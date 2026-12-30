//! Partie en cours chez un joueur : sa voiture et les objets qu'il touche sont simulés ici, sans
//! attendre le réseau. Les autres voitures suivent ce que leurs joueurs envoient.

use crate::effects::Contact;
use crate::lamps;
use crate::net::{self, News, Snapshot, HOST, MAX_PLAYERS};
use crate::physics::*;
use crate::props::{Seen, Spot};
use crate::render::CarView;
use crate::track;
use glam::{Quat, Vec3};
use std::collections::VecDeque;
use std::net::{SocketAddr, UdpSocket};
use std::time::Instant;

#[derive(Clone, Copy, PartialEq)]
enum Slip {
    None,
    Locked,
    Spinning,
}

/// Régime au ralenti, et chute du régime embrayage ouvert, en tours par minute et par seconde.
const IDLE: f32 = 900.0;
const COAST: f32 = 2_800.0;

/// Historique d'une voiture : celle du joueur, ou celle d'un autre reçue du réseau.
#[derive(Default)]
pub struct Replay {
    snaps: VecDeque<Snapshot>,
    spin: [f32; 4],
    pub speed: f32,
    pub rpm: f32,
    pub gear: usize,
    /// Rapport choisi par le joueur ; 0 en boîte automatique.
    pub manual: u8,
    /// Rapport engagé, 0 pour la première.
    pub engaged: u8,
    pub throttle: bool,
    model: u8,
    /// Part de la puissance qui reste au moteur, et roues arrachées.
    pub health: f32,
    lost: [bool; 4],
    /// Pédale d'embrayage enfoncée.
    clutch: bool,
    keys: u8,
    pub limits: u8,
    pub boost: f32,
    pub front_torque: f32,
    /// Avancement de l'allumage des phares, de 0 à 1.
    lights: f32,
    /// Angle du volant, qui suit les roues, et pression montrée par l'aiguille du turbo.
    wheel: f32,
    needle: f32,
    /// Violence du dernier choc, en m/s perdus d'un tick à l'autre ; remis à zéro une fois joué.
    pub impact: f32,
    wheels: [Vec3; 4],
    /// Gaz relâchés à l'instant.
    pub lifted: bool,
    /// Voiture à dessiner pour cette image.
    pub view: Option<CarView>,
    link: Link,
}

/// Suivi de l'horloge d'un autre joueur. Sa voiture est montrée avec un court retard, pour lisser
/// l'arrivée irrégulière des paquets, puis avancée d'autant selon son élan.
#[derive(Default)]
struct Link {
    /// Instant montré, sur son horloge, en ticks.
    clock: f64,
    /// Avance du dernier paquet sur cet instant : la plus faible récente, et la moyenne.
    least: f32,
    ahead: f32,
    heard: f32,
    ping: f32,
    /// Vitesse et lacet lissés.
    velocity: Vec3,
    spin: f32,
}

/// Tours du volant pour les roues : un tour et demi au braquage maximal de 0,6 rad ; et vitesse des bras, en rad/s.
const WHEEL_RATIO: f32 = 1.5 * std::f32::consts::TAU / 0.6;
const WHEEL_PACE: f32 = 15.0;
/// Avance minimale voulue, en ticks : un paquet entier, et un peu de marge.
const MARGIN: f32 = 1.3;
/// Anticipation maximale, en secondes.
const FORESEE: f32 = 0.15;

fn velocity(a: &Snapshot, b: &Snapshot, from: impl Fn(&Snapshot) -> Vec3) -> Vec3 {
    (from(b) - from(a)) / ((b.tick - a.tick).max(1) as f32 * TICK)
}

impl Replay {
    fn push(&mut self, s: Snapshot) {
        if self.snaps.back().is_some_and(|last| s.tick <= last.tick) {
            if s.tick.saturating_add(300) > self.snaps.back().map_or(0, |l| l.tick) {
                return; // paquet en retard ou en double
            }
            *self = Replay::default(); // ce joueur a relancé son jeu
        }
        self.snaps.push_back(s);
        if self.snaps.len() > 30 {
            self.snaps.pop_front();
        }
        if let [.., a, b, c] = self.snaps.make_contiguous() {
            let mid = |s: &Snapshot| center(&s.points);
            let shock = (velocity(b, c, mid) - velocity(a, b, mid)).length();
            // Une réparation arrête aussi la voiture net : ce n'est pas un choc.
            let repaired = (a.keys | b.keys | c.keys) & RESET != 0 || mid(b).distance(mid(c)) > 2.0;
            if !repaired && c.tick - a.tick <= 4 {
                self.impact = self.impact.max(shock);
            }
        }
    }

    /// Reçoit l'état envoyé par un autre joueur.
    fn hear(&mut self, s: Snapshot) {
        let (tick, ping) = (s.tick, s.ping);
        self.push(s);
        let l = &mut self.link;
        let ahead = (tick as f64 - l.clock) as f32;
        (l.heard, l.ping) = (0.0, ping);
        if ahead.abs() > 20.0 {
            (l.clock, l.least, l.ahead) = (tick as f64 - 2.0, 2.0, 2.0);
            return;
        }
        l.ahead += (ahead - l.ahead) * 0.05;
        l.least = if ahead < l.least { ahead } else { l.least + (ahead - l.least) * 0.01 };
    }

    /// Fait avancer l'horloge d'un autre joueur et calcule où montrer sa voiture ;
    /// `ping` : aller-retour du joueur d'ici avec l'hôte.
    fn watch(&mut self, dt: f32, ping: f32) {
        let l = &mut self.link;
        l.heard += dt;
        // Horloge accélérée ou ralentie en douceur : un réseau régulier permet de coller au présent
        let step = (dt / TICK) as f64;
        let fix = ((l.least - MARGIN) as f64 * dt as f64 * 1.5).clamp(-0.15 * step, 0.15 * step);
        l.clock += step + fix;
        l.least -= fix as f32;
        l.ahead -= fix as f32;
        let (clock, present) = (l.clock, l.clock + l.ahead as f64);
        let path = (l.ping + ping) / 2.0;
        self.view = self.sample(clock, dt);
        let (Some(view), Some(new)) = (&mut self.view, self.snaps.back()) else { return };
        let old = &self.snaps[self.snaps.len().saturating_sub(4)];
        let (f, g) = (forward(&old.points), forward(&new.points));
        let turned = (g.x.atan2(g.z) - f.x.atan2(f.z) + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
        let span = (new.tick - old.tick).max(1) as f32 * TICK;
        let moved = velocity(old, new, |s| center(&s.points));
        let l = &mut self.link;
        if moved.length() > 125.0 || new.tick == old.tick {
            (l.velocity, l.spin) = (Vec3::ZERO, 0.0); // réapparition
        } else {
            let near = 1.0 - (-18.0 * dt).exp();
            l.velocity = l.velocity.lerp(moved, near);
            l.spin += ((turned / span).clamp(-6.0, 6.0) - l.spin) * near;
        }
        // Sa vraie place en ce moment : le retard d'affichage et le trajet des paquets, rattrapés sur son élan
        let late = ((present - clock.min(new.tick as f64)) as f32 * TICK + path).clamp(0.0, FORESEE);
        let (middle, turn) = (center(&view.points), Quat::from_rotation_y(l.spin * late));
        let shift = Quat::from_rotation_y(l.spin * late * 0.5) * l.velocity * late;
        for (i, p) in view.points.iter_mut().enumerate() {
            // Une roue arrachée ne suit plus la voiture
            if i < NODES || !self.lost[i - NODES] {
                *p = middle + turn * (*p - middle) + shift;
            }
        }
    }

    /// Vitesse de chaque nœud d'une voiture montrée à ces points.
    fn flow(&self, points: &[Vec3; POINTS]) -> [Vec3; NODES] {
        let middle = center(points);
        std::array::from_fn(|i| self.link.velocity + (Vec3::Y * self.link.spin).cross(points[i] - middle))
    }

    /// Points et braquage interpolés à l'instant `tick`.
    fn sample(&mut self, tick: f64, dt: f32) -> Option<CarView> {
        let before = self.throttle;
        while self.snaps.len() > 2 && self.snaps[1].tick as f64 <= tick {
            self.snaps.pop_front();
        }
        let a = self.snaps.front()?;
        let b = self.snaps.get(1).unwrap_or(a);
        let span = (b.tick - a.tick).max(1) as f32;
        let moved = center(&b.points) - center(&a.points);
        // Au-delà de 2 m par tick (430 km/h) c'est une réapparition : pas d'interpolation.
        let teleport = moved.length() > 2.0 * span;
        let t = if teleport { 1.0 } else { ((tick - a.tick as f64) as f32 / span).clamp(0.0, 1.0) };
        if !teleport && b.tick > a.tick {
            self.speed = moved.dot(forward(&b.points)) / (span * TICK);
            self.wheels = std::array::from_fn(|w| velocity(a, b, |s| s.points[NODES + w]));
        }
        (self.keys, self.limits, self.boost, self.front_torque) = (b.keys, b.limits, b.boost, b.front_torque);
        let step = dt / lamps::duration(b.look.model);
        self.lights = if b.lights { (self.lights + step).min(1.0) } else { (self.lights - step).max(0.0) };
        let soft = match (&a.soft, &b.soft) {
            (Some(a), Some(b)) => Some(a.lerp(b, t)),
            (_, b) => b.clone(),
        };
        self.lost = soft.as_ref().map_or([false; 4], |s| s.lost);
        self.health = soft.as_ref().map_or(1.0, |s| s.health);
        for w in 0..4 {
            let rolling = match self.wheelslip(w) {
                _ if self.lost[w] => self.wheels[w].with_y(0.0).length(),
                Slip::None => self.speed,
                Slip::Locked => 0.0,
                Slip::Spinning => self.speed + 12.0,
            };
            self.spin[w] += rolling * dt / WHEEL_RADIUS;
        }
        self.throttle = b.keys & THROTTLE != 0 && !b.shifting;
        self.lifted = before && !self.throttle;
        let launch = if self.throttle && self.speed.abs() < 5.0 { 3200.0 } else { 0.0 };
        (self.manual, self.engaged, self.model) = (b.gear, b.engaged, b.look.model);
        self.clutch = b.clutch;
        // Roues qui patinent : le moteur s'emballe.
        let flare = if (0..4).any(|w| self.wheelslip(w) == Slip::Spinning) { 1500.0 } else { 0.0 };
        let (shifting, engaged) = (b.shifting, b.engaged);
        let steer = a.steer + (b.steer - a.steer) * t;
        // Les bras vont moins vite que les roues du jeu, qui braquent en un dixième de seconde
        self.wheel += ((steer * WHEEL_RATIO - self.wheel) * (1.0 - (-14.0 * dt).exp())).clamp(-WHEEL_PACE * dt, WHEEL_PACE * dt);
        self.needle += (crate::hud::bar(self.model, self.boost, self.throttle) - self.needle) * (1.0 - (-12.0 * dt).exp());
        let mut view = CarView {
            points: std::array::from_fn(|i| a.points[i].lerp(b.points[i], t)),
            steer,
            spin: self.spin,
            look: b.look,
            brake: b.keys & (BRAKE | HANDBRAKE) != 0,
            lights: self.lights,
            wheel: self.wheel,
            dials: [0.0; 3],
            soft,
        };
        self.rev(shifting, engaged, flare, launch, dt);
        view.dials = [self.speed.abs() * 3.6, self.rpm, self.needle];
        Some(view)
    }

    /// Fait évoluer le régime moteur ; `least` : régime tenu au démarrage, `flare` : emballement des roues.
    fn rev(&mut self, shifting: bool, engaged: u8, flare: f32, least: f32, dt: f32) {
        let open = engaged + 1 == NEUTRAL || self.clutch;
        let revving = open && self.throttle;
        let (target, fall) = if shifting || open {
            // Embrayage ouvert, gaz relâchés : le moteur ralentit seul, retenu par son volant d'inertie.
            (if revving { REDLINE } else { IDLE }, COAST)
        } else {
            // Puis l'embrayage ramène le régime à celui des roues.
            ((drivetrain(self.model, self.speed, engaged + 1).1 + flare).max(least).min(REDLINE), 9_000.0)
        };
        let rise = if revving { 8_000.0 } else { 14_000.0 };
        let near = (target - self.rpm) * (dt * 12.0).min(1.0);
        self.rpm = (self.rpm + near.clamp(-fall * dt, rise * dt)).max(IDLE);
    }

    /// Une roue bloquée ou qui patine, quand l'aide correspondante est coupée.
    fn wheelslip(&self, w: usize) -> Slip {
        if (self.keys & NO_ABS != 0 && self.limits & 1 << w != 0) || (self.keys & HANDBRAKE != 0 && w < 2) {
            Slip::Locked
        } else if self.keys & NO_TCS != 0 && self.limits & 16 << w != 0 {
            Slip::Spinning
        } else {
            Slip::None
        }
    }

    /// Roues au contact du sol, avec leur glissement.
    pub fn contacts(&self, id: usize, view: &CarView) -> Vec<Contact> {
        (0..4)
            .filter_map(|w| {
                if self.lost[w] {
                    return None;
                }
                let center = view.points[NODES + w];
                let (floor, _) = track::current().ground(center.x, center.z);
                if center.y - floor > WHEEL_RADIUS + 0.08 {
                    return None;
                }
                let (fwd, up) = wheel_frame(&view.points, w, view.steer);
                let v = self.wheels[w];
                let scrub = if v.length() > 2.0 { scrub(w, v, fwd, up) } else { 0.0 };
                let locked = match self.wheelslip(w) {
                    Slip::None => 0.0,
                    Slip::Locked => (v.length() / 8.0).min(1.0),
                    Slip::Spinning => 0.75,
                };
                // Un pneu crisse près de sa limite, mais ne marque la route que s'il glisse pour de bon.
                let slip = ((scrub - SKID) / 1.8).clamp(0.0, 1.0).max(locked);
                let squeal = ((scrub - 0.9) / 2.0).clamp(0.0, 1.0).max(locked);
                let surface = track::current().surface(center.x, center.z);
                Some(Contact { car: id, wheel: w, center, velocity: v, slip, squeal, surface })
            })
            .collect()
    }
}

/// Commandes et réglages du joueur, en plus de ses touches.
#[derive(Clone, Copy, Default)]
pub struct Setup {
    /// 0 : boîte automatique ; sinon rapport choisi.
    pub gear: u8,
    /// Boîte manuelle complète, et pédale d'embrayage enfoncée.
    pub full: bool,
    pub clutch: bool,
    pub lights: bool,
    /// Conduite, voir hud::PHYSICS.
    pub physics: u8,
    /// Aide au redressement, de 0 à 10.
    pub assist: u8,
    /// Adhérence, voir Prefs::grip.
    pub grip: u8,
}

impl Setup {
    fn apply(&self, car: &mut Car) {
        car.gear = self.gear.min(REVERSE);
        (car.full, car.clutch) = (self.full, self.full && self.clutch);
        car.set_physics(self.physics);
        car.assist = self.assist.min(10) as f32 / 10.0;
        car.grip = 0.5 + self.grip.min(20) as f32 * 0.05;
        car.lights = self.lights;
    }
}

/// Ticks rattrapés au plus en une image : au-delà, le jeu ralentit.
const CATCH_UP: u32 = 6;
/// Après un contact vu d'ici, les chocs annoncés par l'autre joueur font double emploi pendant ce nombre de ticks.
const FELT: u32 = 20;

pub struct Session {
    socket: UdpSocket,
    host: SocketAddr,
    look: Look,
    /// Simulation locale ; absente tant que l'hôte n'a pas répondu.
    sim: Option<Sim>,
    pub me: usize,
    map: u8,
    pub night: Option<bool>,
    pub replays: [Replay; MAX_PLAYERS],
    pub seen: Seen,
    tick: u32,
    /// Temps écoulé depuis le dernier tick, en ticks.
    spare: f32,
    /// Touches vues depuis le dernier tick : un appui bref n'est pas perdu.
    pressed: u8,
    before: u8,
    /// Tick du dernier contact avec chaque voiture.
    felt: [u32; MAX_PLAYERS],
    born: Instant,
    heard: Instant,
    asked: Option<Instant>,
    ping: f32,
}

impl Session {
    pub fn new(host: SocketAddr, look: Look) -> std::io::Result<Self> {
        let socket = UdpSocket::bind("0.0.0.0:0")?;
        socket.set_nonblocking(true)?;
        let now = Instant::now();
        Ok(Session {
            socket,
            host,
            look,
            sim: None,
            me: 0,
            map: 0,
            night: None,
            replays: Default::default(),
            seen: Seen::default(),
            tick: 1000,
            spare: 0.0,
            pressed: 0,
            before: 0,
            felt: [0; MAX_PLAYERS],
            born: now,
            heard: now,
            asked: None,
            ping: 0.0,
        })
    }

    /// La voiture du joueur.
    pub fn mine(&self) -> &Replay {
        &self.replays[self.me]
    }

    /// Secondes écoulées depuis la dernière réponse de l'hôte.
    pub fn silence(&self) -> f32 {
        self.heard.elapsed().as_secs_f32()
    }

    fn send(&self, packet: &[u8]) {
        // Une perte est sans effet : l'état complet repart au tick suivant.
        let _ = self.socket.send_to(packet, self.host);
    }

    /// Lit le courrier et garde le contact avec l'hôte ; vrai si le circuit vient de changer.
    pub fn receive(&mut self) -> bool {
        if self.asked.is_none_or(|t| t.elapsed().as_millis() >= 50) {
            self.asked = Some(Instant::now());
            self.send(&net::join(self.born.elapsed().as_millis() as u32));
        }
        let (mut mail, host) = (Vec::new(), self.host);
        net::receive(&self.socket, |data, from| mail.extend(net::read(data).filter(|_| from == host)));
        let mut changed = false;
        for news in mail {
            changed |= self.learn(news);
        }
        changed
    }

    fn learn(&mut self, news: News) -> bool {
        match news {
            News::Welcome { you, map, night, stamp } => {
                self.heard = Instant::now();
                let trip = (self.born.elapsed().as_millis() as u32).saturating_sub(stamp) as f32 / 1000.0;
                self.ping = if self.ping == 0.0 { trip } else { self.ping + (trip - self.ping) * 0.1 };
                self.night = Some(night);
                let moved = self.sim.is_none() || map != self.map;
                if moved {
                    let mut sim = Sim::new(track::get(map), MAX_PLAYERS);
                    sim.spawn_at_start(you, self.look);
                    track::set_current_map(map);
                    (self.sim, self.map) = (Some(sim), map);
                    (self.replays, self.seen) = Default::default();
                } else if you != self.me {
                    // L'hôte nous avait perdus de vue : la voiture reste où elle est, sous un autre rang.
                    if let Some(sim) = &mut self.sim {
                        sim.cars[you] = sim.cars[self.me].take();
                    }
                    self.replays = Default::default();
                }
                self.me = you;
                return moved;
            }
            News::Car(s) if s.map == self.map && s.car != self.me => self.replays[s.car].hear(*s),
            News::Props { from, map, tick, items } if map == self.map && from != self.me => {
                let Some(sim) = &mut self.sim else { return false };
                for m in items.iter().filter(|m| sim.props.receive(m)) {
                    if from == HOST || m.home {
                        self.seen.put(sim.track, m.id, m.place);
                    } else {
                        self.seen.push(sim.track, from, tick, m.id, m.place);
                    }
                }
            }
            News::Blow { with, impulse, at } if with != self.me => {
                // Choc que l'autre joueur a vu et pas nous : son retard ne doit pas nous en dispenser.
                if self.tick.saturating_sub(self.felt[with]) > FELT {
                    if let Some(car) = self.sim.as_mut().and_then(|s| s.cars[self.me].as_mut()) {
                        car.shove(impulse, car.center() + at);
                    }
                }
            }
            _ => {}
        }
        false
    }

    /// Avance la partie de `dt` secondes et prépare la vue de chaque voiture.
    pub fn advance(&mut self, dt: f32, keys: u8, setup: &Setup) {
        let (me, ping) = (self.me, self.ping);
        let Some(sim) = &mut self.sim else { return };
        for (id, replay) in self.replays.iter_mut().enumerate().filter(|(id, _)| *id != me) {
            if replay.link.heard > 1.0 {
                *replay = Replay::default(); // joueur parti
            }
            replay.watch(dt, ping);
            if replay.view.is_none() {
                sim.cars[id] = None;
            }
        }
        self.pressed |= keys;
        self.spare += dt / TICK;
        let mut steps = self.spare as u32;
        self.spare -= steps as f32;
        steps = steps.min(CATCH_UP);
        for k in 0..steps {
            for (id, replay) in self.replays.iter().enumerate().filter(|(id, _)| *id != me) {
                let Some(view) = &replay.view else { continue };
                let flow = replay.flow(&view.points);
                let ahead = replay.link.velocity * (k as f32 * TICK);
                sim.follow(id, view.look, &view.points.map(|p| p + ahead), &flow);
            }
            if self.pressed & !self.before & RESET != 0 {
                sim.reset(me);
            }
            self.before = self.pressed;
            if let Some(car) = &mut sim.cars[me] {
                car.keys = self.pressed;
                setup.apply(car);
            }
            self.pressed = keys;
            #[cfg(debug_assertions)]
            if let Some((speed, turn, side, wheel)) = crate::dev::ram(me) {
                if let Some((p, ahead, look)) = sim.cars[me].as_ref().map(|c| (c.center(), forward(&c.points()), c.look)) {
                    let across = Vec3::Y.cross(ahead).normalize_or_zero() * side;
                    sim.spawn(me, p + across, ahead.x.atan2(ahead.z) + turn, look);
                    if let Some(car) = &mut sim.cars[me] {
                        setup.apply(car);
                        car.throw(forward(&car.points()) * speed);
                        if let Some((soft, w)) = car.soft.as_mut().zip(wheel) {
                            soft.lose_wheel(w as usize);
                        }
                    }
                }
            }
            sim.tick();
            self.tick += 1;
            let mut out = Vec::new();
            if let Some(car) = &sim.cars[me] {
                let s = Snapshot::of(car, me, self.tick, self.map, ping);
                out.push(net::encode(&s));
                self.replays[me].push(s);
            }
            for b in &sim.blows {
                self.felt[b.slot] = self.tick;
                out.push(net::blow(b.slot, b.impulse, b.at));
            }
            let moved = sim.props.news();
            for m in &moved {
                self.seen.push(sim.track, me, self.tick, m.id, m.place);
            }
            out.extend(net::encode_props(me, self.map, self.tick, &moved));
            for packet in out {
                let _ = self.socket.send_to(&packet, self.host);
            }
        }
        for (id, replay) in self.replays.iter_mut().enumerate() {
            if id == me {
                replay.view = replay.sample(self.tick as f64 - 1.0 + self.spare as f64, dt);
            } else if let Some(view) = &mut replay.view {
                let nudge = sim.nudge(id);
                let lost = replay.lost;
                view.points.iter_mut().enumerate().filter(|(i, _)| *i < NODES || !lost[i - NODES]).for_each(|(_, p)| *p += nudge);
            }
        }
    }

    /// Objets du circuit, chacun à l'heure de celui qui l'a déplacé.
    pub fn props(&mut self) -> Vec<Spot> {
        let (me, now, replays) = (self.me, self.tick as f64 - 1.0 + self.spare as f64, &self.replays);
        self.seen.sample(track::current(), |id| if id == me { now } else { replays.get(id).map_or(f64::MAX, |r| r.link.clock) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::start_host;
    use std::time::Duration;

    /// Relais entre un joueur et l'hôte, qui retarde chaque paquet et en perd quelques-uns.
    fn slow_line(host: SocketAddr, delay: u64, jitter: u64) -> SocketAddr {
        let [near, far] = [(); 2].map(|_| {
            let s = UdpSocket::bind("127.0.0.1:0").unwrap();
            s.set_nonblocking(true).unwrap();
            s
        });
        let at = near.local_addr().unwrap();
        std::thread::spawn(move || {
            let (mut player, mut dice, mut queue) = (None, 7u64, Vec::new());
            loop {
                for (back, s) in [(false, &near), (true, &far)] {
                    net::receive(s, |d, from| {
                        player = if back { player } else { Some(from) };
                        dice = dice.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        if (dice >> 33) % 50 != 0 {
                            queue.push((Instant::now() + Duration::from_millis(delay + (dice >> 40) % (jitter + 1)), back, d.to_vec()));
                        }
                    });
                }
                let now = Instant::now();
                queue.retain(|(due, back, d)| {
                    if *due <= now {
                        let _ = if *back { near.send_to(d, player.unwrap()) } else { far.send_to(d, host) };
                    }
                    *due > now
                });
                std::thread::sleep(Duration::from_millis(1));
            }
        });
        at
    }

    /// Fait jouer tout le monde en temps réel ; `each` voit les parties après chaque image.
    fn play(players: &mut [Session], keys: &[u8], seconds: f32, mut each: impl FnMut(f32, &mut [Session])) {
        let setup = Setup { physics: 1, assist: 10, grip: 10, ..Default::default() };
        let (start, mut last) = (Instant::now(), Instant::now());
        while start.elapsed().as_secs_f32() < seconds {
            std::thread::sleep(Duration::from_millis(5));
            let dt = last.elapsed().as_secs_f32();
            last = Instant::now();
            for (p, k) in players.iter_mut().zip(keys) {
                p.receive();
                p.advance(dt, *k, &setup);
            }
            each(start.elapsed().as_secs_f32(), players);
        }
    }
    fn place(p: &Session, car: usize) -> Option<Vec3> {
        p.replays[car].view.as_ref().map(|v| center(&v.points))
    }

    /// Deux joueurs à 60-80 ms de l'hôte chacun : sa voiture répond tout de suite, celle de l'autre suit sans à-coups.
    #[test]
    fn own_car_is_immediate_and_others_follow_smoothly_on_a_slow_line() {
        let _alone = crate::PACE.write();
        start_host(17790).unwrap();
        let host: SocketAddr = "127.0.0.1:17790".parse().unwrap();
        let mut two = [0, 2].map(|model| Session::new(slow_line(host, 30, 10), Look { model, paint: 3, wheels: 1 }).unwrap());
        play(&mut two, &[0, 0], 2.0, |_, _| {});
        let (a, b) = (two[0].me, two[1].me);
        assert!(a != b && two[0].silence() < 0.5 && (0.05..0.12).contains(&two[0].ping));
        assert_eq!(two[1].replays[a].view.as_ref().unwrap().look, two[0].look);
        let from = place(&two[0], a).unwrap();
        let (mut replied, mut worst, mut jolts, mut past) = (None, 0.0f32, [0.0f32; 2], Vec::new());
        play(&mut two, &[THROTTLE, 0], 4.0, |t, two| {
            let seen = [0, 1].map(|who| place(&two[who], a).unwrap());
            if replied.is_none() && two[0].replays[a].speed > 0.02 {
                replied = Some(t);
            }
            past.push((t, seen));
            if t > 1.0 {
                worst = worst.max(seen[0].distance(seen[1]));
                // Variation de vitesse entre deux tranches de 50 ms, chez le conducteur puis chez l'autre
                let back = |d: f32| past.iter().rev().find(|p| t - p.0 >= d).unwrap();
                let (p, q) = (back(0.1), back(0.05));
                for who in 0..2 {
                    let v = |a: &(f32, [Vec3; 2]), b: &(f32, [Vec3; 2])| (b.1[who] - a.1[who]) / (b.0 - a.0);
                    jolts[who] = jolts[who].max((v(q, &(t, seen)) - v(p, q)).length());
                }
            }
        });
        let gone = place(&two[0], a).unwrap().distance(from);
        println!("réponse en {replied:?} s, {gone:.1} m parcourus, écart vu par l'autre {worst:.2} m, à-coups {jolts:.2?} m/s, vitesse {:.1}", two[0].mine().speed);
        assert!(gone > 15.0 && replied.unwrap() < 0.08 && worst < 1.0 && jolts[1] < jolts[0] + 4.0);
        assert_eq!(two[1].replays[a].keys, THROTTLE);
        assert!(place(&two[1], b).unwrap().distance(place(&two[0], b).unwrap()) < 0.05);
    }

    /// Un joueur en percute un autre, arrêté devant lui : les deux le ressentent, et leurs écrans finissent d'accord.
    #[test]
    fn a_shunt_moves_both_cars_on_both_screens() {
        let _alone = crate::PACE.write();
        start_host(17791).unwrap();
        let host: SocketAddr = "127.0.0.1:17791".parse().unwrap();
        let mut two = [(); 2].map(|_| Session::new(slow_line(host, 30, 10), Look::default()).unwrap());
        play(&mut two, &[0, 0], 1.5, |_, _| {});
        // Le second se place 14 m derrière le premier, dans son axe
        let ids = [two[0].me, two[1].me];
        let front = two[0].sim.as_ref().unwrap().cars[ids[0]].as_ref().unwrap().points();
        let to = center(&front) - forward(&front) * 14.0;
        two[1].sim.as_mut().unwrap().drop_at(ids[1], to, forward(&front));
        play(&mut two, &[0, 0], 0.7, |_, _| {});
        let before = place(&two[0], ids[0]).unwrap();
        let (mut fastest, mut crash) = ([0.0f32; 2], 0.0f32);
        play(&mut two, &[0, THROTTLE], 3.2, |_, two| {
            for who in 0..2 {
                fastest[who] = fastest[who].max(two[who].mine().speed);
            }
            crash = crash.max(two[0].mine().impact);
        });
        play(&mut two, &[HANDBRAKE, HANDBRAKE], 3.0, |_, _| {});
        let pushed = place(&two[0], ids[0]).unwrap().distance(before);
        let apart = [0, 1].map(|who| place(&two[0], ids[who]).unwrap().distance(place(&two[1], ids[who]).unwrap()));
        println!("vitesses {fastest:.1?} m/s, choc ressenti {crash:.1} m/s, poussé de {pushed:.1} m, désaccord {apart:.2?} m");
        // La même scène sur un seul PC
        let mut one = Sim::new(track::get(0), 2);
        one.drop_at(0, center(&front), forward(&front));
        let setup = Setup { physics: 1, assist: 10, grip: 10, ..Default::default() };
        one.drop_at(1, to, forward(&front));
        let (mut top, mut start) = ([0.0f32; 2], Vec3::ZERO);
        for tick in 0..414 {
            for (car, go) in one.cars.iter_mut().flatten().zip([false, true]) {
                setup.apply(car);
                car.keys = if tick >= 234 { HANDBRAKE } else if go && tick >= 42 { THROTTLE } else { 0 };
            }
            one.tick();
            let v = [0, 1].map(|i| one.cars[i].as_ref().unwrap().body().velocity.length());
            if tick == 41 {
                start = one.cars[0].as_ref().unwrap().center();
            }
            top = [top[0].max(v[0] * (tick > 41) as u8 as f32), top[1].max(v[1])];
        }
        let far = one.cars[0].as_ref().unwrap().center().distance(start);
        println!("sur un seul PC : vitesses {top:.1?} m/s, poussé de {far:.1} m");
        assert!(fastest[0] > top[0] * 0.4 && fastest[0] < top[0] * 1.6 + 1.0 && crash > 1.0 && pushed > 2.0 && pushed < far * 2.0 + 5.0);
        assert!(apart.iter().all(|a| *a < 0.8));
    }

    /// Boîte complète, débrayé : le régime descend gaz relâchés jusqu'au ralenti, et monte si l'on accélère.
    #[test]
    fn engine_speed_follows_the_throttle_while_the_clutch_is_down() {
        let mut r = Replay { rpm: 6000.0, speed: 16.0, clutch: true, ..Default::default() };
        for _ in 0..30 {
            r.rev(false, 0, 0.0, 0.0, 1.0 / 60.0);
        }
        assert!((4_400.0..4_800.0).contains(&r.rpm)); // une demi-seconde
        r.throttle = true;
        for _ in 0..6 {
            r.rev(false, 1, 0.0, 0.0, 1.0 / 60.0);
        }
        assert!(r.rpm > 5_000.0);
        r.throttle = false;
        for _ in 0..180 {
            r.rev(false, 1, 0.0, 0.0, 1.0 / 60.0);
        }
        assert!((r.rpm - IDLE).abs() < 30.0);
        r.clutch = false;
        for _ in 0..60 {
            r.rev(false, 1, 0.0, 0.0, 1.0 / 60.0);
        }
        assert!((r.rpm - drivetrain(0, 16.0, 2).1).abs() < 60.0); // embrayé : régime des roues
    }

    /// Passage de rapport : le régime descend lentement embrayage ouvert, puis rejoint celui des roues.
    #[test]
    fn engine_speed_falls_gently_during_a_shift() {
        let mut r = Replay { rpm: 7000.0, speed: 16.0, ..Default::default() };
        for _ in 0..27 {
            r.rev(true, 0, 0.0, 0.0, 1.0 / 60.0);
        }
        println!("régime après 0,45 s d'embrayage : {:.0}", r.rpm);
        assert!((5_400.0..6_200.0).contains(&r.rpm));
        for _ in 0..40 {
            r.rev(false, 1, 0.0, 0.0, 1.0 / 60.0);
        }
        assert!((r.rpm - drivetrain(0, 16.0, 2).1).abs() < 60.0);
        // Au point mort, l'accélérateur fait monter le moteur sans bouger la voiture.
        r.throttle = true;
        for _ in 0..90 {
            r.rev(false, NEUTRAL - 1, 0.0, 0.0, 1.0 / 60.0);
        }
        assert!(r.rpm > 6_500.0);
    }
}
