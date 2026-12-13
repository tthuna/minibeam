#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod audio;
mod circuit;
mod controls;
#[cfg(debug_assertions)]
mod dev;
mod effects;
mod hud;
mod lamps;
mod menu;
mod net;
mod physics;
mod render;
mod shaders;
mod touge;
mod track;
mod ui;

use audio::{Audio, CarSound, Listener, Sound};
use controls::Controls;
use effects::{Contact, Effects};
use macroquad::prelude::*;
use menu::App;
use net::Snapshot;
use physics::*;
use render::{CarView, Mirror, Renderer, Scene};
use std::collections::VecDeque;
use std::net::{SocketAddr, UdpSocket};
use track::Surface;
use ui::{Ui, YELLOW};

/// Retard d'affichage, en ticks, pour absorber la gigue réseau.
const DELAY: f64 = 2.0;

#[derive(Clone, Copy, PartialEq)]
enum Slip {
    None,
    Locked,
    Spinning,
}

/// Historique d'une voiture reçue du réseau.
/// Régime au ralenti, et chute du régime embrayage ouvert, en tours par minute et par seconde.
const IDLE: f32 = 900.0;
const COAST: f32 = 2_800.0;
/// Durée pendant laquelle le régime se maintient quand le joueur débraye, en secondes.
const HOLD: f32 = 1.5;

/// Déplacement de la caméra voulu par le joueur, à la souris.
struct FreeCamera {
    yaw: f32,
    pitch: f32,
    /// Éloignement, 1 pour la distance d'origine.
    zoom: f32,
    mouse: Vec2,
    /// Retour en douceur vers la position d'origine.
    returning: bool,
}

impl FreeCamera {
    fn new() -> Self {
        FreeCamera { yaw: 0.0, pitch: 0.0, zoom: 1.0, mouse: mouse_position().into(), returning: false }
    }

    /// Lit la souris : clic maintenu pour tourner, molette pour s'éloigner.
    fn control(&mut self, driving: bool) {
        let mouse: Vec2 = mouse_position().into();
        let moved = mouse - self.mouse;
        self.mouse = mouse;
        if !driving {
            return;
        }
        let held = [MouseButton::Left, MouseButton::Right].into_iter().any(|b| is_mouse_button_down(b) && !is_mouse_button_pressed(b));
        let wheel = mouse_wheel().1;
        if held && moved != Vec2::ZERO || wheel != 0.0 {
            self.returning = false;
        }
        if held {
            self.turn(moved / screen_height());
        }
        if wheel != 0.0 {
            self.zoom = (self.zoom * 0.88f32.powf(wheel.signum())).clamp(0.5, 3.5);
        }
    }

    /// Tourne d'un déplacement de souris, en hauteurs d'écran.
    fn turn(&mut self, by: Vec2) {
        use std::f32::consts::{PI, TAU};
        self.yaw = (self.yaw - by.x * 3.5 + PI).rem_euclid(TAU) - PI;
        self.pitch = (self.pitch + by.y * 2.5).clamp(-0.9, 1.3);
    }

    fn settle(&mut self, dt: f32) {
        if self.returning {
            let keep = (-9.0 * dt).exp();
            (self.yaw, self.pitch, self.zoom) = (self.yaw * keep, self.pitch * keep, 1.0 + (self.zoom - 1.0) * keep);
            self.returning = self.yaw.abs() + self.pitch.abs() + (self.zoom - 1.0).abs() > 0.002;
        }
    }

    /// Place de la caméra autour de la voiture, à partir de sa place d'origine.
    fn orbit(&self, eye: Vec3, target: Vec3) -> Vec3 {
        let off = eye - target;
        let flat = off.with_y(0.0);
        let height = (off.y.atan2(flat.length()) + self.pitch).clamp(-0.1, 1.45);
        let around = Quat::from_rotation_y(self.yaw) * flat.normalize_or_zero();
        target + (around * height.cos() + Vec3::Y * height.sin()) * off.length() * self.zoom
    }

    /// Point visé depuis une caméra embarquée : la tête tourne, l'œil ne bouge pas.
    fn look(&self, eye: Vec3, target: Vec3) -> Vec3 {
        let ahead = target - eye;
        let flat = ahead.with_y(0.0);
        let height = (ahead.y.atan2(flat.length()) - self.pitch).clamp(-1.3, 1.3);
        eye + (Quat::from_rotation_y(self.yaw) * flat.normalize_or_zero() * height.cos() + Vec3::Y * height.sin()) * ahead.length()
    }
}

#[derive(Default)]
struct Replay {
    snaps: VecDeque<Snapshot>,
    spin: [f32; 4],
    speed: f32,
    rpm: f32,
    gear: usize,
    /// Rapport choisi par le joueur ; 0 en boîte automatique.
    manual: u8,
    /// Rapport engagé, 0 pour la première.
    engaged: u8,
    throttle: bool,
    model: u8,
    /// Durée depuis que la pédale d'embrayage est enfoncée, en secondes.
    clutch: Option<f32>,
    keys: u8,
    limits: u8,
    boost: f32,
    front_torque: f32,
    /// Avancement de l'allumage des phares, de 0 à 1.
    lights: f32,
    /// Violence du dernier choc, en m/s perdus d'un tick à l'autre ; remis à zéro une fois joué.
    impact: f32,
    wheels: [Vec3; 4],
}

fn velocity(a: &Snapshot, b: &Snapshot, from: impl Fn(&Snapshot) -> Vec3) -> Vec3 {
    (from(b) - from(a)) / ((b.tick - a.tick).max(1) as f32 * TICK)
}

impl Replay {
    fn push(&mut self, s: Snapshot) {
        if self.snaps.back().is_some_and(|last| s.tick <= last.tick) {
            return; // paquet en retard ou en double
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

    /// Points et braquage interpolés à l'instant `tick`.
    fn sample(&mut self, tick: f64, dt: f32) -> Option<CarView> {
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
        for w in 0..4 {
            let rolling = match self.wheelslip(w) {
                Slip::None => self.speed,
                Slip::Locked => 0.0,
                Slip::Spinning => self.speed + 12.0,
            };
            self.spin[w] += rolling * dt / WHEEL_RADIUS;
        }
        self.throttle = b.keys & THROTTLE != 0 && !b.shifting;
        let launch = if self.throttle && self.speed.abs() < 5.0 { 3200.0 } else { 0.0 };
        (self.manual, self.engaged, self.model) = (b.gear, b.engaged, b.look.model);
        self.clutch = b.clutch.then(|| self.clutch.unwrap_or(0.0) + dt);
        // Roues qui patinent : le moteur s'emballe.
        let flare = if (0..4).any(|w| self.wheelslip(w) == Slip::Spinning) { 1500.0 } else { 0.0 };
        let (shifting, engaged) = (b.shifting, b.engaged);
        let view = CarView {
            points: std::array::from_fn(|i| a.points[i].lerp(b.points[i], t)),
            steer: a.steer + (b.steer - a.steer) * t,
            spin: self.spin,
            look: b.look,
            brake: b.keys & (BRAKE | HANDBRAKE) != 0,
            lights: self.lights,
        };
        self.rev(shifting, engaged, flare, launch, dt);
        Some(view)
    }

    /// Fait évoluer le régime moteur ; `least` : régime tenu au démarrage, `flare` : emballement des roues.
    fn rev(&mut self, shifting: bool, engaged: u8, flare: f32, least: f32, dt: f32) {
        let open = engaged + 1 == NEUTRAL || self.clutch.is_some();
        let revving = open && self.throttle;
        let (target, fall) = if !revving && self.clutch.is_some_and(|t| t < HOLD) {
            // Débrayé par le joueur : le régime l'attend, le temps de changer de rapport.
            (self.rpm, 0.0)
        } else if shifting || open {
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
    fn contacts(&self, id: usize, view: &CarView) -> Vec<Contact> {
        (0..4)
            .filter_map(|w| {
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

fn read_keys(controls: &Controls) -> u8 {
    #[cfg(debug_assertions)]
    if dev::keys() != 0 {
        return dev::keys();
    }
    controls.held()
}

/// Place de la caméra embarquée : œil, point visé et champ de vision. Elle suit la tôle, même pliée.
fn onboard(p: &[Vec3; POINTS], view: u8) -> (Vec3, Vec3, f32) {
    let f = forward(p);
    let side = (p[node(2, 0, 2)] + p[node(2, 0, 3)] - p[node(0, 0, 2)] - p[node(0, 0, 3)]).normalize_or_zero();
    let up = f.cross(side).normalize_or_zero();
    if view == 1 {
        // Au pied du pare-brise, capot dans le champ
        let base = (p[node(1, 1, 3)] + p[node(1, 1, 4)]) * 0.5;
        let eye = base - f * 0.05 + up * 0.46;
        (eye, eye + f * 10.0 - up * 1.5, 1.05)
    } else {
        let eye = p[node(1, 0, 5)] + f * 0.30 + up * 0.22;
        (eye, eye + f * 10.0 - up * 0.15, 1.10)
    }
}

/// Joue les sons ponctuels d'une voiture : passage de rapport, décharge du turbo, chocs.
fn one_shots(audio: &mut Audio, car: &mut Replay, model: u8, was_throttle: bool, gain: f32) {
    let gear = car.engaged as usize;
    let turbo = SPECS[model as usize].boost > 0.0;
    if gear != car.gear {
        if gear > car.gear || car.manual > 0 {
            audio.play(Sound::Shift, 0.35 * gain);
        }
        car.gear = gear;
    }
    if turbo && was_throttle && !car.throttle && car.boost > 0.5 {
        audio.play(Sound::Blowoff, 0.5 * gain);
    }
    if car.impact > 1.6 {
        let sound = if car.impact > 4.0 { Sound::Crash } else { Sound::Bump };
        audio.play(sound, (car.impact / 8.0).clamp(0.2, 1.0) * gain);
        // Négatif : délai avant le prochain choc audible
        car.impact = -1.0;
    }
}

/// Une partie, jusqu'au retour au menu.
async fn race(app: &mut App, host: SocketAddr) -> Result<(), String> {
    let socket = UdpSocket::bind("0.0.0.0:0").and_then(|s| s.set_nonblocking(true).map(|_| s));
    let socket = socket.map_err(|e| format!("Réseau indisponible : {e}"))?;
    let mut replays: [Replay; net::MAX_PLAYERS] = Default::default();
    let mut effects = Effects::default();
    let mut me = 0;
    let (mut latest, mut last_packet, started) = (0u32, get_time(), get_time());
    let mut view_tick = 0.0f64;
    let mut eye = Vec3::splat(f32::MAX);
    let mut gear = app.controls.manual() as u8;
    // Dernière demande de rapport refusée, faute d'avoir débrayé
    let mut refused = f64::MIN;
    // La nuit, les phares s'allument d'eux-mêmes au départ.
    let (mut lights, mut night) = (false, None);
    let mut camera = FreeCamera::new();
    let mut changed = f64::MIN; // dernier changement de vue

    let mut pause: Option<menu::PauseMenu> = None;
    #[cfg(debug_assertions)]
    if dev::page().starts_with("pause") {
        pause = Some(menu::PauseMenu::new());
    }
    // Seul sur son propre hôte, le joueur en pause arrête aussi le temps.
    let mut frozen = false;

    loop {
        let dt = if frozen { 0.0 } else { get_frame_time().min(0.1) };
        // En pause, les touches servent au menu : la voiture roule sur son élan.
        let driving = pause.is_none();
        let keys = if driving { read_keys(&app.controls) } else { 0 } | app.prefs.bits();
        if driving && app.controls.next_view() {
            app.prefs.view = (app.prefs.view + 1) % hud::VIEWS.len() as u8;
            menu::save_prefs(&app.prefs);
            changed = get_time();
            camera.returning = true;
        }
        camera.control(driving);
        if driving && app.controls.recenter() {
            camera.returning = true;
        }
        camera.settle(dt);
        let (full, clutch) = (app.controls.full(), driving && app.controls.clutch());
        if app.controls.manual() {
            let mut step = if driving { app.controls.shift() } else { 0 };
            if full && !clutch && step != 0 {
                (step, refused) = (0, get_time());
                app.audio.play(Sound::Ratchet, 0.5);
            }
            // Une voiture réparée repart arrêtée, donc en première.
            gear = match gear {
                _ if keys & RESET != 0 => 1,
                0 => replays[me].engaged + 1, // boîte manuelle choisie en pleine partie
                _ => shift(app.look.model, gear, step, replays[me].speed),
            };
        } else {
            gear = 0;
        }
        if driving && app.controls.toggle_lights() {
            lights = !lights;
            app.audio.play(Sound::Click, 0.6);
        }
        net::send_keys(&socket, host, keys, net::Setup { gear, full, clutch, lights, realistic: app.prefs.realistic, assist: app.prefs.assist, grip: app.prefs.grip }, app.look);
        net::receive(&socket, |data, from| {
            let Some(s) = net::decode(data).filter(|_| from == host) else { return };
            // L'hôte a redémarré : ses ticks repartent de zéro.
            if s.tick.saturating_add(300) < latest {
                replays = Default::default();
                latest = 0;
            }
            if s.map != track::current_map() {
                // L'hôte a choisi un autre circuit : fumée et traces n'y ont plus leur place.
                track::set_current_map(s.map);
                replays = Default::default();
                effects = Effects::default();
            }
            me = s.you;
            if night != Some(s.night) {
                (night, lights) = (Some(s.night), s.night);
                #[cfg(debug_assertions)]
                {
                    lights |= dev::lights();
                }
            }
            latest = latest.max(s.tick);
            last_packet = get_time();
            replays[s.car].push(s);
        });

        view_tick += (dt / TICK) as f64;
        let drift = latest as f64 - DELAY - view_tick;
        view_tick += if drift.abs() > 15.0 { drift } else { drift * dt as f64 * 2.0 };

        let (mut cars, mut sounds, mut mine, mut gravel) = (Vec::new(), Vec::new(), None, 0.0);
        for (id, replay) in replays.iter_mut().enumerate() {
            // Plus de nouvelles depuis 1 s alors que l'hôte émet : joueur parti.
            if replay.snaps.back().is_some_and(|s| s.tick.saturating_add(60) < latest) {
                *replay = Replay::default();
            }
            let was_throttle = replay.throttle;
            let Some(view) = replay.sample(view_tick, dt) else { continue };
            let pos = center(&view.points);
            let contacts = replay.contacts(id, &view);
            let mut skid = 0.0f32;
            for c in &contacts {
                effects.wheel(c, dt);
                if matches!(c.surface, Surface::Asphalt | Surface::Kerb) {
                    skid = skid.max(c.squeal);
                } else if id == me {
                    let loud = if c.surface == Surface::Gravel { 0.25 } else { 0.08 };
                    gravel += loud * (c.velocity.length() / 15.0).min(1.0);
                }
            }
            let gain = if id == me { 1.0 } else { 1.0 / (1.0 + (pos.distance(eye) / 10.0).powi(2)) };
            if replay.impact < 0.0 {
                replay.impact = (replay.impact + dt * 4.0).min(0.0);
            }
            one_shots(&mut app.audio, replay, view.look.model, was_throttle, gain);
            let (rpm, throttle) = (replay.rpm, replay.throttle);
            sounds.push(CarSound { id, model: view.look.model, pos, rpm, throttle, skid });
            if id == me {
                mine = Some(cars.len());
            }
            cars.push(view);
        }

        if let Some(p) = mine.map(|i| &cars[i].points) {
            let speed = replays[me].speed.abs();
            let target = center(p) + Vec3::Y * 0.75;
            let f = forward(p);
            #[cfg(debug_assertions)]
            let f = Quat::from_rotation_y(dev::view()) * f;
            let wanted = target - vec3(f.x, 0.0, f.z).normalize_or_zero() * 5.4 + Vec3::Y * 0.75;
            eye = eye.lerp(wanted, 1.0 - (-(7.0 + speed * 0.25) * dt).exp());
            if !(eye.distance(target) < 25.0) {
                eye = wanted;
            }
            eye.y = eye.y.max(track::current().ground(eye.x, eye.z).0 + 0.5);
            let sprites = effects.sprites(eye, dt);
            let wide = (speed / 70.0).min(1.0) * 0.25;
            let (eye, target, fov) = match app.prefs.view {
                0 => {
                    let eye = camera.orbit(eye, target);
                    (eye.with_y(eye.y.max(track::current().ground(eye.x, eye.z).0 + 0.4)), target, 0.95 + wide)
                }
                view => {
                    let (eye, target, fov) = onboard(p, view);
                    let target = camera.look(eye, target);
                    // Voiture sur le toit : la caméra reste au-dessus du sol.
                    (eye.with_y(eye.y.max(track::current().ground(eye.x, eye.z).0 + 0.2)), target, fov + wide * 0.5)
                }
            };
            // Œil du rétroviseur : au-dessus de la lunette arrière, vers l'arrière
            let flat = f.with_y(0.0).normalize_or_zero();
            let back = center(p) + Vec3::Y * 0.85 - flat * 1.2;
            let mirror = Mirror { eye: back, target: back - forward(p) * 10.0 - Vec3::Y * 0.35, fov: 0.36, hidden: mine };
            let mirror = Some(mirror).filter(|_| app.prefs.mirror);
            app.renderer.draw(&Scene { garage: false, night: night == Some(true), eye, target, fov, cars: &cars, sprites: &sprites, hidden: None, mirror }, dt);
            let right = (target - eye).cross(Vec3::Y).normalize_or_zero();
            if frozen {
                app.audio.update(&[], &Listener { me, ear: eye, right, speed: 0.0, gravel: 0.0 }, dt);
            } else {
                app.audio.update(&sounds, &Listener { me, ear: eye, right, speed, gravel: gravel.min(1.0) }, dt);
            }
        } else {
            clear_background(Color::new(0.05, 0.07, 0.11, 1.0));
        }

        let (ui, k) = (&app.ui, Ui::scale());
        let mine_now = &replays[me];
        let reading = hud::Reading {
            speed: mine_now.speed,
            rpm: mine_now.rpm,
            // En manuel, le rapport demandé s'affiche dès l'appui.
            gear: if mine_now.manual > 0 { mine_now.manual as usize - 1 } else { mine_now.gear },
            model: app.look.model,
            boost: mine_now.boost,
            front_torque: mine_now.front_torque,
            throttle: mine_now.throttle,
            clutch: full.then(|| if clutch { hud::Clutch::Open } else if get_time() - refused < 0.6 { hud::Clutch::Refused } else { hud::Clutch::Closed }),
            active: (mine_now.limits & 15 != 0, mine_now.limits >> 4 != 0),
            lights,
        };
        if app.prefs.mirror && mine.is_some() {
            hud::mirror(&app.renderer.mirror());
        }
        hud::dashboard(ui, &app.prefs, &reading);
        hud::minimap(track::current(), &cars, mine);
        if get_time() - changed < 1.5 {
            let name = format!("Vue : {}", hud::VIEWS[app.prefs.view as usize]);
            ui.text(&ui.bold, &name, (screen_width() / k / 2.0, 160.0), 30.0, 0.5, YELLOW);
        }
        if cars.len() > 1 {
            ui.text(&ui.medium, &format!("{} joueurs", cars.len()), (26.0, 40.0), 24.0, 0.0, WHITE);
        }
        if get_time() - started < 12.0 && pause.is_none() {
            let help = app.controls.help(gearbox(app.look.model).count());
            let width = |line: &String| measure_text(line, Some(&ui.medium), (20.0 * k).round().max(1.0) as u16, 1.0).width;
            let (w, h) = (help.iter().map(width).fold(0.0, f32::max) + 24.0 * k, 10.0 + 26.0 * help.len() as f32);
            draw_rectangle(14.0 * k, 136.0 * k, w, h * k, Color::new(0.02, 0.035, 0.07, 0.72));
            for (i, line) in help.iter().enumerate() {
                ui.text(&ui.medium, line, (26.0, 160.0 + 26.0 * i as f32), 20.0, 0.0, WHITE);
            }
        }
        if get_time() - last_packet > 1.5 {
            let text = format!("Pas de réponse de {host} : vérifie l'IP et le pare-feu de l'hôte (UDP {})", net::PORT);
            ui.text(&ui.medium, &text, (26.0, 220.0), 24.0, 0.0, Color::new(1.0, 0.4, 0.35, 1.0));
        }
        let alone = host.ip().is_loopback() && cars.len() <= 1;
        if let Some(menu) = &mut pause {
            match menu.run(app, alone) {
                menu::Pause::Stay => {}
                menu::Pause::Resume => pause = None,
                menu::Pause::Leave => break,
            }
        } else if is_key_pressed(KeyCode::Escape) {
            pause = Some(menu::PauseMenu::new());
        }
        frozen = pause.is_some() && alone;
        net::HOST_PAUSE.store(frozen, std::sync::atomic::Ordering::Relaxed);
        #[cfg(debug_assertions)]
        dev::shot();
        next_frame().await
    }
    net::HOST_PAUSE.store(false, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

fn window() -> Conf {
    Conf {
        window_title: "MiniBeam".into(),
        window_width: 1280,
        window_height: 720,
        sample_count: 4,
        ..Default::default()
    }
}

#[macroquad::main(window)]
async fn main() {
    let ui = Ui::new();
    // Deux images : la première peut être affichée avant que la fenêtre ait sa taille.
    for _ in 0..2 {
        clear_background(Color::new(0.02, 0.035, 0.07, 1.0));
        ui.text(&ui.bold, "Chargement des circuits...", (50.0, 120.0), 46.0, 0.0, WHITE);
        next_frame().await;
    }
    let (map, night) = menu::load_map();
    let mut app = App { renderer: Renderer::new(), audio: Audio::new(), ui, look: menu::load_look(), fullscreen: false, controls: Controls::default(), prefs: menu::load_prefs(), map, night };
    net::HOST_MAP.store(app.map, std::sync::atomic::Ordering::Relaxed);
    net::HOST_NIGHT.store(app.night, std::sync::atomic::Ordering::Relaxed);
    app.load_settings();
    let mut error = String::new();
    // Argument facultatif : "host" ou une adresse IP, pour sauter le menu une fois.
    let mut direct = std::env::args().nth(1).and_then(|a| menu::connect(&a).map_err(|e| error = e).ok());
    loop {
        let host = match direct.take() {
            Some(host) => host,
            None => match menu::menu(&mut app, std::mem::take(&mut error)).await {
                Some(host) => host,
                None => return,
            },
        };
        if let Err(e) = race(&mut app, host).await {
            error = e;
        }
        app.audio.stop();
        // Échap reste « pressé » jusqu'à l'image suivante : sinon le menu se fermerait aussitôt.
        next_frame().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_camera_turns_around_the_car_and_comes_back() {
        let (eye, target) = (vec3(0.0, 1.5, -5.4), vec3(0.0, 0.75, 0.0));
        let mut c = FreeCamera { yaw: 0.0, pitch: 0.0, zoom: 1.0, mouse: Vec2::ZERO, returning: false };
        assert!(c.orbit(eye, target).distance(eye) < 1e-3 && c.look(target, eye).distance(eye) < 1e-3);
        c.turn(vec2(0.45, 0.3));
        c.zoom = 2.0;
        let moved = c.orbit(eye, target);
        assert!(moved.distance(target) > 10.0 && moved.x.abs() > 5.0 && moved.y > eye.y);
        c.settle(0.016);
        assert!(c.orbit(eye, target).distance(moved) < 1e-3); // reste en place sans la touche
        c.returning = true;
        for _ in 0..90 {
            c.settle(0.016);
        }
        assert!(c.orbit(eye, target).distance(eye) < 0.02 && !c.returning);
    }

    /// Boîte complète : le régime ne baisse pas pendant qu'on débraye, et monte si l'on accélère.
    #[test]
    fn engine_speed_holds_while_the_clutch_is_down() {
        let mut r = Replay { rpm: 6000.0, speed: 16.0, clutch: Some(0.2), ..Default::default() };
        for gear in [0, 0, 1, 1, 1] {
            r.rev(false, gear, 0.0, 0.0, 0.1);
        }
        assert_eq!(r.rpm, 6000.0);
        r.throttle = true;
        for _ in 0..6 {
            r.rev(false, 1, 0.0, 0.0, 1.0 / 60.0);
        }
        assert!(r.rpm > 6_300.0);
        (r.throttle, r.clutch) = (false, None);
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
