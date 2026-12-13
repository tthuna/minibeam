#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod audio;
mod controls;
#[cfg(debug_assertions)]
mod dev;
mod effects;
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
use render::{CarView, Renderer, Scene};
use std::collections::VecDeque;
use std::net::{SocketAddr, UdpSocket};
use track::Surface;
use ui::{Ui, YELLOW};

/// Retard d'affichage, en ticks, pour absorber la gigue réseau.
const DELAY: f64 = 2.0;

/// Historique d'une voiture reçue du réseau.
#[derive(Default)]
struct Replay {
    snaps: VecDeque<Snapshot>,
    spin: f32,
    speed: f32,
    rpm: f32,
    gear: usize,
    /// Rapport choisi par le joueur ; 0 en boîte automatique.
    manual: u8,
    throttle: bool,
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
        self.spin += self.speed * dt / WHEEL_RADIUS;
        self.throttle = b.keys & THROTTLE != 0;
        let launch = if self.throttle && self.speed.abs() < 5.0 { 3200.0 } else { 0.0 };
        self.manual = b.gear;
        let target = drivetrain(self.speed, b.gear).1.max(launch);
        self.rpm += (target - self.rpm) * (dt * 12.0).min(1.0);
        self.rpm = self.rpm.max(900.0);
        Some(CarView {
            points: std::array::from_fn(|i| a.points[i].lerp(b.points[i], t)),
            steer: a.steer + (b.steer - a.steer) * t,
            spin: self.spin,
            look: b.look,
            brake: b.keys & (BRAKE | HANDBRAKE) != 0,
        })
    }

    /// Roues au contact du sol, avec leur glissement.
    fn contacts(&self, id: usize, view: &CarView) -> Vec<Contact> {
        let handbrake = self.snaps.front().is_some_and(|s| s.keys & HANDBRAKE != 0);
        (0..4)
            .filter_map(|w| {
                let center = view.points[NODES + w];
                let (floor, _) = track::current().ground(center.x, center.z);
                if center.y - floor > WHEEL_RADIUS + 0.08 {
                    return None;
                }
                let (fwd, up) = wheel_frame(&view.points, w, view.steer);
                let v = self.wheels[w];
                let sideways = v.dot(up.cross(fwd)).abs();
                let locked = if handbrake && w < 2 { (v.length() / 8.0).min(1.0) } else { 0.0 };
                let slip = ((sideways - 1.2) / 4.0).clamp(0.0, 1.0).max(locked);
                let surface = track::current().surface(center.x, center.z);
                Some(Contact { car: id, wheel: w, center, velocity: v, slip, surface })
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

/// Compte-tours, rapport et vitesse, en bas à droite.
fn dashboard(ui: &Ui, me: &Replay) {
    let k = Ui::scale();
    let (cx, cy, r) = (screen_width() / k - 130.0, screen_height() / k - 115.0, 92.0);
    draw_poly(cx * k, cy * k, 64, (r + 14.0) * k, 0.0, Color::new(0.02, 0.035, 0.07, 0.72));
    const STEPS: usize = 48;
    for i in 0..STEPS {
        let part = (i as f32 + 0.5) / STEPS as f32;
        let angle = (135.0 + 270.0 * part).to_radians();
        let (sin, cos) = angle.sin_cos();
        let lit = part < me.rpm / REDLINE;
        let color = match (lit, part > 0.88) {
            (true, true) => Color::new(1.0, 0.2, 0.15, 1.0),
            (true, false) => YELLOW,
            _ => Color::new(1.0, 1.0, 1.0, 0.14),
        };
        let (a, b) = ((r - 13.0) * k, r * k);
        draw_line(cx * k + cos * a, cy * k + sin * a, cx * k + cos * b, cy * k + sin * b, 5.0 * k, color);
    }
    let gear = if me.speed < -0.5 { "R".into() } else { (me.gear + 1).to_string() };
    ui.text(&ui.bold, &format!("{:.0}", me.speed.abs() * 3.6), (cx, cy + 16.0), 66.0, 0.5, WHITE);
    ui.text(&ui.medium, "km/h", (cx, cy + 40.0), 20.0, 0.5, Color::new(0.75, 0.8, 0.88, 1.0));
    ui.text(&ui.bold, &gear, (cx, cy + 82.0), 40.0, 0.5, YELLOW);
}

/// Joue les sons ponctuels d'une voiture : passage de rapport, décharge du turbo, chocs.
fn one_shots(audio: &mut Audio, car: &mut Replay, model: u8, was_throttle: bool, gain: f32) {
    let gear = drivetrain(car.speed, car.manual).0;
    // Marge de 0,5 m/s : pas de va-et-vient pile sur un changement de rapport.
    let settled = car.manual > 0 || gear_rpm(car.speed - 0.5).0 == gear_rpm(car.speed + 0.5).0;
    let turbo = SPECS[model as usize].turbo;
    if gear != car.gear && settled {
        if gear > car.gear || car.manual > 0 {
            audio.play(Sound::Shift, 0.35 * gain);
        }
        car.gear = gear;
    }
    if turbo && was_throttle && !car.throttle && car.rpm > 4200.0 {
        audio.play(Sound::Blowoff, 0.5 * gain);
    }
    if car.impact > 1.6 {
        let sound = if car.impact > 4.0 { Sound::Crash } else { Sound::Bump };
        audio.play(sound, (car.impact / 8.0).clamp(0.2, 1.0) * gain);
        // Négatif : délai avant le prochain choc audible
        car.impact = -1.0;
    }
}

/// Une partie, jusqu'à Échap.
async fn race(app: &mut App, host: SocketAddr) -> Result<(), String> {
    let socket = UdpSocket::bind("0.0.0.0:0").and_then(|s| s.set_nonblocking(true).map(|_| s));
    let socket = socket.map_err(|e| format!("Réseau indisponible : {e}"))?;
    let mut replays: [Replay; net::MAX_PLAYERS] = Default::default();
    let mut effects = Effects::default();
    let mut me = 0;
    let (mut latest, mut last_packet, started) = (0u32, get_time(), get_time());
    let mut view_tick = 0.0f64;
    let mut eye = Vec3::splat(f32::MAX);
    let mut gear = app.controls.manual as u8;

    while !is_key_pressed(KeyCode::Escape) {
        let dt = get_frame_time().min(0.1);
        let keys = read_keys(&app.controls);
        if app.controls.manual {
            // Une voiture réparée repart arrêtée, donc en première.
            gear = if keys & RESET != 0 { 1 } else { shift(gear, app.controls.shift(), replays[me].speed) };
        }
        net::send_keys(&socket, host, keys, gear, app.look);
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
                    skid = skid.max(c.slip);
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
            let fov = 0.95 + (speed / 70.0).min(1.0) * 0.25;
            app.renderer.draw(&Scene { garage: false, eye, target, fov, cars: &cars, sprites: &sprites });
            let right = (target - eye).cross(Vec3::Y).normalize_or_zero();
            app.audio.update(&sounds, &Listener { me, ear: eye, right, speed, gravel: gravel.min(1.0) }, dt);
        } else {
            clear_background(Color::new(0.05, 0.07, 0.11, 1.0));
        }

        let (ui, k) = (&app.ui, Ui::scale());
        let bottom = screen_height() / k;
        dashboard(ui, &replays[me]);
        if cars.len() > 1 {
            ui.text(&ui.medium, &format!("{} joueurs", cars.len()), (26.0, 40.0), 24.0, 0.0, WHITE);
        }
        if get_time() - started < 12.0 {
            let help = app.controls.help();
            let width = |line: &String| measure_text(line, Some(&ui.medium), (20.0 * k).round().max(1.0) as u16, 1.0).width;
            let (w, h) = (help.iter().map(width).fold(0.0, f32::max) + 24.0 * k, 10.0 + 26.0 * help.len() as f32);
            draw_rectangle(14.0 * k, (bottom - 16.0 - h) * k, w, h * k, Color::new(0.02, 0.035, 0.07, 0.72));
            for (i, line) in help.iter().rev().enumerate() {
                ui.text(&ui.medium, line, (26.0, bottom - 28.0 - 26.0 * i as f32), 20.0, 0.0, WHITE);
            }
        }
        if get_time() - last_packet > 1.5 {
            let text = format!("Pas de réponse de {host} : vérifie l'IP et le pare-feu de l'hôte (UDP {})", net::PORT);
            ui.text(&ui.medium, &text, (26.0, 76.0), 24.0, 0.0, Color::new(1.0, 0.4, 0.35, 1.0));
        }
        #[cfg(debug_assertions)]
        dev::shot();
        next_frame().await
    }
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
    let mut app = App { renderer: Renderer::new(), audio: Audio::new(), ui, look: menu::load_look(), fullscreen: false, controls: Controls::default(), map: menu::load_map() };
    net::HOST_MAP.store(app.map, std::sync::atomic::Ordering::Relaxed);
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
