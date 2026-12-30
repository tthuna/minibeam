#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod audio;
mod cabin;
mod circuit;
mod controls;
#[cfg(debug_assertions)]
mod dev;
mod effects;
mod engine;
mod hud;
mod lamps;
mod menu;
mod net;
mod panels;
mod physics;
#[cfg(debug_assertions)]
mod pilot;
mod props;
mod render;
mod session;
mod shaders;
mod soft;
mod touge;
mod track;
mod ui;

use audio::{Audio, CarSound, Listener, Sound};
use controls::Controls;
use effects::Effects;
use engine::*;
use glam::*;
use menu::App;
use physics::*;
use render::{Mirror, Renderer, Scene};
use session::{Replay, Session, Setup};
use std::net::SocketAddr;
use track::Surface;
use ui::{Ui, YELLOW};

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
        let wheel = mouse_wheel();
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
fn one_shots(audio: &mut Audio, car: &mut Replay, model: u8, gain: f32) {
    let gear = car.engaged as usize;
    let turbo = SPECS[model as usize].boost > 0.0;
    if gear != car.gear {
        if gear > car.gear || car.manual > 0 {
            audio.play(Sound::Shift, 0.35 * gain);
        }
        car.gear = gear;
    }
    if turbo && car.lifted && car.boost > 0.3 {
        // Plus la pression était forte, plus la décharge est longue et franche.
        let sound = if car.boost > 0.7 { Sound::Blowoff } else { Sound::Puff };
        audio.play_at(sound, (0.35 + 0.5 * car.boost) * gain, 0.92 + 0.16 * (model % 4) as f64 / 3.0);
    }
    if car.impact > 1.6 {
        let sound = if car.impact > 4.0 { Sound::Crash } else { Sound::Bump };
        audio.play(sound, (car.impact / 8.0).clamp(0.2, 1.0) * gain);
        // Négatif : délai avant le prochain choc audible
        car.impact = -1.0;
    }
}

/// Fait entendre les objets heurtés : sourd pour les lourds, aigu pour les légers.
fn knocks(audio: &mut Audio, seen: &mut props::Seen, ear: Vec3, silence: &mut f32, dt: f32) {
    *silence = (*silence - dt).max(0.0);
    let loud = |k: &props::Knock| (k.force / 12.0).min(1.0) * (k.kind.mass() / 28.0).powf(0.35) / (1.0 + (k.pos.distance(ear) / 14.0).powi(2));
    let best = seen.knocks.drain(..).max_by(|a, b| loud(a).total_cmp(&loud(b)));
    if let Some(k) = best.filter(|k| *silence == 0.0 && loud(k) > 0.02) {
        audio.play_at(Sound::Bump, loud(&k) * 0.8, 1.9 - 0.8 * (k.kind.mass() as f64 / 28.0).sqrt());
        *silence = 0.06;
    }
}

/// Une partie, jusqu'au retour au menu.
async fn race(app: &mut App, host: SocketAddr) -> Result<(), String> {
    let mut play = Session::new(host, app.look).map_err(|e| format!("Réseau indisponible : {e}"))?;
    #[cfg(debug_assertions)]
    pilot::bots(host, app.prefs.physics);
    let mut effects = Effects::default();
    let (mut silence, started) = (0.0, get_time());
    let mut eye = Vec3::splat(f32::MAX);
    let mut gear = app.controls.manual() as u8;
    // Dernière demande de rapport refusée, faute d'avoir débrayé
    let mut refused = f64::MIN;
    // La nuit, les phares s'allument d'eux-mêmes au départ.
    let (mut lights, mut night) = (false, None);
    let mut camera = FreeCamera::new();
    #[cfg(debug_assertions)]
    let mut piloted = None;
    let mut head = cabin::Head::default();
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
            app.prefs.turn_view(app.look.model, 1);
            menu::save_prefs(&app.prefs);
            changed = get_time();
            camera.returning = true;
        }
        #[cfg(debug_assertions)]
        let keys = piloted.map_or(keys, |k| k | app.prefs.bits());
        let view = app.prefs.view_in(app.look.model);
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
                0 => play.mine().engaged + 1, // boîte manuelle choisie en pleine partie
                _ => shift(app.look.model, gear, step, play.mine().speed),
            };
        } else {
            gear = 0;
        }
        if driving && app.controls.toggle_lights() {
            lights = !lights;
            app.audio.play(Sound::Click, 0.6);
        }
        if play.receive() {
            // L'hôte a choisi un autre circuit : fumée et traces n'y ont plus leur place.
            effects = Effects::default();
        }
        if night != play.night {
            (night, lights) = (play.night, play.night == Some(true));
            #[cfg(debug_assertions)]
            {
                lights |= dev::lights();
            }
        }
        // Sa propre voiture est calculée ici même : elle répond sans attendre l'hôte.
        play.advance(dt, keys, &Setup { gear, full, clutch, lights, physics: app.prefs.physics, assist: app.prefs.assist, grip: app.prefs.grip });
        let me = play.me;

        let (mut cars, mut sounds, mut mine, mut gravel) = (Vec::new(), Vec::new(), None, 0.0);
        for (id, replay) in play.replays.iter_mut().enumerate() {
            let Some(view) = replay.view.take() else { continue };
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
            one_shots(&mut app.audio, replay, view.look.model, gain);
            let (rpm, throttle) = (replay.rpm, replay.throttle);
            sounds.push(CarSound { id, model: view.look.model, pos, rpm, throttle, boost: replay.boost, skid });
            if id == me {
                mine = Some(cars.len());
            }
            cars.push(view);
        }

        #[cfg(debug_assertions)]
        {
            piloted = mine.and_then(|i| pilot::keys(&cars[i].points, play.mine().speed, cars[i].steer));
        }
        if let Some(p) = mine.map(|i| &cars[i].points) {
            let speed = play.mine().speed.abs();
            let velocity = forward(p) * play.mine().speed;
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
            #[cfg(debug_assertions)]
            if view == hud::INSIDE && dev::view() != 0.0 {
                camera.yaw = (dev::view() + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
            }
            let seated = head.view(app.look.model, p, cars[mine.unwrap_or(0)].soft.as_ref(), &rest_nodes(), velocity, (camera.yaw, camera.pitch), dt).filter(|_| view == hud::INSIDE);
            let up = seated.map_or(Vec3::Y, |s| s.2);
            let (eye, target, fov) = match view {
                0 => {
                    let eye = camera.orbit(eye, target);
                    (eye.with_y(eye.y.max(track::current().ground(eye.x, eye.z).0 + 0.4)), target, 0.95 + wide)
                }
                hud::INSIDE => {
                    let (eye, target, _) = seated.unwrap_or((eye, target, up));
                    let shift = Vec3::Y * (track::current().ground(eye.x, eye.z).0 + 0.2 - eye.y).max(0.0);
                    (eye + shift, target + shift, 0.92 + wide * 0.4)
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
            let mirror = Some(mirror).filter(|_| app.prefs.mirror || view == hud::INSIDE);
            let props = play.props();
            knocks(&mut app.audio, &mut play.seen, eye, &mut silence, dt);
            app.renderer.draw(&Scene { garage: false, night: night == Some(true), eye, target, fov, up, inside: mine.filter(|_| view == hud::INSIDE), cars: &cars, props: &props, sprites: &sprites, hidden: None, mirror }, dt);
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
        let mine_now = play.mine();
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
        if view == hud::INSIDE {
            hud::sidelights(ui, &app.prefs, &reading);
        } else {
            if app.prefs.mirror && mine.is_some() {
                hud::mirror(app.renderer.mirror());
            }
            hud::dashboard(ui, &app.prefs, &reading);
        }
        hud::minimap(track::current(), &cars, mine);
        if get_time() - changed < 1.5 {
            let name = format!("Vue : {}", hud::VIEWS[view as usize]);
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
        let health = mine_now.health;
        if health < 0.95 && pause.is_none() {
            let text = format!("Moteur abîmé : {:.0} % de puissance", health * 100.0);
            draw_rectangle(screen_width() / 2.0 - 190.0 * k, 212.0 * k, 380.0 * k, 38.0 * k, Color::new(0.02, 0.035, 0.07, 0.72));
            ui.text(&ui.bold, &text, (screen_width() / k / 2.0, 239.0), 24.0, 0.5, Color::new(1.0, 0.55, 0.25, 1.0));
        }
        if play.silence() > 1.5 {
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
        #[cfg(debug_assertions)]
        if dev::shot() {
            if let Some(car) = mine.map(|i| &cars[i]) {
                println!("{:.0} km/h, {:.0} tr/min, {:.2} bar, volant {:.0} degrés, roues {:.1} degrés", car.dials[0], car.dials[1], car.dials[2], car.wheel.to_degrees(), car.steer.to_degrees());
            }
        }
        next_frame().await
    }
    Ok(())
}

/// Les essais du réseau suivent le temps réel : ils attendent que les longs calculs de physique soient finis.
#[cfg(test)]
static PACE: std::sync::RwLock<()> = std::sync::RwLock::new(());

fn main() {
    engine::run("MiniBeam", game);
}

async fn game() {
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
}
