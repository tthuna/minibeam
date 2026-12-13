//! Menu principal et garage, dessinés par-dessus la voiture exposée en 3D.

use crate::audio::{Audio, Sound, VOLUMES};
use crate::controls::{Controls, ACTIONS};
use crate::hud::{Prefs, GAUGES, VIEWS};
use crate::lamps;
use crate::net;
use crate::physics::{rest_nodes, Look, NODES, POINTS, SPECS};
use crate::render::{CarView, Renderer, Scene, PAINTS, WHEELS};
use crate::track::MAPS;
use crate::ui::{Ui, DIM, YELLOW};
use macroquad::prelude::*;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

const PANEL: Color = Color::new(0.02, 0.035, 0.07, 0.86);

pub struct App {
    pub renderer: Renderer,
    pub audio: Audio,
    pub ui: Ui,
    pub look: Look,
    pub fullscreen: bool,
    pub controls: Controls,
    pub prefs: Prefs,
    /// Circuit des parties hébergées, indice dans MAPS.
    pub map: u8,
    /// Nuit pour les parties hébergées.
    pub night: bool,
}

/// Garage et paramètres sont gardés d'une partie à l'autre.
fn save_path(file: &str) -> Option<PathBuf> {
    Some(PathBuf::from(std::env::var_os("APPDATA")?).join("MiniBeam").join(file))
}

fn load(file: &str) -> String {
    save_path(file).and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default()
}

fn save(file: &str, text: String) {
    if let Some(path) = save_path(file) {
        // Échec sans gravité : le choix vaut alors pour cette partie seulement.
        let _ = std::fs::create_dir_all(path.parent().unwrap());
        let _ = std::fs::write(path, text);
    }
}

pub fn load_look() -> Look {
    parse_look(&load("garage.txt"))
}

pub fn load_prefs() -> Prefs {
    Prefs::parse(&load("conduite.txt"))
}

pub fn save_prefs(prefs: &Prefs) {
    save("conduite.txt", prefs.save());
}

/// Circuit et nuit de la dernière partie hébergée.
pub fn load_map() -> (u8, bool) {
    parse_map(&load("circuit.txt"))
}

fn parse_map(text: &str) -> (u8, bool) {
    let mut n = text.split_whitespace().map(|w| w.parse::<u8>().ok());
    (n.next().flatten().filter(|m| (*m as usize) < MAPS.len()).unwrap_or(0), n.next().flatten() == Some(1))
}

fn parse_look(text: &str) -> Look {
    let mut n = text.split_whitespace().map(|w| w.parse::<u8>().unwrap_or(0));
    let mut next = |count: usize| n.next().filter(|v| (*v as usize) < count).unwrap_or(0);
    Look { model: next(SPECS.len()), paint: next(PAINTS.len()), wheels: next(WHEELS.len()) }
}

/// Lignes de la page Options qui suivent les volumes.
const FULLSCREEN: usize = VOLUMES.len();
const GEARBOX: usize = FULLSCREEN + 1;
const PHYSICS: usize = GEARBOX + 1;
const ASSIST: usize = PHYSICS + 1;
const TCS: usize = ASSIST + 1;
const ABS: usize = TCS + 1;
const GAUGE: usize = ABS + 1;
const VIEW: usize = GAUGE + 1;
const MIRROR: usize = VIEW + 1;
const KEYS: usize = MIRROR + 1;

/// Volumes, plein écran, puis boîte et touches (absentes des fichiers d'avant la 0.5).
fn parse_settings(text: &str) -> ([u8; VOLUMES.len()], bool, Controls) {
    let mut n = text.split_whitespace().map(|w| w.parse::<u16>().ok());
    let volumes = std::array::from_fn(|_| n.next().flatten().filter(|v| *v <= 10).unwrap_or(10) as u8);
    (volumes, n.next().flatten() == Some(1), Controls::parse(n))
}

impl App {
    pub fn load_settings(&mut self) {
        (self.audio.volumes, self.fullscreen, self.controls) = parse_settings(&load("parametres.txt"));
        if self.fullscreen {
            set_fullscreen(true);
        }
    }

    /// Règle un curseur de la page Options, de 0 à 10.
    fn slide(&mut self, row: usize, value: u8) {
        if row == ASSIST {
            if self.prefs.assist != value {
                self.prefs.assist = value;
                save_prefs(&self.prefs);
            }
        } else if self.audio.volumes[row] != value {
            self.audio.volumes[row] = value;
            self.audio.preview(row);
            self.save_settings();
        }
    }

    /// Modifie une ligne de la page Options et l'enregistre.
    fn set(&mut self, row: usize, step: i32) {
        if let Some(v) = self.audio.volumes.get_mut(row) {
            *v = (*v as i32 + step).clamp(0, 10) as u8;
            self.audio.preview(row);
        } else if row == GEARBOX {
            self.controls.manual = !self.controls.manual;
            self.audio.play(Sound::Shift, 0.5);
        } else if (PHYSICS..=MIRROR).contains(&row) {
            let cycle = |v: &mut u8, n: usize| *v = (*v as i32 + step).rem_euclid(n as i32) as u8;
            match row {
                PHYSICS => self.prefs.realistic = !self.prefs.realistic,
                ASSIST => self.prefs.assist = (self.prefs.assist as i32 + step).clamp(0, 10) as u8,
                MIRROR => self.prefs.mirror = !self.prefs.mirror,
                TCS => self.prefs.tcs = !self.prefs.tcs,
                ABS => self.prefs.abs = !self.prefs.abs,
                GAUGE => cycle(&mut self.prefs.gauge, GAUGES.len()),
                _ => cycle(&mut self.prefs.view, VIEWS.len()),
            }
            save_prefs(&self.prefs);
            self.audio.play(Sound::Click, 0.6);
        } else {
            self.fullscreen = !self.fullscreen;
            set_fullscreen(self.fullscreen);
            if !self.fullscreen {
                // Sans cela, la fenêtre garde la taille de l'écran et déborde.
                request_new_screen_size(1280.0, 720.0);
                miniquad::window::set_window_position(80, 60);
            }
        }
        self.save_settings();
    }

    fn save_settings(&self) {
        let [a, b, c, d] = self.audio.volumes;
        save("parametres.txt", format!("{a} {b} {c} {d} {} {}", self.fullscreen as u8, self.controls.save()));
    }
}

/// Convertit "host", "26.1.2.3" ou "26.1.2.3:7777" en adresse de serveur à rejoindre.
pub fn connect(target: &str) -> Result<SocketAddr, String> {
    static HOSTING: AtomicBool = AtomicBool::new(false);
    let target = target.trim();
    if target == "host" {
        // Le serveur survit au retour au menu : on le rejoint au lieu de le relancer.
        if !HOSTING.load(Ordering::Relaxed) {
            net::start_host(net::PORT).map_err(|e| match e.kind() {
                std::io::ErrorKind::AddrInUse => "MiniBeam héberge déjà une partie sur ce PC : ferme-le d'abord.".to_string(),
                _ => format!("Port UDP {} indisponible : {e}", net::PORT),
            })?;
            HOSTING.store(true, Ordering::Relaxed);
        }
        return Ok(SocketAddr::from(([127, 0, 0, 1], net::PORT)));
    }
    target
        .parse()
        .or_else(|_| target.parse::<std::net::IpAddr>().map(|ip| SocketAddr::new(ip, net::PORT)))
        .map_err(|_| format!("Adresse IP invalide : {target}"))
}

/// Voiture neuve posée au centre du garage, tournée de `yaw`.
fn showroom(look: Look, yaw: f32, lights: f32) -> CarView {
    let rot = Quat::from_rotation_y(yaw);
    let rest = rest_nodes();
    let wheel = |i: usize| {
        let side = if i % 2 == 1 { 0.73 } else { -0.73 };
        vec3(side, -0.022, if i < 2 { -1.3 } else { 1.3 })
    };
    let points: [Vec3; POINTS] = std::array::from_fn(|i| rot * if i < NODES { rest[i] } else { wheel(i - NODES) });
    CarView { points, steer: 0.35, spin: [0.0; 4], look, brake: false, lights }
}

#[derive(Clone, Copy, PartialEq)]
enum Page {
    Main,
    Join,
    Garage,
    Settings,
    Keys,
}

/// Début et longueur des curseurs, en unités d'interface.
const SLIDER: (f32, f32) = (238.0, 130.0);

/// Lignes de la page et action de la souris : (ligne survolée, clic, sens du clic sur une flèche).
fn rows(ui: &Ui, labels: &[(String, Option<String>)], selected: usize, top: f32) -> Option<(usize, bool, i32)> {
    let k = Ui::scale();
    let (mx, my) = mouse_position();
    let mut hit = None;
    // Les longues listes se resserrent pour rester au-dessus du bas du panneau.
    let pitch = (440.0 / labels.len() as f32).min(62.0);
    let compact = pitch < 50.0;
    for (i, (label, value)) in labels.iter().enumerate() {
        let (x, y, w, h) = (50.0, top + i as f32 * pitch, 400.0, pitch * 52.0 / 62.0);
        let fit = h / 52.0;
        let on = i == selected;
        let fill = if on { YELLOW } else { Color::new(1.0, 1.0, 1.0, 0.07) };
        draw_rectangle(x * k, y * k, w * k, h * k, fill);
        let ink = if on { Color::new(0.03, 0.05, 0.10, 1.0) } else { WHITE };
        if let Some(value) = value.as_ref().filter(|_| compact) {
            ui.text(&ui.medium, label, (x + 16.0, y + h * 0.69), 20.0, 0.0, if on { ink } else { DIM });
            ui.text(&ui.bold, value, (x + w - 16.0, y + h * 0.69), 22.0, 1.0, ink);
            // Pourcentage : un curseur, à glisser à la souris
            let level = if value == "Muet" { Some(0.0) } else { value.strip_suffix(" %").and_then(|v| v.parse::<f32>().ok()) };
            if let Some(level) = level {
                let (sx, sw, sy) = (SLIDER.0, SLIDER.1, y + h / 2.0);
                let knob = sx + sw * level / 100.0;
                draw_rectangle(sx * k, (sy - 2.0) * k, sw * k, 4.0 * k, Color { a: 0.3, ..ink });
                draw_rectangle(sx * k, (sy - 2.0) * k, (knob - sx) * k, 4.0 * k, if on { ink } else { YELLOW });
                draw_circle(knob * k, sy * k, 7.0 * k, ink);
            }
        } else if let Some(value) = value {
            ui.text(&ui.medium, label, (x + 16.0, y + 20.0 * fit), 17.0 * fit, 0.0, if on { ink } else { DIM });
            ui.text(&ui.bold, value, (x + w / 2.0, y + 42.0 * fit), 25.0 * fit, 0.5, ink);
            ui.text(&ui.bold, "<", (x + 18.0, y + 43.0 * fit), 28.0 * fit, 0.0, ink);
            ui.text(&ui.bold, ">", (x + w - 18.0, y + 43.0 * fit), 28.0 * fit, 1.0, ink);
        } else {
            ui.text(&ui.bold, label, (x + if compact { 16.0 } else { 20.0 }, y + h * 0.69), if compact { 22.0 } else { 29.0 * fit }, 0.0, ink);
        }
        if Rect::new(x * k, y * k, w * k, h * k).contains(vec2(mx, my)) {
            let side = if mx < (x + w / 2.0) * k { -1 } else { 1 };
            hit = Some((i, is_mouse_button_pressed(MouseButton::Left), side));
        }
    }
    hit
}

fn stat(ui: &Ui, y: f32, label: &str, value: &str, level: f32) {
    let k = Ui::scale();
    ui.text(&ui.medium, label, (50.0, y), 19.0, 0.0, DIM);
    ui.text(&ui.medium, value, (450.0, y), 19.0, 1.0, WHITE);
    draw_rectangle(50.0 * k, (y + 8.0) * k, 400.0 * k, 5.0 * k, Color::new(1.0, 1.0, 1.0, 0.12));
    draw_rectangle(50.0 * k, (y + 8.0) * k, 400.0 * level.clamp(0.0, 1.0) * k, 5.0 * k, YELLOW);
}

/// Renvoie le serveur à rejoindre, ou None pour quitter.
pub async fn menu(app: &mut App, mut error: String) -> Option<SocketAddr> {
    let (mut page, mut selected, mut ip) = (Page::Main, 0usize, String::new());
    // Action dont on attend la nouvelle touche
    let mut waiting: Option<usize> = None;
    // Curseur tenu à la souris
    let mut grabbed: Option<usize> = None;
    // Phares de la voiture exposée : commande et avancement
    #[cfg(debug_assertions)]
    let mut lit = crate::dev::lights();
    #[cfg(not(debug_assertions))]
    let mut lit = false;
    let mut lights = 0.0f32;
    let (mut yaw, mut idle, mut last_mouse) = (0.6f32, 10.0f32, vec2(0.0, 0.0));
    loop {
        // Caméra : tourne seule, ou suit la souris quand on fait glisser
        let mouse: Vec2 = mouse_position().into();
        let on_car = mouse.x > 500.0 * Ui::scale();
        idle += get_frame_time();
        if is_mouse_button_down(MouseButton::Left) && on_car {
            yaw -= (mouse.x - last_mouse.x) * 0.006;
            idle = 0.0;
        }
        let moved = mouse != last_mouse;
        last_mouse = mouse;
        if idle > 3.0 {
            yaw += get_frame_time() * 0.22;
        }
        #[cfg(debug_assertions)]
        if let Some(fixed) = crate::dev::turntable() {
            yaw = fixed;
        }
        let eye = vec3(yaw.sin() * 5.4, 0.95, yaw.cos() * 5.4);
        // La cible est décalée pour que la voiture occupe la droite de l'écran, hors du panneau.
        let shift = vec3(yaw.cos(), 0.0, -yaw.sin()) * -1.25;
        let step = get_frame_time() / lamps::duration(app.look.model);
        lights = if lit { (lights + step).min(1.0) } else { (lights - step).max(0.0) };
        #[cfg(debug_assertions)]
        if let Some(fixed) = crate::dev::raise() {
            lights = fixed;
        }
        let car = [showroom(app.look, 0.0, lights)];
        let scene = Scene { garage: true, night: false, eye: eye + shift, target: shift + Vec3::Y * 0.25, fov: 0.80, cars: &car, sprites: &[], hidden: None, mirror: None };
        app.renderer.draw(&scene);

        let (ui, k) = (&app.ui, Ui::scale());
        draw_rectangle(0.0, 0.0, 500.0 * k, screen_height(), PANEL);
        draw_rectangle(500.0 * k, 0.0, 3.0 * k, screen_height(), YELLOW);
        ui.text(&ui.bold, "MINIBEAM", (48.0, 92.0), 78.0, 0.0, WHITE);
        ui.text(&ui.medium, MAPS[app.map as usize].1, (52.0, 122.0), 23.0, 0.0, YELLOW);

        let spec = &SPECS[app.look.model as usize];
        let plain = |s: &str| (s.to_string(), None);
        let labels = match page {
            Page::Main => vec![plain("Jouer (héberge une partie)"), ("Circuit".into(), Some(MAPS[app.map as usize].0.into())), ("Moment".into(), Some(if app.night { "Nuit" } else { "Jour" }.into())), plain("Rejoindre un ami"), plain("Garage"), plain("Options"), plain("Quitter")],
            Page::Join => vec![plain("Se connecter"), plain("Retour")],
            Page::Garage => vec![
                ("Voiture".into(), Some(spec.name.into())),
                ("Couleur".into(), Some(PAINTS[app.look.paint as usize].0.into())),
                ("Jantes".into(), Some(WHEELS[app.look.wheels as usize].into())),
                ("Phares".into(), Some(if lit { "Allumés" } else { "Éteints" }.into())),
                plain("Retour"),
            ],
            Page::Settings => {
                let volume = |(name, v): (&&str, &u8)| (name.to_string(), Some(if *v == 0 { "Muet".into() } else { format!("{} %", v * 10) }));
                let mut l: Vec<_> = VOLUMES.iter().zip(&app.audio.volumes).map(volume).collect();
                l.extend([
                    ("Plein écran".into(), Some(if app.fullscreen { "Oui" } else { "Non" }.into())),
                    ("Boîte de vitesses".into(), Some(if app.controls.manual { "Manuelle" } else { "Automatique" }.into())),
                    ("Physique".into(), Some(if app.prefs.realistic { "Réaliste" } else { "Classique" }.into())),
                    ("Aide au redressement".into(), Some(if app.prefs.realistic { format!("{} %", app.prefs.assist * 10) } else { "Sans effet".into() })),
                    ("Antipatinage (TCS)".into(), Some(if app.prefs.tcs { "Activé" } else { "Coupé" }.into())),
                    ("Antiblocage (ABS)".into(), Some(if app.prefs.abs { "Activé" } else { "Coupé" }.into())),
                    ("Compteurs".into(), Some(GAUGES[app.prefs.gauge as usize].into())),
                    ("Vue".into(), Some(VIEWS[app.prefs.view as usize].into())),
                    ("Rétroviseur".into(), Some(if app.prefs.mirror { "Affiché" } else { "Masqué" }.into())),
                    plain("Touches"),
                    plain("Retour"),
                ]);
                l
            }
            Page::Keys => {
                let key = |i: usize| if waiting == Some(i) { "Appuie sur une touche..." } else { app.controls.name(i) };
                let mut l: Vec<_> = ACTIONS.iter().enumerate().map(|(i, a)| (a.0.to_string(), Some(key(i).to_string()))).collect();
                l.extend([plain("Touches par défaut"), plain("Retour")]);
                l
            }
        };
        let top = if page == Page::Join { 300.0 } else { 170.0 };
        let hit = rows(ui, &labels, selected, top);
        match page {
            Page::Join => {
                ui.text(&ui.medium, "Adresse IP Radmin de l'hôte (Ctrl+V pour coller)", (50.0, 190.0), 21.0, 0.0, DIM);
                draw_rectangle(50.0 * k, 205.0 * k, 400.0 * k, 60.0 * k, Color::new(0.0, 0.0, 0.0, 0.5));
                ui.text(&ui.bold, &format!("{ip}_"), (66.0, 247.0), 36.0, 0.0, WHITE);
            }
            Page::Garage => {
                let drive = match spec.front {
                    0.0 => "Propulsion",
                    1.0 => "Traction",
                    _ => "Intégrale",
                };
                ui.text(&ui.medium, spec.about, (50.0, 498.0), 21.0, 0.0, YELLOW);
                stat(ui, 530.0, "Puissance", &format!("{:.0} ch", spec.power / 735.5), spec.power / 352_000.0);
                stat(ui, 563.0, "Adhérence", &format!("{:.0} %", spec.grip * 100.0), spec.grip / 1.12);
                let breath = if spec.boost > 0.0 { format!("{:.1} bar", spec.boost).replace('.', ",") } else { "Atmosphérique".into() };
                stat(ui, 629.0, "Turbo", &breath, spec.boost / 1.5);
                stat(ui, 596.0, "Transmission", drive, if spec.front > 0.0 && spec.front < 1.0 { 1.0 } else { 0.5 });
            }
            Page::Keys => {
                let hint = if waiting.is_some() { "Échap : annuler" } else { "Entrée ou clic pour changer une touche" };
                ui.text(&ui.medium, hint, (50.0, 640.0), 19.0, 0.0, YELLOW);
            }
            Page::Main | Page::Settings => {}
        }
        if matches!(page, Page::Main | Page::Join) {
            ui.text(&ui.medium, &format!("{}  ·  {}", spec.name, PAINTS[app.look.paint as usize].0), (50.0, 620.0), 21.0, 0.0, DIM);
        }
        ui.text(&ui.medium, &error, (50.0, 648.0), 20.0, 0.0, Color::new(1.0, 0.45, 0.4, 1.0));
        ui.text(&ui.medium, concat!("Flèches + Entrée, ou souris  ·  version ", env!("CARGO_PKG_VERSION")), (50.0, 672.0), 17.0, 0.0, DIM);
        ui.text(&ui.medium, "Tracé © contributeurs OpenStreetMap  ·  relief IGN, GSI et EU-DEM  ·  textures Poly Haven", (50.0, 694.0), 14.0, 0.0, DIM);

        if let Some(action) = waiting {
            // La touche choisie ne doit pas agir aussi sur le menu.
            let cancel = is_key_pressed(KeyCode::Escape) || is_mouse_button_pressed(MouseButton::Left);
            let assigned = !cancel && get_last_key_pressed().is_some_and(|key| app.controls.assign(action, key));
            if assigned {
                app.save_settings();
                app.audio.play(Sound::Ratchet, 0.5);
            }
            if cancel || assigned {
                waiting = None;
            }
            next_frame().await;
            continue;
        }

        // Actions
        let before = selected;
        if let Some((row, ..)) = hit.filter(|_| moved) {
            selected = row;
        }
        let down = is_key_pressed(KeyCode::Down) as usize;
        let up = is_key_pressed(KeyCode::Up) as usize * (labels.len() - 1);
        selected = (selected + down + up) % labels.len();
        if selected != before {
            app.audio.play(Sound::Click, 0.25);
        }
        // Curseur attrapé : il suit la souris jusqu'au relâchement du bouton
        let at = mouse.x / Ui::scale() - SLIDER.0;
        let slider = |row: usize| row < VOLUMES.len() || (row == ASSIST && app.prefs.realistic);
        if let Some((row, true, _)) = hit.filter(|h| page == Page::Settings && slider(h.0) && (-12.0..SLIDER.1 + 12.0).contains(&at)) {
            grabbed = Some(row);
        }
        if !is_mouse_button_down(MouseButton::Left) {
            grabbed = None;
        }
        if let Some(row) = grabbed {
            selected = row;
            app.slide(row, (at / SLIDER.1 * 10.0).round().clamp(0.0, 10.0) as u8);
        }
        let clicked = hit.filter(|h| h.1 && grabbed.is_none());
        if let Some((row, ..)) = clicked {
            selected = row;
        }
        let enter = is_key_pressed(KeyCode::Enter) || is_key_pressed(KeyCode::KpEnter) || clicked.is_some();

        let keys = is_key_pressed(KeyCode::Right) as i32 - is_key_pressed(KeyCode::Left) as i32;
        let step = if keys != 0 { keys } else { clicked.map_or(enter as i32, |c| c.2) };
        if page == Page::Settings && selected < KEYS {
            if step != 0 {
                app.set(selected, step);
            }
        } else if page == Page::Main && (selected == 1 || selected == 2) {
            if step != 0 {
                if selected == 1 {
                    app.map = (app.map as i32 + step).rem_euclid(MAPS.len() as i32) as u8;
                } else {
                    app.night = !app.night;
                }
                save("circuit.txt", format!("{} {}", app.map, app.night as u8));
                app.audio.play(Sound::Click, 0.6);
            }
        } else if page == Page::Garage && selected == 3 {
            if step != 0 {
                lit = !lit;
                app.audio.play(Sound::Click, 0.6);
            }
        } else if page == Page::Garage && selected < 3 {
            if step != 0 {
                let cycle = |v: &mut u8, n: usize| *v = (*v as i32 + step).rem_euclid(n as i32) as u8;
                match selected {
                    0 => cycle(&mut app.look.model, SPECS.len()),
                    1 => cycle(&mut app.look.paint, PAINTS.len()),
                    _ => cycle(&mut app.look.wheels, WHEELS.len()),
                }
                let l = app.look;
                save("garage.txt", format!("{} {} {}", l.model, l.paint, l.wheels));
                app.audio.play(if selected == 1 { Sound::Click } else { Sound::Ratchet }, 0.5);
            }
        } else if enter {
            app.audio.play(Sound::Click, 0.6);
            let target = match (page, selected) {
                (Page::Main, 0) => Some("host"),
                (Page::Join, 0) => Some(ip.as_str()),
                (Page::Main, 6) => return None,
                _ => None,
            };
            if target == Some("host") {
                net::HOST_MAP.store(app.map, Ordering::Relaxed);
                net::HOST_NIGHT.store(app.night, Ordering::Relaxed);
            }
            match target.map(connect) {
                Some(Ok(addr)) => return Some(addr),
                Some(Err(e)) => error = e,
                None => {
                    error.clear();
                    (page, selected) = match (page, selected) {
                        (Page::Main, 3) => (Page::Join, 0),
                        (Page::Main, 4) => (Page::Garage, 0),
                        (Page::Main, _) => (Page::Settings, 0),
                        (Page::Settings, KEYS) => (Page::Keys, 0),
                        (Page::Keys, row) if row < ACTIONS.len() => {
                            waiting = Some(row);
                            (page, row)
                        }
                        (Page::Keys, row) if row == ACTIONS.len() => {
                            app.controls.reset_keys();
                            app.save_settings();
                            (page, row)
                        }
                        (Page::Keys, _) => (Page::Settings, KEYS),
                        _ => (Page::Main, 0),
                    };
                }
            }
        }
        while let Some(c) = get_char_pressed() {
            if page == Page::Join && (c.is_ascii_digit() || c == '.' || c == ':') && ip.len() < 21 {
                ip.push(c);
            }
        }
        if is_key_pressed(KeyCode::Backspace) {
            ip.pop();
        }
        if is_key_down(KeyCode::LeftControl) && is_key_pressed(KeyCode::V) {
            ip = miniquad::window::clipboard_get().unwrap_or_default().trim().chars().take(21).collect();
        }
        if is_key_pressed(KeyCode::Escape) {
            if page == Page::Main {
                return None;
            }
            (page, selected) = if page == Page::Keys { (Page::Settings, KEYS) } else { (Page::Main, 0) };
        }
        #[cfg(debug_assertions)]
        {
            match crate::dev::page().as_str() {
                "garage" => page = Page::Garage,
                "settings" => page = Page::Settings,
                "keys" => page = Page::Keys,
                _ => {}
            }
            crate::dev::shot();
        }
        next_frame().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_choice_survives_a_damaged_file() {
        assert_eq!(parse_look("2 3 1"), Look { model: 2, paint: 3, wheels: 1 });
        assert_eq!(parse_look("99 x"), Look::default());
        assert_eq!(parse_look(""), Look::default());
    }

    #[test]
    fn circuit_file_holds_the_night() {
        assert_eq!(parse_map("4 1"), (4, true));
        assert_eq!(parse_map("2"), (2, false)); // avant l'ajout de la nuit
        assert_eq!(parse_map("99 x"), (0, false));
    }

    #[test]
    fn settings_survive_a_damaged_file() {
        assert_eq!(parse_settings("7 0 10 3 1"), ([7, 0, 10, 3], true, Controls::default()));
        assert_eq!(parse_settings("99 x -1"), ([10; 4], false, Controls::default()));
        assert_eq!(parse_settings(""), ([10; 4], false, Controls::default()));
        let mut manual = Controls::default();
        manual.manual = true;
        assert_eq!(parse_settings(&format!("7 0 10 3 0 {}", manual.save())), ([7, 0, 10, 3], false, manual));
    }

    #[test]
    fn addresses_are_parsed() {
        assert_eq!(connect("26.1.2.3").unwrap().port(), net::PORT);
        assert_eq!(connect(" 26.1.2.3:99 ").unwrap().port(), 99);
        assert!(connect("26.1.2").is_err());
    }
}
