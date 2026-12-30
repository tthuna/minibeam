//! Menu principal et garage, dessinés par-dessus la voiture exposée en 3D.

use crate::audio::{Audio, Sound, VOLUMES};
use crate::engine::*;
use crate::controls::{Controls, ACTIONS, GEARBOXES};
use crate::hud::{Prefs, COMPOUNDS, GAUGES, VIEWS};
use crate::lamps;
use crate::net;
use crate::physics::{rest_nodes, Look, NODES, POINTS, SPECS};
use crate::render::{CarView, Graphics, Renderer, Scene, GRAPHICS, PAINTS, PRESETS, WHEELS};
use crate::track::MAPS;
use crate::ui::{Ui, DIM, YELLOW};
use glam::{vec2, vec3, Quat, Vec2, Vec3};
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
const COMPOUND: usize = ASSIST + 1;
const GRIP: usize = COMPOUND + 1;
const TCS: usize = GRIP + 1;
const ABS: usize = TCS + 1;
const GAUGE: usize = ABS + 1;
const VIEW: usize = GAUGE + 1;
const MIRROR: usize = VIEW + 1;
const GRAPHICS_ROW: usize = MIRROR + 1;
const KEYS: usize = GRAPHICS_ROW + 1;

/// Volumes, plein écran, puis boîte et touches (absentes des fichiers d'avant la 0.5).
fn parse_settings(text: &str) -> ([u8; VOLUMES.len()], bool, Controls) {
    let mut n = text.split_whitespace().map(|w| w.parse::<u16>().ok());
    let volumes = std::array::from_fn(|_| n.next().flatten().filter(|v| *v <= 10).unwrap_or(10) as u8);
    (volumes, n.next().flatten() == Some(1), Controls::parse(n))
}

/// Un réglage absent ou abîmé reprend sa meilleure valeur.
fn parse_graphics(text: &str) -> Graphics {
    let mut n = text.split_whitespace().map(|w| w.parse::<u8>().ok());
    GRAPHICS.map(|(_, values)| n.next().flatten().filter(|v| (*v as usize) < values.len()).unwrap_or(values.len() as u8 - 1))
}

impl App {
    pub fn load_settings(&mut self) {
        self.renderer.graphics = parse_graphics(&load("graphismes.txt"));
        set_full_rate(load("cadence.txt").trim() == "1");
        (self.audio.volumes, self.fullscreen, self.controls) = parse_settings(&load("parametres.txt"));
        if self.fullscreen {
            set_fullscreen(true);
        }
    }

    /// Ligne 0 : qualité d'ensemble ; ensuite, un réglage par ligne, puis la cadence.
    fn set_graphics(&mut self, row: usize, step: i32) {
        if row > GRAPHICS.len() {
            set_full_rate(!full_rate());
            // À part : graphismes.txt a une valeur par réglage graphique, et leur nombre peut changer.
            return save("cadence.txt", (full_rate() as u8).to_string());
        }
        let g = &mut self.renderer.graphics;
        let cycle = |v: usize, n: usize| (v as i32 + step).rem_euclid(n as i32) as usize;
        if row == 0 {
            let now = PRESETS.iter().position(|p| p.1 == *g).unwrap_or(1);
            *g = PRESETS[cycle(now, PRESETS.len())].1;
        } else {
            g[row - 1] = cycle(g[row - 1] as usize, GRAPHICS[row - 1].1.len()) as u8;
        }
        let text: Vec<_> = g.iter().map(|v| v.to_string()).collect();
        save("graphismes.txt", text.join(" "));
    }

    /// Position d'un curseur de la page Options, de 0 à 1 ; None pour les autres lignes.
    fn level(&self, row: usize) -> Option<f32> {
        match row {
            ASSIST => (self.prefs.physics > 0).then(|| self.prefs.assist as f32 / 10.0),
            GRIP => Some(self.prefs.grip as f32 / 20.0),
            _ => self.audio.volumes.get(row).map(|v| *v as f32 / 10.0),
        }
    }

    /// Place un curseur de la page Options.
    fn slide(&mut self, row: usize, level: f32) {
        let steps = |n: f32| (level * n).round() as u8;
        if row == ASSIST || row == GRIP {
            let before = self.prefs;
            if row == ASSIST { self.prefs.assist = steps(10.0) } else { self.prefs.grip = steps(20.0) }
            if self.prefs != before {
                save_prefs(&self.prefs);
            }
        } else if self.audio.volumes[row] != steps(10.0) {
            self.audio.volumes[row] = steps(10.0);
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
            self.controls.gearbox = (self.controls.gearbox as i32 + step).rem_euclid(GEARBOXES.len() as i32) as u8;
            self.audio.play(Sound::Shift, 0.5);
        } else if (PHYSICS..=MIRROR).contains(&row) {
            let cycle = |v: &mut u8, n: usize| *v = (*v as i32 + step).rem_euclid(n as i32) as u8;
            match row {
                PHYSICS => cycle(&mut self.prefs.physics, crate::hud::PHYSICS.len()),
                ASSIST => self.prefs.assist = (self.prefs.assist as i32 + step).clamp(0, 10) as u8,
                COMPOUND => self.prefs.next_compound(step),
                GRIP => self.prefs.grip = (self.prefs.grip as i32 + step).clamp(0, 20) as u8,
                MIRROR => self.prefs.mirror = !self.prefs.mirror,
                TCS => self.prefs.tcs = !self.prefs.tcs,
                ABS => self.prefs.abs = !self.prefs.abs,
                GAUGE => cycle(&mut self.prefs.gauge, GAUGES.len()),
                _ => self.prefs.turn_view(self.look.model, step),
            }
            save_prefs(&self.prefs);
            self.audio.play(Sound::Click, 0.6);
        } else {
            self.fullscreen = !self.fullscreen;
            set_fullscreen(self.fullscreen);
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
    CarView { points, steer: 0.35, spin: [0.0; 4], look, brake: false, lights, wheel: 1.4, dials: [0.0, 0.0, 0.0], soft: None }
}

#[derive(Clone, Copy, PartialEq)]
enum Page {
    Main,
    Join,
    Garage,
    Settings,
}

type Labels = Vec<(String, Option<String>)>;

fn plain(s: &str) -> (String, Option<String>) {
    (s.to_string(), None)
}

/// Début et longueur des curseurs dans une ligne, en unités d'interface.
const SLIDER: (f32, f32) = (188.0, 130.0);

/// Lignes de la page et action de la souris : (ligne survolée, clic, sens du clic sur une flèche).
/// `level` : position du curseur d'une ligne, si elle en a un ; `corner` : coin de la première ligne.
fn rows(ui: &Ui, labels: &Labels, level: impl Fn(usize) -> Option<f32>, selected: usize, corner: (f32, f32)) -> Option<(usize, bool, i32)> {
    let k = Ui::scale();
    let (mx, my) = mouse_position();
    let mut hit = None;
    // Les longues listes se resserrent pour rester au-dessus du bas du panneau.
    let pitch = (if labels.len() > 12 { 456.0 } else { 440.0 } / labels.len() as f32).min(62.0);
    let compact = pitch < 50.0;
    for (i, (label, value)) in labels.iter().enumerate() {
        let (x, y, w, h) = (corner.0, corner.1 + i as f32 * pitch, 400.0, pitch * 52.0 / 62.0);
        let fit = h / 52.0;
        let on = i == selected;
        let fill = if on { YELLOW } else { Color::new(1.0, 1.0, 1.0, 0.07) };
        draw_rectangle(x * k, y * k, w * k, h * k, fill);
        let ink = if on { Color::new(0.03, 0.05, 0.10, 1.0) } else { WHITE };
        if let Some(value) = value.as_ref().filter(|_| compact) {
            ui.text(&ui.medium, label, (x + 16.0, y + h * 0.69), 20.0, 0.0, if on { ink } else { DIM });
            ui.text(&ui.bold, value, (x + w - 16.0, y + h * 0.69), 22.0, 1.0, ink);
            if let Some(level) = level(i) {
                let (sx, sw, sy) = (x + SLIDER.0, SLIDER.1, y + h / 2.0);
                let knob = sx + sw * level;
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

/// Ligne choisie d'une liste, à la souris ou au clavier.
struct Cursor {
    selected: usize,
    mouse: Vec2,
    /// Curseur tenu à la souris.
    grabbed: Option<usize>,
}

/// Action du joueur sur la ligne choisie.
struct Input {
    enter: bool,
    /// Sens du changement demandé : -1, 0 ou 1.
    step: i32,
}

impl Cursor {
    fn new(selected: usize) -> Self {
        Cursor { selected, mouse: mouse_position().into(), grabbed: None }
    }

    /// Dessine la liste et lit les commandes ; les curseurs de la page Options suivent la souris.
    fn run(&mut self, app: &mut App, labels: &Labels, sliders: bool, corner: (f32, f32)) -> Input {
        let level = |row: usize| app.level(row).filter(|_| sliders);
        let hit = rows(&app.ui, labels, level, self.selected, corner);
        let mouse: Vec2 = mouse_position().into();
        let at = (mouse.x / Ui::scale() - corner.0 - SLIDER.0) / SLIDER.1;
        // Le bouton de la ligne doit être enfoncé sur le curseur ; celui-ci suit ensuite jusqu'au relâchement.
        if let Some((row, true, _)) = hit.filter(|h| level(h.0).is_some() && (-0.1..1.1).contains(&at)) {
            self.grabbed = Some(row);
        }
        if !is_mouse_button_down(MouseButton::Left) {
            self.grabbed = None;
        }
        let before = self.selected;
        if let Some((row, ..)) = hit.filter(|_| mouse != self.mouse) {
            self.selected = row;
        }
        self.mouse = mouse;
        let down = is_key_pressed(KeyCode::Down) as usize;
        let up = is_key_pressed(KeyCode::Up) as usize * (labels.len() - 1);
        self.selected = (self.selected + down + up) % labels.len();
        if let Some(row) = self.grabbed {
            self.selected = row;
            app.slide(row, at.clamp(0.0, 1.0));
        }
        if self.selected != before {
            app.audio.play(Sound::Click, 0.25);
        }
        let clicked = hit.filter(|h| h.1 && self.grabbed.is_none());
        if let Some((row, ..)) = clicked {
            self.selected = row;
        }
        let enter = is_key_pressed(KeyCode::Enter) || is_key_pressed(KeyCode::KpEnter) || clicked.is_some();
        let keys = is_key_pressed(KeyCode::Right) as i32 - is_key_pressed(KeyCode::Left) as i32;
        Input { enter, step: if keys != 0 { keys } else { clicked.map_or(enter as i32, |c| c.2) } }
    }
}

/// Page affichée dans les Options.
#[derive(Clone, Copy, PartialEq)]
enum Sub {
    Root,
    Keys,
    Graphics,
}

/// Page Options et ses pages Touches et Graphismes, communes au menu principal et à la pause.
struct Options {
    cursor: Cursor,
    sub: Sub,
    /// Action dont on attend la nouvelle touche.
    waiting: Option<usize>,
}

impl Options {
    fn new() -> Self {
        Options { cursor: Cursor::new(0), sub: Sub::Root, waiting: None }
    }

    fn labels(&self, app: &App) -> Labels {
        if self.sub == Sub::Graphics {
            let g = &app.renderer.graphics;
            let quality = PRESETS.iter().find(|p| p.1 == *g).map_or("Personnalisée", |p| p.0);
            let mut l = vec![("Qualité".to_string(), Some(quality.to_string()))];
            l.extend(GRAPHICS.iter().zip(g).map(|((name, values), v)| (name.to_string(), Some(values[*v as usize].to_string()))));
            l.push(("Images par seconde".into(), Some(if full_rate() { "Écran" } else { "Économe" }.into())));
            l.push(plain("Retour"));
            l
        } else if self.sub == Sub::Keys {
            let key = |i: usize| if self.waiting == Some(i) { "Appuie sur une touche..." } else { app.controls.name(i) };
            let mut l: Vec<_> = ACTIONS.iter().enumerate().map(|(i, a)| (a.0.to_string(), Some(key(i).to_string()))).collect();
            l.extend([plain("Touches par défaut"), plain("Retour")]);
            l
        } else {
            let volume = |(name, v): (&&str, &u8)| (name.to_string(), Some(if *v == 0 { "Muet".into() } else { format!("{} %", v * 10) }));
            let mut l: Vec<_> = VOLUMES.iter().zip(&app.audio.volumes).map(volume).collect();
            l.extend([
                ("Plein écran".into(), Some(if app.fullscreen { "Oui" } else { "Non" }.into())),
                ("Boîte de vitesses".into(), Some(GEARBOXES[app.controls.gearbox as usize].into())),
                ("Physique".into(), Some(match crate::hud::PHYSICS[app.prefs.physics as usize] {
                    // Les autres voitures n'ont pas de structure détaillée
                    name if app.prefs.physics == 2 && !crate::soft::exists(app.look.model) => format!("{name} (Réaliste ici)"),
                    name => name.into(),
                })),
                ("Aide au redressement".into(), Some(if app.prefs.physics > 0 { format!("{} %", app.prefs.assist * 10) } else { "Sans effet".into() })),
                ("Gomme des pneus".into(), Some(app.prefs.compound().map_or("Personnalisée", |c| COMPOUNDS[c].0).into())),
                ("Adhérence".into(), Some(format!("{} %", app.prefs.grip as u32 * 5 + 50))),
                ("Antipatinage (TCS)".into(), Some(if app.prefs.tcs { "Activé" } else { "Coupé" }.into())),
                ("Antiblocage (ABS)".into(), Some(if app.prefs.abs { "Activé" } else { "Coupé" }.into())),
                ("Compteurs".into(), Some(GAUGES[app.prefs.gauge as usize].into())),
                ("Vue".into(), Some(VIEWS[app.prefs.view_in(app.look.model) as usize].into())),
                ("Rétroviseur".into(), Some(if app.prefs.mirror { "Affiché" } else { "Masqué" }.into())),
                plain("Graphismes"),
                plain("Touches"),
                plain("Retour"),
            ]);
            l
        }
    }

    /// Dessine la page et applique les commandes ; vrai quand le joueur en sort.
    fn run(&mut self, app: &mut App) -> bool {
        let (labels, corner) = (self.labels(app), (50.0, 170.0));
        if self.sub == Sub::Graphics {
            app.ui.text(&app.ui.medium, &format!("{} images/s", get_fps()), (450.0, 640.0), 21.0, 1.0, YELLOW);
        }
        if self.sub == Sub::Keys {
            let hint = if self.waiting.is_some() { "Échap : annuler" } else { "Entrée ou clic pour changer une touche" };
            app.ui.text(&app.ui.medium, hint, (50.0, 640.0), 19.0, 0.0, YELLOW);
        }
        if let Some(action) = self.waiting {
            rows(&app.ui, &labels, |_| None, self.cursor.selected, corner);
            // La touche choisie ne doit pas agir aussi sur le menu.
            let cancel = is_key_pressed(KeyCode::Escape) || is_mouse_button_pressed(MouseButton::Left);
            let assigned = !cancel && get_last_key_pressed().is_some_and(|key| app.controls.assign(action, key));
            if assigned {
                app.save_settings();
                app.audio.play(Sound::Ratchet, 0.5);
            }
            if cancel || assigned {
                self.waiting = None;
            }
            return false;
        }
        let input = self.cursor.run(app, &labels, self.sub == Sub::Root, corner);
        let row = self.cursor.selected;
        let mut back = is_key_pressed(KeyCode::Escape);
        if self.sub == Sub::Root && row < GRAPHICS_ROW {
            if input.step != 0 {
                app.set(row, input.step);
            }
        } else if self.sub == Sub::Graphics && row <= GRAPHICS.len() + 1 {
            if input.step != 0 {
                app.set_graphics(row, input.step);
                app.audio.play(Sound::Click, 0.5);
            }
        } else if input.enter {
            app.audio.play(Sound::Click, 0.6);
            match (self.sub, row) {
                (Sub::Root, GRAPHICS_ROW) => (self.sub, self.cursor.selected) = (Sub::Graphics, 0),
                (Sub::Root, KEYS) => (self.sub, self.cursor.selected) = (Sub::Keys, 0),
                (Sub::Keys, row) if row < ACTIONS.len() => self.waiting = Some(row),
                (Sub::Keys, row) if row == ACTIONS.len() => {
                    app.controls.reset_keys();
                    app.save_settings();
                }
                _ => back = true,
            }
        }
        if back && self.sub != Sub::Root {
            self.cursor.selected = if self.sub == Sub::Keys { KEYS } else { GRAPHICS_ROW };
            self.sub = Sub::Root;
            return false;
        }
        back
    }
}

/// Suite donnée à la pause.
#[derive(Clone, Copy, PartialEq)]
pub enum Pause {
    Stay,
    Resume,
    Leave,
}

/// Menu ouvert par Échap en pleine partie.
pub struct PauseMenu {
    cursor: Cursor,
    options: Option<Options>,
}

impl PauseMenu {
    pub fn new() -> Self {
        PauseMenu { cursor: Cursor::new(0), options: None }
    }

    /// Dessine le menu par-dessus la partie ; `frozen` : la partie attend, le joueur étant seul.
    pub fn run(&mut self, app: &mut App, frozen: bool) -> Pause {
        let k = Ui::scale();
        #[cfg(debug_assertions)]
        if crate::dev::page() == "pause-options" && self.options.is_none() {
            self.options = Some(Options::new());
        }
        if let Some(options) = &mut self.options {
            draw_rectangle(0.0, 0.0, 500.0 * k, screen_height(), PANEL);
            draw_rectangle(500.0 * k, 0.0, 3.0 * k, screen_height(), YELLOW);
            app.ui.text(&app.ui.bold, "OPTIONS", (48.0, 110.0), 64.0, 0.0, WHITE);
            if options.run(app) {
                self.options = None;
            }
            return Pause::Stay;
        }
        let labels = vec![plain("Reprendre"), plain("Options"), plain("Retour au menu")];
        let (x, top) = (screen_width() / k / 2.0 - 200.0, 300.0);
        draw_rectangle(0.0, 0.0, screen_width(), screen_height(), Color::new(0.0, 0.0, 0.0, 0.35));
        draw_rectangle((x - 30.0) * k, 190.0 * k, 460.0 * k, 345.0 * k, PANEL);
        draw_rectangle((x - 30.0) * k, 190.0 * k, 460.0 * k, 3.0 * k, YELLOW);
        app.ui.text(&app.ui.bold, "PAUSE", (x, 255.0), 56.0, 0.0, WHITE);
        let note = if frozen { "La partie attend" } else { "La partie continue pour les autres joueurs" };
        app.ui.text(&app.ui.medium, note, (x, 282.0), 19.0, 0.0, DIM);
        app.ui.text(&app.ui.medium, "Flèches + Entrée, ou souris  ·  Échap : reprendre", (x, 515.0), 17.0, 0.0, DIM);
        let input = self.cursor.run(app, &labels, false, (x, top));
        if is_key_pressed(KeyCode::Escape) {
            return Pause::Resume;
        }
        if !input.enter {
            return Pause::Stay;
        }
        app.audio.play(Sound::Click, 0.6);
        match self.cursor.selected {
            0 => Pause::Resume,
            1 => {
                self.options = Some(Options::new());
                Pause::Stay
            }
            _ => Pause::Leave,
        }
    }
}

/// Renvoie le serveur à rejoindre, ou None pour quitter.
pub async fn menu(app: &mut App, mut error: String) -> Option<SocketAddr> {
    let (mut page, mut cursor, mut ip) = (Page::Main, Cursor::new(0), String::new());
    let mut options = Options::new();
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
        let scene = Scene { garage: true, night: false, eye: eye + shift, target: shift + Vec3::Y * 0.25, fov: 0.80, up: Vec3::Y, inside: None, cars: &car, props: &[], sprites: &[], hidden: None, mirror: None };
        app.renderer.draw(&scene, get_frame_time());

        let (ui, k) = (&app.ui, Ui::scale());
        draw_rectangle(0.0, 0.0, 500.0 * k, screen_height(), PANEL);
        draw_rectangle(500.0 * k, 0.0, 3.0 * k, screen_height(), YELLOW);
        ui.text(&ui.bold, "MINIBEAM", (48.0, 92.0), 78.0, 0.0, WHITE);
        ui.text(&ui.medium, MAPS[app.map as usize].1, (52.0, 122.0), 23.0, 0.0, YELLOW);

        let spec = &SPECS[app.look.model as usize];
        let labels: Labels = match page {
            Page::Settings => vec![],
            Page::Main => vec![plain("Jouer (héberge une partie)"), ("Circuit".into(), Some(MAPS[app.map as usize].0.into())), ("Moment".into(), Some(if app.night { "Nuit" } else { "Jour" }.into())), plain("Rejoindre un ami"), plain("Garage"), plain("Options"), plain("Quitter")],
            Page::Join => vec![plain("Se connecter"), plain("Retour")],
            Page::Garage => vec![
                ("Voiture".into(), Some(spec.name.into())),
                ("Couleur".into(), Some(PAINTS[app.look.paint as usize].0.into())),
                ("Jantes".into(), Some(WHEELS[app.look.wheels as usize].into())),
                ("Phares".into(), Some(if lit { "Allumés" } else { "Éteints" }.into())),
                plain("Retour"),
            ],
        };
        let top = if page == Page::Join { 300.0 } else { 170.0 };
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
                stat(ui, 596.0, "Transmission", &format!("{drive} {} vitesses, {}", spec.gearbox.count(), spec.diff.name()), if spec.front > 0.0 && spec.front < 1.0 { 1.0 } else { 0.5 });
            }
            Page::Main | Page::Settings => {}
        }
        if matches!(page, Page::Main | Page::Join) {
            ui.text(&ui.medium, &format!("{}  ·  {}", spec.name, PAINTS[app.look.paint as usize].0), (50.0, 620.0), 21.0, 0.0, DIM);
        }
        ui.text(&ui.medium, &error, (50.0, 648.0), 20.0, 0.0, Color::new(1.0, 0.45, 0.4, 1.0));
        ui.text(&ui.medium, &format!("Flèches + Entrée, ou souris  ·  version {}", env!("CARGO_PKG_VERSION").replace('-', "")), (50.0, 672.0), 17.0, 0.0, DIM);
        ui.text(&ui.medium, "Tracé © contributeurs OpenStreetMap  ·  relief IGN, GSI et EU-DEM  ·  textures Poly Haven", (50.0, 694.0), 14.0, 0.0, DIM);

        if page == Page::Settings {
            if options.run(app) {
                (page, cursor) = (Page::Main, Cursor::new(5));
            }
            #[cfg(debug_assertions)]
            crate::dev::shot();
            next_frame().await;
            continue;
        }

        // Actions
        let Input { enter, step } = cursor.run(app, &labels, false, (50.0, top));
        let selected = cursor.selected;
        if page == Page::Main && (selected == 1 || selected == 2) {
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
                    page = match (page, selected) {
                        (Page::Main, 3) => Page::Join,
                        (Page::Main, 4) => Page::Garage,
                        (Page::Main, _) => {
                            options = Options::new();
                            Page::Settings
                        }
                        _ => Page::Main,
                    };
                    cursor = Cursor::new(0);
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
            ip = clipboard().unwrap_or_default().trim().chars().take(21).collect();
        }
        if is_key_pressed(KeyCode::Escape) {
            if page == Page::Main {
                return None;
            }
            (page, cursor) = (Page::Main, Cursor::new(0));
        }
        #[cfg(debug_assertions)]
        {
            match crate::dev::page().as_str() {
                "garage" => page = Page::Garage,
                "settings" => page = Page::Settings,
                "graphics" => (page, options.sub) = (Page::Settings, Sub::Graphics),
                "keys" => (page, options.sub) = (Page::Settings, Sub::Keys),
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
        manual.gearbox = 1;
        assert_eq!(parse_settings(&format!("7 0 10 3 0 {}", manual.save())), ([7, 0, 10, 3], false, manual));
    }

    #[test]
    fn graphics_survive_a_damaged_file_and_presets_are_valid() {
        assert_eq!(parse_graphics("0 1 2 0 1 0"), [0, 1, 2, 0, 1, 0]);
        assert_eq!(parse_graphics("3 x 9"), PRESETS[2].1);
        for (_, p) in PRESETS {
            assert_eq!(parse_graphics(&p.map(|v| v.to_string()).join(" ")), p);
        }
    }

    #[test]
    fn addresses_are_parsed() {
        assert_eq!(connect("26.1.2.3").unwrap().port(), net::PORT);
        assert_eq!(connect(" 26.1.2.3:99 ").unwrap().port(), 99);
        assert!(connect("26.1.2").is_err());
    }
}
