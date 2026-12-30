//! Affichage en course : compteurs au choix, pression du turbo, mini-carte et aides à la conduite.

use crate::cabin;
use crate::engine::*;
use crate::physics::{NEUTRAL, REVERSE, center, forward, NO_ABS, NO_TCS, REDLINE, SPECS};
use crate::render::CarView;
use crate::track::Track;
use crate::ui::{Ui, DIM, YELLOW};
use glam::{vec2, Vec2, Vec3};

/// Styles du compte-tours.
pub const GAUGES: [&str; 4] = ["Arc numérique", "Cadrans à aiguille", "Barre de course", "Discret"];
pub const VIEWS: [&str; 4] = ["Poursuite", "Capot", "Devant la grille", "Intérieur"];
/// Vue depuis la place du conducteur.
pub const INSIDE: u8 = 3;

/// Taille du rétroviseur, en unités d'interface.
pub const MIRROR: (f32, f32) = (430.0, 108.0);

const PANEL: Color = Color::new(0.02, 0.035, 0.07, 0.72);
const RED: Color = Color::new(1.0, 0.2, 0.15, 1.0);
const FAINT: Color = Color::new(1.0, 1.0, 1.0, 0.14);

/// Préférences de conduite et d'affichage.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Prefs {
    pub tcs: bool,
    pub abs: bool,
    pub gauge: u8,
    pub view: u8,
    /// Conduite, voir PHYSICS.
    pub physics: u8,
    /// Rétroviseur central.
    pub mirror: bool,
    /// Aide au redressement en conduite réaliste, de 0 à 10.
    pub assist: u8,
    /// Adhérence, de 0 à 20 : 50 à 150 %, par pas de 5.
    pub grip: u8,
}

/// Conduites proposées : la dernière détaille carrosserie, suspension et pneus des voitures refaites.
pub const PHYSICS: [&str; 3] = ["Classique", "Réaliste", "Simulation"];

/// Gommes proposées et adhérence de chacune, comme `Prefs::grip`.
pub const COMPOUNDS: [(&str, u8); 4] = [("Hard", 6), ("Medium", 10), ("Soft", 13), ("Hyper-soft", 16)];

impl Default for Prefs {
    fn default() -> Self {
        Prefs { tcs: true, abs: true, gauge: 0, view: 0, physics: 1, mirror: true, assist: 10, grip: 10 }
    }
}

impl Prefs {
    pub fn parse(text: &str) -> Self {
        let mut n = text.split_whitespace().map(|w| w.parse::<u8>().ok());
        let mut next = |count: usize, default: u8| n.next().flatten().filter(|v| (*v as usize) < count).unwrap_or(default);
        Prefs { tcs: next(2, 1) == 1, abs: next(2, 1) == 1, gauge: next(GAUGES.len(), 0), view: next(VIEWS.len(), 0), physics: next(PHYSICS.len(), 1), mirror: next(2, 1) == 1, assist: next(11, 10), grip: next(21, 10) }
    }

    pub fn save(&self) -> String {
        format!("{} {} {} {} {} {} {} {}", self.tcs as u8, self.abs as u8, self.gauge, self.view, self.physics, self.mirror as u8, self.assist, self.grip)
    }

    /// Gomme correspondant à l'adhérence réglée.
    pub fn compound(&self) -> Option<usize> {
        COMPOUNDS.iter().position(|c| c.1 == self.grip)
    }

    /// Gomme suivante ou précédente ; depuis un réglage personnalisé, la plus proche dans ce sens.
    pub fn next_compound(&mut self, step: i32) {
        let next = if step > 0 { COMPOUNDS.iter().find(|c| c.1 > self.grip) } else { COMPOUNDS.iter().rev().find(|c| c.1 < self.grip) };
        self.grip = next.unwrap_or(if step > 0 { &COMPOUNDS[0] } else { &COMPOUNDS[3] }).1;
    }

    /// Vue à montrer dans ce modèle : sans habitacle, l'intérieur laisse place à la poursuite.
    pub fn view_in(&self, model: u8) -> u8 {
        if self.view == INSIDE && !cabin::exists(model) { 0 } else { self.view }
    }

    /// Passe à la vue suivante ou précédente qu'offre ce modèle.
    pub fn turn_view(&mut self, model: u8, step: i32) {
        let count = VIEWS.len() as i32 - !cabin::exists(model) as i32;
        self.view = (self.view_in(model) as i32 + step).rem_euclid(count) as u8;
    }

    /// Bits joints aux touches envoyées à l'hôte.
    pub fn bits(&self) -> u8 {
        (!self.tcs as u8 * NO_TCS) | (!self.abs as u8 * NO_ABS)
    }
}

/// Pédale d'embrayage, en boîte manuelle complète.
#[derive(Clone, Copy, PartialEq)]
pub enum Clutch {
    Closed,
    Open,
    /// Changement de rapport demandé sans débrayer.
    Refused,
}

/// Ce que montrent les compteurs.
pub struct Reading {
    /// Vitesse en m/s, négative en marche arrière.
    pub speed: f32,
    pub rpm: f32,
    /// Rapport engagé, 0 pour la première ; NEUTRAL - 1 et REVERSE - 1 en manuel.
    pub gear: usize,
    pub model: u8,
    /// Pression de suralimentation, de 0 à 1.
    pub boost: f32,
    /// Couple aux roues avant, en kg·m.
    pub front_torque: f32,
    pub throttle: bool,
    /// None quand la boîte débraye seule.
    pub clutch: Option<Clutch>,
    /// Intervention en cours de l'ABS et du TCS.
    pub active: (bool, bool),
    pub lights: bool,
}

impl Reading {
    fn kmh(&self) -> f32 {
        self.speed.abs() * 3.6
    }

    fn gear(&self) -> String {
        match self.gear as u8 + 1 {
            NEUTRAL => "N".into(),
            REVERSE => "R".into(),
            _ if self.speed < -0.5 => "R".into(),
            gear => gear.to_string(),
        }
    }

    fn bar(&self) -> f32 {
        bar(self.model, self.boost, self.throttle)
    }
}

/// Pression affichée, en bars par rapport à l'air ambiant : dépression gaz fermés.
pub fn bar(model: u8, boost: f32, throttle: bool) -> f32 {
    if boost > 0.02 || throttle { boost * SPECS[model as usize % SPECS.len()].boost } else { -0.6 }
}

/// Fin de l'échelle du couple avant, en kg·m.
const TORQUE_MAX: f32 = 50.0;

fn polar(angle: f32) -> Vec2 {
    Vec2::from_angle(angle.to_radians())
}

/// Cadran à aiguille gradué de `range.0` à `range.1` ; `red` : début de la zone rouge.
#[allow(clippy::too_many_arguments)]
fn dial(ui: &Ui, (cx, cy): (f32, f32), r: f32, value: f32, range: (f32, f32), step: f32, label: &dyn Fn(f32) -> String, red: f32) {
    let k = Ui::scale();
    let c = vec2(cx, cy) * k;
    let angle = |v: f32| 135.0 + 270.0 * ((v - range.0) / (range.1 - range.0)).clamp(0.0, 1.0);
    draw_circle(c.x, c.y, (r + 10.0) * k, Color::new(0.02, 0.025, 0.035, 0.85));
    draw_ring(c.x, c.y, (r + 10.0) * k, 2.0 * k, Color::new(0.75, 0.78, 0.82, 0.8));
    let count = ((range.1 - range.0) / step).round() as usize;
    for i in 0..=count * 2 {
        let v = range.0 + step * i as f32 * 0.5;
        let (dir, major) = (polar(angle(v)), i % 2 == 0);
        let color = if v >= red { RED } else { WHITE };
        let from = r - if major { 0.13 * r } else { 0.07 * r };
        let (a, b) = (c + dir * from * k, c + dir * r * k);
        draw_line(a.x, a.y, b.x, b.y, if major { 2.5 } else { 1.2 } * k, color);
        if major {
            let p = vec2(cx, cy) + dir * r * 0.70;
            let size = (r * 0.17).max(10.0);
            ui.text(&ui.medium, &label(v), (p.x, p.y + size * 0.35), size, 0.5, color);
        }
    }
    let dir = polar(angle(value));
    let side = dir.perp() * 0.035 * r * k;
    let tip = c + dir * r * 0.9 * k;
    draw_triangle(c - dir * r * 0.15 * k + side, c - dir * r * 0.15 * k - side, tip, RED);
    draw_circle(c.x, c.y, r * 0.09 * k, Color::new(0.12, 0.13, 0.15, 1.0));
}

/// Pression du turbo en bars.
fn boost_dial(ui: &Ui, at: (f32, f32), r: f32, me: &Reading) {
    let max = (SPECS[me.model as usize].boost * 2.0).ceil() / 2.0 + 0.5;
    dial(ui, at, r, me.bar(), (-1.0, max), 0.5, &|v| if v.fract() == 0.0 { format!("{v:.0}") } else { String::new() }, SPECS[me.model as usize].boost + 0.05);
    ui.text(&ui.bold, &format!("{:.1}", me.bar()).replace('.', ","), (at.0, at.1 + r * 0.62), r * 0.36, 0.5, YELLOW);
    ui.text(&ui.medium, "bar", (at.0, at.1 + r * 0.90), r * 0.24, 0.5, DIM);
}

/// Couple aux roues avant en kg·m, gradué jusqu'à 50 : l'instrument propre aux Skyline GT-R.
fn torque_dial(ui: &Ui, at: (f32, f32), r: f32, me: &Reading) {
    dial(ui, at, r, me.front_torque, (0.0, TORQUE_MAX), 10.0, &|v| format!("{v:.0}"), f32::MAX);
    ui.text(&ui.medium, "AVANT", (at.0, at.1 - r * 0.28), (r * 0.20).max(9.0), 0.5, DIM);
    ui.text(&ui.bold, &format!("{:.0}", me.front_torque), (at.0, at.1 + r * 0.62), r * 0.36, 0.5, YELLOW);
    ui.text(&ui.medium, "kg·m", (at.0, at.1 + r * 0.90), r * 0.24, 0.5, DIM);
}

/// Compteurs, en bas à droite, dans le style choisi.
pub fn dashboard(ui: &Ui, prefs: &Prefs, me: &Reading) {
    let k = Ui::scale();
    let (w, h) = (screen_width() / k, screen_height() / k);
    let turbo = SPECS[me.model as usize].boost > 0.0;
    let torque = SPECS[me.model as usize].name.contains("Skyline");
    let speed = format!("{:.0}", me.kmh());
    let part = (me.rpm / REDLINE).clamp(0.0, 1.0);
    // Bord gauche des compteurs, où se placent les voyants
    let left = match prefs.gauge {
        1 => {
            dial(ui, (w - 262.0, h - 92.0), 70.0, me.rpm / 1000.0, (0.0, 8.0), 1.0, &|v| format!("{v:.0}"), REDLINE / 1000.0 - 0.3);
            ui.text(&ui.medium, "x1000 tr/min", (w - 262.0, h - 113.0), 10.0, 0.5, DIM);
            ui.text(&ui.bold, &me.gear(), (w - 262.0, h - 37.0), 30.0, 0.5, YELLOW);
            dial(ui, (w - 94.0, h - 92.0), 70.0, me.kmh(), (0.0, 320.0), 40.0, &|v| format!("{v:.0}"), f32::MAX);
            ui.text(&ui.bold, &speed, (w - 94.0, h - 43.0), 23.0, 0.5, WHITE);
            ui.text(&ui.medium, "km/h", (w - 94.0, h - 30.0), 12.0, 0.5, DIM);
            if turbo {
                boost_dial(ui, (w - 402.0, h - 64.0), 42.0, me);
            }
            if torque {
                torque_dial(ui, (w - 512.0, h - 64.0), 42.0, me);
            }
            w - if torque { 572.0 } else if turbo { 462.0 } else { 352.0 }
        }
        2 => {
            let (x, y, width) = (w - 396.0, h - 106.0, 380.0);
            draw_rectangle(x * k, y * k, width * k, 90.0 * k, PANEL);
            const LIGHTS: usize = 30;
            for i in 0..LIGHTS {
                let at = (i as f32 + 0.5) / LIGHTS as f32;
                let color = match at {
                    _ if at > part => FAINT,
                    _ if at > 0.88 => RED,
                    _ if at > 0.68 => YELLOW,
                    _ => Color::new(0.2, 0.85, 0.35, 1.0),
                };
                draw_rectangle((x + 10.0 + i as f32 * 12.0) * k, (y + 10.0) * k, 9.0 * k, 22.0 * k, color);
            }
            ui.text(&ui.bold, &me.gear(), (x + 34.0, y + 78.0), 50.0, 0.5, YELLOW);
            ui.text(&ui.medium, &format!("{:.0} tr/min", (me.rpm / 50.0).round() * 50.0), (x + 72.0, y + 72.0), 20.0, 0.0, DIM);
            ui.text(&ui.bold, &speed, (x + width - 66.0, y + 78.0), 50.0, 1.0, WHITE);
            ui.text(&ui.medium, "km/h", (x + width - 58.0, y + 76.0), 19.0, 0.0, DIM);
            if turbo {
                // Même langage : une barre horizontale, graduée en bars
                let max = SPECS[me.model as usize].boost;
                draw_rectangle(x * k, (y - 34.0) * k, width * k, 28.0 * k, PANEL);
                draw_rectangle((x + 72.0) * k, (y - 24.0) * k, 220.0 * k, 8.0 * k, FAINT);
                draw_rectangle((x + 72.0) * k, (y - 24.0) * k, 220.0 * (me.bar() / max).clamp(0.0, 1.0) * k, 8.0 * k, Color::new(0.35, 0.75, 1.0, 1.0));
                ui.text(&ui.medium, "TURBO", (x + 10.0, y - 14.0), 17.0, 0.0, DIM);
                ui.text(&ui.bold, &format!("{:.2} bar", me.bar()).replace('.', ","), (x + width - 10.0, y - 13.0), 19.0, 1.0, WHITE);
            }
            if torque {
                let y = y - 34.0;
                draw_rectangle(x * k, (y - 34.0) * k, width * k, 28.0 * k, PANEL);
                draw_rectangle((x + 72.0) * k, (y - 24.0) * k, 220.0 * k, 8.0 * k, FAINT);
                draw_rectangle((x + 72.0) * k, (y - 24.0) * k, 220.0 * (me.front_torque / TORQUE_MAX).clamp(0.0, 1.0) * k, 8.0 * k, YELLOW);
                ui.text(&ui.medium, "AVANT", (x + 10.0, y - 14.0), 17.0, 0.0, DIM);
                ui.text(&ui.bold, &format!("{:.0} kg·m", me.front_torque), (x + width - 10.0, y - 13.0), 19.0, 1.0, WHITE);
            }
            x - 12.0
        }
        3 => {
            ui.text(&ui.bold, &speed, (w - 84.0, h - 30.0), 62.0, 1.0, WHITE);
            ui.text(&ui.medium, "km/h", (w - 76.0, h - 32.0), 20.0, 0.0, WHITE);
            ui.text(&ui.bold, &me.gear(), (w - 214.0, h - 32.0), 46.0, 0.0, YELLOW);
            draw_rectangle((w - 216.0) * k, (h - 20.0) * k, 190.0 * k, 5.0 * k, Color::new(0.0, 0.0, 0.0, 0.5));
            draw_rectangle((w - 216.0) * k, (h - 20.0) * k, 190.0 * part * k, 5.0 * k, if part > 0.88 { RED } else { YELLOW });
            ui.text(&ui.medium, &format!("{:.0} tr/min", (me.rpm / 50.0).round() * 50.0), (w - 26.0, h - 94.0), 17.0, 1.0, WHITE);
            if turbo {
                ui.text(&ui.medium, &format!("turbo {:.1} bar", me.bar()).replace('.', ","), (w - 26.0, h - 116.0), 17.0, 1.0, WHITE);
            }
            if torque {
                ui.text(&ui.medium, &format!("couple avant {:.0} kg·m", me.front_torque), (w - 26.0, h - 138.0), 17.0, 1.0, WHITE);
            }
            w - 236.0
        }
        _ => {
            let (cx, cy, r) = (w - 130.0, h - 115.0, 92.0);
            draw_circle(cx * k, cy * k, (r + 14.0) * k, PANEL);
            const STEPS: usize = 48;
            for i in 0..STEPS {
                let at = (i as f32 + 0.5) / STEPS as f32;
                let color = match (at < part, at > 0.88) {
                    (true, true) => RED,
                    (true, false) => YELLOW,
                    _ => FAINT,
                };
                let (c, dir) = (vec2(cx, cy) * k, polar(135.0 + 270.0 * at));
                let (a, b) = (c + dir * (r - 13.0) * k, c + dir * r * k);
                draw_line(a.x, a.y, b.x, b.y, 5.0 * k, color);
            }
            ui.text(&ui.medium, &format!("{:.0} tr/min", (me.rpm / 50.0).round() * 50.0), (cx, cy - 42.0), 17.0, 0.5, DIM);
            ui.text(&ui.bold, &speed, (cx, cy + 16.0), 66.0, 0.5, WHITE);
            ui.text(&ui.medium, "km/h", (cx, cy + 40.0), 20.0, 0.5, DIM);
            ui.text(&ui.bold, &me.gear(), (cx, cy + 82.0), 40.0, 0.5, YELLOW);
            if turbo {
                boost_dial(ui, (w - 298.0, h - 64.0), 42.0, me);
            }
            if torque {
                torque_dial(ui, (w - 408.0, h - 64.0), 42.0, me);
            }
            w - if torque { 468.0 } else if turbo { 358.0 } else { 246.0 }
        }
    };
    signals(ui, prefs, me, left);
}

/// À bord, les cadrans de la voiture suffisent : il ne reste que le rapport et les voyants.
pub fn sidelights(ui: &Ui, prefs: &Prefs, me: &Reading) {
    let k = Ui::scale();
    let (w, h) = (screen_width() / k, screen_height() / k);
    draw_rectangle((w - 66.0) * k, (h - 68.0) * k, 50.0 * k, 52.0 * k, PANEL);
    ui.text(&ui.bold, &me.gear(), (w - 41.0, h - 28.0), 40.0, 0.5, YELLOW);
    signals(ui, prefs, me, w - 72.0);
}

/// Voyants à gauche de `left` : gris au repos, jaune quand l'aide intervient, rouge quand elle est coupée.
fn signals(ui: &Ui, prefs: &Prefs, me: &Reading, left: f32) {
    let k = Ui::scale();
    let h = screen_height() / k;
    for (i, (name, on, active)) in [("ABS", prefs.abs, me.active.0), ("TCS", prefs.tcs, me.active.1)].into_iter().enumerate() {
        let (x, y) = (left - 50.0, h - 40.0 - 28.0 * i as f32);
        let (fill, ink) = match (on, active) {
            (false, _) => (Color::new(0.55, 0.08, 0.06, 0.85), WHITE),
            (true, true) => (YELLOW, Color::new(0.03, 0.05, 0.10, 1.0)),
            _ => (PANEL, DIM),
        };
        draw_rectangle(x * k, y * k, 48.0 * k, 24.0 * k, fill);
        ui.text(&ui.bold, name, (x + 24.0, y + 18.0), 18.0, 0.5, ink);
    }
    let (x, y) = (left - 50.0, h - 96.0);
    let (fill, ink) = if me.lights { (Color::new(0.10, 0.55, 0.25, 0.9), WHITE) } else { (PANEL, DIM) };
    draw_rectangle(x * k, y * k, 48.0 * k, 24.0 * k, fill);
    ui.text(&ui.bold, "FEUX", (x + 24.0, y + 18.0), 17.0, 0.5, ink);
    if let Some(clutch) = me.clutch {
        let y = y - 28.0;
        let (fill, ink) = match clutch {
            Clutch::Closed => (PANEL, DIM),
            Clutch::Open => (YELLOW, Color::new(0.03, 0.05, 0.10, 1.0)),
            Clutch::Refused => (RED, WHITE),
        };
        draw_rectangle(x * k, y * k, 48.0 * k, 24.0 * k, fill);
        ui.text(&ui.bold, "EMBR.", (x + 24.0, y + 18.0), 17.0, 0.5, ink);
    }
}

/// Rétroviseur en haut de l'écran ; l'image est retournée, comme dans un miroir.
pub fn mirror(image: &wgpu::TextureView) {
    let k = Ui::scale();
    let (w, h) = (MIRROR.0 * k, MIRROR.1 * k);
    let (x, y, rim) = ((screen_width() - w) / 2.0, 12.0 * k, 4.0 * k);
    draw_rectangle(x - rim, y - rim, w + rim * 2.0, h + rim * 2.0, Color::new(0.015, 0.016, 0.02, 1.0));
    draw_mirrored(image, x, y, w, h);
}

/// Plan du circuit en bas à gauche, nord en haut ; `me` : indice du joueur dans `cars`.
pub fn minimap(track: &Track, cars: &[CarView], me: Option<usize>) {
    let (path, stride) = track.path();
    if path.len() < 2 {
        return;
    }
    let k = Ui::scale();
    const SIZE: f32 = 196.0;
    let (low, high) = path.iter().fold((Vec2::MAX, Vec2::MIN), |(a, b), p| (a.min(vec2(p.x, p.z)), b.max(vec2(p.x, p.z))));
    let zoom = (SIZE - 28.0) / (high - low).max_element();
    let extent = (high - low) * zoom + 28.0;
    let corner = vec2(16.0, screen_height() / k - 16.0 - extent.y);
    draw_rectangle(corner.x * k, corner.y * k, extent.x * k, extent.y * k, PANEL);
    let at = |p: Vec3| (corner + 14.0 + (vec2(p.x, p.z) - low) * zoom) * k;
    let points: Vec<Vec2> = path.iter().step_by(stride).map(|p| at(*p)).collect();
    let mut segments: Vec<(Vec2, Vec2)> = points.windows(2).map(|s| (s[0], s[1])).collect();
    if !track.mountain {
        segments.push((points[points.len() - 1], points[0]));
    }
    for (width, color) in [(5.5, Color::new(0.0, 0.0, 0.0, 0.8)), (2.8, Color::new(0.92, 0.94, 0.97, 1.0))] {
        for (a, b) in &segments {
            draw_line(a.x, a.y, b.x, b.y, width * k, color);
        }
    }
    // Ligne de départ
    if let Some(i) = (1..path.len()).find(|i| (i * if stride > 1 { 1 } else { 8 }) as f32 >= track.start) {
        let (p, d) = (at(path[i]), (at(path[i]) - at(path[i - 1])).normalize_or_zero().perp() * 6.0 * k);
        draw_line(p.x - d.x, p.y - d.y, p.x + d.x, p.y + d.y, 2.5 * k, RED);
    }
    let order = (0..cars.len()).filter(|i| Some(*i) != me).chain(me);
    for i in order {
        let (p, f) = (at(center(&cars[i].points)), forward(&cars[i].points));
        let d = vec2(f.x, f.z).normalize_or_zero();
        if Some(i) == me {
            let arrow = |s: f32| [p + d * 8.0 * s * k, p - (d * 5.0 - d.perp() * 5.0) * s * k, p - (d * 5.0 + d.perp() * 5.0) * s * k];
            for (s, color) in [(1.35, BLACK), (1.0, YELLOW)] {
                let [a, b, c] = arrow(s);
                draw_triangle(a, b, c, color);
            }
        } else {
            draw_circle(p.x, p.y, 4.5 * k, BLACK);
            draw_circle(p.x, p.y, 3.4 * k, Color::new(0.35, 0.75, 1.0, 1.0));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preferences_survive_saving_and_damaged_files() {
        let p = Prefs { tcs: false, abs: true, gauge: 2, view: 1, physics: 2, mirror: false, assist: 4, grip: 13 };
        assert_eq!(Prefs::parse(&p.save()), p);
        // Fichier d'avant la conduite réaliste
        assert_eq!(Prefs::parse("0 1 2 1"), Prefs { physics: 1, mirror: true, assist: 10, grip: 10, ..p });
        assert_eq!(Prefs::parse(""), Prefs::default());
        assert_eq!(Prefs::parse("9 x 77 -1"), Prefs::default());
        assert_eq!((p.bits(), Prefs::default().bits()), (NO_TCS, 0));
    }

    #[test]
    fn inside_view_is_skipped_without_a_cabin() {
        let tour = |model: u8| {
            let mut p = Prefs::default();
            std::array::from_fn::<u8, 5, _>(|_| {
                p.turn_view(model, 1);
                p.view
            })
        };
        assert_eq!((tour(4), tour(0)), ([1, 2, 3, 0, 1], [1, 2, 0, 1, 2]));
        // Choisie dans une voiture, puis changement de voiture
        let mut p = Prefs { view: INSIDE, ..Prefs::default() };
        assert_eq!((Prefs::parse(&p.save()).view, p.view_in(16), p.view_in(5)), (INSIDE, INSIDE, 0));
        p.turn_view(5, 1);
        assert_eq!(p.view, 1);
    }

    #[test]
    fn compounds_cycle_both_ways_and_from_a_custom_grip() {
        let mut p = Prefs::default();
        assert_eq!(p.compound(), Some(1));
        let mut seen = vec![];
        for _ in 0..4 {
            p.next_compound(1);
            seen.push(p.compound().unwrap());
        }
        assert_eq!(seen, [2, 3, 0, 1]);
        p.grip = 8;
        assert_eq!(p.compound(), None);
        p.next_compound(-1);
        assert_eq!(p.compound(), Some(0));
        p.next_compound(-1);
        assert_eq!(p.compound(), Some(3));
    }

    #[test]
    fn boost_reads_vacuum_then_full_pressure() {
        let model = SPECS.iter().position(|s| s.name.contains("F40")).unwrap() as u8;
        let mut r = Reading { speed: 0.0, rpm: 900.0, gear: 0, model, boost: 0.0, front_torque: 0.0, throttle: false, clutch: None, active: (false, false), lights: false };
        assert!(r.bar() < 0.0);
        (r.boost, r.throttle) = (1.0, true);
        assert_eq!(r.bar(), SPECS[model as usize].boost);
    }
}
