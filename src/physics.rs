//! Carrosserie souple façon BeamNG : des nœuds (masses) reliés par des poutres
//! (ressorts amortis) qui se déforment définitivement au-delà d'un seuil de force.
//! Repère : y vers le haut, la voiture avance vers +z, +x est à sa GAUCHE.

use crate::props::{Body, Props};
use crate::soft::{self, Soft, SoftState};
use crate::track::{Surface, Track};
use glam::{vec3, Mat3, Mat4, Quat, Vec3};

pub const TICK: f32 = 1.0 / 60.0;
const SUBSTEPS: usize = 33;
const DT: f32 = TICK / SUBSTEPS as f32;

const PLANES: [f32; 6] = [-2.1, -1.3, -0.45, 0.45, 1.3, 2.1];
pub const NODES: usize = 40;
/// Nœuds + centres des 4 roues : tout ce qu'il faut pour dessiner une voiture.
pub const POINTS: usize = NODES + 4;
pub const WHEEL_RADIUS: f32 = 0.33;

pub const THROTTLE: u8 = 1;
pub const BRAKE: u8 = 2;
pub const LEFT: u8 = 4;
pub const RIGHT: u8 = 8;
pub const HANDBRAKE: u8 = 16;
pub const RESET: u8 = 32;
/// Aides coupées par le joueur : antiblocage des freins et antipatinage.
pub const NO_ABS: u8 = 64;
pub const NO_TCS: u8 = 128;

const STIFFNESS: f32 = 1.5e6;
const DAMPING: f32 = 300.0;
const YIELD: f32 = 9_000.0;
pub const GRAVITY: f32 = 9.81;
const SUSPENSION_TOP: f32 = 0.3;
const SUSPENSION_REST: f32 = 0.4;

/// x : 0 droite, 1 milieu, 2 gauche ; y : 0 bas, 1 haut ; z : tranche, de l'arrière vers l'avant.
pub const fn node(x: usize, y: usize, z: usize) -> usize {
    z * 6 + y * 3 + x
}
/// Nœuds du toit : x = 0 droite, 1 gauche ; front = 0 arrière, 1 avant.
pub const fn roof(x: usize, front: usize) -> usize {
    36 + front * 2 + x
}
/// (côté, tranche) de chaque roue ; les deux premières sont à l'arrière.
const WHEELS: [(usize, usize); 4] = [(0, 1), (2, 1), (0, 4), (2, 4)];

#[derive(Clone, Copy)]
pub struct Obb {
    pub center: Vec3,
    pub axes: [Vec3; 3],
    pub half: [f32; 3],
    /// Mur long et fin : on ne sort jamais par les bouts, sinon la voiture
    /// s'accrocherait au raccord entre deux tronçons de rail.
    pub wall: bool,
}

impl Obb {
    pub fn new(center: Vec3, size: Vec3, rot: Mat3) -> Self {
        let wall = size.z > size.x * 3.0;
        Obb { center, axes: [rot.x_axis, rot.y_axis, rot.z_axis], half: (size * 0.5).to_array(), wall }
    }

    /// Distance d'un point à la boîte, nulle à l'intérieur.
    pub fn distance(&self, p: Vec3) -> f32 {
        let d = p - self.center;
        Vec3::from_array(std::array::from_fn(|i| (d.dot(self.axes[i]).abs() - self.half[i]).max(0.0))).length()
    }

    /// Si `p` est dans la boîte : normale de la face la plus proche et profondeur.
    pub fn penetration(&self, p: Vec3) -> Option<(Vec3, f32)> {
        let d = p - self.center;
        let mut best = (Vec3::ZERO, f32::MAX);
        for i in 0..3 {
            let x = d.dot(self.axes[i]);
            let depth = self.half[i] - x.abs();
            if depth <= 0.0 {
                return None;
            }
            if depth < best.1 && !(self.wall && i == 2) {
                best = (self.axes[i] * x.signum(), depth);
            }
        }
        Some(best)
    }

    fn ray(&self, origin: Vec3, dir: Vec3) -> Option<(f32, Vec3)> {
        let d = origin - self.center;
        let (mut near, mut far, mut normal) = (0.0f32, f32::MAX, Vec3::ZERO);
        for i in 0..3 {
            let (o, v) = (d.dot(self.axes[i]), dir.dot(self.axes[i]));
            if v.abs() < 1e-6 {
                if o.abs() > self.half[i] {
                    return None;
                }
                continue;
            }
            let enter = (-self.half[i] * v.signum() - o) / v;
            let exit = (self.half[i] * v.signum() - o) / v;
            if enter > near {
                (near, normal) = (enter, -self.axes[i] * v.signum());
            }
            far = far.min(exit);
        }
        // Normale nulle : l'origine est déjà dans la boîte.
        (near < far && normal != Vec3::ZERO).then_some((near, normal))
    }
}

pub struct Spec {
    pub name: &'static str,
    pub about: &'static str,
    /// Puissance aux roues, en watts.
    pub power: f32,
    /// Part du couple envoyée à l'avant.
    pub front: f32,
    pub grip: f32,
    /// Pression maximale du turbo, en bars ; 0 pour un moteur atmosphérique.
    pub boost: f32,
    /// Masse simulée (1,25 t pour toutes) rapportée à celle du vrai modèle : une légère accélère plus.
    pub lightness: f32,
    /// Fermeté des ressorts : fréquence d'oscillation de la caisse, en hertz.
    pub ride: f32,
    pub diff: Diff,
    pub gearbox: Gearbox,
}

/// Boîte de vitesses du vrai modèle.
pub struct Gearbox {
    /// Démultiplication de chaque rapport, de la première au dernier.
    pub ratios: &'static [f32],
    /// Rapport de pont.
    axle: f32,
    /// Régime maximal du vrai moteur, en tr/min ; tous les compteurs du jeu s'arrêtent à REDLINE.
    redline: f32,
    /// Circonférence des roues motrices, en mètres.
    tyre: f32,
}

impl Gearbox {
    pub fn count(&self) -> u8 {
        self.ratios.len() as u8
    }

    /// Vitesse au régime maximal d'un rapport (0 pour la première), en m/s.
    pub fn top(&self, index: usize) -> f32 {
        self.redline / 60.0 * self.tyre / (self.ratios[index.min(self.ratios.len() - 1)] * self.axle)
    }
}

pub fn gearbox(model: u8) -> &'static Gearbox {
    &SPECS[model as usize].gearbox
}

/// Différentiel des essieux moteurs.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Diff {
    Open,
    Viscous,
    Torsen,
    /// À glissement limité, à disques.
    Clutch,
}

impl Diff {
    pub fn name(self) -> &'static str {
        match self {
            Diff::Open => "diff. libre",
            Diff::Viscous => "viscocoupleur",
            Diff::Torsen => "Torsen",
            Diff::Clutch => "autobloquant",
        }
    }

    /// Force des deux roues d'un essieu, selon ce que chacune peut passer au sol ; vrai pour celle qui patine.
    /// La roue la plus chargée reçoit au plus `bias` fois l'autre, plus la précontrainte.
    fn split(self, force: f32, room: [f32; 2]) -> [(f32, bool); 2] {
        let (bias, preload) = match self {
            Diff::Open => (1.1, 0.0),
            Diff::Viscous => (1.6, 100.0),
            Diff::Torsen => (2.2, 0.0),
            Diff::Clutch => (2.6, 400.0),
        };
        let light = (room[1] < room[0]) as usize;
        let half = force * 0.5;
        let low = half.min(room[light]);
        let wanted = (force - low).min((low * bias + preload).max(half.min(low)));
        let high = wanted.min(room[1 - light]);
        let mut out = [(high, wanted > high); 2];
        out[light] = (low, half > low);
        out
    }
}

/// L'Impreza de rallye garde une boîte à six rapports imaginée : les vrais changeaient à chaque épreuve.
/// Ceux de l'Alpina et les ponts de la 250 GTO et de la FD3S sont les plus plausibles, faute de source sûre.
/// Le cinquième rapport des Volvo est leur surmultiplicateur électrique.
pub const SPECS: [Spec; 21] = [
    Spec { name: "Subaru Impreza WRX STi", about: "Berline GC8, boxer turbo", power: 206_000.0, front: 0.42, grip: 1.0, boost: 1.1, lightness: 1.0, ride: 1.75, diff: Diff::Clutch, gearbox: Gearbox { ratios: &[3.166, 1.882, 1.296, 0.972, 0.738], axle: 4.444, redline: 8000.0, tyre: 1.92 } },
    Spec { name: "Subaru Impreza Rallye", about: "GC8 préparée, livrée 58", power: 228_000.0, front: 0.5, grip: 1.06, boost: 1.5, lightness: 1.0, ride: 1.9, diff: Diff::Clutch, gearbox: Gearbox { ratios: &[5.0, 3.077, 2.162, 1.633, 1.29, 1.0], axle: 2.97, redline: 7200.0, tyre: 1.98 } },
    Spec { name: "Subaru BRZ", about: "Coupé propulsion, boxer atmosphérique", power: 172_000.0, front: 0.0, grip: 1.0, boost: 0.0, lightness: 1.0, ride: 1.8, diff: Diff::Torsen, gearbox: Gearbox { ratios: &[3.626, 2.189, 1.541, 1.213, 1.0, 0.767], axle: 4.1, redline: 7500.0, tyre: 1.98 } },
    Spec { name: "Nissan Skyline GT-R R32", about: "BNR32, six cylindres biturbo RB26", power: 206_000.0, front: 0.30, grip: 1.03, boost: 0.9, lightness: 1.0, ride: 1.8, diff: Diff::Clutch, gearbox: Gearbox { ratios: &[3.214, 1.925, 1.302, 1.0, 0.752], axle: 4.111, redline: 7500.0, tyre: 1.98 } },
    Spec { name: "Nissan Skyline GT-R R34", about: "BNR34, RB26DETT biturbo", power: 243_000.0, front: 0.35, grip: 1.06, boost: 1.0, lightness: 1.0, ride: 1.95, diff: Diff::Clutch, gearbox: Gearbox { ratios: &[3.827, 2.36, 1.685, 1.312, 1.0, 0.793], axle: 3.545, redline: 8000.0, tyre: 2.05 } },
    Spec { name: "Toyota Sprinter Trueno AE86", about: "Coupé panda, 4A-GE atmosphérique", power: 96_000.0, front: 0.0, grip: 0.92, boost: 0.0, lightness: 1.0, ride: 1.7, diff: Diff::Clutch, gearbox: Gearbox { ratios: &[3.587, 2.022, 1.384, 1.0, 0.861], axle: 4.3, redline: 7600.0, tyre: 1.81 } },
    Spec { name: "Subaru Impreza STi Type R", about: "Coupé GC8 deux portes, boxer turbo", power: 206_000.0, front: 0.38, grip: 1.02, boost: 1.2, lightness: 1.0, ride: 1.85, diff: Diff::Clutch, gearbox: Gearbox { ratios: &[3.083, 2.062, 1.545, 1.151, 0.825], axle: 4.444, redline: 8000.0, tyre: 1.92 } },
    Spec { name: "Mazda RX-7 FC3S", about: "Savanna RX-7, rotatif 13B turbo", power: 151_000.0, front: 0.0, grip: 0.98, boost: 0.75, lightness: 1.0, ride: 1.7, diff: Diff::Viscous, gearbox: Gearbox { ratios: &[3.483, 2.015, 1.391, 1.0, 0.719], axle: 4.1, redline: 7000.0, tyre: 1.98 } },
    Spec { name: "Mazda RX-7 FD3S", about: "Rotatif 13B-REW biturbo séquentiel", power: 188_000.0, front: 0.0, grip: 1.04, boost: 0.8, lightness: 0.99, ride: 1.9, diff: Diff::Torsen, gearbox: Gearbox { ratios: &[3.483, 2.015, 1.391, 1.0, 0.719], axle: 4.1, redline: 8000.0, tyre: 1.99 } },
    Spec { name: "Honda NSX", about: "Moteur central, V6 VTEC atmosphérique", power: 201_000.0, front: 0.0, grip: 1.06, boost: 0.0, lightness: 0.91, ride: 1.95, diff: Diff::Clutch, gearbox: Gearbox { ratios: &[3.071, 1.952, 1.4, 1.033, 0.771], axle: 4.062, redline: 8000.0, tyre: 1.98 } },
    Spec { name: "Nissan 180SX", about: "RPS13, SR20DET turbo", power: 151_000.0, front: 0.0, grip: 0.97, boost: 0.8, lightness: 1.02, ride: 1.7, diff: Diff::Viscous, gearbox: Gearbox { ratios: &[3.321, 1.902, 1.308, 1.0, 0.759], axle: 4.083, redline: 7500.0, tyre: 1.97 } },
    Spec { name: "Nissan Sil80", about: "180SX à face avant de Silvia S13", power: 151_000.0, front: 0.0, grip: 0.97, boost: 0.8, lightness: 1.04, ride: 1.8, diff: Diff::Clutch, gearbox: Gearbox { ratios: &[3.321, 1.902, 1.308, 1.0, 0.759], axle: 4.083, redline: 7500.0, tyre: 1.97 } },
    Spec { name: "Citroën BX GTi 16 S", about: "Traction, 1.9 seize soupapes", power: 118_000.0, front: 1.0, grip: 0.93, boost: 0.0, lightness: 1.17, ride: 1.35, diff: Diff::Open, gearbox: Gearbox { ratios: &[2.923, 1.85, 1.28, 0.968, 0.756], axle: 4.428, redline: 7200.0, tyre: 1.85 } },
    Spec { name: "Peugeot 205 GTI 1.9", about: "Petite traction, 1.9 injection", power: 96_000.0, front: 1.0, grip: 0.94, boost: 0.0, lightness: 1.38, ride: 1.6, diff: Diff::Open, gearbox: Gearbox { ratios: &[2.923, 1.85, 1.36, 1.069, 0.865], axle: 3.688, redline: 6500.0, tyre: 1.84 } },
    Spec { name: "Renault Super 5 GT Turbo", about: "Traction légère, 1.4 turbo", power: 88_000.0, front: 1.0, grip: 0.92, boost: 0.7, lightness: 1.47, ride: 1.6, diff: Diff::Open, gearbox: Gearbox { ratios: &[3.091, 1.842, 1.32, 0.967, 0.758], axle: 3.733, redline: 6500.0, tyre: 1.71 } },
    Spec { name: "BMW Alpina B6 3.5", about: "E30 préparée, six cylindres 3.5", power: 192_000.0, front: 0.0, grip: 0.98, boost: 0.0, lightness: 1.04, ride: 1.65, diff: Diff::Clutch, gearbox: Gearbox { ratios: &[3.72, 2.4, 1.77, 1.26, 1.0], axle: 2.93, redline: 6600.0, tyre: 1.91 } },
    Spec { name: "Volvo 240 Turbo", about: "Berline suédoise, 2.1 turbo", power: 114_000.0, front: 0.0, grip: 0.89, boost: 0.7, lightness: 0.93, ride: 1.4, diff: Diff::Open, gearbox: Gearbox { ratios: &[4.03, 2.16, 1.37, 1.0, 0.79], axle: 3.73, redline: 6300.0, tyre: 1.93 } },
    Spec { name: "Volvo 240 Turbo break", about: "Le grand break, 2.1 turbo", power: 114_000.0, front: 0.0, grip: 0.88, boost: 0.7, lightness: 0.89, ride: 1.35, diff: Diff::Open, gearbox: Gearbox { ratios: &[4.03, 2.16, 1.37, 1.0, 0.79], axle: 3.73, redline: 6300.0, tyre: 1.93 } },
    Spec { name: "Mercedes 190 E Evo II", about: "2.5-16 Evolution II, 502 exemplaires", power: 173_000.0, front: 0.0, grip: 1.04, boost: 0.0, lightness: 0.93, ride: 1.8, diff: Diff::Clutch, gearbox: Gearbox { ratios: &[4.08, 2.52, 1.77, 1.26, 1.0], axle: 3.27, redline: 7700.0, tyre: 1.97 } },
    Spec { name: "Ferrari F40", about: "V8 biturbo, moteur central", power: 352_000.0, front: 0.0, grip: 1.12, boost: 1.1, lightness: 1.01, ride: 2.2, diff: Diff::Clutch, gearbox: Gearbox { ratios: &[2.769, 1.722, 1.227, 0.962, 0.767], axle: 3.9, redline: 7750.0, tyre: 2.09 } },
    Spec { name: "Ferrari 250 GTO", about: "V12 3.0, légende de 1962", power: 221_000.0, front: 0.0, grip: 0.90, boost: 0.0, lightness: 1.25, ride: 1.5, diff: Diff::Clutch, gearbox: Gearbox { ratios: &[3.15, 1.95, 1.4, 1.0, 0.91], axle: 3.78, redline: 7500.0, tyre: 2.2 } },
];

pub const REDLINE: f32 = 7200.0;

/// Nombre de rapports de la plus grande boîte ; voir `Gearbox::count` pour celle d'une voiture.
pub const GEARS: u8 = 6;
/// Point mort et marche arrière en boîte manuelle, à la suite des rapports.
pub const NEUTRAL: u8 = GEARS + 1;
pub const REVERSE: u8 = GEARS + 2;
/// Vitesse maximale en marche arrière, en m/s.
const TOP_REVERSE: f32 = 12.0;

/// Durée d'un passage de rapport, embrayage ouvert et gaz relâchés, en secondes.
const SHIFT_TIME: f32 = 0.45;
/// Glissement qui donne la tenue maximale d'un pneu en conduite réaliste, en radians (7 degrés).
const PEAK: f32 = 0.125;

/// Braquage maximal en contre-braquant, en radians (52 degrés, comme une voiture de drift).
const LOCK: f32 = 0.9;

/// Force aux deux roues avant (N) vers couple sur l'arbre avant (kg·m), avec un pont de 4,11 comme une GT-R.
const FRONT_SHAFT: f32 = WHEEL_RADIUS / 4.11 / 9.806_65;

/// Charge d'une roue à l'arrêt et enfoncement correspondant : la garde au sol ne dépend pas des ressorts.
const CORNER: f32 = 312.5;
const SAG: f32 = CORNER * GRAVITY / 39_000.0;

/// Report de la force des pneus du moyeu vers le sol, en fraction de la hauteur de caisse.
const LEVER: f32 = 0.5;
/// Le même report pour les forces en long, qui font plonger au freinage et cabrer à l'accélération.
const LEVER_LONG: f32 = 0.6;
/// Durée pendant laquelle un coup de frein en glisse laisse la voiture basculer, en secondes.
const SWING_TIME: f32 = 0.9;
/// Freinage minimal d'un pneu pendant ce balancement : le reste lui sert à tourner.
const SWING_BRAKE: f32 = 0.15;
/// Distance du milieu de la roue à l'axe autour duquel elle braque, vers l'extérieur, en mètres.
const PIVOT: f32 = 0.045;
/// Part du pneu que l'antipatinage laisse au moteur en plein virage, et pendant un drift au frein à main.
const TCS_ROOM: (f32, f32) = (0.4, 0.6);

/// Longueur de la semelle d'un pneu, en mètres : la distance qu'il lui faut pour prendre son appui.
const TREAD: f32 = 0.25;
/// Glissement en long qui donne la traction maximale.
const LONG_PEAK: f32 = 0.10;
/// Inertie d'une roue avec sa part de transmission, en kg·m².
const SPIN_INERTIA: f32 = 1.3;

/// Angle de pneu en moins à partir de 144 km/h, en part de la tenue maximale.
const CALM: f32 = 0.3;

/// Roue posée au sol pendant un pas de calcul.
#[derive(Clone, Copy)]
struct Touch {
    normal: Vec3,
    long_dir: Vec3,
    lat_dir: Vec3,
    v_long: f32,
    v_lat: f32,
    load: f32,
    /// Adhérence totale, et part latérale demandée de -1 à 1.
    grip: f32,
    hold: f32,
    /// Ce que le virage laisse au pneu, de 0 à 1.
    spare: f32,
    drag: f32,
}

/// Valeur de `scrub` à partir de laquelle un pneu laisse de la gomme : bien au-delà d'un virage propre.
pub const SKID: f32 = 1.9;

/// Angle de dérive d'une roue rapporté à celui de sa tenue maximale : au-delà de 1, elle glisse.
pub fn scrub(wheel: usize, v: Vec3, fwd: Vec3, up: Vec3) -> f32 {
    (v.dot(up.cross(fwd)).abs() / (v.dot(fwd).abs() + 1.0)).atan() / if wheel < 2 { PEAK * 0.8 } else { PEAK }
}

/// Part de l'aide qui reste pendant une glissade lancée au frein à main.
const DRIFT_HELP: f32 = 0.5;

/// Tenue latérale d'un pneu réaliste, de -1 à 1 : progressive jusqu'à `peak`, puis légèrement décroissante.
fn cornering(slip: f32, peak: f32) -> f32 {
    let s = slip.abs() / peak;
    let hold = if s < 1.0 { 2.0 * s / (1.0 + s * s) } else { 0.86 + 0.14 * (-0.7 * (s - 1.0)).exp() };
    hold * slip.signum()
}

/// Rapport engagé (0 = première) et régime moteur pour une vitesse en m/s, en boîte automatique.
pub fn gear_rpm(model: u8, speed: f32) -> (usize, f32) {
    let b = gearbox(model);
    let last = b.ratios.len() - 1;
    let gear = (0..last).find(|g| speed.abs() < b.top(*g) * 0.97).unwrap_or(last);
    (gear, (speed.abs() / b.top(gear) * REDLINE).clamp(950.0, REDLINE))
}

/// Comme `gear_rpm`, selon la boîte : `gear` vaut 0 en automatique, sinon le rapport choisi, NEUTRAL ou REVERSE.
pub fn drivetrain(model: u8, speed: f32, gear: u8) -> (usize, f32) {
    if gear == 0 {
        return gear_rpm(model, speed);
    }
    if gear == NEUTRAL {
        return (0, 950.0);
    }
    if gear == REVERSE {
        return (0, (speed.abs() / TOP_REVERSE * REDLINE).clamp(950.0, REDLINE));
    }
    let b = gearbox(model);
    let index = (gear.min(b.count()) - 1) as usize;
    (index, (speed.abs() / b.top(index) * REDLINE).clamp(950.0, REDLINE))
}

/// Rapport manuel après une demande de changement, dans l'ordre R, N, 1 à 5 ou 6 selon la voiture.
/// Refuse de rétrograder en surrégime, et d'inverser le sens de marche en roulant.
pub fn shift(model: u8, gear: u8, step: i32, speed: f32) -> u8 {
    const STILL: f32 = 2.0;
    match (gear, step) {
        (_, 0) => return gear,
        (REVERSE, s) => return if s > 0 { NEUTRAL } else { REVERSE },
        (NEUTRAL, s) if s < 0 => return if speed < STILL { REVERSE } else { NEUTRAL },
        // Du point mort, en roulant : le rapport qui convient à la vitesse.
        (NEUTRAL, _) => return if speed < -STILL { NEUTRAL } else { gear_rpm(model, speed).0 as u8 + 1 },
        (1, s) if s < 0 => return NEUTRAL,
        _ => {}
    }
    let wanted = (gear as i32 + step).clamp(1, gearbox(model).count() as i32) as u8;
    let overrev = wanted < gear && speed.abs() > gearbox(model).top(wanted as usize - 1);
    if overrev { gear } else { wanted }
}

struct Beam {
    a: usize,
    b: usize,
    rest: f32,
    original: f32,
    yield_force: f32,
}

/// Voiture d'un autre joueur : elle suit ce qu'il envoie, et cède un peu quand on la heurte.
#[derive(Clone, Copy, Default)]
struct Ghost {
    /// Vitesse et décalage dus aux chocs subis ici, le temps que l'autre joueur les confirme.
    give: Vec3,
    offset: Vec3,
    /// Élan reçu pendant le tick, et points de contact pondérés par leur force.
    impulse: Vec3,
    at: Vec3,
    weight: f32,
}

/// Choc donné à la voiture d'un autre joueur pendant un tick.
#[derive(Clone, Copy, Debug)]
pub struct Blow {
    pub slot: usize,
    /// Élan transmis, en N·s, et point touché par rapport au centre de la voiture.
    pub impulse: Vec3,
    pub at: Vec3,
}

pub struct Car {
    ghost: Option<Ghost>,
    /// Repère local de la voiture, en mètres entiers : loin du centre du monde, les positions absolues
    /// n'ont plus assez de décimales pour la simulation. `pos` et `wheels` en partent.
    base: Vec3,
    pos: [Vec3; NODES],
    vel: [Vec3; NODES],
    force: [Vec3; NODES],
    /// Poussée des objets renversés, constante pendant un tick.
    push: [Vec3; NODES],
    mass: [f32; NODES],
    beams: Vec<Beam>,
    wheels: [Vec3; 4],
    pub steer: f32,
    pub keys: u8,
    /// 0 : boîte automatique ; 1 à 6, NEUTRAL ou REVERSE : rapport choisi par le joueur.
    pub gear: u8,
    /// Rapport réellement engagé, 0 pour la première ; en manuel, aussi NEUTRAL - 1 et REVERSE - 1.
    pub engaged: u8,
    /// Rapport en cours d'engagement, et temps restant ; gaz coupés d'ici là.
    next: u8,
    shifting: f32,
    /// Boîte manuelle complète : le joueur débraye lui-même, rien ne coupe les gaz à sa place.
    pub full: bool,
    /// Pédale d'embrayage enfoncée : le moteur n'entraîne plus les roues.
    pub clutch: bool,
    /// Carrosserie détaillée de la conduite « Simulation » ; `pos` et `vel` s'en déduisent alors.
    pub soft: Option<Box<Soft>>,
    /// Conduite réaliste plutôt que classique ; vrai aussi en simulation.
    pub realistic: bool,
    /// Aide au redressement en conduite réaliste, de 0 à 1.
    pub assist: f32,
    /// Adhérence voulue par le joueur, 1 pour la normale.
    pub grip: f32,
    /// Glissade lancée au frein à main : l'aide reste en retrait jusqu'à ce que la voiture soit droite.
    drifting: bool,
    /// Temps restant pour faire basculer la voiture après un coup de frein en glisse.
    swing: f32,
    pub look: Look,
    pub lights: bool,
    /// Pression du turbo, de 0 à 1.
    pub boost: f32,
    /// Couple envoyé aux roues avant, en kg·m sur l'arbre avant.
    pub front_torque: f32,
    /// Pression de freinage : au-delà de 1, les roues se bloquent sans ABS.
    brake: f32,
    /// Enfoncement des suspensions, en mètres.
    travel: [f32; 4],
    /// Charge de chaque roue, en newtons.
    loads: [f32; 4],
    /// Part du couple envoyée à l'avant en ce moment.
    split: f32,
    /// Roues à la limite d'adhérence : bits 0 à 3 au freinage, 4 à 7 à l'accélération.
    pub limits: u8,
}

const GHOST_MASS: f32 = 1250.0;
/// Temps que met une voiture heurtée à rejoindre la place annoncée par son joueur, en secondes.
const GHOST_EASE: f32 = 0.25;

/// Choix du garage : indices dans SPECS, PAINTS et WHEELS de l'affichage.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Look {
    pub model: u8,
    pub paint: u8,
    pub wheels: u8,
}

/// Les 8 nœuds d'une cellule de collision, indexés par bits : 1 = gauche, 2 = haut, 4 = avant.
/// Cellules 0 à 4 : tranches de caisse ; 5 : habitacle.
fn cell_nodes(c: usize) -> [usize; 8] {
    std::array::from_fn(|i| {
        let (x, y, z) = (i & 1, i >> 1 & 1, i >> 2);
        match (c, y) {
            (5, 1) => roof(x, z),
            (5, _) => node(x * 2, 1, 1 + z * 3),
            _ => node(x * 2, y, c + z),
        }
    })
}

/// Position des nœuds d'une voiture neuve, dans son propre repère.
pub fn rest_nodes() -> [Vec3; NODES] {
    let mut local = [Vec3::ZERO; NODES];
    for (z, &pz) in PLANES.iter().enumerate() {
        for y in 0..2 {
            for x in 0..3 {
                local[node(x, y, z)] = vec3(x as f32 * 0.85 - 0.85, y as f32 * 0.5, pz);
            }
        }
    }
    for x in 0..2 {
        for (front, z) in [-0.9, 0.35].into_iter().enumerate() {
            local[roof(x, front)] = vec3(x as f32 * 1.3 - 0.65, 1.0, z);
        }
    }
    local
}

impl Car {
    fn new(origin: Vec3, yaw: f32, look: Look) -> Self {
        let local = rest_nodes();
        let mass = std::array::from_fn(|i| match local[i].y {
            0.0 => 45.0,
            0.5 => 22.0,
            _ => 10.0,
        });
        let mut beams = Vec::new();
        for a in 0..NODES {
            for b in a + 1..NODES {
                let len = local[a].distance(local[b]);
                if len < 1.45 {
                    // Zones de déformation avant/arrière molles, habitacle rigide.
                    let crumple = ((local[a].z + local[b].z) * 0.5).abs() > 1.0;
                    let yield_force = YIELD * if crumple { 0.6 } else { 1.5 };
                    beams.push(Beam { a, b, rest: len, original: len, yield_force });
                }
            }
        }
        let rot = Quat::from_rotation_y(yaw);
        let base = home(origin);
        let origin = origin - base;
        Car {
            ghost: None,
            base,
            pos: local.map(|p| origin + rot * p),
            vel: [Vec3::ZERO; NODES],
            force: [Vec3::ZERO; NODES],
            push: [Vec3::ZERO; NODES],
            mass,
            beams,
            wheels: [origin; 4],
            steer: 0.0,
            keys: 0,
            gear: 0,
            engaged: 0,
            next: 0,
            shifting: 0.0,
            full: false,
            clutch: false,
            soft: None,
            realistic: false,
            assist: 1.0,
            grip: 1.0,
            drifting: false,
            swing: 0.0,
            look,
            lights: false,
            boost: 0.0,
            front_torque: 0.0,
            brake: 0.0,
            travel: [SAG; 4],
            loads: [0.0; 4],
            split: SPECS[look.model as usize].front,
            limits: 0,
        }
    }

    pub fn points(&self) -> [Vec3; POINTS] {
        std::array::from_fn(|i| self.base + if i < NODES { self.pos[i] } else { self.wheels[i - NODES] })
    }

    /// Centre de la voiture dans le monde.
    pub fn center(&self) -> Vec3 {
        self.base + center(&self.pos)
    }

    /// Change de repère local quand la voiture s'éloigne du sien.
    fn rebase(&mut self) {
        if self.pos[0].x.abs().max(self.pos[0].z.abs()) > 700.0 {
            let base = home(self.base + self.pos[0]);
            let shift = self.base - base;
            self.base = base;
            self.pos.iter_mut().chain(&mut self.wheels).for_each(|p| *p += shift);
            if let Some(soft) = &mut self.soft {
                soft.shift(shift);
            }
        }
    }

    /// Obstacles proches, dans le repère local.
    fn around(&self, track: &Track) -> Vec<Obb> {
        let mut near = track.near(self.center());
        near.iter_mut().for_each(|b| b.center -= self.base);
        near
    }

    fn velocity(&self) -> Vec3 {
        let total: f32 = self.mass.iter().sum();
        self.vel.iter().zip(&self.mass).map(|(v, m)| *v * *m).sum::<Vec3>() / total
    }

    /// Double rigide de la voiture pour Rapier, en repère monde.
    pub fn body(&self) -> Body {
        let total: f32 = self.mass.iter().sum();
        let center = self.pos.iter().zip(&self.mass).map(|(p, m)| *p * *m).sum::<Vec3>() / total;
        let velocity = self.velocity();
        // Rotation d'ensemble : moment cinétique rapporté au tenseur d'inertie
        let (mut moment, mut inertia) = (Vec3::ZERO, Mat3::ZERO);
        for i in 0..NODES {
            let (r, m) = (self.pos[i] - center, self.mass[i]);
            moment += r.cross(self.vel[i] - velocity) * m;
            inertia += (Mat3::IDENTITY * r.length_squared() - Mat3::from_cols(r * r.x, r * r.y, r * r.z)) * m;
        }
        let cells = std::array::from_fn(|c| {
            let cell = self.cell(c);
            Obb { center: cell.center + self.base, ..cell }
        });
        let [x, y, z] = cells[2].axes;
        let wheels = self.wheels.map(|w| w + self.base);
        Body { center: center + self.base, axes: Mat3::from_cols(x, y, z), velocity, spin: inertia.inverse() * moment, cells, wheels }
    }

    /// Reçoit une impulsion (en N·s) près d'un point du monde ; elle agit pendant le prochain tick.
    pub fn shove(&mut self, impulse: Vec3, at: Vec3) {
        // Répartie sur les nœuds voisins : un gros choc plie la tôle à cet endroit
        let at = at - self.base;
        let share: [f32; NODES] = std::array::from_fn(|i| self.mass[i] / (self.pos[i].distance_squared(at) + 0.15).powi(2));
        let total: f32 = share.iter().sum();
        self.push.iter_mut().zip(share).for_each(|(p, s)| *p += impulse * (s / total / TICK));
    }

    /// Voiture d'un autre joueur, calculée chez lui.
    pub fn is_ghost(&self) -> bool {
        self.ghost.is_some()
    }

    /// Avance d'un pas une voiture calculée ailleurs : elle file tout droit, et un choc la pousse d'un bloc.
    fn drift(&mut self) {
        let Some(g) = &mut self.ghost else { return };
        let total: Vec3 = self.force.iter().copied().sum();
        for (f, p) in self.force.iter_mut().zip(&self.pos) {
            let weight = f.length();
            g.at += *p * weight;
            g.weight += weight;
            *f = Vec3::ZERO;
        }
        g.impulse += total * DT;
        let kick = total * vec3(1.0, 0.2, 1.0) * (DT / GHOST_MASS);
        g.give += kick;
        g.offset += g.give * DT;
        for (p, v) in self.pos.iter_mut().zip(&mut self.vel) {
            *v += kick;
            *p += *v * DT;
        }
    }

    fn cell(&self, c: usize) -> Obb {
        let p = cell_nodes(c).map(|n| self.pos[n]);
        // Moyenne des 4 arêtes parallèles à un axe
        let edge = |bit: usize| -> Vec3 {
            (0..8).map(|i| if i & bit != 0 { p[i] } else { -p[i] }).sum::<Vec3>() * 0.25
        };
        let (ex, ey, ez) = (edge(1), edge(2), edge(4));
        let z = ez.normalize_or_zero();
        let x = (ex - z * ex.dot(z)).normalize_or_zero();
        Obb {
            center: p.iter().copied().sum::<Vec3>() / 8.0,
            axes: [x, z.cross(x), z],
            half: [ex.length() * 0.5, ey.length() * 0.5, ez.length() * 0.5],
            wall: false,
        }
    }

    fn beam_forces(&mut self) {
        for b in &mut self.beams {
            let d = self.pos[b.b] - self.pos[b.a];
            let len = d.length().max(1e-4);
            let dir = d / len;
            let mut f = STIFFNESS * (len - b.rest);
            if f.abs() > b.yield_force {
                // Plasticité : la longueur au repos suit, la tôle reste pliée.
                let rest = len - b.yield_force * f.signum() / STIFFNESS;
                b.rest = rest.clamp(b.original * 0.35, b.original * 1.4);
                f = STIFFNESS * (len - b.rest);
            }
            f += DAMPING * (self.vel[b.b] - self.vel[b.a]).dot(dir);
            self.force[b.a] += dir * f;
            self.force[b.b] -= dir * f;
        }
    }

    /// Vrai pendant un passage de rapport.
    pub fn is_shifting(&self) -> bool {
        self.shifting > 0.0
    }

    /// Choisit le rapport ; l'embrayage coupe les gaz le temps du passage.
    fn gearbox(&mut self, speed: f32) {
        if self.gear > 0 {
            // Un second appui pendant le passage change sa destination, sans le rallonger.
            let last = gearbox(self.look.model).count();
            self.next = if self.gear < NEUTRAL { self.gear.min(last) } else { self.gear.min(REVERSE) } - 1;
            if self.full {
                (self.engaged, self.shifting) = (self.next, 0.0);
                return;
            }
            if self.shifting <= 0.0 && self.next != self.engaged {
                self.shifting = SHIFT_TIME;
            }
        } else if self.engaged >= GEARS {
            self.engaged = 0; // retour en automatique depuis le point mort ou la marche arrière
        }
        if self.shifting > 0.0 {
            self.shifting -= DT;
            if self.shifting <= 0.0 {
                self.engaged = self.next;
            }
            return;
        }
        if self.gear > 0 {
            return;
        }
        // Marge en descendant : la vitesse perdue pendant un passage ne fait pas rétrograder aussitôt.
        let (up, down) = (gear_rpm(self.look.model, speed).0 as u8, gear_rpm(self.look.model, speed.abs() / 0.85).0 as u8);
        if up > self.engaged || down < self.engaged {
            self.next = if up > self.engaged { up } else { down };
            self.shifting = SHIFT_TIME;
        }
    }

    /// Braquage voulu en conduite réaliste. Avec l'aide, le volant suit de lui-même la route des roues avant :
    /// il contre-braque dans une glissade, et une touche demande au plus la tenue maximale du pneu.
    /// Sans elle, les roues ne tournent que si le joueur le demande.
    fn steering(&mut self, input: f32, speed: f32) -> f32 {
        let pace = speed.abs();
        let slow = input * 0.6 / (1.0 + pace * 0.05);
        if speed < 4.0 {
            self.drifting = false;
            return slow;
        }
        let f = forward(&self.pos);
        let left = Vec3::Y.cross(f).normalize_or_zero();
        // Route suivie par un essieu, par rapport au cap
        let course = |plane: usize| {
            let v = self.vel[node(0, 0, plane)] + self.vel[node(2, 0, plane)];
            v.dot(left).atan2(v.dot(f))
        };
        let (front, rear) = (course(4), course(1));
        let pulled = self.keys & HANDBRAKE != 0;
        // Freiner en pleine glissade la prolonge : le poids passe à l'avant, et la voiture peut basculer
        // d'un côté à l'autre. L'aide reste en retrait le temps de ce balancement.
        let swing = self.keys & BRAKE != 0 && rear.abs() > 0.15 && input * front > 0.0;
        self.swing = if swing { SWING_TIME } else { (self.swing - DT).max(0.0) };
        self.drifting = pulled || (self.drifting && rear.abs() > 0.07) || self.swing > 0.0;
        let help = self.assist * if pulled { 0.0 } else if self.drifting { DRIFT_HELP } else { 1.0 };
        let wanted = if input * front > 0.0 {
            // Contre-braquer à la main donne tout l'angle que la glissade réclame.
            front + input * PEAK
        } else if input != 0.0 {
            // Arrière qui décroche, au-delà de 10 degrés à pleine aide, bien plus tard à aide réduite :
            // le volant en demande moins, puis contre-braque.
            let slide = ((-rear * input - 0.17 - 0.5 * (1.0 - help)) / 0.17).clamp(0.0, 1.0);
            // À haute vitesse, la touche demande moins d'angle : presque autant de tenue, et l'arrière reste en place.
            let calm = 1.0 - CALM * ((speed - 20.0) / 20.0).clamp(0.0, 1.0);
            let helped = front + input * PEAK * (calm - 1.5 * slide);
            slow + (helped - slow) * (help * 2.5).min(1.0)
        } else {
            front * help
        };
        let wanted = wanted.clamp(-LOCK, LOCK);
        slow + (wanted - slow) * ((speed - 4.0) / 6.0).min(1.0)
    }

    /// Force motrice de chaque roue (arrière droite et gauche, puis avant), et vrai pour celles qui patinent.
    fn drives(&mut self, spec: &Spec, engine: f32, touching: &[Option<Touch>; 4]) -> [(f32, bool); 4] {
        let free = self.keys & NO_TCS != 0;
        if !self.realistic || engine <= 0.0 {
            return std::array::from_fn(|i| {
                let force = engine * if i < 2 { 1.0 - spec.front } else { spec.front } * 0.5;
                let grip = touching[i].map_or(0.0, |t| t.grip);
                let most = if self.realistic { grip * 0.9 } else { f32::MAX };
                (force.clamp(-most, most), force.abs() > grip * 0.92)
            });
        }
        // Avec l'antipatinage, assez pour faire glisser l'arrière à l'accélérateur, sans patiner.
        let least = if self.drifting { TCS_ROOM.1 } else { TCS_ROOM.0 };
        let room = touching.map(|t| t.map_or(0.0, |t| t.grip * if free { 0.92 } else { t.spare.max(least) * 0.95 }));
        let (back, front) = ([room[0], room[1]], [room[2], room[3]]);
        if spec.front > 0.0 && spec.front < 1.0 {
            // Les GT-R sont presque des propulsions tant que l'arrière tient ; ailleurs, la répartition de base
            // est celle du constructeur. Dans les deux cas, ce que l'arrière ne passe plus va à l'avant.
            let (base, most) = if spec.name.contains("GT-R") { (0.08, 0.5) } else { (spec.front, 0.6) };
            let passed: f32 = spec.diff.split(engine * (1.0 - base), back).iter().map(|d| d.0).sum();
            let wanted = (1.0 - passed / engine).clamp(base, most);
            self.split += (wanted - self.split) * (DT * 15.0).min(1.0);
        }
        let [a, b] = spec.diff.split(engine * (1.0 - self.split), back);
        let [c, d] = spec.diff.split(engine * self.split, front);
        [a, b, c, d]
    }

    /// Commandes du conducteur : volant, boîte, turbo et freins. Rend la force du moteur aux roues, et vrai
    /// s'il freine. `turning` : vitesse des roues motrices, celle de la voiture quand elles ne patinent pas.
    fn pilot(&mut self, speed: f32, turning: f32) -> (f32, bool) {
        let spec = &SPECS[self.look.model as usize];
        let keys = self.keys;
        let key = |k: u8| keys & k != 0;

        let input = (key(LEFT) as i32 - key(RIGHT) as i32) as f32;
        let wanted = if self.realistic { self.steering(input, speed) } else { input * 0.6 / (1.0 + speed.abs() * 0.05) };
        self.gearbox(speed);
        let throttle = key(THROTTLE) && !self.is_shifting();
        // Rapport engagé, comme un choix manuel
        let gear = self.engaged + 1;
        let pace = if self.realistic { 4.5 } else { 2.5 };
        self.steer += (wanted - self.steer).clamp(-pace * DT, pace * DT);

        // La touche frein passe en marche arrière une fois la voiture arrêtée.
        if spec.boost > 0.0 {
            // Le turbo ne souffle qu'avec du régime, et met du temps à se lancer.
            let spool = ((drivetrain(self.look.model, speed, gear).1 - 1800.0) / 2200.0).clamp(0.0, 1.0);
            let wanted = if throttle { spool } else { 0.0 };
            // Le passage de rapport est trop court pour vider le circuit.
            let fall = if self.clutch || self.is_shifting() && key(THROTTLE) { 0.8 } else { 6.0 };
            self.boost += (wanted - self.boost).clamp(-fall * DT, 2.2 * DT);
        }
        // En boîte manuelle, le frein ne fait que freiner : la marche arrière se passe au levier.
        let reversing = self.gear == 0 && key(BRAKE) && !key(THROTTLE) && speed < 0.5;
        let engine = if gear == NEUTRAL || self.clutch {
            0.0
        } else if gear == REVERSE {
            if throttle && speed > -TOP_REVERSE { -5_000.0 } else { 0.0 }
        } else if throttle {
            // Courbe de puissance : pleine vers 6000 tr/min, creuse à bas régime
            let (index, rpm) = drivetrain(self.look.model, turning, gear);
            let top = spec.gearbox.top(index);
            let rev = rpm / 6000.0;
            let mut power = spec.power * (1.0 - 0.45 * (1.0 - rev).powi(2));
            if spec.boost > 0.0 {
                power *= 0.78 + 0.22 * self.boost;
            }
            power *= spec.lightness;
            let pace = turning.abs().max(1.0);
            if self.gear > 1 {
                // Rapport trop long : sous 3600 tr/min, la puissance chute avec le régime.
                power *= (pace / top * REDLINE / 3600.0).min(1.0);
            }
            if self.gear > 0 && index + 1 < spec.gearbox.ratios.len() && pace >= top {
                power = 0.0; // rupteur : il faut passer le rapport supérieur
            }
            (power / pace).min(9_000.0)
        } else if reversing && speed > -TOP_REVERSE {
            -5_000.0
        } else if self.realistic && speed > 3.0 && !self.is_shifting() {
            // Frein moteur : plus fort sur un rapport court et à haut régime
            -(400.0 + 1_500.0 * drivetrain(self.look.model, speed, gear).1 / REDLINE / (1.0 + self.engaged as f32 * 0.35))
        } else {
            0.0
        };
        let braking = key(BRAKE) && !reversing;
        self.brake = if braking { (self.brake + 2.2 * DT).min(1.3) } else { (self.brake - 8.0 * DT).max(0.0) };
        (engine, braking)
    }

    fn wheel_forces(&mut self, track: &Track, near: &[Obb]) {
        let spec = &SPECS[self.look.model as usize];
        let keys = self.keys;
        let key = |k: u8| keys & k != 0;
        let speed = self.velocity().dot(forward(&self.pos));
        let (engine, braking) = self.pilot(speed, speed);
        self.limits = 0;
        // Premier passage : contact au sol, charge et dérive de chaque roue
        let mut touching: [Option<Touch>; 4] = [None; 4];
        let travel = self.travel;
        for (i, (side, plane)) in WHEELS.into_iter().enumerate() {
            let hub = node(side, 0, plane);
            let rear = i < 2;
            let (fwd, up) = wheel_frame(&self.pos, i, self.steer);
            let origin = self.pos[hub] + up * SUSPENSION_TOP;

            let (x, z) = (origin.x + self.base.x, origin.z + self.base.z);
            let (h, n) = track.ground(x, z);
            let surface = track.surface(x, z);
            // Vibreur : bosses de 2 cm tous les 60 cm
            let bump = if surface == Surface::Kerb { 0.01 + 0.01 * ((x + z) * 10.5).sin() } else { 0.0 };
            let facing = up.dot(n);
            let mut hit = (facing > 0.1).then(|| ((origin.y - h - bump) * n.y / facing, n));
            for b in near {
                if let Some(h) = b.ray(origin, -up) {
                    if hit.is_none_or(|g| h.0 < g.0) {
                        hit = Some(h);
                    }
                }
            }
            let reach = SUSPENSION_REST + WHEEL_RADIUS;
            let (dist, normal) = hit.filter(|h| h.0 < reach).unwrap_or((reach, Vec3::Y));
            // Le pivot est fixé à la caisse, juste derrière le moyeu : la roue braque sur place, sans se promener
            let (still, turned) = (up.cross(wheel_frame(&self.pos, i, 0.0).0), up.cross(fwd));
            let inward = (still * (0.12 - PIVOT) + turned * PIVOT) * if side == 2 { -1.0 } else { 1.0 };
            self.wheels[i] = origin - up * (dist - WHEEL_RADIUS) + inward;
            let compression = reach - dist;
            self.travel[i] = compression.max(0.0);
            self.loads[i] = 0.0;
            if compression <= 0.0 {
                continue;
            }

            let v = self.vel[hub];
            let rise = v.dot(normal);
            let bump_stop = (compression - 0.25).max(0.0) * 200_000.0;
            let load = if self.realistic {
                // Ressort propre à la voiture, amortisseur plus ferme en détente qu'en compression.
                let stiffness = CORNER * (std::f32::consts::TAU * spec.ride).powi(2);
                let spring = (CORNER * GRAVITY + stiffness * (compression - SAG)).max(0.0) * (compression / 0.03).min(1.0);
                let damper = 2.0 * (stiffness * CORNER).sqrt() * if rise < 0.0 { 0.4 } else { 0.65 };
                // Barre antiroulis : la roue la plus enfoncée appuie davantage. Plus ferme à l'avant d'une
                // propulsion, pour garder les deux roues arrière au sol ; à l'arrière d'une traction.
                let bar = stiffness * if rear == (spec.front == 1.0) { 0.3 } else { 0.12 };
                spring + bar * (compression - travel[i ^ 1]) - damper * rise
            } else {
                compression * 39_000.0 - 3_500.0 * rise
            };
            let load = (load + bump_stop).max(0.0);
            self.loads[i] = load;
            let long_dir = (fwd - normal * fwd.dot(normal)).normalize_or_zero();
            let lat_dir = normal.cross(long_dir);
            let (v_long, v_lat) = (v.dot(long_dir), v.dot(lat_dir));

            let (friction, drag) = surface.tyre();
            let mut grip = friction * spec.grip * self.grip * load;
            if self.realistic {
                // Pneus de route, l'arrière un peu plus large ; chargé, un pneu tient un peu moins bien qu'à proportion.
                grip *= if rear { 0.95 } else { 0.87 } * (1.0 - 0.05 * (load / 3_100.0 - 1.0)).clamp(0.85, 1.05);
            }
            let hold = if self.realistic {
                cornering((v_lat / (v_long.abs() + 1.0)).atan(), if rear { PEAK * 0.8 } else { PEAK })
            } else {
                (v_lat / (v_long.abs() + 1.0) / 0.12).clamp(-1.0, 1.0)
            };
            // Ce que le virage laisse au pneu : les aides n'en prennent pas plus.
            let spare = (1.0 - hold * hold).max(0.0).sqrt();
            touching[i] = Some(Touch { normal, long_dir, lat_dir, v_long, v_lat, load, grip, hold, spare, drag });
        }

        // Deuxième passage : le couple moteur, à travers les différentiels
        let drives = self.drives(spec, engine, &touching);

        // Dernier passage : forces des pneus
        let mut pulled = 0.0; // force motrice des roues avant
        for (i, (side, plane)) in WHEELS.into_iter().enumerate() {
            let Some(Touch { normal, long_dir, lat_dir, v_long, v_lat, load, grip, hold, spare, drag }) = touching[i] else { continue };
            let (hub, strut, rear) = (node(side, 0, plane), node(side, 1, plane), i < 2);
            // Sans ABS, garder le frein enfoncé bloque les roues, l'avant d'abord ; il faut doser par impulsions.
            let free = key(NO_ABS);
            let locked = braking && free && self.brake > if rear { 1.2 } else { 1.0 } && v_long.abs() > 1.0;
            if braking && v_long.abs() > 3.0 && (locked || !free) {
                self.limits |= 1 << i;
            }
            let tyre = if locked || (rear && key(HANDBRAKE)) {
                // Roue bloquée : elle glisse dans toutes les directions.
                let slide = long_dir * v_long + lat_dir * v_lat;
                -slide / slide.length().max(0.3) * grip * 0.7
            } else {
                let ((mut drive, spinning), mut side) = (drives[i], grip);
                if spinning {
                    self.limits |= 16 << i;
                    if key(NO_TCS) {
                        // Patinage : moins de traction, et bien moins de tenue latérale.
                        drive = drive.signum() * grip * 0.8;
                        side = grip * 0.5;
                    }
                }
                if !rear {
                    pulled += drive.max(0.0);
                }
                let mut long = drive - v_long.clamp(-1.0, 1.0) * (80.0 + drag * load);
                if braking {
                    // Juste avant le blocage, un freinage bien dosé bat légèrement l'ABS.
                    // L'ABS relâche la pression en virage, pour que la voiture tourne encore.
                    let force = if free { self.brake.min(1.0) * 0.97 } else { (0.95 * spare).clamp(if self.swing > 0.0 { SWING_BRAKE } else { 0.35 }, 0.9) };
                    long -= (v_long / 0.3).clamp(-1.0, 1.0) * grip * force;
                }
                (long_dir * long - lat_dir * hold * side).clamp_length_max(grip)
            };
            // Le pneu pousse au ras du sol, sous le moyeu : c'est ce qui fait pencher et plonger la caisse.
            let low = if self.realistic { tyre * LEVER + long_dir * tyre.dot(long_dir) * (LEVER_LONG - LEVER) } else { Vec3::ZERO };
            self.force[hub] += tyre + low + normal * load * 0.5;
            self.force[strut] += normal * load * 0.5 - low;
        }
        // Lissage d'un dixième de seconde, comme l'aiguille d'un manomètre
        self.front_torque += (pulled * FRONT_SHAFT - self.front_torque) * (DT * 10.0).min(1.0);
    }

    /// Suspension, pneus et freins de la conduite « Simulation ».
    fn soft_wheels(&mut self, track: &Track, near: &[Obb]) {
        let Some(mut soft) = self.soft.take() else { return };
        let spec = &SPECS[self.look.model as usize];
        let keys = self.keys;
        let key = |k: u8| keys & k != 0;
        let speed = self.velocity().dot(forward(&self.pos));
        let split = self.split;
        let share = |w: usize| if w < 2 { 1.0 - split } else { split } * 0.5;
        let turning: f32 = (0..4).map(|w| if soft.wheel_lost(w) { speed } else { soft.tyres[w].spin * WHEEL_RADIUS } * share(w)).sum();
        // Des roues qui patinent font monter le moteur en régime ; bloquées, elles ne le calent pas
        let (mut engine, braking) = self.pilot(speed, if speed.abs() < turning.abs() { turning } else { speed });
        engine *= if engine > 0.0 || speed < 1.0 { soft.health } else { 0.6 };
        self.limits = 0;

        let stiffness = CORNER * (std::f32::consts::TAU * spec.ride).powi(2);
        let travel: [(f32, f32); 4] = std::array::from_fn(|w| soft.travel(w));
        let mut touching: [Option<Touch>; 4] = [None; 4];
        let mut contact = [Vec3::ZERO; 4];
        for w in 0..4 {
            self.loads[w] = 0.0;
            let rear = w < 2;
            let Some(corner) = soft.corner(w, if rear { 0.0 } else { self.steer }) else {
                self.wheels[w] = soft.hubs[w];
                self.travel[w] = 0.0;
                continue;
            };
            // Ressort, amortisseur, barre antiroulis et butées, entre la roue et la caisse
            let (squeeze, rate) = travel[w];
            let across = if soft.wheel_lost(w ^ 1) { squeeze } else { travel[w ^ 1].0 };
            let bar = stiffness * if rear == (spec.front == 1.0) { 0.3 } else { 0.12 };
            let damper = 2.0 * (stiffness * CORNER).sqrt() * if rate > 0.0 { 0.4 } else { 0.65 };
            let stops = (squeeze - 0.10).max(0.0) * 220_000.0 + (squeeze + 0.12).min(0.0) * 120_000.0;
            let push = (soft.sprung(w) + stiffness * squeeze).max(0.0) + bar * (squeeze - across) + damper * rate + stops;
            soft.suspend(w, push.clamp(-20_000.0, 70_000.0));
            soft.bump(w, corner.forward, near);

            let hub = soft.hubs[w];
            self.wheels[w] = hub;
            self.travel[w] = (SAG + squeeze).max(0.0);
            const ABOVE: f32 = 0.3;
            let (up, origin) = (corner.up, hub + corner.up * ABOVE);
            let (x, z) = (hub.x + self.base.x, hub.z + self.base.z);
            let (h, n) = track.ground(x, z);
            let surface = track.surface(x, z);
            let bump = if surface == Surface::Kerb { 0.01 + 0.01 * ((x + z) * 10.5).sin() } else { 0.0 };
            // Le pneu est un disque : son point le plus bas est sous le moyeu, même quand la voiture penche
            let lean = soft.axles[w].dot(n).clamp(-1.0, 1.0);
            let radius = WHEEL_RADIUS * (1.0 - lean * lean).sqrt() + 0.10 * lean.abs();
            let mut best = (radius - (hub.y - h - bump) * n.y, n);
            for b in near {
                if let Some((dist, n)) = b.ray(origin, -up) {
                    let deep = ABOVE + WHEEL_RADIUS - dist;
                    if n.y > 0.3 && deep > best.0 {
                        best = (deep, n);
                    }
                }
            }
            let (deep, normal) = best;
            if deep <= 0.0 {
                continue;
            }
            // Pneu : souple, puis la jante touche
            let rise = corner.velocity.dot(normal);
            let load = (deep * 220_000.0 + (deep - 0.07).max(0.0) * 500_000.0 - rise * 1_600.0).clamp(0.0, 60_000.0);
            self.loads[w] = load;
            contact[w] = hub - normal * (radius - deep);
            let long_dir = (corner.forward - normal * corner.forward.dot(normal)).normalize_or_zero();
            let lat_dir = normal.cross(long_dir);
            let (v_long, v_lat) = (corner.velocity.dot(long_dir), corner.velocity.dot(lat_dir));
            let (friction, drag) = surface.tyre();
            let mut grip = friction * spec.grip * self.grip * load;
            // Un peu plus à l'arrière qu'en réaliste : ici, le frein moteur et le transfert de charge l'entament vraiment
            grip *= if rear { 1.01 } else { 0.88 } * (1.0 - 0.05 * (load / 3_100.0 - 1.0)).clamp(0.85, 1.05);
            // Une roue de travers ne pose plus toute sa gomme
            grip *= 1.0 - (lean.abs() - 0.12).clamp(0.0, 0.5);
            let hold = cornering(soft.tyres[w].bend.1 / TREAD, if rear { PEAK * 0.8 } else { PEAK });
            let spare = (1.0 - hold * hold).max(0.0).sqrt();
            touching[w] = Some(Touch { normal, long_dir, lat_dir, v_long, v_lat, load, grip, hold, spare, drag });
        }

        let drives = self.drives(spec, engine, &touching);
        let mut pulled = 0.0;
        for w in 0..4 {
            if soft.wheel_lost(w) {
                continue;
            }
            let rear = w < 2;
            let mut tyre = soft.tyres[w];
            let Some(Touch { normal, long_dir, lat_dir, v_long, v_lat, load, grip, spare, drag, .. }) = touching[w] else {
                // En l'air : le moteur la lance, les freins l'arrêtent
                let wanted = if braking || rear && key(HANDBRAKE) { 0.0 } else { tyre.spin + engine * share(w) * WHEEL_RADIUS / SPIN_INERTIA * DT };
                tyre.spin = wanted.clamp(-60.0, 260.0);
                tyre.bend = (0.0, 0.0);
                soft.tyres[w] = tyre;
                continue;
            };
            // Glissement en long, positif quand la roue tourne moins vite que la route
            let slip = (v_long - tyre.spin * WHEEL_RADIUS) / v_long.abs().max(2.0);
            let (mut drive, spinning) = drives[w];
            if spinning {
                self.limits |= 16 << w;
            }
            if key(NO_TCS) {
                if spinning && engine > 0.0 {
                    drive = drive.max(grip * 1.35).min(engine * 0.7); // le surplus fait patiner la roue
                }
            } else if drive > 0.0 {
                drive *= ((0.16 + slip) / 0.08).clamp(0.0, 1.0);
            }
            let mut brake = 0.0;
            if braking {
                brake = if key(NO_ABS) {
                    self.brake / if rear { 1.2 } else { 1.0 } * grip
                } else {
                    // L'ABS vise le glissement qui freine le mieux, moins en virage pour que la voiture tourne encore
                    let room = spare.clamp(if self.swing > 0.0 { SWING_BRAKE } else { 0.35 }, 1.0);
                    (grip * room * (1.0 + (LONG_PEAK * 0.9 * room - slip) * 12.0)).clamp(0.0, grip * 1.1 * self.brake.min(1.0))
                };
                if v_long.abs() > 3.0 && (!key(NO_ABS) || slip.abs() > 0.3) {
                    self.limits |= 1 << w;
                }
            }
            if rear && key(HANDBRAKE) {
                brake = grip * 1.5 + 1_500.0;
            }
            if !rear {
                pulled += drive.max(0.0);
            }

            // Gomme : elle se tord avec le glissement, et revient en roulant
            let rolling = tyre.spin * WHEEL_RADIUS;
            let relax = 1.0 + rolling.abs() * DT / TREAD;
            let lat_peak = if rear { PEAK * 0.8 } else { PEAK };
            let (mut a, mut b) = ((tyre.bend.0 + (v_long - rolling) * DT) / relax, (tyre.bend.1 + v_lat * DT) / relax);
            let strain = |a: f32, b: f32| (a / (TREAD * LONG_PEAK)).hypot(b / (TREAD * lat_peak));
            let most = strain(a, b);
            if most > 6.0 {
                (a, b) = (a * 6.0 / most, b * 6.0 / most);
            }
            let s = strain(a, b);
            let pull = cornering(s, 1.0) * grip / s.max(1e-6);
            // Presque à l'arrêt, la gomme amortit ses propres oscillations
            let calm = (1.0 - v_long.hypot(v_lat) / 3.0).max(0.0) * 1_800.0 * (load / 3_100.0).min(1.0);
            let long = -pull * a / (TREAD * LONG_PEAK) - calm * (v_long - rolling);
            let lat = -pull * b / (TREAD * lat_peak) - calm * v_lat;
            tyre.bend = (a, b);

            // Rotation : couple moteur, réaction du sol, puis freins, qui ne peuvent qu'arrêter la roue
            tyre.spin += (drive - long) * WHEEL_RADIUS / SPIN_INERTIA * DT;
            let bite = brake * WHEEL_RADIUS / SPIN_INERTIA * DT;
            tyre.spin -= tyre.spin.clamp(-bite, bite);
            soft.tyres[w] = tyre;

            let ground = (long_dir * long + lat_dir * lat).clamp_length_max(grip * 1.05);
            let resist = long_dir * v_long.clamp(-1.0, 1.0) * (80.0 + drag * load);
            soft.grip(w, ground - resist + normal * load, contact[w]);
        }
        self.front_torque += (pulled * FRONT_SHAFT - self.front_torque) * (DT * 10.0).min(1.0);
        self.soft = Some(soft);
    }

    /// Repère d'ensemble de la caisse, dans le repère local.
    fn frame(&self) -> Mat4 {
        let (at, turn) = soft::pose(&rest_nodes(), &self.pos);
        Mat4::from_rotation_translation(turn, at)
    }

    /// Classique (0), réaliste (1) ou simulation (2). Entrer dans la simulation ou en sortir répare la voiture.
    pub fn set_physics(&mut self, mode: u8) {
        self.realistic = mode > 0;
        let detailed = mode == 2 && soft::exists(self.look.model);
        if detailed == self.soft.is_some() || self.is_ghost() {
            return;
        }
        let (frame, velocity) = (self.frame(), self.velocity());
        let new = Car::new(Vec3::ZERO, 0.0, self.look);
        self.pos = rest_nodes().map(|p| frame.transform_point3(p));
        self.vel = [velocity; NODES];
        self.beams = new.beams;
        self.soft = detailed.then(|| Box::new(Soft::new(soft::template(self.look.model).expect("modèle"), frame, velocity)));
    }

    /// Lance une voiture détaillée à une vitesse donnée, roues comprises.
    #[cfg(any(test, debug_assertions))]
    pub fn throw(&mut self, v: Vec3) {
        self.vel = [v; NODES];
        if let Some(soft) = &mut self.soft {
            soft.vel.fill(v);
            soft.tyres.iter_mut().for_each(|t| t.spin = v.length() / WHEEL_RADIUS);
        }
    }

    /// Carrosserie détaillée, pour l'affichage et les autres joueurs.
    pub fn soft_state(&self) -> Option<SoftState> {
        let soft = self.soft.as_ref()?;
        // Le même repère que l'affichage, qui y ajoute les écarts
        let frame = crate::render::car_frame(&self.points(), &rest_nodes());
        Some(soft.state(frame, self.base))
    }

    fn soft_integrate(&mut self, track: &Track, near: &[Obb]) {
        let cells = std::array::from_fn(|c| self.cell(c));
        let Some(soft) = &mut self.soft else { return };
        for i in 0..NODES {
            let f = self.force[i] + self.push[i];
            if f != Vec3::ZERO {
                soft.press(i, f);
            }
            self.force[i] = Vec3::ZERO;
        }
        soft.integrate(track, near, &cells, self.base, DT);
        soft.cage(&mut self.pos, &mut self.vel);
    }

    fn integrate(&mut self, track: &Track, near: &[Obb]) {
        for i in 0..NODES {
            let drag = self.vel[i] * self.vel[i].length() * (0.42 / NODES as f32);
            let accel = (self.force[i] + self.push[i] - drag) / self.mass[i] - Vec3::Y * GRAVITY;
            self.vel[i] += accel * DT;
            self.pos[i] += self.vel[i] * DT;
            self.force[i] = Vec3::ZERO;
            let (h, n) = track.ground(self.pos[i].x + self.base.x, self.pos[i].z + self.base.z);
            if self.pos[i].y < h {
                self.contact(i, n, (h - self.pos[i].y) * n.y);
            }
            for b in near {
                if let Some((n, depth)) = b.penetration(self.pos[i]) {
                    self.contact(i, n, depth);
                }
            }
        }
    }

    /// Contact rigide : sort le nœud, annule la vitesse entrante, frotte.
    fn contact(&mut self, i: usize, n: Vec3, depth: f32) {
        self.pos[i] += n * depth;
        let vn = self.vel[i].dot(n);
        if vn < 0.0 {
            let tangent = self.vel[i] - n * vn;
            let slide = tangent.length().max(1e-6);
            self.vel[i] = tangent * (1.0 - (-vn * 0.4 / slide).min(1.0));
        }
    }
}

/// Origine du repère local qui convient à une voiture en `p` : le monde lui-même près du centre.
fn home(p: Vec3) -> Vec3 {
    vec3((p.x / 1024.0).round() * 1024.0, 0.0, (p.z / 1024.0).round() * 1024.0)
}

pub fn center(p: &[Vec3]) -> Vec3 {
    p[..NODES].iter().copied().sum::<Vec3>() / NODES as f32
}

pub fn forward(p: &[Vec3]) -> Vec3 {
    (p[node(0, 0, 4)] + p[node(2, 0, 4)] - p[node(0, 0, 1)] - p[node(2, 0, 1)]).normalize_or_zero()
}

/// (avant, haut) d'une roue, pris sur les nœuds voisins : un châssis tordu fausse la géométrie.
pub fn wheel_frame(p: &[Vec3], wheel: usize, steer: f32) -> (Vec3, Vec3) {
    let (side, plane) = WHEELS[wheel];
    let up = (p[node(side, 1, plane)] - p[node(side, 0, plane)]).normalize_or_zero();
    let rail = p[node(side, 0, plane + 1)] - p[node(side, 0, plane - 1)];
    let fwd = (rail - up * rail.dot(up)).normalize_or_zero();
    let angle = if wheel < 2 { 0.0 } else { steer };
    (fwd * angle.cos() + up.cross(fwd) * angle.sin(), up)
}

/// Nœuds de `a` dans les cellules de `b`, avec réaction égale et opposée.
fn collide(a: &mut Car, b: &mut Car) {
    let shift = a.base - b.base;
    for c in 0..6 {
        let cell = b.cell(c);
        let nodes = cell_nodes(c);
        if let Some(soft) = &mut a.soft {
            // La tôle détaillée touche l'autre voiture, pare-chocs et capot compris
            let speed = nodes.iter().map(|&k| b.vel[k]).sum::<Vec3>() / 8.0;
            let reach = cell.half.iter().map(|h| h * h).sum::<f32>();
            for i in 0..soft.shell() {
                if (soft.pos[i] + shift).distance_squared(cell.center) > reach {
                    continue;
                }
                let Some((n, depth)) = cell.penetration(soft.pos[i] + shift) else { continue };
                let rel = soft.vel[i] - speed;
                let (vn, m) = (rel.dot(n), soft.mass(i));
                // Un nœud léger rebondirait : sa part d'amortissement suit sa masse
                let push = depth * 400_000.0 * (m / 4.0).min(1.0) + (-vn).max(0.0) * (0.4 * m / DT).min(4_000.0);
                let tangent = rel - n * vn;
                let f = n * push - tangent / tangent.length().max(0.5) * push * 0.3;
                soft.force[i] += f;
                soft.wake(i);
                for k in nodes {
                    b.force[k] -= f / 8.0;
                }
            }
            continue;
        }
        for i in 0..NODES {
            let Some((n, depth)) = cell.penetration(a.pos[i] + shift) else { continue };
            let rel = a.vel[i] - nodes.iter().map(|&k| b.vel[k]).sum::<Vec3>() / 8.0;
            let vn = rel.dot(n);
            let push = depth * 800_000.0 + (-vn).max(0.0) * 6_000.0;
            let tangent = rel - n * vn;
            let f = n * push - tangent / tangent.length().max(0.5) * push * 0.3;
            a.force[i] += f;
            for k in nodes {
                b.force[k] -= f / 8.0;
            }
        }
    }
}

pub struct Sim {
    pub track: &'static Track,
    pub cars: Vec<Option<Car>>,
    pub props: Props,
    /// Chocs donnés aux autres joueurs pendant le dernier tick.
    pub blows: Vec<Blow>,
}

impl Sim {
    pub fn new(track: &'static Track, slots: usize) -> Self {
        Sim { track, cars: (0..slots).map(|_| None).collect(), props: Props::new(track), blows: vec![] }
    }

    /// Place la voiture d'un autre joueur, avec la vitesse de chacun de ses nœuds.
    pub fn follow(&mut self, slot: usize, look: Look, points: &[Vec3; POINTS], velocity: &[Vec3; NODES]) {
        let known = self.cars[slot].take().filter(|c| c.is_ghost() && c.look == look);
        let mut car = known.unwrap_or_else(|| Car { ghost: Some(Ghost::default()), ..Car::new(points[0], 0.0, look) });
        let Ghost { give, offset, .. } = car.ghost.unwrap_or_default();
        car.base = home(points[0]);
        car.pos = std::array::from_fn(|i| points[i] + offset - car.base);
        car.wheels = std::array::from_fn(|i| points[NODES + i] + offset - car.base);
        car.vel = velocity.map(|v| v + give);
        self.cars[slot] = Some(car);
    }

    /// Décalage dû aux chocs donnés ici à la voiture d'un autre joueur.
    pub fn nudge(&self, slot: usize) -> Vec3 {
        self.cars[slot].as_ref().and_then(|c| c.ghost).map_or(Vec3::ZERO, |g| g.offset)
    }

    /// Pose une voiture neuve ; la remonte tant qu'elle chevauche un obstacle.
    pub fn spawn(&mut self, slot: usize, mut origin: Vec3, yaw: f32, look: Look) {
        self.cars[slot] = None;
        let mut solids = self.track.near(origin);
        solids.extend(self.cars.iter().flatten().flat_map(|c| {
            (0..6).map(|i| {
                let cell = c.cell(i);
                Obb { center: cell.center + c.base, ..cell }
            })
        }));
        let car = loop {
            let car = Car::new(origin, yaw, look);
            if !solids.iter().any(|b| car.pos.iter().any(|p| b.penetration(*p + car.base).is_some())) {
                break car;
            }
            origin.y += 0.5;
        };
        self.cars[slot] = Some(car);
    }

    #[cfg(test)]
    pub fn drop_at(&mut self, slot: usize, p: Vec3, ahead: Vec3) {
        self.spawn(slot, p.with_y(self.track.ground(p.x, p.z).0 + 0.5), ahead.x.atan2(ahead.z), Look::default());
    }

    pub fn spawn_at_start(&mut self, slot: usize, look: Look) {
        let (p, yaw) = self.track.grid.get(slot).copied().unwrap_or_default();
        #[cfg(debug_assertions)]
        let (p, yaw) = crate::dev::spot(&self.track.line).unwrap_or((p, yaw));
        self.spawn(slot, p + Vec3::Y * 0.5, yaw, look);
    }

    /// Répare la voiture sur place et la remet à l'endroit.
    pub fn reset(&mut self, slot: usize) {
        if let Some(car) = &self.cars[slot] {
            let (mut c, mut f) = (car.center(), forward(&car.pos));
            if let Some((road, yaw)) = self.track.rescue(c) {
                (c, f) = (road, vec3(yaw.sin(), 0.0, yaw.cos()));
            }
            let floor = self.track.ground(c.x, c.z).0 + 0.5;
            let mode = if car.soft.is_some() { 2 } else { car.realistic as u8 };
            self.spawn(slot, vec3(c.x, c.y.max(floor), c.z), f.x.atan2(f.z), car.look);
            if let Some(car) = &mut self.cars[slot] {
                car.set_physics(mode);
            }
        }
    }

    pub fn tick(&mut self) {
        let track = self.track;
        self.cars.iter_mut().flatten().filter(|c| !c.is_ghost()).for_each(Car::rebase);
        let around: Vec<Vec<Obb>> = self.cars.iter().map(|c| c.as_ref().filter(|c| !c.is_ghost()).map_or(vec![], |c| c.around(track))).collect();
        for _ in 0..SUBSTEPS {
            for i in 0..self.cars.len() {
                let (left, right) = self.cars.split_at_mut(i);
                let Some(a) = &mut right[0] else { continue };
                if !a.is_ghost() {
                    if let Some(soft) = &mut a.soft {
                        soft.beam_forces();
                        a.soft_wheels(track, &around[i]);
                    } else {
                        a.beam_forces();
                        a.wheel_forces(track, &around[i]);
                    }
                }
                for b in left.iter_mut().flatten() {
                    if !(a.is_ghost() && b.is_ghost()) && (a.pos[0] + a.base - b.base).distance_squared(b.pos[0]) < 100.0 {
                        collide(a, b);
                        collide(b, a);
                    }
                }
            }
            for (car, near) in self.cars.iter_mut().zip(&around) {
                match car {
                    Some(car) if car.is_ghost() => car.drift(),
                    Some(car) if car.soft.is_some() => car.soft_integrate(track, near),
                    Some(car) => car.integrate(track, near),
                    None => {}
                }
            }
        }
        for c in self.cars.iter_mut().flatten() {
            c.push = [Vec3::ZERO; NODES];
            if let Some(soft) = &mut c.soft {
                soft.settle(track, c.base, TICK);
            }
        }
        self.blows.clear();
        for (slot, car) in self.cars.iter_mut().enumerate() {
            let Some(car) = car else { continue };
            let middle = center(&car.pos);
            let Some(g) = &mut car.ghost else { continue };
            if g.weight > 0.0 && g.impulse.is_finite() {
                self.blows.push(Blow { slot, impulse: g.impulse, at: g.at / g.weight - middle });
            }
            let keep = (-TICK / GHOST_EASE).exp();
            *g = Ghost { give: g.give * keep, offset: g.offset * keep, ..Default::default() };
        }
        self.props.step(&mut self.cars);
        let (hx, hz) = track.half();
        for i in 0..self.cars.len() {
            // Un NaN échoue aussi à la comparaison et déclenche la réapparition.
            let lost = |c: &&Car| !c.is_ghost() && !c.pos.iter().map(|p| *p + c.base).all(|p| p.x.abs() < hx && p.z.abs() < hz && p.y.abs() < 2000.0);
            if let Some(look) = self.cars[i].as_ref().filter(lost).map(|c| c.look) {
                self.spawn_at_start(i, look);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::track::{TOUGE, TRACK};

    fn sim(world: Vec<Obb>, n: usize) -> Sim {
        let mut s = Sim::new(Track::flat(world), n);
        for i in 0..n {
            s.spawn(i, vec3(0.0, 0.5, i as f32 * 20.0), 0.0, Look::default());
        }
        s
    }
    fn run(s: &mut Sim, seconds: f32) {
        for _ in 0..(seconds / TICK) as usize {
            s.tick();
        }
    }
    fn car(s: &mut Sim, i: usize) -> &mut Car {
        s.cars[i].as_mut().unwrap()
    }
    /// Plus grande déformation permanente d'une poutre, en mètres.
    fn damage(c: &Car) -> f32 {
        c.beams.iter().map(|b| (b.rest - b.original).abs()).fold(0.0, f32::max)
    }

    #[test]
    fn rests_then_drives_straight_brakes_and_reverses() {
        let mut s = sim(vec![], 1);
        run(&mut s, 3.0);
        let c = car(&mut s, 0);
        let height = c.pos[node(1, 0, 2)].y;
        println!("repos: h={height} v={} dégâts={}", c.velocity(), damage(c));
        assert!((0.25..0.45).contains(&height));
        assert!(c.velocity().length() < 0.05 && damage(c) == 0.0);
        c.keys = THROTTLE;
        run(&mut s, 8.0);
        let c = car(&mut s, 0);
        println!("8 s plein gaz: v={} x={} dégâts={}", c.velocity(), c.center().x, damage(c));
        assert!(c.velocity().z > 25.0 && c.center().x.abs() < 1.0 && damage(c) == 0.0);
        c.keys = BRAKE;
        run(&mut s, 8.0);
        let v = car(&mut s, 0).velocity();
        println!("frein puis recule: {v}");
        assert!(v.z < -5.0);
    }

    #[test]
    fn wheels_pivot_on_the_spot_when_steered() {
        let mut s = sim(vec![], 1);
        run(&mut s, 2.0);
        // Moyeu visible : 6,5 cm vers l'extérieur depuis le milieu de la roue
        let hubs = |c: &Car| -> [Vec3; 4] {
            std::array::from_fn(|i| {
                let (fwd, up) = wheel_frame(&c.pos, i, c.steer);
                c.wheels[i] - center(&c.pos) + up.cross(fwd) * if i % 2 == 1 { 0.065 } else { -0.065 }
            })
        };
        let straight = hubs(car(&mut s, 0));
        for keys in [LEFT, RIGHT] {
            car(&mut s, 0).keys = keys;
            run(&mut s, 1.0);
            assert!(car(&mut s, 0).steer.abs() > 0.5);
            let far = hubs(car(&mut s, 0)).iter().zip(straight).map(|(a, b)| a.distance(b)).fold(0.0, f32::max);
            println!("moyeu déplacé de {:.1} mm", far * 1000.0);
            assert!(far < 0.015);
            // Le moyeu visible est bien du côté extérieur
            let c = car(&mut s, 0);
            let (hub, axle) = (hubs(c)[3] + center(&c.pos), (c.wheels[3] + c.wheels[2]) * 0.5);
            assert!(hub.distance(axle) > c.wheels[3].distance(axle) + 0.04);
        }
    }

    #[test]
    fn manual_gearbox_needs_the_right_gear() {
        let launch = |gear: u8, seconds: f32| {
            let mut s = sim(vec![], 1);
            run(&mut s, 1.0);
            car(&mut s, 0).gear = gear;
            car(&mut s, 0).keys = THROTTLE;
            run(&mut s, seconds);
            car(&mut s, 0).velocity().z
        };
        let (auto, first, sixth) = (launch(0, 2.0), launch(1, 2.0), launch(6, 2.0));
        println!("2 s plein gaz: auto {auto}, 1re {first}, 6e {sixth}");
        assert!((auto - first).abs() < 1.0 && sixth < first * 0.6);
        let limited = launch(1, 8.0);
        println!("rupteur en 1re: {limited}");
        assert!((limited - gearbox(0).top(0)).abs() < 2.0);
    }

    #[test]
    fn shifting_stays_in_range_and_refuses_overrev() {
        assert_eq!((shift(0, 1, -1, 0.0), shift(0, 1, 1, 10.0), shift(0, 5, 1, 70.0)), (NEUTRAL, 2, 5));
        assert_eq!((shift(0, 4, -1, 48.0), shift(0, 4, -1, 30.0)), (4, 3));
        assert_eq!(drivetrain(0, 20.0, 0), gear_rpm(0, 20.0));
        assert!(drivetrain(0, 20.0, 5).1 < drivetrain(0, 20.0, 2).1);
    }

    #[test]
    fn every_car_has_its_own_gearbox() {
        for (m, spec) in SPECS.iter().enumerate() {
            let (m, b) = (m as u8, &spec.gearbox);
            let tops: Vec<f32> = (0..b.ratios.len()).map(|g| b.top(g) * 3.6).collect();
            println!("{} : {} rapports, {tops:.0?} km/h", spec.name, b.count());
            let six = ["BRZ", "R34", "Rallye"].iter().any(|n| spec.name.contains(n));
            assert_eq!(b.count(), if six { 6 } else { 5 });
            assert!(tops.is_sorted() && (40.0..95.0).contains(&tops[0]) && (200.0..400.0).contains(tops.last().unwrap()));
            assert_eq!(shift(m, b.count(), 1, 60.0), b.count());
            assert_eq!(gear_rpm(m, 150.0), (b.ratios.len() - 1, REDLINE));
        }
        // Un sixième rapport demandé par le réseau à une boîte qui en a cinq.
        let mut s = sim(vec![], 1);
        car(&mut s, 0).gear = 6;
        run(&mut s, 1.0);
        assert_eq!(car(&mut s, 0).engaged, 4);
    }

    #[test]
    fn full_manual_drives_only_with_the_clutch_released() {
        let mut s = sim(vec![], 1);
        run(&mut s, 1.0);
        let mut go = |gear: u8, clutch: bool, seconds: f32| {
            let c = car(&mut s, 0);
            (c.full, c.realistic, c.keys, c.gear, c.clutch) = (true, true, THROTTLE, gear, clutch);
            run(&mut s, seconds);
            let c = car(&mut s, 0);
            assert!(!c.is_shifting());
            (c.velocity().z, c.engaged)
        };
        assert!(go(1, true, 2.0).0.abs() < 0.1);
        let (fast, _) = go(1, false, 2.0);
        let (coast, gear) = go(2, true, 0.3);
        println!("1re {fast:.1} m/s, débrayé {coast:.1}");
        assert!(fast > 8.0 && coast <= fast && coast > fast - 1.0 && gear == 1); // passé aussitôt, sans pousser
        assert!(go(2, false, 1.0).0 > coast + 2.0);
    }

    #[test]
    fn steers_left_without_rolling_over() {
        let mut s = sim(vec![], 1);
        car(&mut s, 0).vel = [Vec3::Z * 20.0; NODES];
        car(&mut s, 0).keys = THROTTLE | LEFT;
        run(&mut s, 1.0);
        assert!(car(&mut s, 0).center().x > 0.5);
        run(&mut s, 5.0);
        let (_, up) = wheel_frame(&car(&mut s, 0).pos, 0, 0.0);
        println!("virage: up={up} v={}", car(&mut s, 0).velocity().length());
        assert!(up.y > 0.95);
    }

    #[test]
    fn wall_crash_bends_permanently_and_reset_repairs() {
        let wall = Obb::new(vec3(0.0, 2.0, 10.0), vec3(20.0, 4.0, 2.0), Mat3::IDENTITY);
        let mut s = sim(vec![wall], 1);
        car(&mut s, 0).vel = [Vec3::Z * 20.0; NODES];
        run(&mut s, 2.0);
        let c = car(&mut s, 0);
        let length = c.pos[node(1, 0, 5)].distance(c.pos[node(1, 0, 0)]);
        println!("mur à 72 km/h: longueur {length} (4.2) dégâts {} v={}", damage(c), c.velocity());
        assert!((2.2..4.0).contains(&length));
        assert!(c.pos.iter().all(|p| p.is_finite() && p.z < 9.01));
        s.reset(0);
        assert_eq!(damage(car(&mut s, 0)), 0.0);
    }

    #[test]
    fn rear_end_crash_shares_momentum() {
        let mut s = sim(vec![], 2);
        car(&mut s, 0).vel = [Vec3::Z * 25.0; NODES];
        run(&mut s, 1.1);
        let (a, b) = (car(&mut s, 0).velocity().z, car(&mut s, 1).velocity().z);
        println!("choc arrière: {a} / {b}, dégâts {} {}", damage(car(&mut s, 0)), damage(car(&mut s, 1)));
        assert!(b > 7.0 && a < 17.0 && (a + b - 25.0).abs() < 4.0);
        assert!(damage(car(&mut s, 0)) > 0.02 && damage(car(&mut s, 1)) > 0.02);
        assert!(car(&mut s, 0).center().z < car(&mut s, 1).center().z);
    }

    #[test]
    fn every_car_launches_cleanly_on_magny_cours() {
        for model in 0..SPECS.len() as u8 {
            let mut s = Sim::new(&TRACK, 1);
            s.spawn_at_start(0, Look { model, ..Default::default() });
            run(&mut s, 2.0);
            car(&mut s, 0).keys = THROTTLE;
            run(&mut s, 5.0);
            let c = car(&mut s, 0);
            let p = c.center();
            println!("{}: v={} sol={:?} dégâts={}", SPECS[model as usize].name, c.velocity().length(), TRACK.surface(p.x, p.z), damage(c));
            assert!(c.velocity().length() > 20.0 && damage(c) == 0.0);
            assert_eq!(TRACK.surface(p.x, p.z), Surface::Asphalt);
        }
    }

    /// Un pilote automatique prudent boucle le tour : tracé continu, sans obstacle ni piège.
    #[test]
    fn autopilot_completes_a_clean_lap() {
        clean_lap(&TRACK, TRACK.centerline(), 0);
    }

    #[test]
    fn autopilot_laps_spa() {
        clean_lap(&crate::track::SPA, crate::track::SPA.line.clone(), 0);
    }

    #[test]
    fn autopilot_laps_the_nordschleife() {
        clean_lap(&crate::track::NORDSCHLEIFE, crate::track::NORDSCHLEIFE.line.clone(), 0);
    }

    #[test]
    fn autopilot_loops_the_autobahn() {
        clean_lap(&crate::track::AUTOBAHN, crate::track::AUTOBAHN.line.clone(), 0);
    }

    /// Loin du centre du monde, une voiture arrêtée ne tremble pas et ne se déforme pas.
    #[test]
    fn a_car_rests_quietly_far_from_the_origin() {
        let mut s = Sim::new(&crate::track::AUTOBAHN, 1);
        let p = s.track.line[400];
        assert!(p.z.abs() > 2500.0, "{p}");
        s.spawn(0, p + Vec3::Y * 0.5, 0.0, Look::default());
        car(&mut s, 0).keys = HANDBRAKE; // la route est en légère pente
        run(&mut s, 4.0);
        let c = car(&mut s, 0);
        println!("au repos à {} : vitesse {}", c.center(), c.velocity().length());
        assert!(c.velocity().length() < 0.05 && damage(c) == 0.0);
    }

    #[test]
    fn autopilot_laps_montreal() {
        clean_lap(&crate::track::MONTREAL, crate::track::MONTREAL.line.clone(), 0);
    }

    #[test]
    fn autopilot_laps_with_realistic_physics() {
        for track in [&*crate::track::SPA, &*crate::track::NORDSCHLEIFE] {
            clean_lap(track, track.line.clone(), 1);
        }
    }

    fn clean_lap(track: &'static Track, line: Vec<Vec3>, mode: u8) {
        // Allure en virage, en m/s² : la Nordschleife est étroite, on y coupe moins.
        let pace = if track.half().0 > 3000.0 { 3.4 } else { 5.0 };
        let line: Vec<Vec3> = line.iter().map(|p| p.with_y(0.0)).collect();
        let mut s = Sim::new(track, 1);
        s.spawn_at_start(0, Look { model: if mode == 2 { 7 } else { 0 }, ..Default::default() });
        car(&mut s, 0).set_physics(mode);
        let nearest = |p: Vec3| {
            let d = |q: &Vec3| vec3(q.x - p.x, 0.0, q.z - p.z).length_squared();
            (0..line.len()).min_by(|a, b| d(&line[*a]).total_cmp(&d(&line[*b]))).unwrap()
        };
        let at = |i: usize| line[i % line.len()];
        let (mut travelled, mut last, mut off, mut ticks) = (0i32, nearest(car(&mut s, 0).center()), 0, 0);
        while travelled < line.len() as i32 && ticks < 60 * 1500 {
            let c = car(&mut s, 0);
            let (p, f, v) = (c.center(), forward(&c.pos), c.velocity().length());
            let i = nearest(p);
            travelled += (i as i32 - last as i32 + line.len() as i32 / 2).rem_euclid(line.len() as i32) - line.len() as i32 / 2;
            last = i;
            // Virage le plus serré sur la distance de freinage
            let turn = |k: usize| (at(k + 36) - at(k + 18)).normalize().angle_between((at(k + 18) - at(k)).normalize()) / 18.0;
            let limit = (0..(40.0 + v * v / 12.0) as usize).step_by(4).map(|k| (pace / turn(i + line.len() - 24 + k).max(1e-3) + (k as f32 - 24.0).max(0.0) * 8.0).sqrt());
            let limit = limit.fold(if track.half().0 > 3000.0 { 34.0 } else { 45.0 }, f32::min);
            let to = at(i + 6 + (v * 0.45) as usize) - p.with_y(0.0);
            let side = f.z * to.x - f.x * to.z;
            let wanted = (side / to.length_squared().max(1.0) * 5.8).clamp(-0.6, 0.6);
            c.keys = if v < limit { THROTTLE } else if v > limit + 1.5 { BRAKE } else { 0 }
                | if wanted > c.steer + 0.01 { LEFT } else if wanted < c.steer - 0.01 { RIGHT } else { 0 };
            off += matches!(track.surface(p.x, p.z), Surface::Grass | Surface::Gravel) as i32;
            s.tick();
            ticks += 1;
        }
        let c = car(&mut s, 0);
        println!("tour de {} m : {travelled} m en {:.1} s, hors piste {off} ticks, dégâts {}", line.len(), ticks as f32 * TICK, damage(c));
        assert!(travelled >= line.len() as i32, "bloqué à {}", c.center());
        assert!(off < 60 && damage(c) < 0.01);
    }

    /// Le même pilote prudent descend tout le col sans toucher un rail.
    #[test]
    fn autopilot_descends_the_mountain_pass() {
        let line = &TOUGE.line;
        let mut s = Sim::new(&TOUGE, 1);
        s.spawn_at_start(0, Look::default());
        let at = |i: usize| line[i.min(line.len() - 1)].with_y(0.0);
        let (mut i, mut off, mut ticks) = (20, 0, 0);
        while i + 10 < line.len() && ticks < 60 * 900 {
            let c = car(&mut s, 0);
            let (p, f, v) = (c.center(), forward(&c.pos), c.velocity().length());
            let d = |k: &usize| at(*k).distance_squared(p.with_y(0.0));
            i = (i.saturating_sub(5)..(i + 15).min(line.len())).min_by(|a, b| d(a).total_cmp(&d(b))).unwrap();
            let turn = |k: usize| (at(k + 12) - at(k + 6)).angle_between(at(k + 6) - at(k)) / 6.0;
            let limit = (0..(20.0 + v * v / 8.0) as usize)
                .step_by(3)
                .filter(|k| i + k + 12 < line.len())
                .map(|k| (4.0 / turn((i + k).saturating_sub(6)).max(1e-3) + (k as f32 - 8.0).max(0.0) * 6.0).sqrt())
                .fold(28.0, f32::min);
            let to = at(i + 4 + (v * 0.4) as usize) - p.with_y(0.0);
            let side = f.z * to.x - f.x * to.z;
            let wanted = (side / to.length_squared().max(1.0) * 5.8).clamp(-0.6, 0.6);
            c.keys = if v < limit { THROTTLE } else if v > limit + 1.0 { BRAKE } else { 0 }
                | if wanted > c.steer + 0.01 { LEFT } else if wanted < c.steer - 0.01 { RIGHT } else { 0 };
            off += (TOUGE.surface(p.x, p.z) != Surface::Asphalt) as i32;
            s.tick();
            ticks += 1;
        }
        let c = car(&mut s, 0);
        println!("col: {i} m sur {} en {:.1} s, hors route {off} ticks, dégâts {}", line.len(), ticks as f32 * TICK, damage(c));
        assert!(i + 10 >= line.len(), "bloqué à {i} m, {}", c.center());
        assert!(off < 30 && damage(c) < 0.01);
    }

    #[test]
    fn repairing_below_the_pass_brings_the_car_back_on_the_road() {
        let mut s = Sim::new(&TOUGE, 1);
        let (p, q) = (TOUGE.line[1000], TOUGE.line[1010]);
        let out = (q - p).cross(Vec3::Y).normalize() * 18.0;
        s.spawn(0, vec3(p.x + out.x, TOUGE.ground(p.x + out.x, p.z + out.z).0 + 1.0, p.z + out.z), 0.0, Look::default());
        s.reset(0);
        let c = car(&mut s, 0).center();
        assert_eq!(TOUGE.surface(c.x, c.z), Surface::Asphalt);
    }

    /// Vitesse perdue et écart latéral d'un freinage d'urgence en braquant, avec ou sans ABS.
    #[test]
    fn abs_keeps_steering_and_stops_shorter() {
        let stop = |extra: u8| {
            let mut s = sim(vec![], 1);
            run(&mut s, 1.0);
            car(&mut s, 0).vel = [Vec3::Z * 30.0; NODES];
            let from = car(&mut s, 0).center().z;
            car(&mut s, 0).keys = BRAKE | extra;
            let mut locked = false;
            while car(&mut s, 0).velocity().z > 1.5 {
                s.tick();
                locked |= car(&mut s, 0).limits & 15 != 0;
            }
            assert!(locked);
            let straight = car(&mut s, 0).center().z - from;
            let mut s = sim(vec![], 1);
            run(&mut s, 1.0);
            car(&mut s, 0).vel = [Vec3::Z * 30.0; NODES];
            car(&mut s, 0).keys = BRAKE | LEFT | extra;
            run(&mut s, 1.6);
            (straight, car(&mut s, 0).center().x)
        };
        let (with, without) = (stop(0), stop(NO_ABS));
        println!("freinage à 108 km/h : ABS {with:?}, sans {without:?} (distance, déport en braquant)");
        assert!(with.0 < without.0 - 3.0 && with.1 > without.1 * 1.3);
    }

    /// Écart entre le cap et la route suivie, en degrés.
    fn drift(c: &Car) -> f32 {
        let (f, v) = (forward(&c.pos).with_y(0.0), c.velocity().with_y(0.0));
        if v.length() < 3.0 { 0.0 } else { f.angle_between(v).to_degrees() }
    }

    /// Plein gaz et volant à fond, puis brusque changement de direction : (dérive maximale, accélération latérale, dérive une fois les touches relâchées).
    fn swerve(model: u8, realistic: bool, speed: f32) -> (f32, f32, f32) {
        let mut s = sim(vec![], 1);
        s.spawn(0, vec3(0.0, 0.5, 0.0), 0.0, Look { model, ..Default::default() });
        run(&mut s, 1.0);
        let c = car(&mut s, 0);
        (c.vel, c.realistic) = ([Vec3::Z * speed; NODES], realistic);
        let (mut worst, mut pull) = (0.0f32, 0.0f32);
        for (keys, seconds) in [(THROTTLE | LEFT, 2.5), (THROTTLE | RIGHT, 2.5), (LEFT, 1.0), (0, 1.5)] {
            for _ in 0..(seconds / TICK) as i32 {
                car(&mut s, 0).keys = keys;
                let before = car(&mut s, 0).velocity();
                s.tick();
                let c = car(&mut s, 0);
                worst = worst.max(drift(c));
                let v = c.velocity();
                pull += (v - before).dot(v.cross(Vec3::Y).normalize_or_zero()).abs() / TICK / (7.5 / TICK);
            }
        }
        let (_, up) = wheel_frame(&car(&mut s, 0).pos, 0, 0.0);
        assert!(up.y > 0.95, "{} se retourne", SPECS[model as usize].name);
        (worst, pull, drift(car(&mut s, 0)))
    }

    /// Un joueur au clavier lance un drift au frein à main puis l'entretient :
    /// (angle atteint frein à main tiré, secondes tenues entre 12 et 60 degrés, contre-braquage automatique, angle maximal).
    fn drift_run(model: u8, assist: f32) -> (f32, f32, f32, f32) {
        let mut s = sim(vec![], 1);
        s.spawn(0, vec3(0.0, 0.5, 0.0), 0.0, Look { model, ..Default::default() });
        run(&mut s, 1.0);
        let c = car(&mut s, 0);
        (c.vel, c.realistic, c.assist) = ([Vec3::Z * 22.0; NODES], true, assist);
        let (mut reached, mut held, mut turned, mut last, mut worst) = (0.0f32, 0.0, 0.0f32, 0.0, 0.0f32);
        for t in 0..60 * 8 {
            let c = car(&mut s, 0);
            let angle = drift(c);
            let soon = angle + (angle - last) * 18.0; // angle prévu dans 0,3 s
            (last, worst) = (angle, worst.max(angle));
            c.keys = match t {
                0..24 => LEFT,
                24..54 => LEFT | HANDBRAKE,
                54..60 => HANDBRAKE,
                _ if soon > 34.0 => THROTTLE | RIGHT,
                _ if soon < 22.0 => THROTTLE | LEFT,
                _ => THROTTLE,
            };
            if t == 59 {
                (reached, turned) = (angle, -c.steer);
            }
            held += if t >= 60 && (12.0..60.0).contains(&angle) { TICK } else { 0.0 };
            s.tick();
        }
        (reached, held, turned, worst)
    }

    #[test]
    fn handbrake_starts_a_drift_the_player_can_hold() {
        for name in ["AE86", "FC3S", "180SX", "BRZ", "R34", "Alpina"] {
            let model = SPECS.iter().position(|s| s.name.contains(name)).unwrap();
            for assist in [1.0, 0.5, 0.0] {
                let run = drift_run(model as u8, assist);
                println!("drift {name}, aide {assist} : {run:.2?} (angle, secondes tenues, contre-braquage automatique, maximum)");
                // Les roues ne redressent pas tant que le frein à main est tiré, et la glisse dure.
                assert!(run.0 > 25.0 && run.1 > 1.0 && run.2 < 0.02);
                // Avec l'aide, contre-braquer rattrape toujours la voiture.
                assert!(assist == 0.0 || run.3 < 85.0);
            }
        }
    }

    #[test]
    fn grip_setting_changes_cornering_and_braking() {
        for realistic in [false, true] {
            let run_with = |grip: f32, keys: u8| {
                let mut s = sim(vec![], 1);
                run(&mut s, 1.0);
                let c = car(&mut s, 0);
                (c.vel, c.realistic, c.grip, c.keys) = ([Vec3::Z * 30.0; NODES], realistic, grip, keys);
                run(&mut s, 1.2);
                let c = car(&mut s, 0);
                let (_, up) = wheel_frame(&c.pos, 0, 0.0);
                assert!(up.y > 0.95, "se retourne à {grip}");
                (c.velocity().x.atan2(c.velocity().z).to_degrees(), c.velocity().length())
            };
            let [low, normal, high] = [0.5, 1.0, 1.5].map(|g| (run_with(g, LEFT).0, run_with(g, BRAKE).1));
            println!("réaliste {realistic}, adhérence 50/100/150 % : {low:.1?} {normal:.1?} {high:.1?} (degrés tournés, m/s après freinage)");
            assert!(low.0 < normal.0 && normal.0 < high.0 && low.1 > normal.1 && normal.1 > high.1);
        }
    }

    #[test]
    fn skyline_front_torque_follows_the_throttle() {
        for name in ["R32", "R34", "AE86"] {
            let model = SPECS.iter().position(|s| s.name.contains(name)).unwrap() as u8;
            let mut s = sim(vec![], 1);
            s.spawn(0, vec3(0.0, 0.5, 0.0), 0.0, Look { model, ..Default::default() });
            run(&mut s, 1.0);
            let idle = car(&mut s, 0).front_torque;
            car(&mut s, 0).keys = THROTTLE;
            let mut peak = 0.0f32;
            for _ in 0..180 {
                s.tick();
                peak = peak.max(car(&mut s, 0).front_torque);
            }
            car(&mut s, 0).keys = 0;
            run(&mut s, 1.0);
            let lifted = car(&mut s, 0).front_torque;
            println!("couple avant {name} : repos {idle:.1}, maximum {peak:.1}, gaz lâchés {lifted:.1} kg·m");
            assert!(idle < 0.1 && lifted < 0.1);
            assert!(if name == "AE86" { peak == 0.0 } else { (10.0..45.0).contains(&peak) });
        }
    }

    /// Virage tenu, gaz entretenus : (roulis en degrés, dérive avant et arrière rapportées à la tenue maximale, m/s²).
    fn steady_turn(model: u8, speed: f32, grip: f32) -> (f32, f32, f32, f32) {
        let mut s = sim(vec![], 1);
        s.spawn(0, vec3(0.0, 0.5, 0.0), 0.0, Look { model, ..Default::default() });
        run(&mut s, 1.0);
        let c = car(&mut s, 0);
        (c.vel, c.realistic, c.grip) = ([Vec3::Z * speed; NODES], true, grip);
        let (mut roll, mut slip, mut turned, mut n) = (0.0f32, [0.0f32; 2], 0.0, 0);
        for t in 0..150 {
            let c = car(&mut s, 0);
            let slow = c.velocity().length() < speed;
            c.keys = LEFT | if slow { THROTTLE } else { 0 };
            let before = c.velocity();
            s.tick();
            if t >= 60 {
                let c = car(&mut s, 0);
                let side = (c.pos[node(2, 0, 2)] - c.pos[node(0, 0, 2)]).normalize();
                roll = roll.max(side.y.abs().asin().to_degrees());
                for (i, (x, z)) in WHEELS.into_iter().enumerate() {
                    let (fwd, up) = wheel_frame(&c.pos, i, c.steer);
                    let k = (i < 2) as usize;
                    slip[k] = slip[k].max(scrub(i, c.vel[node(x, 0, z)], fwd, up));
                }
                turned += before.angle_between(c.velocity()) / TICK * c.velocity().length();
                n += 1;
            }
        }
        (roll, slip[0], slip[1], turned / n as f32)
    }

    /// Charge des essieux avant et arrière, en newtons.
    fn axle_loads(c: &Car) -> (f32, f32) {
        (c.loads[2] + c.loads[3], c.loads[0] + c.loads[1])
    }

    #[test]
    fn braking_moves_the_weight_to_the_front() {
        for model in [5, 2, 4, 12, 19] {
            let mut s = sim(vec![], 1);
            s.spawn(0, vec3(0.0, 0.5, 0.0), 0.0, Look { model, ..Default::default() });
            run(&mut s, 1.0);
            let rest = axle_loads(car(&mut s, 0));
            let c = car(&mut s, 0);
            (c.vel, c.realistic, c.keys) = ([Vec3::Z * 30.0; NODES], true, BRAKE);
            run(&mut s, 0.8);
            let braking = axle_loads(car(&mut s, 0));
            car(&mut s, 0).keys = 0;
            run(&mut s, 0.6);
            let after = axle_loads(car(&mut s, 0));
            println!("{} : avant/arrière au repos {rest:.0?}, au freinage {braking:.0?}, relâché {after:.0?}", SPECS[model as usize].name);
            let part = |l: (f32, f32)| l.0 / (l.0 + l.1);
            assert!((0.12..0.30).contains(&(part(braking) - part(rest))));
        }
    }

    /// Drift tenu à gauche, puis bascule à droite avec `brake` images de frein : (dérive avant, secondes pour repasser
    /// droit, plus grande dérive de l'autre côté, secondes pour l'atteindre, dérive deux secondes après avoir tout lâché).
    fn transition(model: u8, assist: f32, brake: u32) -> (f32, f32, f32, f32, f32) {
        let mut s = sim(vec![], 1);
        s.spawn(0, vec3(0.0, 0.5, 0.0), 0.0, Look { model, ..Default::default() });
        run(&mut s, 1.0);
        let c = car(&mut s, 0);
        (c.vel, c.realistic, c.assist) = ([Vec3::Z * 24.0; NODES], true, assist);
        let signed = |c: &Car| {
            let (f, v) = (forward(&c.pos), c.velocity());
            f.cross(v).y.signum() * drift(c)
        };
        let (mut first, mut other, mut when, mut crossed, mut last) = (0.0f32, 0.0f32, 0.0, 0.0, 0.0);
        const FLIP: u32 = 110;
        for t in 0..FLIP + 130 {
            let c = car(&mut s, 0);
            let a = signed(c);
            let soon = a.abs() + (a.abs() - last) * 18.0; // angle prévu dans 0,3 s
            last = a.abs();
            c.keys = match t {
                0..24 => LEFT,
                24..48 => LEFT | HANDBRAKE,
                48..FLIP if soon > 30.0 => THROTTLE | RIGHT,
                48..FLIP if soon < 20.0 => THROTTLE | LEFT,
                48..FLIP => THROTTLE,
                _ if t < FLIP + brake => RIGHT | BRAKE,
                _ => RIGHT | THROTTLE,
            };
            if t == FLIP {
                first = a;
            }
            if t > FLIP && a * first < 0.0 {
                let now = (t - FLIP) as f32 * TICK;
                if crossed == 0.0 {
                    crossed = now;
                }
                if a.abs() > other {
                    (other, when) = (a.abs(), now);
                }
            }
            s.tick();
        }
        car(&mut s, 0).keys = 0;
        run(&mut s, 2.0);
        (first, crossed, other, when, signed(car(&mut s, 0)))
    }

    #[test]
    fn braking_in_a_drift_swings_the_car_to_the_other_side() {
        for name in ["AE86", "FC3S", "180SX", "BRZ", "Alpina", "R34"] {
            let model = SPECS.iter().position(|s| s.name.contains(name)).unwrap() as u8;
            for assist in [1.0, 0.5] {
                let [none, tap, long] = [0, 12, 24].map(|n| transition(model, assist, n));
                println!("bascule {name}, aide {assist} : sans frein {none:.1?}, coup bref {tap:.1?}, long {long:.1?}");
                for t in [none, tap, long] {
                    assert!(t.0 < 0.0 && t.1 < 0.6 && (assist < 1.0 || t.4.abs() < 5.0));
                }
                // Le poids porté à l'avant par le frein accentue la bascule.
                assert!(tap.2 > none.2 && tap.2 < 75.0);
            }
        }
    }

    #[test]
    fn manual_gearbox_reaches_neutral_and_reverse() {
        assert_eq!((shift(0, 1, -1, 0.0), shift(0, NEUTRAL, -1, 0.0), shift(0, REVERSE, -1, 0.0)), (NEUTRAL, REVERSE, REVERSE));
        assert_eq!((shift(0, REVERSE, 1, -5.0), shift(0, NEUTRAL, 1, 0.0), shift(0, NEUTRAL, 1, -5.0)), (NEUTRAL, 1, NEUTRAL));
        // Pas de marche arrière en roulant ; du point mort, le rapport adapté à la vitesse.
        assert_eq!((shift(0, NEUTRAL, -1, 10.0), shift(0, NEUTRAL, 1, 35.0)), (NEUTRAL, 3));
        let mut s = sim(vec![], 1);
        run(&mut s, 1.0);
        let mut go = |gear: u8, keys: u8, seconds: f32| {
            let c = car(&mut s, 0);
            (c.gear, c.keys, c.realistic) = (gear, keys, true);
            run(&mut s, seconds);
            car(&mut s, 0).velocity().z
        };
        assert!(go(1, BRAKE, 2.0).abs() < 0.1); // le frein ne fait plus reculer
        assert!(go(NEUTRAL, THROTTLE, 2.0).abs() < 0.1);
        let back = go(REVERSE, THROTTLE, 4.0);
        println!("marche arrière : {back:.1} m/s");
        assert!((-12.5..-6.0).contains(&back));
        assert!(go(REVERSE, BRAKE, 3.0).abs() < 0.1);
        assert!(go(1, THROTTLE, 2.0) > 5.0);
    }

    #[test]
    fn a_clean_turn_leaves_no_rubber() {
        let mut bad = vec![];
        for (i, spec) in SPECS.iter().enumerate() {
            // 80, 115 et 130 % : gommes Hard, Soft et Hyper-soft
            for (speed, grip) in [(15.0, 1.0), (25.0, 1.0), (40.0, 1.0), (25.0, 0.8), (25.0, 1.15), (25.0, 1.3)] {
                let (roll, front, rear, lateral) = steady_turn(i as u8, speed, grip);
                println!("virage {} à {:.0} km/h gomme {grip} : roulis {roll:.1}°, avant {front:.2}, arrière {rear:.2}, {lateral:.1} m/s²", spec.name, speed * 3.6);
                if roll > 6.0 || front.max(rear) > SKID {
                    bad.push((spec.name, speed, grip));
                }
            }
        }
        assert!(bad.is_empty(), "{bad:?}");
    }

    #[test]
    fn a_real_slide_still_leaves_rubber() {
        let mut s = sim(vec![], 1);
        s.spawn(0, vec3(0.0, 0.5, 0.0), 0.0, Look { model: 5, ..Default::default() });
        run(&mut s, 1.0);
        let c = car(&mut s, 0);
        (c.vel, c.realistic, c.keys) = ([Vec3::Z * 22.0; NODES], true, LEFT);
        run(&mut s, 0.5);
        car(&mut s, 0).keys = LEFT | HANDBRAKE;
        run(&mut s, 0.6);
        let c = car(&mut s, 0);
        let (fwd, up) = wheel_frame(&c.pos, 0, c.steer);
        let slip = scrub(0, c.vel[node(0, 0, 1)], fwd, up);
        println!("glissade au frein à main : {slip:.1}");
        assert!(slip > SKID * 1.5);
    }

    #[test]
    fn differentials_share_what_the_light_wheel_cannot_take() {
        let sum = |d: Diff| d.split(4_000.0, [800.0, 3_500.0]).iter().map(|w| w.0).sum::<f32>();
        println!("roue légère à 800 N : {:?}", [Diff::Open, Diff::Viscous, Diff::Torsen, Diff::Clutch].map(sum));
        assert!(sum(Diff::Open) < sum(Diff::Viscous) && sum(Diff::Viscous) < sum(Diff::Torsen) && sum(Diff::Torsen) < sum(Diff::Clutch));
        // Adhérence égale : moitié-moitié, sans patinage, pour tous.
        assert_eq!(Diff::Open.split(2_000.0, [3_000.0; 2]), [(1_000.0, false); 2]);
        assert_eq!(Diff::Clutch.split(2_000.0, [3_000.0; 2]), [(1_000.0, false); 2]);
    }

    #[test]
    fn realistic_cars_hold_the_road() {
        let mut bad = false;
        for model in 0..SPECS.len() as u8 {
            for speed in [15.0, 28.0, 45.0] {
                let (old, new) = (swerve(model, false, speed), swerve(model, true, speed));
                println!("{} à {:.0} km/h : classique {old:.1?}, réaliste {new:.1?} (dérive en degrés, m/s²)", SPECS[model as usize].name, speed * 3.6);
                bad |= new.0 > 35.0 || new.2 > 8.0;
            }
        }
        assert!(!bad);
    }

    #[test]
    fn abs_lets_the_car_turn_in_both_modes() {
        for realistic in [false, true] {
            let turned = |keys: u8| {
                let mut s = sim(vec![], 1);
                run(&mut s, 1.0);
                let c = car(&mut s, 0);
                (c.vel, c.realistic, c.keys) = ([Vec3::Z * 35.0; NODES], realistic, keys);
                run(&mut s, 1.5);
                let c = car(&mut s, 0);
                let v = c.velocity();
                (v.x.atan2(v.z).to_degrees(), v.length(), drift(c))
            };
            let (rolling, braking) = (turned(LEFT), turned(LEFT | BRAKE));
            println!("réaliste {realistic} : roue libre {rolling:.1?}, ABS {braking:.1?} (degrés tournés, m/s, dérive)");
            assert!(braking.0 > rolling.0 * 0.8 && braking.1 < rolling.1 - 4.0 && braking.2 < 15.0);
        }
    }

    #[test]
    fn automatic_gearbox_cuts_the_throttle_while_shifting() {
        let mut s = sim(vec![], 1);
        run(&mut s, 1.0);
        car(&mut s, 0).keys = THROTTLE;
        let (mut cuts, mut gained, mut was) = (0, f32::MIN, false);
        for _ in 0..60 * 12 {
            let before = car(&mut s, 0).velocity().z;
            s.tick();
            let c = car(&mut s, 0);
            if c.is_shifting() {
                cuts += !was as i32;
                if was {
                    gained = gained.max(c.velocity().z - before);
                }
            }
            was = c.is_shifting();
        }
        let c = car(&mut s, 0);
        println!("{cuts} passages, rapport {} à {} m/s, gain pendant un passage {gained}", c.engaged + 1, c.velocity().z);
        assert!(gained <= 0.0 && cuts == c.engaged as i32 && cuts >= 3);
    }

    #[test]
    fn traction_control_prevents_wheelspin_on_a_powerful_car() {
        let model = SPECS.iter().position(|s| s.name.contains("F40")).unwrap() as u8;
        let launch = |extra: u8| {
            let mut s = sim(vec![], 1);
            s.spawn(0, vec3(0.0, 0.5, 0.0), 0.0, Look { model, ..Default::default() });
            run(&mut s, 1.0);
            car(&mut s, 0).keys = THROTTLE | extra;
            run(&mut s, 3.0);
            (car(&mut s, 0).velocity().length(), car(&mut s, 0).center().x)
        };
        let (with, without) = (launch(0), launch(NO_TCS));
        println!("F40, 3 s plein gaz : TCS {with:?}, sans {without:?}");
        assert!(with.0 > without.0 + 1.0 && without.1.abs() < 1.5);
    }

    #[test]
    fn turbo_takes_time_to_spool_and_dies_off_throttle() {
        let mut s = sim(vec![], 1);
        run(&mut s, 1.0);
        car(&mut s, 0).keys = THROTTLE;
        run(&mut s, 0.3);
        let early = car(&mut s, 0).boost;
        run(&mut s, 2.5);
        let full = car(&mut s, 0).boost;
        car(&mut s, 0).keys = 0;
        run(&mut s, 0.5);
        println!("turbo : {early} puis {full} puis {}", car(&mut s, 0).boost);
        assert!(early < 0.2 && full > 0.7 && car(&mut s, 0).boost == 0.0);
    }

    #[test]
    fn slides_along_a_jointed_rail_without_snagging() {
        // Rail en 20 tronçons, abordé à 15 degrés et 90 km/h
        let rail = (0..20).map(|i| Obb::new(vec3(3.0, 0.5, i as f32 * 4.0), vec3(0.3, 2.0, 4.0), Mat3::IDENTITY));
        let mut s = sim(rail.collect(), 1);
        car(&mut s, 0).vel = [vec3(6.5, 0.0, 24.0); NODES];
        run(&mut s, 1.5);
        let c = car(&mut s, 0);
        println!("rail: v={} x={} dégâts={}", c.velocity(), c.center().x, damage(c));
        assert!(c.velocity().z > 10.0 && c.pos.iter().all(|p| p.x < 3.2));
    }

    #[test]
    fn gravel_slows_more_than_asphalt() {
        assert!(Surface::Gravel.tyre().0 < Surface::Asphalt.tyre().0 && Surface::Gravel.tyre().1 > 0.0);
        let (gear, rpm) = gear_rpm(0, 0.0);
        assert_eq!((gear, rpm), (0, 950.0));
        assert!(gear_rpm(0, 100.0) == (4, REDLINE) && gear_rpm(0, -5.0).1 > 950.0);
    }

    // --- Conduite « Simulation »

    const DETAILED: [u8; 7] = [4, 6, 7, 8, 10, 16, 17];

    fn detailed(world: Vec<Obb>, model: u8, v: f32) -> Sim {
        let mut s = Sim::new(Track::flat(world), 1);
        s.spawn(0, vec3(0.0, soft::RIDE, 0.0), 0.0, Look { model, ..Default::default() });
        let c = car(&mut s, 0);
        c.set_physics(2);
        launch(c, v);
        s
    }
    fn launch(c: &mut Car, v: f32) {
        c.vel = [Vec3::Z * v; NODES];
        let soft = c.soft.as_mut().unwrap();
        soft.vel.fill(Vec3::Z * v);
        soft.tyres.iter_mut().for_each(|t| t.spin = v / WHEEL_RADIUS);
    }
    fn bent(s: &mut Sim) -> f32 {
        car(s, 0).soft.as_ref().unwrap().bent()
    }
    fn report(s: &mut Sim, what: &str) {
        let bend = bent(s);
        let c = car(s, 0);
        let (f, up) = (forward(&c.pos), wheel_frame(&c.pos, 0, 0.0).1);
        let soft = c.soft.as_ref().unwrap();
        let lost: Vec<bool> = (0..4).map(|w| soft.wheel_lost(w)).collect();
        println!("{what}: c={:.2} v={:.2} cap={:.2} haut={:.3} pli={bend:.3} ouvert={:?} detache={:?} roues={lost:?} moteur={:.2} charges={:.0?}",
            c.center(), c.velocity(), f.x.atan2(f.z), up.y, soft.open, soft.loose, soft.health, c.loads);
    }

    #[test]
    fn detailed_cars_rest_accelerate_and_stop() {
        let _busy = crate::PACE.read();
        for model in DETAILED {
            let mut s = detailed(vec![], model, 0.0);
            run(&mut s, 3.0);
            report(&mut s, SPECS[model as usize].name);
            let c = car(&mut s, 0);
            assert!(c.velocity().length() < 0.03 && (0.30..0.40).contains(&c.pos[node(1, 0, 2)].y));
            assert_eq!(bent(&mut s), 0.0);
            car(&mut s, 0).keys = THROTTLE;
            let mut hundred = 0.0;
            for k in 0..480 {
                s.tick();
                if hundred == 0.0 && car(&mut s, 0).velocity().z > 27.8 {
                    hundred = k as f32 * TICK;
                }
            }
            report(&mut s, &format!("  8 s plein gaz, 0-100 en {hundred:.1} s"));
            let c = car(&mut s, 0);
            assert!(c.velocity().z > 24.0 && c.center().x.abs() < 1.0);
            launch(c, 27.8);
            c.keys = BRAKE;
            let from = c.center().z;
            while car(&mut s, 0).velocity().z > 0.5 {
                s.tick();
            }
            let stop = car(&mut s, 0).center().z - from;
            report(&mut s, &format!("  100-0 en {stop:.1} m"));
            assert!((30.0..60.0).contains(&stop) && bent(&mut s) == 0.0);
        }
    }

    /// Accélération latérale moyenne en virage, en g, touche enfoncée deux secondes, puis lacet restant relâché.
    fn cornering_of(model: u8, mode: u8, keys: u8, v: f32) -> (f32, f32) {
        let mut s = detailed(vec![], model, v);
        let c = car(&mut s, 0);
        if mode < 2 {
            c.set_physics(mode);
            c.vel = [Vec3::Z * v; NODES];
        }
        c.keys = keys;
        run(&mut s, 1.0);
        let a = car(&mut s, 0).velocity();
        run(&mut s, 0.5);
        let b = car(&mut s, 0).velocity();
        let g = (b - a).cross(b.normalize()).length() / 0.5 / GRAVITY;
        car(&mut s, 0).keys = 0;
        run(&mut s, 1.0);
        let c = car(&mut s, 0);
        (g, forward(&c.pos).angle_between(c.velocity().normalize_or_zero()))
    }

    #[test]
    fn detailed_cars_corner() {
        let _busy = crate::PACE.read();
        for model in DETAILED {
            for (keys, v) in [(LEFT, 22.0), (LEFT, 38.0), (LEFT | THROTTLE, 18.0)] {
                let ((real, _), (g, drift)) = (cornering_of(model, 1, keys, v), cornering_of(model, 2, keys, v));
                println!("{} {keys} à {v} m/s : {g:.2} g, réaliste {real:.2} g, dérive relâchée {drift:.3}", SPECS[model as usize].name);
                assert!(g > 0.6 && drift < 0.25);
            }
        }
    }

    #[test]
    fn detailed_crashes_break_the_car_and_reset_repairs() {
        let _busy = crate::PACE.read();
        for kmh in [15.0, 30.0, 50.0, 70.0, 100.0, 160.0] {
            for model in [4, 16] {
                let wall = Obb::new(vec3(0.0, 2.0, 8.0), vec3(20.0, 4.0, 2.0), Mat3::IDENTITY);
                let mut s = detailed(vec![wall], model, kmh / 3.6);
                run(&mut s, 2.0);
                let c = car(&mut s, 0);
                let length = c.pos[node(1, 0, 5)].distance(c.pos[node(1, 0, 0)]);
                report(&mut s, &format!("mur {kmh} km/h {model} longueur {length:.2}"));
                let soft = car(&mut s, 0).soft.as_ref().unwrap();
                assert!(kmh > 20.0 || !soft.loose.contains(&true) && soft.health == 1.0);
                assert!(kmh < 90.0 || soft.open[soft::FRONT] && soft.open[soft::HOOD] && soft.health < 0.7);
                assert!((kmh / 200.0 - 0.25..kmh / 90.0).contains(&(4.2 - length)));
                assert!(car(&mut s, 0).soft.as_ref().unwrap().pos.iter().all(|p| p.is_finite()));
                s.reset(0);
                assert_eq!(bent(&mut s), 0.0);
            }
        }
    }

    /// Au repos, chaque morceau reste à sa place : la tôle ne s'affaisse pas et rien ne perce dessous.
    #[test]
    fn detailed_panels_do_not_sag() {
        let _busy = crate::PACE.read();
        for model in DETAILED {
            let mut s = detailed(vec![], model, 0.0);
            run(&mut s, 2.0);
            let state = car(&mut s, 0).soft_state().unwrap();
            let t = soft::template(model).unwrap();
            let worst = [0, 1, 2, 3].map(|part| t.parts[part].clone().map(|i| (state.delta[i].length(), i)).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap());
            println!("{} : {:?}", SPECS[model as usize].name, worst.map(|(d, i)| (d, t.rest[i], state.delta[i])));
            assert!(worst.iter().all(|w| w.0 < 0.012));
        }
    }

    #[test]
    fn detailed_rear_hits_spare_the_bonnet() {
        let _busy = crate::PACE.read();
        for (model, kmh) in [(4, 60.0), (17, 60.0), (8, 90.0)] {
            let wall = Obb::new(vec3(0.0, 2.0, -8.0), vec3(20.0, 4.0, 2.0), Mat3::IDENTITY);
            let mut s = detailed(vec![wall], model, -kmh / 3.6);
            run(&mut s, 2.0);
            report(&mut s, &format!("mur arrière {kmh} km/h {model}"));
            let soft = car(&mut s, 0).soft.as_ref().unwrap();
            assert!(!soft.loose[soft::HOOD] && soft.health > 0.95 && soft.open[soft::REAR]);
        }
    }

    #[test]
    fn detailed_corner_hit_tears_a_wheel() {
        let _busy = crate::PACE.read();
        for (x, kmh) in [(1.0, 50.0), (1.0, 90.0), (1.15, 50.0), (1.15, 80.0), (1.25, 110.0)] {
            let post = Obb::new(vec3(x, 1.0, 8.0), vec3(1.0, 4.0, 1.0), Mat3::IDENTITY);
            let mut s = detailed(vec![post], 4, kmh / 3.6);
            run(&mut s, 2.5);
            report(&mut s, &format!("poteau x={x} {kmh} km/h"));
            assert!(x > 1.0 || kmh < 60.0 || car(&mut s, 0).soft.as_ref().unwrap().wheel_lost(3));
        }
    }

    #[test]
    fn detailed_car_laps_montreal_unharmed() {
        let _busy = crate::PACE.read();
        clean_lap(&crate::track::MONTREAL, crate::track::MONTREAL.line.clone(), 2);
    }

    #[test]
    fn detailed_car_survives_a_jump_and_a_far_away_start() {
        let _busy = crate::PACE.read();
        let mut s = detailed(vec![], 4, 20.0);
        let soft = car(&mut s, 0).soft.as_mut().unwrap();
        soft.pos.iter_mut().for_each(|p| p.y += 0.8);
        run(&mut s, 3.0);
        report(&mut s, "saut de 0,8 m");
        assert!(!car(&mut s, 0).soft.as_ref().unwrap().open.contains(&true) && bent(&mut s) < 0.05);
        let mut s = Sim::new(&crate::track::AUTOBAHN, 1);
        let p = s.track.line[400];
        s.spawn(0, p + Vec3::Y * 0.5, 0.0, Look { model: 7, ..Default::default() });
        car(&mut s, 0).set_physics(2);
        car(&mut s, 0).keys = HANDBRAKE;
        run(&mut s, 3.0);
        report(&mut s, "au loin");
        assert!(car(&mut s, 0).velocity().length() < 0.05 && bent(&mut s) == 0.0);
    }

    #[test]
    fn detailed_cars_crash_into_each_other() {
        let _busy = crate::PACE.read();
        for (kmh, both) in [(60.0, true), (100.0, false)] {
            let mut s = Sim::new(Track::flat(vec![]), 2);
            for i in 0..2 {
                s.spawn(i, vec3(0.0, soft::RIDE, i as f32 * 12.0), 0.0, Look { model: 4 + 2 * i as u8, ..Default::default() });
                if i == 0 || both {
                    car(&mut s, i).set_physics(2);
                }
            }
            launch(car(&mut s, 0), kmh / 3.6);
            run(&mut s, 1.5);
            let (a, b) = (car(&mut s, 0).velocity().z, car(&mut s, 1).velocity().z);
            report(&mut s, &format!("arrière à {kmh} km/h : {a:.1} / {b:.1}"));
            assert!(b > kmh / 3.6 * 0.3 && a < b + 1.0 && (a + b) < kmh / 3.6 * 1.05);
        }
    }

    #[test]
    fn detailed_car_drifts_with_the_throttle() {
        let _busy = crate::PACE.read();
        let mut s = detailed(vec![], 10, 14.0);
        let c = car(&mut s, 0);
        (c.assist, c.keys) = (0.3, THROTTLE | LEFT | NO_TCS);
        let mut most = 0.0f32;
        for _ in 0..180 {
            s.tick();
            let c = car(&mut s, 0);
            most = most.max(forward(&c.pos).angle_between(c.velocity().normalize_or_zero()));
        }
        report(&mut s, &format!("dérive à l'accélérateur : {most:.2} rad"));
        assert!(most > 0.15);
    }

    #[test]
    fn detailed_tick_is_fast() {
        let _busy = crate::PACE.read();
        let mut s = detailed(vec![], 4, 20.0);
        let start = std::time::Instant::now();
        run(&mut s, 5.0);
        let each = start.elapsed().as_secs_f32() * 1000.0 / 300.0;
        println!("un tick : {each:.2} ms");
        assert!(each < 6.0);
    }
}
