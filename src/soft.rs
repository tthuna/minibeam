//! Conduite « Simulation » : carrosserie détaillée, placée d'après la forme de chaque modèle.
//! Des poutres de plusieurs matériaux se plient, les boulons du capot et des pare-chocs lâchent,
//! et chaque roue tient par de vrais bras. Les 40 nœuds de `physics` (l'« ossature ») s'en déduisent :
//! caméra, objets renversés et chocs entre voitures n'ont pas à connaître ce détail.
//! Même repère que `physics` : x à gauche, y au-dessus du plancher, z vers l'avant.

use crate::lamps::Skin;
use crate::physics::{rest_nodes, Obb, GRAVITY, NODES, WHEEL_RADIUS};
use crate::render::{raw_mesh, CAR_TEXTURE};
use crate::track::Track;
use glam::{vec2, vec3, vec4, Mat3, Mat4, Quat, Vec3, Vec4};
use std::ops::Range;
use std::sync::OnceLock;

/// Hauteur du plancher physique au-dessus du sol (RIDE dans build_cars.py).
pub const RIDE: f32 = 0.352;
const AXLE: f32 = 1.3;
pub const MASS: f32 = 1250.0;
/// Masse d'une roue avec son moyeu.
const HUB: f32 = 34.0;

/// Morceaux de la voiture : la caisse, puis ceux qui se détachent.
pub const BODY: usize = 0;
pub const HOOD: usize = 1;
pub const FRONT: usize = 2;
pub const REAR: usize = 3;
pub const PARTS: usize = 4;

/// Contours des pièces d'un modèle, en mètres ; hauteurs au-dessus du sol, x compté du milieu vers le côté.
pub struct Cut {
    model: u8,
    /// Demi-largeur du capot, à deux distances z.
    side: [(f32, f32); 2],
    /// Bord avant et bord arrière du capot, selon x.
    nose: &'static [(f32, f32)],
    cowl: &'static [(f32, f32)],
    /// Haut du pare-chocs avant selon x ; début en z au ras du sol, et pente de la coupe.
    front: &'static [(f32, f32)],
    front_z: (f32, f32),
    /// Haut du pare-chocs arrière, et sa coupe en z.
    rear: (f32, f32),
}

const VOLVO_FRONT: &[(f32, f32)] = &[(0.0, 0.645)];
const CUTS: [Cut; 7] = [
    Cut { model: 4, side: [(0.72, 0.70), (1.85, 0.65)], nose: &[(0.0, 2.135), (0.40, 2.09), (0.66, 1.84)], cowl: &[(0.0, 0.86), (0.7, 0.70)], front: &[(0.0, 0.735), (0.40, 0.735), (0.41, 0.615)], front_z: (1.64, 0.0), rear: (0.70, -1.64) },
    Cut { model: 6, side: [(0.93, 0.73), (1.87, 0.68)], nose: &[(0.0, 2.13), (0.35, 2.11), (0.55, 2.0), (0.68, 1.87)], cowl: &[(0.0, 1.03), (0.73, 0.90)], front: &[(0.0, 0.69), (0.36, 0.66), (0.37, 0.53)], front_z: (1.66, 0.0), rear: (0.595, -1.66) },
    Cut { model: 7, side: [(0.60, 0.745), (1.85, 0.70)], nose: &[(0.0, 2.10), (0.39, 2.09), (0.395, 1.81), (0.72, 1.80)], cowl: &[(0.0, 0.72), (0.74, 0.58)], front: &[(0.0, 0.625)], front_z: (1.92, 0.5), rear: (0.60, -1.73) },
    Cut { model: 8, side: [(0.50, 0.68), (1.62, 0.65)], nose: &[(0.0, 2.0), (0.47, 1.93), (0.485, 1.62), (0.7, 1.58)], cowl: &[(0.0, 0.74), (0.68, 0.50)], front: &[(0.0, 0.60)], front_z: (1.74, 0.0), rear: (0.61, -1.74) },
    Cut { model: 10, side: [(0.90, 0.735), (1.77, 0.66)], nose: &[(0.0, 2.01), (0.370, 2.0), (0.375, 1.765), (0.7, 1.76)], cowl: &[(0.0, 0.88), (0.74, 0.66)], front: &[(0.0, 0.65), (0.38, 0.65), (0.66, 0.615)], front_z: (1.81, 0.0), rear: (0.67, -1.93) },
    Cut { model: 16, side: [(0.90, 0.735), (2.03, 0.65)], nose: &[(0.0, 2.13), (0.65, 2.07)], cowl: &[(0.0, 1.005), (0.4, 1.0), (0.73, 0.90)], front: VOLVO_FRONT, front_z: (1.77, 0.0), rear: (0.655, -1.93) },
    Cut { model: 17, side: [(0.90, 0.735), (1.98, 0.65)], nose: &[(0.0, 2.08), (0.65, 2.02)], cowl: &[(0.0, 1.005), (0.4, 1.0), (0.73, 0.90)], front: VOLVO_FRONT, front_z: (1.75, 0.0), rear: (0.655, -1.93) },
];

/// Ligne brisée, prolongée à plat aux deux bouts.
fn along(line: &[(f32, f32)], x: f32) -> f32 {
    let k = line.partition_point(|p| p.0 <= x);
    match (k.checked_sub(1).map(|k| line[k]), line.get(k)) {
        (Some(a), Some(b)) => a.1 + (b.1 - a.1) * (x - a.0) / (b.0 - a.0),
        (Some(a), None) => a.1,
        (None, b) => b.map_or(0.0, |b| b.1),
    }
}

impl Cut {
    pub fn of(model: u8) -> Option<&'static Cut> {
        CUTS.iter().find(|c| c.model == model)
    }

    /// Distances signées aux bords d'une pièce : toutes positives à l'intérieur.
    pub fn edges(&self, part: usize, p: Vec3) -> [f32; 4] {
        let (x, y) = (p.x.abs(), p.y + RIDE);
        match part {
            HOOD => [along(&self.side, p.z) - x, along(self.nose, x) - p.z, p.z - along(self.cowl, x), y - 0.60],
            FRONT => [along(self.front, x) - y, p.z - self.front_z.0 - self.front_z.1 * (y - 0.3).max(0.0), 1.0, 1.0],
            _ => [self.rear.0 - y, self.rear.1 - p.z, 1.0, 1.0],
        }
    }

    /// Fond du compartiment moteur : z arrière et avant, demi-largeur ; et plans des coupes de pare-chocs.
    pub fn bay(&self) -> (f32, f32, f32) {
        (along(self.cowl, 0.6), along(self.nose, 0.3), along(&self.side, 1.8))
    }

    pub fn bumpers(&self) -> [(f32, f32); 2] {
        [(self.front_z.0, along(self.front, 0.5)), (self.rear.1, self.rear.0)]
    }
}

pub fn exists(model: u8) -> bool {
    Cut::of(model).is_some()
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    /// Tôle ou châssis : se plie sans rompre.
    Metal,
    /// Appui : ne fait que repousser.
    Prop,
    /// Boulon d'une attache, qui cède avec tout son groupe.
    Bolt(u8),
    /// Bras de suspension d'une roue.
    Arm(u8),
}

#[derive(Clone, Copy)]
struct Beam {
    a: u16,
    b: u16,
    kind: Kind,
    stiff: f32,
    damp: f32,
    strength: f32,
    rest: f32,
    original: f32,
}

/// Attaches d'une pièce : (pièce, loquet du capot).
#[derive(Clone, Copy)]
struct Mount {
    part: usize,
    latch: bool,
}

struct Strut {
    /// Rotules basse et haute du moyeu, sommet de l'amortisseur, puis points bas du châssis derrière et devant l'essieu.
    low: usize,
    high: usize,
    tower: usize,
    rail: [usize; 2],
    length: f32,
}

/// Structure d'un modèle, calculée une fois d'après son dessin.
pub struct Template {
    pub rest: Vec<Vec3>,
    mass: Vec<f32>,
    /// Nœuds de chaque morceau ; les moyeux viennent après.
    pub parts: [Range<usize>; PARTS],
    beams: Vec<Beam>,
    mounts: Vec<Mount>,
    struts: [Strut; 4],
    /// Chaque nœud de l'ossature : mélange de nœuds de la caisse, exact pour tout mouvement d'ensemble.
    cage: Vec<Vec<(usize, f32)>>,
    /// Traverse avant et cloison du moteur : leur rapprochement mesure les dégâts.
    crush: [Vec<usize>; 2],
    /// Avancée du centre de gravité.
    balance: f32,
}

#[derive(Clone, Copy, PartialEq)]
enum Metal {
    Frame,
    Skin,
    Roof,
    Engine,
    Panel,
}

struct Builder {
    rest: Vec<Vec3>,
    metal: Vec<Metal>,
    /// Tranche de caisse de chaque nœud.
    slice: Vec<i32>,
    beams: Vec<Beam>,
}

impl Builder {
    fn node(&mut self, p: Vec3, metal: Metal, slice: i32) -> usize {
        self.rest.push(p);
        self.metal.push(metal);
        self.slice.push(slice);
        self.rest.len() - 1
    }

    fn beam(&mut self, a: usize, b: usize, kind: Kind, stiff: f32, damp: f32, strength: f32) {
        let length = self.rest[a].distance(self.rest[b]);
        self.beams.push(Beam { a: a as u16, b: b as u16, kind, stiff, damp, strength, rest: length, original: length });
    }

    /// Relie un nœud à ses `count` plus proches voisins parmi `among`.
    fn bolt(&mut self, from: usize, among: &Range<usize>, count: usize, kind: Kind, stiff: f32, strength: f32) {
        for to in self.nearest(self.rest[from], among, count) {
            self.beam(from, to, kind, stiff, 60.0, strength);
        }
    }

    fn nearest(&self, p: Vec3, among: &Range<usize>, count: usize) -> Vec<usize> {
        let mut all: Vec<usize> = among.clone().filter(|i| self.metal[*i] != Metal::Engine).collect();
        all.sort_by(|a, b| self.rest[*a].distance_squared(p).total_cmp(&self.rest[*b].distance_squared(p)));
        all.truncate(count);
        all
    }
}

/// Mélange de nœuds qui redonne exactement `p` pour tout déplacement affine.
fn blend(p: Vec3, near: &[usize], rest: &[Vec3]) -> Vec<(usize, f32)> {
    let row = |i: usize| (rest[i] - p).extend(1.0);
    let weight = |i: usize| (rest[i].distance_squared(p) + 0.02).recip().powi(2);
    let mut m = Mat4::from_diagonal(vec4(1e-4, 1e-4, 1e-4, 1e-7));
    for &i in near {
        let (q, w) = (row(i), weight(i));
        m += Mat4::from_cols(q * q.x, q * q.y, q * q.z, q * q.w) * w;
    }
    let k = m.inverse() * Vec4::W;
    let raw: Vec<(usize, f32)> = near.iter().map(|&i| (i, weight(i) * row(i).dot(k))).collect();
    let total: f32 = raw.iter().map(|r| r.1).sum();
    raw.into_iter().map(|(i, w)| (i, w / total)).collect()
}

fn build(model: u8) -> Template {
    let cut = Cut::of(model).expect("voiture simulée");
    let (v, i, groups) = raw_mesh(model as usize);
    let &(_, first, count) = groups.iter().find(|g| g.0 == CAR_TEXTURE).expect("carrosserie");
    let skin = Skin { vertices: &v, indices: &i[first as usize..(first + count) as usize] };
    // Mesures sur le dessin, hauteurs comptées du plancher
    let top = |x: f32, z: f32| skin.reach(vec2(x, z), |p| vec2(p.x, p.z), |p| p.y);
    let wide = |y: f32, z: f32| skin.reach(vec2(y, z), |p| vec2(p.y, p.z), |p| p.x).unwrap_or(0.82).clamp(0.70, 0.95);
    let ahead = |x: f32, y: f32, s: f32| skin.reach(vec2(x, y), |p| vec2(p.x, p.y), |p| p.z * s).unwrap_or(2.1).clamp(1.95, 2.25) * s;
    let high = |h: f32| h - RIDE;
    let mut b = Builder { rest: vec![], metal: vec![], slice: vec![], beams: vec![] };

    // --- Caisse : treize tranches
    let (nose, tail) = (ahead(0.0, high(0.50), 1.0) - 0.20, ahead(0.0, high(0.50), -1.0) + 0.20);
    let slices = [tail, -1.80, -1.55, -1.05, -0.65, -0.25, 0.15, 0.55, 0.85, 1.05, 1.55, 1.80, nose];
    let mut rails = [[0; 2]; 13];
    for (s, z) in slices.into_iter().enumerate() {
        let (bay, cabin, id) = (z > 0.9, (-1.0..0.7).contains(&z), s as i32);
        for (k, side) in [-1.0f32, 1.0].into_iter().enumerate() {
            rails[s][k] = b.node(vec3(0.40 * side, high(0.25), z), Metal::Frame, id);
            b.node(vec3((wide(high(0.42), z) - 0.05) * side, high(0.31), z), Metal::Frame, id);
            b.node(vec3(wide(high(0.62), z) * side, high(0.62), z), Metal::Skin, id);
            let x = if bay || cabin { 0.73 } else { 0.62 };
            // Sous les vitres, le haut de porte ; ailleurs, le bord du capot ou du coffre
            let y = if cabin { high(0.92) } else { top(x, z).unwrap_or(high(0.85)).min(high(1.0)) };
            b.node(vec3(x * side, y, z), Metal::Skin, id);
        }
        if s == 12 {
            b.node(vec3(0.0, high(0.62), z), Metal::Frame, id);
            b.node(vec3(0.0, high(0.28), z), Metal::Frame, id);
        } else if !bay && !cabin {
            b.node(vec3(0.0, top(0.0, z).unwrap_or(high(0.9)).min(high(1.05)), z), Metal::Skin, id);
        }
        if z < 0.5 {
            if let Some(y) = top(0.0, z).filter(|y| *y > high(1.17)) {
                for x in [-0.50, 0.0, 0.50] {
                    b.node(vec3(x, top(x, z).unwrap_or(y).max(high(1.1)), z), Metal::Roof, id);
                }
            }
        }
    }
    // Points d'attache des suspensions : bras hauts, puis sommets d'amortisseur
    let mut mounts_high = [[0; 2]; 4];
    let mut towers = [0; 4];
    for w in 0..4 {
        let (side, z) = (if w % 2 == 1 { 1.0 } else { -1.0 }, if w < 2 { -AXLE } else { AXLE });
        for (k, dz) in [-0.25, 0.25].into_iter().enumerate() {
            mounts_high[w][k] = b.node(vec3(0.40 * side, high(0.50), z + dz), Metal::Frame, -1);
        }
        towers[w] = b.node(vec3(0.55 * side, high(0.77), z), Metal::Frame, -1);
    }
    let shell = 0..b.rest.len();
    for (x, y, z) in [(-0.17, 0.36, 1.05), (0.17, 0.36, 1.05), (-0.17, 0.66, 1.05), (0.17, 0.66, 1.05), (-0.17, 0.36, 1.55), (0.17, 0.36, 1.55), (-0.17, 0.62, 1.55), (0.17, 0.62, 1.55)] {
        b.node(vec3(x, high(y), z), Metal::Engine, -2);
    }
    let body = 0..b.rest.len();
    for p in body.clone() {
        for q in p + 1..body.end {
            let (sp, sq, length) = (b.slice[p], b.slice[q], b.rest[p].distance(b.rest[q]));
            let (mp, mq) = (b.metal[p], b.metal[q]);
            let engines = (mp == Metal::Engine) as u8 + (mq == Metal::Engine) as u8;
            let linked = match engines {
                2 => true,
                // Supports du moteur
                1 => length < 0.42,
                _ if sp < 0 || sq < 0 => length < 0.80,
                _ => sp == sq || (sp - sq).abs() == 1 && length < 1.05,
            };
            if !linked {
                continue;
            }
            // Habitacle rigide, extrémités qui s'écrasent
            let z = (b.rest[p].z + b.rest[q].z) * 0.5;
            let end = ((z.abs() - 0.80) / 0.9).clamp(0.0, 1.0);
            let (stiff, strength) = match (mp, mq) {
                (Metal::Engine, Metal::Engine) => (3.0e6, 400_000.0),
                (Metal::Engine, _) | (_, Metal::Engine) => (6.0e5, 14_000.0),
                (Metal::Frame, Metal::Frame) => (1.8e6, 70_000.0 - 52_000.0 * end),
                (Metal::Roof, _) | (_, Metal::Roof) => (5.0e5, 11_000.0),
                (Metal::Frame, _) | (_, Metal::Frame) => (9.0e5, 24_000.0 - 17_500.0 * end),
                _ => (6.0e5, 14_000.0 - 10_500.0 * end),
            };
            b.beam(p, q, Kind::Metal, stiff, 170.0, strength);
        }
    }

    // --- Pièces boulonnées
    let mut mounts: Vec<Mount> = vec![];
    let panel = |b: &mut Builder, first: usize| {
        for p in first..b.rest.len() {
            for q in p + 1..b.rest.len() {
                if b.rest[p].distance(b.rest[q]) < 0.95 {
                    b.beam(p, q, Kind::Metal, 1.0e5, 22.0, 1_500.0);
                }
            }
        }
    };
    let first = b.rest.len();
    let hood_z = |k: usize, x: f32| {
        let (back, front) = (along(cut.cowl, x) + 0.04, along(cut.nose, x) - 0.04);
        back + (front - back) * k as f32 / 3.0
    };
    for k in 0..4 {
        for t in [-1.0f32, 0.0, 1.0] {
            // Les bords suivent le contour ; l'avant reste entre les phares
            let x = (along(&cut.side, hood_z(k, 0.3)) - 0.05).min(if k == 3 { 0.36 } else { 1.0 });
            let z = hood_z(k, if k == 3 { 0.36 } else { x * t.abs() });
            b.node(vec3(x * t, top(x * t, z).unwrap_or(high(0.85)), z), Metal::Panel, -3);
        }
    }
    // Armature sous la tôle : à plat, elle s'affaisserait entre ses attaches
    for k in 0..3 {
        let (a, c) = (b.rest[first + 1 + k * 3], b.rest[first + 4 + k * 3]);
        b.node((a + c) * 0.5 - Vec3::Y * 0.15, Metal::Panel, -3);
    }
    let hood = first..b.rest.len();
    panel(&mut b, first);
    // Deux charnières, un loquet, et les bords posés sur les ailes
    for (nodes, latch) in [(vec![first], false), (vec![first + 2], false), (vec![first + 10], true)] {
        let id = mounts.len() as u8;
        mounts.push(Mount { part: HOOD, latch });
        for n in nodes {
            b.bolt(n, &shell, 4, Kind::Bolt(id), 1.6e5, if latch { 4_000.0 } else { 12_000.0 });
        }
    }
    for n in [1, 3, 5, 6, 8, 9, 11] {
        b.bolt(first + n, &shell, 2, Kind::Prop, 5.0e4, 900.0);
    }

    let mut bumpers = vec![];
    for (part, s) in [(FRONT, 1.0f32), (REAR, -1.0)] {
        let first = b.rest.len();
        let (limit, roof) = if part == FRONT { (cut.front_z.0, along(cut.front, 0.6)) } else { (-cut.rear.1, cut.rear.0) };
        let rows = [0.31, roof - 0.07];
        for h in rows {
            for x in [-0.62, -0.32, 0.0, 0.32, 0.62f32] {
                let z = ahead(x, high(h), s);
                b.node(vec3(x, high(h), z), Metal::Panel, -4);
            }
            for side in [-1.0, 1.0] {
                let z = (limit + 0.10).min(1.95) * s;
                b.node(vec3(wide(high(h), z) * side, high(h), z), Metal::Panel, -4);
            }
        }
        let z = b.rest[first + 2].z;
        b.node(vec3(0.0, high(0.44), z - 0.28 * s), Metal::Panel, -4);
        panel(&mut b, first);
        // Attaches aux longerons, puis aux ailes
        for pair in [[1, 8], [3, 10], [5, 12], [6, 13]] {
            let id = mounts.len() as u8;
            mounts.push(Mount { part, latch: false });
            for n in pair {
                b.bolt(first + n, &shell, 3, Kind::Bolt(id), 1.2e5, if model >= 16 { 5_000.0 } else { 3_300.0 });
            }
        }
        bumpers.push(first..b.rest.len());
    }

    // --- Moyeux et bras
    let hubs = b.rest.len();
    let struts = std::array::from_fn(|w| {
        let (side, z) = (if w % 2 == 1 { 1.0 } else { -1.0 }, if w < 2 { -AXLE } else { AXLE });
        let low = b.node(vec3(0.68 * side, high(0.20), z), Metal::Engine, -5);
        let up = b.node(vec3(0.68 * side, high(0.50), z), Metal::Engine, -5);
        let s = if w < 2 { [2, 3] } else { [9, 10] };
        let rail = s.map(|s: usize| rails[s][w % 2]);
        for (a, ends) in [(low, rail), (up, mounts_high[w])] {
            for e in ends {
                b.beam(a, e, Kind::Arm(w as u8), 3.0e6, 900.0, 26_000.0);
            }
        }
        b.beam(low, up, Kind::Metal, 4.0e6, 900.0, 1e9);
        Strut { low, high: up, tower: towers[w], rail, length: b.rest[low].distance(b.rest[towers[w]]) }
    });

    // --- Masses : 1 250 kg, un peu plus à l'avant
    let mut mass: Vec<f32> = b.metal.iter().map(|m| match m {
        Metal::Frame => 9.0,
        Metal::Skin => 5.5,
        Metal::Roof => 4.0,
        Metal::Engine => 24.0,
        Metal::Panel => 1.1,
    }).collect();
    mass[hubs..].fill(HUB / 2.0);
    let whole = |m: &[f32], f: &dyn Fn(usize) -> f32| m.iter().enumerate().map(|(i, m)| m * f(i)).sum::<f32>();
    const BALANCE: f32 = 0.05;
    let rest = &b.rest;
    // La tôle porte ce qui manque au total, plus lourde d'un côté pour équilibrer la voiture
    let shell_mass: f32 = mass[shell.clone()].iter().sum();
    let fixed: f32 = mass.iter().sum::<f32>() - shell_mass;
    let scale = (MASS - fixed) / shell_mass;
    mass[shell.clone()].iter_mut().for_each(|m| *m *= scale);
    let (m1, m2) = (shell.clone().map(|i| mass[i] * rest[i].z).sum::<f32>(), shell.clone().map(|i| mass[i] * rest[i].z * rest[i].z).sum::<f32>());
    let missing = BALANCE * MASS - whole(&mass, &|i| rest[i].z);
    let mean = m1 / (MASS - fixed);
    let tilt = missing / (m2 - m1 * mean);
    shell.clone().for_each(|i| mass[i] *= 1.0 + tilt * (rest[i].z - mean));
    let balance = whole(&mass, &|i| rest[i].z) / MASS;

    let cage = rest_nodes().into_iter().map(|p| blend(p, &b.nearest(p, &shell, 12), &b.rest)).collect();
    let pick = |s: i32| shell.clone().filter(|i| b.slice[*i] == s).collect::<Vec<_>>();
    let crush = [pick(12), pick(8)];
    let [front, rear] = [bumpers[0].clone(), bumpers[1].clone()];
    Template { mass, parts: [body, hood, front, rear], beams: b.beams, mounts, struts, cage, crush, balance, rest: b.rest }
}

impl Template {
    /// Nombre de nœuds, moyeux exclus.
    pub fn count(&self) -> usize {
        self.parts[REAR].end
    }
}

pub fn template(model: u8) -> Option<&'static Template> {
    static ALL: [OnceLock<Template>; CUTS.len()] = [const { OnceLock::new() }; CUTS.len()];
    let k = CUTS.iter().position(|c| c.model == model)?;
    Some(ALL[k].get_or_init(|| build(model)))
}

/// Roue arrachée : un disque qui roule, ralentit et finit à plat.
#[derive(Clone, Copy)]
struct Stray {
    velocity: Vec3,
    still: f32,
}

/// Pneu : vitesse de la roue, et déformation de la gomme en long et en travers, en mètres.
#[derive(Clone, Copy, Default)]
pub struct Tyre {
    pub spin: f32,
    pub bend: (f32, f32),
}

pub struct Soft {
    pub model: &'static Template,
    pub pos: Vec<Vec3>,
    pub vel: Vec<Vec3>,
    pub force: Vec<Vec3>,
    beams: Vec<Beam>,
    /// Attaches encore en place.
    held: Vec<bool>,
    /// Pièces : loquet ouvert ou détachées ; temps d'immobilité de celles-ci.
    pub open: [bool; PARTS],
    pub loose: [bool; PARTS],
    still: [f32; PARTS],
    pub tyres: [Tyre; 4],
    strays: [Option<Stray>; 4],
    /// Centre et axe de chaque roue, vers l'extérieur de la voiture.
    pub hubs: [Vec3; 4],
    pub axles: [Vec3; 4],
    /// Part de la puissance qui reste au moteur.
    pub health: f32,
}

/// Repère d'une roue simulée.
pub struct Corner {
    pub forward: Vec3,
    pub up: Vec3,
    pub velocity: Vec3,
}

impl Soft {
    /// Voiture neuve, posée dans le repère donné.
    pub fn new(model: &'static Template, frame: Mat4, velocity: Vec3) -> Self {
        let pos: Vec<Vec3> = model.rest.iter().map(|p| frame.transform_point3(*p)).collect();
        let out = |w: usize| frame.transform_vector3(Vec3::X * if w % 2 == 1 { 1.0 } else { -1.0 });
        Soft {
            vel: vec![velocity; pos.len()],
            force: vec![Vec3::ZERO; pos.len()],
            beams: model.beams.clone(),
            held: vec![true; model.mounts.len()],
            open: [false; PARTS],
            loose: [false; PARTS],
            still: [0.0; PARTS],
            tyres: [Tyre::default(); 4],
            strays: [None; 4],
            hubs: std::array::from_fn(|w| (pos[model.struts[w].low] + pos[model.struts[w].high]) * 0.5 + out(w) * 0.05),
            axles: std::array::from_fn(out),
            health: 1.0,
            pos,
            model,
        }
    }

    /// Position et vitesse de l'ossature.
    pub fn cage(&self, pos: &mut [Vec3; NODES], vel: &mut [Vec3; NODES]) {
        for ((p, v), mix) in pos.iter_mut().zip(vel).zip(&self.model.cage) {
            (*p, *v) = mix.iter().fold((Vec3::ZERO, Vec3::ZERO), |(p, v), &(i, w)| (p + self.pos[i] * w, v + self.vel[i] * w));
        }
    }

    /// Force reçue par un nœud de l'ossature.
    pub fn press(&mut self, node: usize, force: Vec3) {
        for &(i, w) in &self.model.cage[node] {
            self.force[i] += force * w;
        }
    }

    pub fn wheel_lost(&self, w: usize) -> bool {
        self.strays[w].is_some()
    }

    /// Nombre de nœuds, moyeux exclus.
    pub fn shell(&self) -> usize {
        self.model.parts[REAR].end
    }

    /// Remet en mouvement un morceau immobile qu'on vient de toucher.
    pub fn wake(&mut self, node: usize) {
        for (still, r) in self.still.iter_mut().zip(&self.model.parts) {
            if r.contains(&node) {
                *still = 0.0;
            }
        }
    }

    pub fn mass(&self, i: usize) -> f32 {
        self.model.mass[i]
    }

    fn asleep(&self, part: usize) -> bool {
        self.loose[part] && self.still[part] > 1.0
    }

    /// Ressorts, tôle pliée et boulons qui lâchent.
    pub fn beam_forces(&mut self) {
        let mut broken: Option<u8> = None;
        let asleep: [bool; PARTS] = std::array::from_fn(|k| self.asleep(k));
        let parts = &self.model.parts;
        for b in &mut self.beams {
            let (i, j) = (b.a as usize, b.b as usize);
            if asleep.iter().zip(parts).any(|(s, r)| *s && r.contains(&i)) {
                continue;
            }
            let d = self.pos[j] - self.pos[i];
            let len = d.length().max(1e-4);
            let dir = d / len;
            let mut f = b.stiff * (len - b.rest);
            let mut damp = b.damp;
            if b.kind == Kind::Prop && f > 0.0 {
                continue;
            }
            // Le métal plié durcit : il faut de plus en plus de force pour l'écraser davantage
            let strain = (b.rest / b.original - 1.0).abs();
            let strength = b.strength * (1.0 + 2.8 * strain);
            if f.abs() > strength {
                let rest = len - strength * f.signum() / b.stiff;
                b.rest = rest.clamp(b.original * 0.25, b.original * 1.5);
                f = (b.stiff * (len - b.rest)).clamp(-3.0 * strength, 3.0 * strength);
                damp *= 2.5; // la tôle qui se plie absorbe le choc au lieu de le rendre
                let stretch = b.rest / b.original;
                match b.kind {
                    // Un boulon ne suit que quelques centimètres ; les charnières plient un peu plus
                    Kind::Bolt(g) if (b.rest - b.original).abs() > if g < 2 { 0.03 } else { 0.018 } => broken = Some(g),
                    Kind::Arm(w) if !(0.80..1.17).contains(&stretch) => broken = Some(100 + w),
                    _ => {}
                }
            }
            // Une tôle froissée ne rend presque rien de ce qu'elle a encaissé
            let rate = (self.vel[j] - self.vel[i]).dot(dir);
            if strain > 0.01 && f * rate < 0.0 {
                f *= 1.0 - 0.75 * (rate.abs() / 0.5).min(1.0);
            }
            f += damp * rate;
            self.force[i] += dir * f;
            self.force[j] -= dir * f;
        }
        match broken {
            Some(w) if w >= 100 => self.lose_wheel((w - 100) as usize),
            Some(g) => self.unbolt(g as usize),
            None => {}
        }
    }

    fn unbolt(&mut self, mount: usize) {
        self.held[mount] = false;
        self.beams.retain(|b| b.kind != Kind::Bolt(mount as u8));
        let part = self.model.mounts[mount].part;
        let left = self.model.mounts.iter().zip(&self.held).filter(|(m, h)| m.part == part && **h).count();
        // Un pare-chocs qui ne tient plus que par un bout pend ; le capot s'ouvre dès que son loquet cède
        self.open[part] |= part != HOOD || self.model.mounts[mount].latch || left == 0;
        if left == 0 {
            self.loose[part] = true;
            let range = self.model.parts[part].clone();
            self.beams.retain(|b| b.kind != Kind::Prop || !range.contains(&(b.a as usize)));
        }
    }

    pub fn lose_wheel(&mut self, w: usize) {
        let s = &self.model.struts[w];
        let (low, high) = (s.low as u16, s.high as u16);
        self.beams.retain(|b| ![b.a, b.b].iter().any(|n| *n == low || *n == high));
        let velocity = (self.vel[s.low] + self.vel[s.high]) * 0.5;
        self.strays[w] = Some(Stray { velocity: velocity.clamp_length_max(60.0) + self.axles[w] * 1.5, still: 0.0 });
    }

    /// Repère d'une roue ; `None` si elle est arrachée. `steer` : braquage demandé.
    pub fn corner(&mut self, w: usize, steer: f32) -> Option<Corner> {
        if self.strays[w].is_some() {
            return None;
        }
        let s = &self.model.struts[w];
        let up = (self.pos[s.high] - self.pos[s.low]).normalize_or(Vec3::Y);
        let rail = self.pos[s.rail[1]] - self.pos[s.rail[0]];
        let straight = (rail - up * rail.dot(up)).normalize_or(Vec3::Z);
        let side = if w % 2 == 1 { 1.0 } else { -1.0 };
        // Un bras plié met la roue de travers
        let mut bent = [0.0; 2];
        for b in self.beams.iter().filter(|b| b.kind == Kind::Arm(w as u8) && b.a as usize == s.low) {
            bent[(b.b as usize == s.rail[1]) as usize] = b.rest - b.original;
        }
        let angle = steer + ((bent[0] - bent[1]) * 2.2 * side).clamp(-0.6, 0.6);
        let forward = straight * angle.cos() + up.cross(straight) * angle.sin();
        self.axles[w] = up.cross(forward) * side;
        self.hubs[w] = self.pos[s.low] + up * 0.13 + self.axles[w] * 0.05;
        Some(Corner { forward, up, velocity: (self.vel[s.low] * 0.57) + self.vel[s.high] * 0.43 })
    }

    /// Enfoncement d'un amortisseur depuis sa position à l'arrêt, et sa vitesse.
    pub fn travel(&self, w: usize) -> (f32, f32) {
        let s = &self.model.struts[w];
        let d = self.pos[s.tower] - self.pos[s.low];
        let len = d.length().max(0.05);
        (s.length - len, -(self.vel[s.tower] - self.vel[s.low]).dot(d / len))
    }

    /// Poussée de l'amortisseur entre la roue et la caisse.
    pub fn suspend(&mut self, w: usize, force: f32) {
        let s = &self.model.struts[w];
        let f = (self.pos[s.tower] - self.pos[s.low]).normalize_or_zero() * force;
        self.force[s.tower] += f;
        self.force[s.low] -= f;
    }

    /// Poids posé à l'arrêt sur un amortisseur, roue déduite.
    pub fn sprung(&self, w: usize) -> f32 {
        let share = 0.5 + self.model.balance / (2.0 * AXLE) * if w < 2 { -1.0 } else { 1.0 };
        MASS * 0.5 * share * GRAVITY - HUB * GRAVITY
    }

    /// Force appliquée en un point de la roue, reprise par les deux rotules du moyeu.
    pub fn grip(&mut self, w: usize, force: Vec3, at: Vec3) {
        let s = &self.model.struts[w];
        let post = self.pos[s.high] - self.pos[s.low];
        let height = post.length().max(0.05);
        let moment = (at - self.pos[s.low]).cross(force);
        let top = moment.cross(post / height) / height;
        self.force[s.high] += top;
        self.force[s.low] += force - top;
    }

    /// Roue qui touche un obstacle par le flanc ou par la bande de roulement.
    pub fn bump(&mut self, w: usize, forward: Vec3, near: &[Obb]) {
        let hub = self.hubs[w];
        for at in [hub + self.axles[w] * 0.11, hub + forward * 0.29, hub - forward * 0.29] {
            for (n, depth) in near.iter().filter_map(|b| b.penetration(at)) {
                let s = &self.model.struts[w];
                let inward = ((self.vel[s.low] + self.vel[s.high]) * 0.5).dot(n);
                let f = (depth * 700_000.0 - inward.min(0.0) * 9_000.0).min(140_000.0);
                self.grip(w, n * f, at);
            }
        }
    }

    /// Air sur un capot ouvert : il se soulève, puis se rabat vers le pare-brise.
    fn wind(&mut self) {
        if !self.open[HOOD] || self.loose[HOOD] {
            return;
        }
        let r = self.model.parts[HOOD].clone();
        let at = |k: usize| self.pos[r.start + k];
        let n = (at(9) - at(0)).cross(at(2) - at(0)).normalize_or_zero();
        let v = self.vel[r.start + 4];
        let lift = n * (0.17 * v.length_squared() - 0.78 * n.dot(v) * v.length());
        let count = r.len() as f32;
        r.for_each(|i| self.force[i] += lift.clamp_length_max(4_000.0) / count);
    }

    /// Avance d'un pas : pesanteur, air, sol et obstacles. `cells` : volumes de la voiture, qui repoussent ses morceaux.
    pub fn integrate(&mut self, track: &Track, near: &[Obb], cells: &[Obb; 6], base: Vec3, dt: f32) {
        self.wind();
        let model = self.model;
        for (part, range) in model.parts.iter().enumerate() {
            if self.asleep(part) {
                range.clone().for_each(|i| self.force[i] = Vec3::ZERO);
                continue;
            }
            let free = part != BODY && self.open[part];
            let mut fastest = 0.0f32;
            for i in range.clone() {
                let m = model.mass[i];
                let drag = self.vel[i] * self.vel[i].length() * (0.42 / MASS) * if self.loose[part] { 12.0 } else { 1.0 };
                self.vel[i] += (self.force[i] / m - drag - Vec3::Y * GRAVITY) * dt;
                self.pos[i] += self.vel[i] * dt;
                self.force[i] = Vec3::ZERO;
                let (h, n) = track.ground(self.pos[i].x + base.x, self.pos[i].z + base.z);
                if self.pos[i].y < h {
                    self.touch(i, n, (h - self.pos[i].y) * n.y);
                }
                for b in near {
                    if let Some((n, depth)) = b.penetration(self.pos[i]) {
                        self.touch(i, n, depth);
                    }
                }
                if free {
                    // Un morceau libre ne traverse pas la voiture
                    let own = if self.loose[part] { &cells[..] } else { &cells[5..] };
                    for b in own {
                        if let Some((n, depth)) = b.penetration(self.pos[i]) {
                            self.pos[i] += n * depth.min(0.003);
                            let inward = (self.vel[i] - self.vel[model.parts[BODY].start]).dot(n);
                            self.vel[i] -= n * inward.min(0.0);
                        }
                    }
                }
                fastest = fastest.max(self.vel[i].length_squared());
            }
            if self.loose[part] {
                self.still[part] = if fastest < 0.05 { self.still[part] + dt } else { 0.0 };
            }
        }
        for (w, s) in model.struts.iter().enumerate() {
            for i in [s.low, s.high] {
                if self.strays[w].is_none() {
                    self.vel[i] += (self.force[i] / model.mass[i] - Vec3::Y * GRAVITY) * dt;
                    self.pos[i] += self.vel[i] * dt;
                }
                self.force[i] = Vec3::ZERO;
            }
        }
    }

    /// Contact rigide : sort le nœud, annule la vitesse entrante, frotte.
    fn touch(&mut self, i: usize, n: Vec3, depth: f32) {
        self.pos[i] += n * depth;
        let vn = self.vel[i].dot(n);
        if vn < 0.0 {
            let tangent = self.vel[i] - n * vn;
            let slide = tangent.length().max(1e-6);
            self.vel[i] = tangent * (1.0 - (-vn * 0.4 / slide).min(1.0));
        }
    }

    /// Une fois par tick : roues arrachées, et état du moteur.
    pub fn settle(&mut self, track: &Track, base: Vec3, dt: f32) {
        for w in 0..4 {
            let Some(mut s) = self.strays[w] else { continue };
            if s.still > 1.0 {
                continue;
            }
            let near = if s.velocity.length_squared() > 0.1 { track.near(self.hubs[w] + base) } else { vec![] };
            let (mut p, mut out) = (self.hubs[w], self.axles[w]);
            const STEPS: usize = 6;
            for _ in 0..STEPS {
                let dt = dt / STEPS as f32;
                s.velocity.y -= GRAVITY * dt;
                p += s.velocity * dt;
                let (h, n) = track.ground(p.x + base.x, p.z + base.z);
                let lean = out.dot(n);
                let reach = WHEEL_RADIUS * (1.0 - lean * lean).max(0.0).sqrt() + 0.10 * lean.abs();
                let deep = reach - (p.y - h) * n.y;
                if deep > 0.0 {
                    p += n * deep;
                    let vn = s.velocity.dot(n);
                    if vn < 0.0 {
                        s.velocity -= n * vn * if vn < -1.0 { 1.4 } else { 1.0 };
                    }
                    // Debout, elle roule presque sans frein ; de travers ou à plat, elle frotte
                    let skid = out * s.velocity.dot(out) + (s.velocity - out * s.velocity.dot(out)) * lean.abs();
                    let slow = |v: Vec3, a: f32| v * (1.0 - (a * dt / v.length().max(1e-4)).min(1.0));
                    s.velocity += slow(skid, 6.0) - skid;
                    s.velocity = slow(s.velocity, 0.5);
                    let fall = (1.0 - s.velocity.length() / 5.0).clamp(0.0, 1.0) * (lean.abs() * 9.0 + 0.4) + 0.05;
                    let side = if lean < 0.0 { -1.0 } else { 1.0 };
                    out = (out + (n * side - out * lean.abs()) * fall * dt).normalize_or(n);
                }
                for b in &near {
                    let center = Obb { center: b.center, axes: b.axes, half: b.half.map(|h| h + 0.22), ..*b };
                    if let Some((n, depth)) = center.penetration(p) {
                        p += n * depth;
                        s.velocity -= n * s.velocity.dot(n).min(0.0) * 1.3;
                    }
                }
            }
            s.still = if s.velocity.length() < 0.15 && out.y.abs() > 0.985 { s.still + dt } else { 0.0 };
            (self.hubs[w], self.axles[w], self.strays[w]) = (p, out, Some(s));
        }
        let mean = |at: &[usize], p: &[Vec3]| at.iter().map(|i| p[*i]).sum::<Vec3>() / at.len() as f32;
        let [front, back] = &self.model.crush;
        let length = |p: &[Vec3]| mean(front, p).distance(mean(back, p));
        let crushed = length(&self.model.rest) - length(&self.pos);
        self.health = self.health.min(1.0 - ((crushed - 0.22) / 0.55).clamp(0.0, 0.85));
        // L'avant écrasé déforme le loquet du capot, puis les deux supports du pare-chocs
        for (k, mount) in self.model.mounts.iter().enumerate() {
            let limit = match mount.part {
                HOOD if mount.latch => 0.40,
                FRONT => 0.34 + 0.26 * (k % 2) as f32,
                _ => f32::MAX,
            };
            if self.held[k] && crushed > limit {
                self.unbolt(k);
            }
        }
    }

    pub fn shift(&mut self, by: Vec3) {
        self.pos.iter_mut().chain(&mut self.hubs).for_each(|p| *p += by);
    }

    /// Ce que l'affichage et les autres joueurs doivent savoir. `frame` : repère de la caisse, dans le monde.
    pub fn state(&self, frame: Mat4, base: Vec3) -> SoftState {
        let mut state = SoftState { delta: vec![Vec3::ZERO; self.model.parts[REAR].end], health: self.health, ..Default::default() };
        let inverse = frame.inverse();
        for (part, range) in self.model.parts.iter().enumerate() {
            let own = (part != BODY && self.open[part]).then(|| pose(&self.model.rest[range.clone()], &self.pos[range.clone()]));
            let back = match own {
                Some((p, q)) => {
                    let world = Mat4::from_rotation_translation(q, p + base);
                    state.place[part] = Some(if self.loose[part] {
                        Place { loose: true, at: p + base, turn: q }
                    } else {
                        let (_, turn, at) = (inverse * world).to_scale_rotation_translation();
                        Place { loose: false, at, turn }
                    });
                    world.inverse()
                }
                None => inverse,
            };
            for i in range.clone() {
                state.delta[i] = back.transform_point3(self.pos[i] + base) - self.model.rest[i];
            }
        }
        // Axes des roues tenues, vus de la caisse ; ceux des autres, dans le monde
        for w in 0..4 {
            state.lost[w] = self.wheel_lost(w);
            state.axles[w] = if state.lost[w] { self.axles[w] } else { inverse.transform_vector3(self.axles[w]) };
        }
        state
    }

    #[cfg(test)]
    pub fn bent(&self) -> f32 {
        self.beams.iter().filter(|b| b.kind == Kind::Metal).map(|b| (b.rest - b.original).abs()).fold(0.0, f32::max)
    }
}

/// Repère qui amène au mieux les points au repos sur les points actuels.
pub fn pose(rest: &[Vec3], now: &[Vec3]) -> (Vec3, Quat) {
    let mean = |p: &[Vec3]| p.iter().copied().sum::<Vec3>() / p.len() as f32;
    let (from, to) = (mean(rest), mean(now));
    let mut m = Mat3::from_diagonal(Vec3::splat(1e-5));
    for (r, p) in rest.iter().zip(now) {
        let (r, p) = (*r - from, *p - to);
        m += Mat3::from_cols(p * r.x, p * r.y, p * r.z);
    }
    // Rotation la plus proche (décomposition polaire) ; un morceau écrasé à plat donnerait n'importe quoi
    m *= 1.0 / m.determinant().abs().max(1e-12).cbrt();
    for _ in 0..30 {
        let next = (m + m.inverse().transpose()) * 0.5;
        if !next.is_finite() {
            break;
        }
        m = next;
    }
    let turn = if m.determinant() > 0.0 { Quat::from_mat3(&m).normalize() } else { Quat::IDENTITY };
    let turn = if turn.is_finite() { turn } else { Quat::IDENTITY };
    (to - turn * from, turn)
}

/// Place d'un morceau ouvert ou détaché : dans le monde s'il est détaché, sinon par rapport à la caisse.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Place {
    pub loose: bool,
    pub at: Vec3,
    pub turn: Quat,
}

impl Place {
    pub fn matrix(&self, car: Mat4) -> Mat4 {
        let own = Mat4::from_rotation_translation(self.turn, self.at);
        if self.loose { own } else { car * own }
    }
}

/// Carrosserie détaillée à un instant.
#[derive(Clone, Default, Debug)]
pub struct SoftState {
    /// Écart de chaque nœud à sa place d'origine, dans le repère de son morceau.
    pub delta: Vec<Vec3>,
    pub place: [Option<Place>; PARTS],
    pub axles: [Vec3; 4],
    pub lost: [bool; 4],
    pub health: f32,
}

impl SoftState {
    pub fn lerp(&self, to: &SoftState, t: f32) -> SoftState {
        if self.delta.len() != to.delta.len() {
            return to.clone();
        }
        SoftState {
            delta: self.delta.iter().zip(&to.delta).map(|(a, b)| a.lerp(*b, t)).collect(),
            place: std::array::from_fn(|k| match (self.place[k], to.place[k]) {
                (Some(a), Some(b)) if a.loose == b.loose => Some(Place { loose: b.loose, at: a.at.lerp(b.at, t), turn: a.turn.slerp(b.turn, t) }),
                (_, b) => b,
            }),
            axles: std::array::from_fn(|w| if self.lost[w] == to.lost[w] { self.axles[w].lerp(to.axles[w], t).normalize_or(to.axles[w]) } else { to.axles[w] }),
            ..*to
        }
    }

    /// Écart de la caisse en un point quelconque de son repère, comme le shader.
    pub fn offset(&self, model: u8, at: Vec3) -> Vec3 {
        let Some(t) = template(model).filter(|t| self.delta.len() == t.parts[REAR].end) else { return Vec3::ZERO };
        bind(at, &t.rest, &t.parts[BODY]).iter().map(|&(i, w)| self.delta[i] * w).sum()
    }
}

/// Nœuds qui entraînent un sommet, avec leurs poids. Chaque influence s'éteint avant de changer de voisin :
/// la tôle reste lisse.
pub fn bind(p: Vec3, rest: &[Vec3], nodes: &Range<usize>) -> [(usize, f32); 8] {
    let mut near = [(nodes.start, f32::MAX); 9];
    for i in nodes.clone() {
        let d = rest[i].distance_squared(p);
        if d < near[8].1 {
            let k = near.partition_point(|n| n.1 <= d);
            near[k..].rotate_right(1);
            near[k] = (i, d);
        }
    }
    let far = near[8].1.sqrt().max(1e-3);
    let raw: [(usize, f32); 8] = std::array::from_fn(|k| {
        let d = near[k].1.sqrt();
        (near[k].0, ((far - d).max(0.0) / (far * (d + 0.03))).powi(2) + 1e-9)
    });
    let total: f32 = raw.iter().map(|r| r.1).sum();
    raw.map(|(i, w)| (i, w / total))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn structures_weigh_right_and_follow_the_car() {
        for c in &CUTS {
            let t = template(c.model).unwrap();
            let total: f32 = t.mass.iter().sum();
            println!("{} : {} nœuds, {} poutres, équilibre {:.3}", c.model, t.rest.len(), t.beams.len(), t.balance);
            assert!((total - MASS).abs() < 1.0 && (t.balance - 0.05).abs() < 0.01, "{total} {}", t.balance);
            assert!(t.parts[REAR].end < 256 && t.mass.iter().all(|m| *m > 0.5));
            // L'ossature suit exactement un déplacement d'ensemble
            let frame = Mat4::from_rotation_translation(Quat::from_euler(glam::EulerRot::YXZ, 1.0, 0.3, -0.2), vec3(5.0, 1.0, -3.0));
            let soft = Soft::new(t, frame, Vec3::X);
            let (mut p, mut v) = ([Vec3::ZERO; NODES], [Vec3::ZERO; NODES]);
            soft.cage(&mut p, &mut v);
            for (p, r) in p.iter().zip(rest_nodes()) {
                assert!(p.distance(frame.transform_point3(r)) < 0.02, "{} : {r}", c.model);
            }
            let state = soft.state(frame, Vec3::ZERO);
            assert!(state.delta.iter().all(|d| d.length() < 1e-3) && soft.bent() == 0.0);
        }
    }

    #[test]
    fn a_turned_panel_finds_its_pose() {
        let rest: Vec<Vec3> = (0..9).map(|i| vec3((i % 3) as f32, 0.0, (i / 3) as f32)).chain([vec3(1.0, -0.2, 1.0)]).collect();
        let (at, turn) = (vec3(3.0, 1.0, 2.0), Quat::from_euler(glam::EulerRot::YXZ, 2.0, 1.2, 0.4));
        let now: Vec<Vec3> = rest.iter().map(|p| turn * *p + at).collect();
        let (p, q) = pose(&rest, &now);
        assert!(p.distance(at) < 1e-3 && q.dot(turn).abs() > 0.9999, "{p} {q}");
    }
}
