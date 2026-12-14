//! Phares : emplacement sur chaque voiture, et blocs escamotables découpés dans la carrosserie.

use crate::physics::SPECS;
use crate::render::{Vertex, CAR_TEXTURE};
use glam::{vec2, vec3, Vec2, Vec3};

/// Hauteur du plancher physique au-dessus du sol, longueur, hauteur et largeur des vues dépliées (build_cars.py).
const RIDE: f32 = 0.352;
const LEN: f32 = 4.5;
const TALL: f32 = 1.5;
const WIDE: f32 = 1.8;
/// Matières du shader.
const BODY: u8 = 1;
const GLOW: u8 = 4;
const PLASTIC: u8 = 10;
const PAINT: u8 = 11;

/// Phares d'un modèle, en mètres : x vers le côté, z vers l'avant, hauteur au-dessus du sol.
#[derive(Clone, Copy)]
enum Lamps {
    Fixed { x: f32, height: f32 },
    /// Couvercle de z.0 (charnière) à z.1 et de x.0 à x.1 ; nombre d'optiques rondes, 0 pour une rectangulaire.
    Popup { z: (f32, f32), x: (f32, f32), round: u8 },
    /// Comme Popup, mais tout le bloc se lève : axe `back` en arrière du couvercle, et optique en hauteur dans une
    /// façade noire ; `lens` : largeur et hauteur.
    Pod { z: (f32, f32), x: (f32, f32), back: f32, lens: (f32, f32) },
}
use Lamps::*;

/// Dans l'ordre de physics::SPECS.
const LAMPS: [Lamps; SPECS.len()] = [
    Fixed { x: 0.58, height: 0.65 },                          // Impreza
    Fixed { x: 0.58, height: 0.65 },                          // Impreza Rallye
    Fixed { x: 0.66, height: 0.62 },                          // BRZ
    Fixed { x: 0.52, height: 0.65 },                          // R32
    Fixed { x: 0.60, height: 0.65 },                          // R34
    Pod { z: (1.905, 2.045), x: (0.366, 0.668), back: 0.12, lens: (0.20, 0.14) }, // AE86
    Fixed { x: 0.58, height: 0.65 },                          // Impreza coupé
    Popup { z: (1.60, 1.93), x: (0.40, 0.76), round: 0 },     // RX-7 FC3S
    Popup { z: (1.53, 1.79), x: (0.42, 0.70), round: 1 },     // RX-7 FD3S
    Popup { z: (1.56, 1.86), x: (0.40, 0.74), round: 2 },     // NSX
    Popup { z: (1.60, 1.92), x: (0.42, 0.76), round: 0 },     // 180SX
    Fixed { x: 0.53, height: 0.626 },                         // Sil80
    Fixed { x: 0.51, height: 0.60 },                          // BX
    Fixed { x: 0.55, height: 0.625 },                         // 205
    Fixed { x: 0.55, height: 0.615 },                         // Super 5
    Fixed { x: 0.565, height: 0.652 },                        // Alpina B6
    Fixed { x: 0.465, height: 0.66 },                         // Volvo 240
    Fixed { x: 0.465, height: 0.66 },                         // Volvo 240 break
    Fixed { x: 0.48, height: 0.662 },                         // 190 E Evo II
    Popup { z: (1.52, 1.82), x: (0.42, 0.76), round: 2 },     // F40
    Fixed { x: 0.485, height: 0.545 },                        // 250 GTO
];

pub fn pops_up(model: u8) -> bool {
    matches!(LAMPS[model as usize % LAMPS.len()], Popup { .. } | Pod { .. })
}

/// Milieu du feu arrière gauche, pour son halo.
pub fn tail(model: u8) -> Vec3 {
    // La 250 GTO a ses feux plus bas et plus au centre que les autres
    if model as usize == LAMPS.len() - 1 { vec3(0.52, 0.29, -2.10) } else { vec3(0.66, 0.42, -2.12) }
}

/// Durée complète de l'allumage, sortie des blocs comprise, en secondes.
pub fn duration(model: u8) -> f32 {
    if pops_up(model) { 0.9 } else { 0.12 }
}

/// Ouverture des blocs et éclat des lampes, de 0 à 1, selon l'avancement de l'allumage.
pub fn stage(model: u8, progress: f32) -> (f32, f32) {
    let smooth = |a: f32, b: f32| {
        let t = ((progress - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    // Les lampes s'allument en fin de course, une fois le bloc presque sorti.
    if pops_up(model) { (smooth(0.0, 0.9), smooth(0.7, 1.0)) } else { (0.0, progress) }
}

/// Blocs escamotables des deux côtés, fermés, prêts à dessiner.
pub struct Blocks {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    /// Nombre d'indices du couvercle, en tête : lui seul porte le dessin de la carrosserie.
    pub lid: usize,
    /// Trou dans la carrosserie : z puis x, minimum et maximum.
    pub rect: [f32; 4],
    /// Charnière : hauteur et z ; angle ouvert, en radians.
    pub hinge: Vec2,
    pub angle: f32,
}

pub struct Fitted {
    /// Lampe gauche allumée, dans le repère de la voiture ; la droite est symétrique.
    pub lamp: Vec3,
    pub blocks: Option<Blocks>,
}

/// Triangles de la carrosserie, hors accessoires.
struct Skin<'a> {
    vertices: &'a [Vertex],
    indices: &'a [u32],
}

impl Skin<'_> {
    /// Plus grande coordonnée `out` de la tôle au point donné dans les deux autres axes.
    fn reach(&self, at: Vec2, flat: impl Fn(Vec3) -> Vec2, out: impl Fn(Vec3) -> f32) -> Option<f32> {
        let hits = self.indices.chunks_exact(3).filter_map(|t| {
            let p = [t[0], t[1], t[2]].map(|i| self.vertices[i as usize].pos);
            let [a, b, c] = p.map(&flat);
            let area = (b - a).perp_dot(c - a);
            if area.abs() < 1e-9 {
                return None;
            }
            let (v, w) = ((at - a).perp_dot(c - a) / area, (b - a).perp_dot(at - a) / area);
            let inside = v >= -1e-3 && w >= -1e-3 && v + w <= 1.001;
            inside.then(|| out(p[0]) * (1.0 - v - w) + out(p[1]) * v + out(p[2]) * w)
        });
        hits.reduce(f32::max)
    }
}

/// Rotation qui lève l'avant du bloc ; même calcul dans OBJECT_VS.
fn turn(p: Vec3, hinge: Vec2, angle: f32) -> Vec3 {
    let (sin, cos) = angle.sin_cos();
    let (y, z) = (p.y - hinge.x, p.z - hinge.y);
    vec3(p.x, hinge.x + y * cos + z * sin, hinge.y + z * cos - y * sin)
}

/// Place d'un point du dessus sur la carrosserie dépliée, comme body_uv dans build_cars.py.
fn top_uv(x: f32, z: f32) -> Vec2 {
    vec2((LEN / 2.0 - z) / LEN, (2.0 * TALL + WIDE / 2.0 - x) / (TALL * 3.0 + WIDE))
}

/// Quadrilatères, chacun avec son symétrique de l'autre côté de la voiture.
#[derive(Default)]
struct Shape {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
}

impl Shape {
    fn quad(&mut self, corners: [Vec3; 4], normals: [Vec3; 4], color: [f32; 3], mat: u8, moves: bool) {
        for side in [1.0, -1.0] {
            let base = self.vertices.len() as u32;
            for (p, n) in corners.into_iter().zip(normals) {
                let mut normal = crate::render::normal(vec3(n.x * side, n.y, n.z));
                normal[3] = moves as u16 * 257;
                let [r, g, b] = color.map(|c| (c * 255.0) as u8);
                let pos = vec3(p.x * side, p.y, p.z);
                let uv = if mat == BODY { top_uv(pos.x, pos.z) } else { Vec2::ZERO };
                self.vertices.push(Vertex { pos, uv, normal, color: [r, g, b, mat] });
            }
            self.indices.extend([0, 1, 2, 0, 2, 3].map(|k| base + k));
        }
    }
}

/// Place les phares sur un modèle chargé ; `groups` : (texture, premier indice, nombre).
pub fn fit(model: usize, vertices: &[Vertex], indices: &[u32], groups: &[(u32, i32, i32)]) -> Fitted {
    let &(_, first, count) = groups.iter().find(|g| g.0 == CAR_TEXTURE).expect("carrosserie");
    let skin = Skin { vertices, indices: &indices[first as usize..(first + count) as usize] };
    let (z, x, round, back, pod) = match LAMPS[model] {
        Fixed { x, height } => {
            let y = height - RIDE;
            let front = skin.reach(vec2(x, y), |p| vec2(p.x, p.y), |p| p.z).unwrap_or(2.0);
            return Fitted { lamp: vec3(x, y, front), blocks: None };
        }
        Popup { z, x, round } => (z, x, round, 0.0, None),
        Pod { z, x, back, lens } => (z, x, 0, back, Some(lens)),
    };
    let surface = |x: f32, z: f32| skin.reach(vec2(x, z), |p| vec2(p.x, p.z), |p| p.y).unwrap_or(0.25);
    let middle = (x.0 + x.1) * 0.5;
    let hinge = vec2(surface(middle, z.0 - back), z.0 - back);
    // Assez ouvert pour découvrir une façade de 14 cm, ou celle que demande l'optique, du côté où le capot est le plus haut
    let inner = x.0 + 0.03;
    let shown = |angle: f32| {
        let top = turn(vec3(inner, surface(inner, z.1), z.1), hinge, angle);
        top.y - surface(inner, top.z)
    };
    let wanted = pod.map_or(0.14, |lens| lens.1 + 0.045);
    let widest = if pod.is_some() { 95 } else { 68 };
    let angle = (40..widest).map(|a| a as f32 / 100.0).find(|a| shown(*a) > wanted).unwrap_or(widest as f32 / 100.0);
    let mut shape = Shape::default();

    // Couvercle : la tôle elle-même, avec son dessin
    const N: usize = 8;
    let across = |i: usize| x.0 + (x.1 - x.0) * i as f32 / N as f32;
    let along = |j: usize| z.0 + (z.1 - z.0) * j as f32 / N as f32;
    let lid: Vec<Vec<Vec3>> =
        (0..=N).map(|j| (0..=N).map(|i| vec3(across(i), surface(across(i), along(j)), along(j))).collect()).collect();
    let normal = |p: Vec3| {
        const E: f32 = 0.015;
        let dx = surface(p.x - E, p.z) - surface(p.x + E, p.z);
        let dz = surface(p.x, p.z - E) - surface(p.x, p.z + E);
        vec3(dx, 2.0 * E, dz).normalize()
    };
    for j in 0..N {
        for i in 0..N {
            let corners = [lid[j][i], lid[j][i + 1], lid[j + 1][i + 1], lid[j + 1][i]];
            shape.quad(corners, corners.map(normal), [1.0; 3], BODY, true);
        }
    }
    let lid_indices = shape.indices.len();

    // Le reste est dessiné ouvert, puis replié dans la carrosserie
    let open = |p: Vec3| turn(p, hinge, angle);
    let shut = |p: Vec3| turn(p, hinge, -angle);
    let facing = |n: Vec3| [turn(n, Vec2::ZERO, -angle); 4];
    for (i, out) in [(0, -1.0), (N, 1.0)] {
        for j in 0..N {
            let (a, b) = (open(lid[j][i]), open(lid[j + 1][i]));
            let foot = |p: Vec3| vec3(p.x, (surface(p.x, p.z) - 0.05).min(p.y), p.z);
            shape.quad([a, b, foot(b), foot(a)].map(shut), facing(vec3(out, 0.0, 0.0)), [1.0; 3], PAINT, true);
        }
    }
    if pod.is_some() {
        // L'arrière du bloc quitte la tôle lui aussi
        for i in 0..N {
            let (a, b) = (open(lid[0][i]), open(lid[0][i + 1]));
            let foot = |p: Vec3| vec3(p.x, surface(p.x, p.z) - 0.05, p.z);
            shape.quad([a, b, foot(b), foot(a)].map(shut), facing(-Vec3::Z), [1.0; 3], PAINT, true);
        }
    }
    let edge: Vec<Vec3> = (0..=N).map(|i| open(lid[N][i])).collect();
    let face = edge[N / 2].z - 0.003;
    let floor = |x: f32| surface(x, face);
    for s in edge.windows(2) {
        let [a, b] = [s[0], s[1]].map(|p| vec3(p.x, p.y, face));
        let foot = |p: Vec3| vec3(p.x, floor(p.x) - 0.05, face);
        let (color, mat) = if pod.is_some() { ([0.022, 0.022, 0.025], PLASTIC) } else { ([1.0; 3], PAINT) };
        shape.quad([a, b, foot(b), foot(a)].map(shut), facing(Vec3::Z), color, mat, true);
    }

    // Optique : verre sur toute la face, lampes par-dessus
    // Elle suit l'inclinaison du couvercle, qui plonge vers l'aile.
    let margin = pod.map_or(0.024, |lens| (x.1 - x.0 - lens.0) * 0.5);
    let (x0, x1) = (x.0 + margin, x.1 - margin);
    let brow = |x: f32| {
        let i = edge.iter().rposition(|p| p.x <= x).unwrap_or(0).min(N - 1);
        edge[i].y + (edge[i + 1].y - edge[i].y) * (x - edge[i].x) / (edge[i + 1].x - edge[i].x)
    };
    let visor = if pod.is_some() { 0.024 } else { 0.014 };
    let (y0, y1) = (brow(x0) - visor, brow(x1) - visor);
    let high = |x: f32| y0 + (y1 - y0) * (x - x0) / (x1 - x0);
    let tall = (y0 - floor(inner) - 0.014).min(pod.map_or(0.105, |lens| lens.1));
    let mut pane = |corners: [(f32, f32); 4], out: f32, color: [f32; 3], mat: u8| {
        shape.quad(corners.map(|(x, y)| shut(vec3(x, y, face + out))), facing(Vec3::Z), color, mat, true);
    };
    let rim = |m: f32| {
        let (a, b) = (x0 - m, x1 + m);
        [(a, high(a) - tall - m), (b, high(b) - tall - m), (b, high(b) + m), (a, high(a) + m)]
    };
    pane(rim(0.010), 0.002, [0.03, 0.03, 0.034], PLASTIC);
    const BULB: [f32; 3] = [1.0, 0.97, 0.86];
    pane(rim(0.0), 0.004, [0.34, 0.35, 0.35], GLOW);
    let center = |x: f32| high(x) - tall * 0.5;
    if round == 0 {
        pane(rim(-0.014), 0.008, BULB, GLOW);
    }
    for k in 0..round {
        let pitch = (x1 - x0) / round as f32;
        let (cx, radius) = (x0 + pitch * (k as f32 + 0.5), (tall * 0.5 - 0.004).min(pitch * 0.5 - 0.004));
        // Disque en bandes horizontales
        const SLICES: usize = 10;
        for s in 0..SLICES {
            let at = |s: usize| {
                let (sin, cos) = (std::f32::consts::PI * (s as f32 / SLICES as f32 - 0.5)).sin_cos();
                (radius * cos, center(cx) + radius * sin)
            };
            let ((wa, ya), (wb, yb)) = (at(s), at(s + 1));
            pane([(cx - wa, ya), (cx + wa, ya), (cx + wb, yb), (cx - wb, yb)], 0.008, BULB, GLOW);
        }
    }

    // Logement sombre, visible par la fente devant le bloc
    let top = [(x.0, z.0), (x.1, z.0), (x.1, z.1), (x.0, z.1)].map(|(x, z)| vec3(x, surface(x, z), z));
    let deep = top.map(|p| p - Vec3::Y * 0.10);
    for k in 0..4 {
        let l = (k + 1) % 4;
        shape.quad([top[k], top[l], deep[l], deep[k]], [Vec3::Y; 4], [0.015; 3], PLASTIC, false);
    }
    shape.quad(deep, [Vec3::Y; 4], [0.015; 3], PLASTIC, false);

    let Shape { vertices, indices } = shape;
    let blocks = Blocks { vertices, indices, lid: lid_indices, rect: [z.0, z.1, x.0, x.1], hinge, angle };
    Fitted { lamp: vec3(middle, center(middle), face + 0.02), blocks: Some(blocks) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn popup_lamps_light_up_only_once_raised() {
        let trueno = SPECS.iter().position(|s| s.name.contains("AE86")).unwrap() as u8;
        assert!(pops_up(trueno) && !pops_up(0));
        assert_eq!(stage(trueno, 0.0), (0.0, 0.0));
        assert_eq!(stage(trueno, 1.0), (1.0, 1.0));
        let (raised, bright) = stage(trueno, 0.6);
        assert!(raised > 0.5 && bright == 0.0);
        let names: Vec<_> = SPECS.iter().enumerate().filter(|(i, _)| pops_up(*i as u8)).map(|(_, s)| s.name).collect();
        for name in ["AE86", "FC3S", "FD3S", "NSX", "180SX", "F40"] {
            assert!(names.iter().any(|n| n.contains(name)), "{name} absente de {names:?}");
        }
        assert_eq!(names.len(), 6);
    }

    #[test]
    fn every_car_has_its_lamps_on_the_bodywork() {
        for model in 0..SPECS.len() {
            let (v, i, groups) = crate::render::car_mesh(model);
            let fitted = fit(model, &v, &i, &groups);
            let l = fitted.lamp;
            assert!((1.75..2.25).contains(&l.z) && (0.15..0.55).contains(&l.y), "{} : {l}", SPECS[model].name);
            if let Some(b) = fitted.blocks {
                // Fermé, rien ne dépasse du capot ; ouvert, l'avant monte d'au moins 8 cm
                let top = b.hinge.x + 0.03;
                assert!(b.vertices.iter().all(|v| v.pos.y < top), "{}", SPECS[model].name);
                assert!((b.rect[1] - b.rect[0]) * b.angle.sin() > 0.08);
            }
        }
    }

    #[test]
    fn opening_lifts_the_front_of_the_lid() {
        let hinge = vec2(0.3, 1.6);
        let front = turn(vec3(0.5, 0.25, 1.9), hinge, 0.45);
        assert!(front.y > 0.35 && front.z < 1.91);
        assert!(turn(front, hinge, -0.45).distance(vec3(0.5, 0.25, 1.9)) < 1e-5);
    }
}
