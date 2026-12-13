//! Mont Haruna (Gunma, Japon) : descente de la route départementale 33, du col vers Ikaho.
//! Tracé OpenStreetMap et relief GSI, voir tools/build_haruna.py ; décor calculé au lancement.
//! Une aire de demi-tour est ajoutée à chaque extrémité.

use crate::physics::Obb;
use crate::render::Vertex;
use crate::track::Track;
use macroquad::math::{vec2, vec3, Mat3, Vec2, Vec3};
use std::collections::BTreeMap;
use std::f32::consts::PI;

/// Étendue en mètres ; un pixel des cartes de surface par mètre.
const W: usize = 2560;
const H: usize = 2240;
/// Maille du relief : plus fine qu'à Magny-Cours, car les pentes sont raides.
const CELL: f32 = 2.0;
/// Demi-largeur de la chaussée et rayon des aires de demi-tour.
pub const HALF: f32 = 3.9;
const LOT: f32 = 13.0;
/// Distance entre le bord de la chaussée et les rails.
const VERGE: f32 = 1.1;
/// Abscisse de la ligne de départ.
const START: usize = 95;

/// Textures du décor, voir SCENERY dans render.rs.
pub const CONCRETE: u32 = 0;
pub const PLAIN: u32 = 2;
pub const SEATS: u32 = 3;
const TREES: u32 = 5;
pub const SIGNS: u32 = 7;

pub fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Tracé et relief réels, écrits par tools/build_haruna.py.
struct Survey {
    road: Vec<Vec2>,
    /// Altitudes au-dessus du point le plus bas, une tous les STEP mètres.
    heights: Vec<f32>,
}

const STEP: usize = 10;

impl Survey {
    fn load() -> Self {
        let data: &[u8] = include_bytes!("../assets/haruna.bin");
        let word = |i: usize| <[u8; 4]>::try_from(&data[i * 4..i * 4 + 4]).unwrap();
        let int = |i: usize| u32::from_le_bytes(word(i)) as usize;
        assert_eq!((int(0), int(1)), (W, H), "étendue à reporter dans touge.rs");
        let count = int(2);
        let road = (0..count).map(|k| vec2(f32::from_le_bytes(word(4 + k * 2)), f32::from_le_bytes(word(5 + k * 2))));
        let heights = data[16 + count * 8..].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as f32 / 10.0);
        Survey { road: road.collect(), heights: heights.collect() }
    }

    fn height(&self, q: Vec2) -> f32 {
        let (w, h) = (W / STEP + 1, H / STEP + 1);
        let g = (q + vec2(W as f32, H as f32) * 0.5) / STEP as f32;
        let (i, j) = ((g.x.max(0.0) as usize).min(w - 2), (g.y.max(0.0) as usize).min(h - 2));
        let (u, v) = (g.x - i as f32, g.y - j as f32);
        let c = |i: usize, j: usize| self.heights[j * w + i];
        (c(i, j) * (1.0 - u) + c(i + 1, j) * u) * (1.0 - v) + (c(i, j + 1) * (1.0 - u) + c(i + 1, j + 1) * u) * v
    }
}

/// Moyenne glissante répétée, extrémités fixes.
fn smooth<T: Copy + std::ops::Add<Output = T> + std::ops::Mul<f32, Output = T>>(v: &mut [T], passes: usize) {
    for _ in 0..passes {
        let old = v.to_vec();
        for i in 1..v.len() - 1 {
            v[i] = (old[i - 1] + old[i] * 2.0 + old[i + 1]) * 0.25;
        }
    }
}

/// Milieu de la route, un point par mètre.
fn centerline(path: &[Vec2]) -> Vec<Vec2> {
    let (mut line, mut ahead) = (vec![path[0]], 1.0);
    for s in path.windows(2) {
        let length = s[0].distance(s[1]);
        while ahead <= length {
            line.push(s[0].lerp(s[1], ahead / length));
            ahead += 1.0;
        }
        ahead -= length;
    }
    // Arrondit les angles du relevé
    smooth(&mut line, 24);
    line
}

fn tangent(line: &[Vec2], i: usize) -> Vec2 {
    (line[(i + 1).min(line.len() - 1)] - line[i.saturating_sub(1)]).normalize()
}

/// Altitude de chaque point : le relief lissé le long de la route, à plat aux deux bouts.
fn profile(survey: &Survey, line: &[Vec2]) -> Vec<f32> {
    let last = line.len() - 1;
    let mut y: Vec<f32> = (0..=last).map(|i| survey.height(line[i.clamp(40, last - 40)])).collect();
    smooth(&mut y, 900);
    y
}

/// Point de la route le plus proche (distance, indice) de chaque nœud d'une grille partant d'`origin`, dans la limite de `reach`.
pub fn nearest(line: &[Vec2], origin: Vec2, (w, h): (usize, usize), step: f32, reach: f32) -> Vec<(f32, usize)> {
    let mut out = vec![(f32::MAX, 0); w * h];
    for (i, p) in line.iter().enumerate() {
        let q = (*p - origin) / step;
        let r = reach / step;
        let range = |c: f32, n: usize| (c - r).ceil().max(0.0) as usize..=((c + r).floor() as usize).min(n - 1);
        for gz in range(q.y, h) {
            for gx in range(q.x, w) {
                let d = p.distance(origin + vec2(gx as f32, gz as f32) * step);
                let slot = &mut out[gz * w + gx];
                if d < slot.0 {
                    *slot = (d, i);
                }
            }
        }
    }
    out
}

/// Distance signée au bord du bitume, aires de demi-tour comprises.
fn edge(line: &[Vec2], to_line: f32, q: Vec2) -> f32 {
    let lot = q.distance(line[0]).min(q.distance(line[line.len() - 1])) - LOT;
    (to_line - HALF).min(lot)
}

/// Versants réels, au pas du terrain du jeu.
fn hillside(survey: &Survey, (w, h): (usize, usize)) -> Vec<f32> {
    let origin = vec2(W as f32, H as f32) * -0.5;
    let mut fine: Vec<f32> =
        (0..w * h).map(|n| survey.height(origin + vec2((n % w) as f32, (n / w) as f32) * CELL)).collect();
    // Adoucit les arêtes de la grille d'origine
    for _ in 0..4 {
        let old = fine.clone();
        for j in 1..h - 1 {
            for i in 1..w - 1 {
                let n = j * w + i;
                fine[n] = (old[n] * 2.0 + old[n - 1] + old[n + 1] + old[n - w] + old[n + w]) / 6.0;
            }
        }
    }
    fine
}
/// Décor en cours de construction, rangé par texture.
#[derive(Default)]
pub struct Decor {
    pub groups: BTreeMap<u32, Vec<Vertex>>,
}

impl Decor {
    /// Quadrilatère : 4 sommets, indices ajoutés à l'envoi vers la carte graphique.
    pub fn quad(&mut self, texture: u32, p: [Vec3; 4], n: [Vec3; 4], uv: [(f32, f32); 4], color: [f32; 3], material: u8) {
        let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0) as u8;
        let out = self.groups.entry(texture).or_default();
        for k in 0..4 {
            let m = n[k].normalize_or_zero() * 127.0 + 128.0;
            out.push(Vertex {
                pos: p[k],
                uv: vec2(uv[k].0, uv[k].1),
                normal: [m.x as u8, m.y as u8, m.z as u8, 0],
                color: [byte(color[0]), byte(color[1]), byte(color[2]), material],
            });
        }
    }

    pub fn plain(&mut self, p: [Vec3; 4], n: Vec3, color: [f32; 3], material: u8) {
        self.quad(PLAIN, p, [n; 4], [(0.0, 0.0); 4], color, material);
    }

    /// Boîte centrée en `c`, de demi-tailles `half`, tournée de `yaw`.
    pub fn block(&mut self, c: Vec3, half: Vec3, yaw: f32, color: [f32; 3], material: u8) {
        let rot = Mat3::from_rotation_y(yaw);
        for axis in 0..3 {
            for sign in [-1.0, 1.0] {
                let unit = |i: usize| Vec3::from_array(std::array::from_fn(|k| if k == i { 1.0 } else { 0.0 }));
                let (n, a, b) = (unit(axis) * sign, unit((axis + 1) % 3), unit((axis + 2) % 3));
                let corner = |s: f32, t: f32| c + rot * ((n + a * s + b * t) * half);
                let p = [corner(-1.0, -1.0), corner(1.0, -1.0), corner(1.0, 1.0), corner(-1.0, 1.0)];
                self.plain(p, rot * n, color, material);
            }
        }
    }

    /// Deux plans croisés ; normales en éventail pour que le feuillage s'éclaire comme un volume.
    pub fn tree(&mut self, foot: Vec3, size: f32, kind: f32, yaw: f32, tint: [f32; 3]) {
        for a in [yaw, yaw + PI / 2.0] {
            let side = vec3(a.cos(), 0.0, a.sin()) * size / 2.0;
            let p = [foot - side, foot + side, foot + side + Vec3::Y * size, foot - side + Vec3::Y * size];
            let n = p.map(|p| (p - foot) * vec3(1.0, 0.5, 1.0));
            let u = kind / 4.0;
            self.quad(TREES, p, n, [(u, 1.0), (u + 0.25, 1.0), (u + 0.25, 0.0), (u, 0.0)], tint, 5);
        }
    }
}

/// Boîte de collision longue et fine entre deux points au sol.
pub fn barrier(a: Vec3, b: Vec3, height: f32, thick: f32) -> Obb {
    let d = b - a;
    let (low, high) = (a.y.min(b.y) - 0.5, a.y.max(b.y) + height);
    let middle = vec3((a.x + b.x) / 2.0, (low + high) / 2.0, (a.z + b.z) / 2.0);
    let size = vec3(thick, high - low, vec2(d.x, d.z).length());
    Obb::new(middle, size, Mat3::from_rotation_y(d.x.atan2(d.z)))
}

/// Glissière à deux ondes, ou muret de béton quand la montagne monte derrière.
pub fn roadside(decor: &mut Decor, boxes: &mut Vec<Obb>, a: Vec3, b: Vec3, inward: Vec3, uphill: bool) {
    if uphill {
        let (top, back) = (Vec3::Y * 1.1, -inward * 0.35);
        let uv = |v: f32| [(0.0, v), (1.0, v), (1.0, 0.0), (0.0, 0.0)];
        let tint = [0.8, 0.82, 0.78];
        decor.quad(CONCRETE, [a - Vec3::Y * 0.3, b - Vec3::Y * 0.3, b + top, a + top], [inward; 4], uv(0.35), tint, 0);
        decor.quad(CONCRETE, [a + top, b + top, b + top + back, a + top + back], [Vec3::Y; 4], uv(0.1), tint, 0);
        boxes.push(barrier(a + back * 0.5, b + back * 0.5, 1.1, 0.35));
        return;
    }
    const WAVES: [(f32, f32); 7] =
        [(0.0, 0.38), (0.07, 0.46), (0.07, 0.55), (0.0, 0.60), (0.07, 0.65), (0.07, 0.74), (0.0, 0.82)];
    for w in WAVES.windows(2) {
        let at = |e: Vec3, (o, h): (f32, f32)| e + inward * o + Vec3::Y * h;
        let n = inward + Vec3::Y * (w[0].0 - w[1].0) * 12.0;
        decor.plain([at(a, w[0]), at(b, w[0]), at(b, w[1]), at(a, w[1])], n, [0.62, 0.64, 0.66], 2);
    }
    decor.block(a - inward * 0.08 + Vec3::Y * 0.3, vec3(0.05, 0.55, 0.05), 0.0, [0.35, 0.36, 0.38], 2);
    boxes.push(barrier(a, b, 0.95, 0.3));
}

pub fn build() -> Track {
    let survey = Survey::load();
    let line = centerline(&survey.road);
    let y = profile(&survey, &line);
    let last = line.len() - 1;
    assert!(line.len() < 8192, "abscisse codée sur 8192 m");

    // Relief : versants au loin, plateforme de la route au plus près
    let size = (W / CELL as usize + 1, H / CELL as usize + 1);
    let mut heights = hillside(&survey, size);
    for (n, (d, i)) in nearest(&line, vec2(W as f32, H as f32) * -0.5, size, CELL, 26.0).into_iter().enumerate() {
        if d == f32::MAX {
            continue;
        }
        let q = vec2((n % size.0) as f32 * CELL - W as f32 / 2.0, (n / size.0) as f32 * CELL - H as f32 / 2.0);
        let sd = edge(&line, d, q);
        let road = if sd < d - HALF {
            y[if i < last / 2 { 0 } else { last }]
        } else {
            let slope = y[(i + 1).min(last)] - y[i.saturating_sub(1)];
            y[i] + slope * 0.5 * (q - line[i]).dot(tangent(&line, i))
        };
        let wild = smoothstep(2.0, 9.0, sd);
        heights[n] = road + (heights[n] - road) * wild;
    }

    // Cartes de surface, même codage que build_track.py
    let near = nearest(&line, vec2(W as f32, H as f32) * -0.5 + 0.5, (W, H), 1.0, 32.0);
    let (mut surface, mut along) = (Vec::with_capacity(W * H * 4), Vec::with_capacity(W * H * 4));
    let coded = |v: f32| ((v.clamp(0.0, 1.0) * 65535.0) as u16).to_be_bytes();
    for (n, &(d, i)) in near.iter().enumerate() {
        let q = vec2((n % W) as f32 + 0.5 - W as f32 / 2.0, (n / W) as f32 + 0.5 - H as f32 / 2.0);
        let sd = if d == f32::MAX { 60.0 } else { edge(&line, d, q) };
        let (rel, t) = (q - line[i], tangent(&line, i));
        let (ahead, side) = (rel.dot(t), rel.x * t.y - rel.y * t.x);
        // Au-delà des extrémités, pas de ligne centrale.
        let beyond = (i == 0 && ahead < 0.0) || (i == last && ahead > 0.0);
        let lateral = if beyond { 12.0 } else { side };
        surface.extend(coded((sd + 64.0) / 128.0));
        surface.extend([255, 255]);
        along.extend(coded((i as f32 + ahead) / 8192.0));
        along.extend([0, ((lateral + 12.0) / 24.0 * 255.0).clamp(0.0, 255.0) as u8]);
    }

    let mut track = Track { size, cell: CELL, heights, surface, kerb: along, start: START as f32, ..Default::default() };
    let ground = |track: &Track, q: Vec2| vec3(q.x, track.ground(q.x, q.y).0, q.y);
    let (mut decor, mut boxes) = (Decor::default(), Vec::new());
    let left = |i: usize| {
        let t = tangent(&line, i);
        vec2(t.y, -t.x)
    };
    let clear = |q: Vec2| {
        let d = line.iter().map(|p| p.distance_squared(q)).fold(f32::MAX, f32::min).sqrt();
        edge(&line, d, q)
    };

    // Rails et murets des deux côtés, interrompus au droit des aires de demi-tour
    for i in (0..last - 4).step_by(4) {
        for side in [-1.0, 1.0] {
            let at = |i: usize, offset: f32| line[i] + left(i) * side * offset;
            let (a, b) = (at(i, HALF + VERGE), at(i + 4, HALF + VERGE));
            if clear(a.lerp(b, 0.5)) < VERGE * 0.6 {
                continue;
            }
            let (a, b) = (ground(&track, a), ground(&track, b));
            let uphill = ground(&track, at(i, HALF + 11.0)).y > y[i] + 1.0;
            let inward = left(i + 2) * -side;
            let inward = vec3(inward.x, 0.0, inward.y);
            roadside(&mut decor, &mut boxes, a, b, inward, uphill);

            // Balises rouges et blanches à l'extérieur des virages serrés
            let turn = tangent(&line, i.saturating_sub(4)).angle_between(tangent(&line, (i + 8).min(last)));
            if turn.abs() > 12.0 / 38.0 && turn.signum() == side {
                let (c, d) = (a.lerp(b, 0.15) - inward * 0.25, a.lerp(b, 0.85) - inward * 0.25);
                for p in [c, d] {
                    let post = p - inward * 0.06 + Vec3::Y * 0.8;
                    decor.block(post, vec3(0.04, 0.95, 0.04), 0.0, [0.35, 0.36, 0.38], 2);
                }
                let stripe = (d - c) / 4.0;
                for k in 0..4 {
                    let (p, q) = (c + stripe * k as f32, c + stripe * (k + 1) as f32);
                    let color = if k % 2 == 0 { [0.62, 0.03, 0.025] } else { [0.8, 0.8, 0.8] };
                    let up = |p: Vec3, h: f32| p + Vec3::Y * h;
                    decor.plain([up(p, 1.2), up(q, 1.2), up(q, 1.75), up(p, 1.75)], inward, color, 3);
                }
            }
        }
    }
    for end in [line[0], line[last]] {
        let at = |k: usize| end + Vec2::from_angle(k as f32 / 24.0 * 2.0 * PI) * (LOT + VERGE);
        for k in 0..24 {
            let (a, b) = (at(k), at(k + 1));
            if clear(a.lerp(b, 0.5)) > VERGE * 0.6 {
                let inward = (end - a.lerp(b, 0.5)).normalize();
                let (a, b) = (ground(&track, a), ground(&track, b));
                roadside(&mut decor, &mut boxes, a, b, vec3(inward.x, 0.0, inward.y), false);
            }
        }
    }

    // Portique de bois au départ
    let (side, t) = (left(START), tangent(&line, START));
    let (foot, yaw) = (ground(&track, line[START]), t.x.atan2(t.y));
    const WOOD: [f32; 3] = [0.20, 0.09, 0.04];
    for s in [-1.0, 1.0] {
        let p = ground(&track, line[START] + side * s * (HALF + 1.9));
        let (c, half) = (p + Vec3::Y * 2.6, vec3(0.22, 3.2, 0.22));
        decor.block(c, half, yaw, WOOD, 3);
        boxes.push(Obb::new(c, half * 2.0, Mat3::from_rotation_y(yaw)));
    }
    decor.block(foot + Vec3::Y * 5.7, vec3(HALF + 2.6, 0.22, 0.28), yaw, WOOD, 3);
    decor.block(foot + Vec3::Y * 4.8, vec3(HALF + 1.9, 0.14, 0.18), yaw, WOOD, 3);

    // Forêt
    let mut seed = 58u32;
    let mut random = move |a: f32, b: f32| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        a + (b - a) * (seed >> 8) as f32 / (1 << 24) as f32
    };
    const SPACING: usize = 9;
    for gz in 0..H / SPACING {
        for gx in 0..W / SPACING {
            let q = vec2((gx * SPACING) as f32 + random(0.5, 8.5), (gz * SPACING) as f32 + random(0.5, 8.5));
            let (scale, kind, yaw) = (random(8.0, 14.0), random(0.0, 4.0).floor().min(3.0), random(0.0, PI));
            let (light, keep) = (random(0.75, 1.05), random(0.0, 1.0) < 0.88);
            let (d, _) = near[q.y as usize * W + q.x as usize];
            let q = q - vec2(W as f32, H as f32) * 0.5;
            let sd = if d == f32::MAX { 60.0 } else { edge(&line, d, q) };
            if !keep || sd < 8.0 {
                continue;
            }
            let foot = ground(&track, q) - Vec3::Y * 0.2;
            decor.tree(foot, scale, kind, yaw, [light, light, light * 0.9]);
            if sd < 30.0 {
                boxes.push(Obb::new(foot + Vec3::Y * 2.0, vec3(0.5, 5.0, 0.5), Mat3::from_rotation_y(yaw)));
            }
        }
    }

    track.grid = (0..8)
        .map(|k| {
            let i = START - 8 - k * 9;
            let t = tangent(&line, i);
            (ground(&track, line[i] + left(i) * if k % 2 == 0 { 1.9 } else { -1.9 }), t.x.atan2(t.y))
        })
        .collect();
    track.line = line.iter().zip(&y).map(|(p, y)| vec3(p.x, *y, p.y)).collect();
    track.mountain = true;
    track.lane = 1.9;
    track.boxes = boxes;
    track.decor = Some(decor);
    track
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::track::{Surface, TOUGE};

    #[test]
    fn road_is_smooth_wide_enough_and_never_crosses_itself() {
        let line = centerline(&Survey::load().road);
        println!("{} m, dénivelé {} m", line.len(), TOUGE.line[0].y - TOUGE.line[line.len() - 1].y);
        assert!((5000..8000).contains(&line.len()));
        let mut closest = (f32::MAX, 0, 0);
        for i in (4..line.len() - 4).step_by(2) {
            let turn = (line[i] - line[i - 4]).angle_between(line[i + 4] - line[i]).abs();
            assert!(turn < 4.0 / 10.0, "virage trop serré à {i} : {turn}");
            for j in (i + 80..line.len()).step_by(4) {
                let gap = line[i].distance(line[j]);
                if gap < closest.0 {
                    closest = (gap, i, j);
                }
            }
        }
        // Place pour les deux chaussées, leurs rails et le talus
        println!("portions les plus proches : {closest:?}");
        assert!(closest.0 > 18.0, "{closest:?}");
    }

    #[test]
    fn road_is_flat_paved_and_free_of_obstacles() {
        for (p, _) in &TOUGE.grid {
            assert_eq!(TOUGE.surface(p.x, p.z), Surface::Asphalt);
        }
        for (i, p) in TOUGE.line.iter().enumerate() {
            assert_eq!(TOUGE.surface(p.x, p.z), Surface::Asphalt);
            let (h, n) = TOUGE.ground(p.x, p.z);
            assert!((h - p.y).abs() < 0.15 && n.y > 0.98, "bosse à {i} : {h} / {}", p.y);
        }
        for b in &TOUGE.boxes {
            let d = TOUGE.line.iter().map(|p| vec2(p.x - b.center.x, p.z - b.center.z).length()).fold(f32::MAX, f32::min);
            assert!(d > HALF + 0.6, "obstacle sur la route en {}", b.center);
        }
    }
}
