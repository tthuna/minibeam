//! Col de Kazemori : route de montagne imaginaire, calculée au lancement.
//! Une descente étroite d'un bout à l'autre, avec une aire de demi-tour à chaque extrémité.

use crate::physics::Obb;
use crate::render::Vertex;
use crate::track::Track;
use macroquad::math::{vec2, vec3, Mat3, Vec2, Vec3};
use std::collections::BTreeMap;
use std::f32::consts::PI;

/// Étendue en mètres ; un pixel des cartes de surface par mètre.
const W: usize = 1024;
const H: usize = 1280;
/// Maille du relief : plus fine qu'à Magny-Cours, car les pentes sont raides.
const CELL: f32 = 2.0;
/// Demi-largeur de la chaussée et rayon des aires de demi-tour.
pub const HALF: f32 = 3.9;
const LOT: f32 = 13.0;
/// Distance entre le bord de la chaussée et les rails.
const VERGE: f32 = 1.1;
const GRADE: f32 = 0.05;
/// Abscisse de la ligne de départ.
const START: usize = 95;

/// Textures du décor, voir SCENERY dans render.rs.
const CONCRETE: u32 = 0;
const PLAIN: u32 = 2;
const TREES: u32 = 5;

/// Sommets du tracé (x, z) et rayon du virage qui les arrondit, du haut vers le bas du col.
const CORNERS: [(f32, f32, f32); 36] = [
    (-300.0, -580.0, 0.0),
    (-120.0, -545.0, 60.0),
    (60.0, -575.0, 50.0),
    (330.0, -500.0, 16.0),
    (80.0, -430.0, 45.0),
    (-100.0, -445.0, 45.0),
    (-360.0, -350.0, 15.0),
    (-130.0, -290.0, 40.0),
    (40.0, -325.0, 35.0),
    (200.0, -270.0, 40.0),
    (390.0, -290.0, 20.0),
    (400.0, -130.0, 30.0),
    (210.0, -160.0, 35.0),
    (60.0, -100.0, 30.0),
    (-100.0, -150.0, 30.0),
    (-260.0, -110.0, 35.0),
    (-420.0, -150.0, 14.0),
    (-300.0, 20.0, 30.0),
    (-380.0, 150.0, 18.0),
    (-150.0, 120.0, 40.0),
    (20.0, 30.0, 25.0),
    (180.0, 110.0, 30.0),
    (400.0, 60.0, 15.0),
    (200.0, 220.0, 40.0),
    (20.0, 190.0, 35.0),
    (-160.0, 270.0, 35.0),
    (-400.0, 260.0, 15.0),
    (-230.0, 370.0, 35.0),
    (-60.0, 350.0, 30.0),
    (90.0, 420.0, 35.0),
    (260.0, 350.0, 35.0),
    (420.0, 390.0, 16.0),
    (230.0, 490.0, 40.0),
    (50.0, 510.0, 40.0),
    (-120.0, 580.0, 50.0),
    (-330.0, 550.0, 0.0),
];

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Milieu de la route, un point par mètre.
fn centerline() -> Vec<Vec2> {
    let corner = |i: usize| vec2(CORNERS[i].0, CORNERS[i].1);
    let mut path = vec![corner(0)];
    for i in 1..CORNERS.len() - 1 {
        let (b, r) = (corner(i), CORNERS[i].2);
        let (u, v) = ((corner(i - 1) - b).normalize(), (corner(i + 1) - b).normalize());
        let half_turn = (PI - u.angle_between(v).abs()) / 2.0;
        let middle = b + (u + v).normalize() * (r / half_turn.cos());
        let (from, to) = (b + u * r * half_turn.tan() - middle, b + v * r * half_turn.tan() - middle);
        let sweep = from.angle_between(to);
        path.extend((0..=12).map(|k| middle + Vec2::from_angle(sweep * k as f32 / 12.0).rotate(from)));
    }
    path.push(corner(CORNERS.len() - 1));

    let (mut line, mut ahead) = (vec![path[0]], 1.0);
    for s in path.windows(2) {
        let length = s[0].distance(s[1]);
        while ahead <= length {
            line.push(s[0].lerp(s[1], ahead / length));
            ahead += 1.0;
        }
        ahead -= length;
    }
    // Entrées de virage progressives
    for _ in 0..24 {
        let old = line.clone();
        for i in 1..line.len() - 1 {
            line[i] = (old[i - 1] + old[i] * 2.0 + old[i + 1]) * 0.25;
        }
    }
    line
}

fn tangent(line: &[Vec2], i: usize) -> Vec2 {
    (line[(i + 1).min(line.len() - 1)] - line[i.saturating_sub(1)]).normalize()
}

/// Altitude de chaque point : descente continue, à plat aux deux bouts.
fn profile(n: usize) -> Vec<f32> {
    let mut y = vec![5.0; n];
    for i in (0..n - 1).rev() {
        let ends = smoothstep(30.0, 90.0, i as f32) * smoothstep(30.0, 90.0, (n - i) as f32);
        y[i] = y[i + 1] + GRADE * ends * (1.0 + 0.35 * (i as f32 / 140.0).sin());
    }
    y
}

/// Point de la route le plus proche (distance, indice) de chaque nœud d'une grille, dans la limite de `reach`.
fn nearest(line: &[Vec2], (w, h): (usize, usize), step: f32, shift: f32, reach: f32) -> Vec<(f32, usize)> {
    let mut out = vec![(f32::MAX, 0); w * h];
    let origin = vec2(W as f32, H as f32) * -0.5 + shift;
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

/// Versants : moyenne des altitudes de la route pondérée par la distance, plus quelques bosses.
fn hillside(line: &[Vec2], y: &[f32]) -> Vec<f32> {
    const STEP: usize = 8;
    let (cw, ch) = (W / STEP + 1, H / STEP + 1);
    let mut coarse = Vec::with_capacity(cw * ch);
    for j in 0..ch {
        for i in 0..cw {
            let q = vec2((i * STEP) as f32 - W as f32 / 2.0, (j * STEP) as f32 - H as f32 / 2.0);
            let (mut sum, mut total, mut closest) = (0.0, 0.0, f32::MAX);
            for k in (0..line.len()).step_by(8) {
                let d2 = q.distance_squared(line[k]);
                let weight = 1.0 / (d2 + 4.0).powi(2);
                sum += y[k] * weight;
                total += weight;
                closest = closest.min(d2);
            }
            let bumps = (q.x / 41.0 + q.y / 67.0).sin() * 3.5 + (q.x / 73.0 - q.y / 38.0).sin() * 3.5;
            coarse.push(sum / total + bumps * smoothstep(15.0, 70.0, closest.sqrt()));
        }
    }
    let ratio = STEP / CELL as usize;
    let (w, h) = ((cw - 1) * ratio + 1, (ch - 1) * ratio + 1);
    let mut fine: Vec<f32> = (0..w * h)
        .map(|n| {
            let (gx, gz) = ((n % w) as f32 / ratio as f32, (n / w) as f32 / ratio as f32);
            let (i, j) = ((gx as usize).min(cw - 2), (gz as usize).min(ch - 2));
            let (u, v) = (gx - i as f32, gz - j as f32);
            let c = |i: usize, j: usize| coarse[j * cw + i];
            (c(i, j) * (1.0 - u) + c(i + 1, j) * u) * (1.0 - v) + (c(i, j + 1) * (1.0 - u) + c(i + 1, j + 1) * u) * v
        })
        .collect();
    // Adoucit les arêtes de la grille grossière
    for _ in 0..6 {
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
    fn quad(&mut self, texture: u32, p: [Vec3; 4], n: [Vec3; 4], uv: [(f32, f32); 4], color: [f32; 3], material: u8) {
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

    fn plain(&mut self, p: [Vec3; 4], n: Vec3, color: [f32; 3], material: u8) {
        self.quad(PLAIN, p, [n; 4], [(0.0, 0.0); 4], color, material);
    }

    /// Boîte centrée en `c`, de demi-tailles `half`, tournée de `yaw`.
    fn block(&mut self, c: Vec3, half: Vec3, yaw: f32, color: [f32; 3], material: u8) {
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
    fn tree(&mut self, foot: Vec3, size: f32, kind: f32, yaw: f32, tint: [f32; 3]) {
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
fn barrier(a: Vec3, b: Vec3, height: f32, thick: f32) -> Obb {
    let d = b - a;
    let (low, high) = (a.y.min(b.y) - 0.5, a.y.max(b.y) + height);
    let middle = vec3((a.x + b.x) / 2.0, (low + high) / 2.0, (a.z + b.z) / 2.0);
    let size = vec3(thick, high - low, vec2(d.x, d.z).length());
    Obb::new(middle, size, Mat3::from_rotation_y(d.x.atan2(d.z)))
}

/// Glissière à deux ondes, ou muret de béton quand la montagne monte derrière.
fn roadside(decor: &mut Decor, boxes: &mut Vec<Obb>, a: Vec3, b: Vec3, inward: Vec3, uphill: bool) {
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
    let line = centerline();
    let y = profile(line.len());
    let last = line.len() - 1;
    assert!(line.len() < 8192, "abscisse codée sur 8192 m");

    // Relief : versants au loin, plateforme de la route au plus près
    let size = (W / CELL as usize + 1, H / CELL as usize + 1);
    let mut heights = hillside(&line, &y);
    for (n, (d, i)) in nearest(&line, size, CELL, 0.0, 26.0).into_iter().enumerate() {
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
    let near = nearest(&line, (W, H), 1.0, 0.5, 32.0);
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
        let line = centerline();
        println!("{} m, dénivelé {} m", line.len(), TOUGE.line[0].y - TOUGE.line[line.len() - 1].y);
        assert!((5000..8000).contains(&line.len()));
        for i in (4..line.len() - 4).step_by(2) {
            let turn = (line[i] - line[i - 4]).angle_between(line[i + 4] - line[i]).abs();
            assert!(turn < 4.0 / 10.0, "virage trop serré à {i} : {turn}");
            for j in (i + 80..line.len()).step_by(4) {
                assert!(line[i].distance(line[j]) > 24.0, "{i} et {j} trop proches");
            }
        }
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
