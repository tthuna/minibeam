//! Découpe d'une voiture en morceaux détachables pour la conduite « Simulation » : capot et pare-chocs
//! sont taillés dans la carrosserie le long de leurs joints, et ce qu'ils cachaient est ajouté derrière.

use crate::render::{Vertex, CAR_TEXTURE};
use crate::soft::{self, Cut, BODY, FRONT, HOOD, PARTS, REAR, RIDE};
use glam::{vec3, Vec2, Vec3};
use std::collections::HashMap;

/// Matières du shader.
const PLASTIC: u8 = 10;
const METAL: u8 = 12;
const PAINT: u8 = 11;
/// Groupe des pièces unies et des transparentes, et dernier groupe des pièces mobiles.
const PLAIN: u32 = 2;
const CLEAR: u32 = 101;

/// Nœuds qui entraînent un sommet, et leurs poids sur 65 535.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Bond {
    nodes: [u8; 8],
    weights: [u16; 8],
}

/// Voiture découpée. Les premiers indices sont ceux du modèle d'origine : ses pièces mobiles y restent valables.
pub struct Pieces {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub bonds: Vec<Bond>,
    /// Morceau, texture, premier indice et nombre.
    pub groups: Vec<(usize, u32, i32, i32)>,
}

pub fn bond(model: u8, part: usize, p: Vec3) -> Bond {
    let t = soft::template(model).expect("voiture simulée");
    let near = soft::bind(p, &t.rest, &t.parts[part]);
    let mut weights = near.map(|n| (n.1 * 65_535.0) as u16);
    weights[0] += 65_535 - weights.iter().map(|w| *w as u32).sum::<u32>() as u16;
    Bond { nodes: near.map(|n| n.0 as u8), weights }
}

fn between(a: &Vertex, b: &Vertex, t: f32) -> Vertex {
    let mix = |a: f32, b: f32| a + (b - a) * t;
    Vertex {
        pos: a.pos.lerp(b.pos, t),
        uv: a.uv.lerp(b.uv, t),
        normal: std::array::from_fn(|k| mix(a.normal[k] as f32, b.normal[k] as f32) as u16),
        // L'identifiant de matière ne se mélange pas
        color: std::array::from_fn(|k| if k == 3 { a.color[3] } else { mix(a.color[k] as f32, b.color[k] as f32) as u8 }),
    }
}

/// Coupe un polygone là où `side` s'annule : la part positive, puis l'autre.
fn split(poly: &[Vertex], side: impl Fn(Vec3) -> f32) -> [Vec<Vertex>; 2] {
    let d: Vec<f32> = poly.iter().map(|v| side(v.pos)).collect();
    let mut out = [Vec::new(), Vec::new()];
    for (i, v) in poly.iter().enumerate() {
        let j = (i + 1) % poly.len();
        out[(d[i] <= 0.0) as usize].push(*v);
        if (d[i] > 0.0) != (d[j] > 0.0) {
            let cut = between(v, &poly[j], d[i] / (d[i] - d[j]));
            out.iter_mut().for_each(|o| o.push(cut));
        }
    }
    out.map(|p| if p.len() < 3 { vec![] } else { p })
}

/// Pièces d'un seul tenant : numéro de la pièce de chaque sommet. Les sommets confondus ne comptent que pour un.
fn components(v: &[Vertex], triangles: &[u32]) -> Vec<u32> {
    let mut parent: Vec<u32> = (0..v.len() as u32).collect();
    fn root(parent: &mut [u32], mut i: u32) -> u32 {
        while parent[i as usize] != i {
            parent[i as usize] = parent[parent[i as usize] as usize];
            i = parent[i as usize];
        }
        i
    }
    let mut seen: HashMap<[i32; 3], u32> = HashMap::new();
    for t in triangles.chunks_exact(3) {
        for k in t {
            let first = *seen.entry((v[*k as usize].pos * 5_000.0).round().as_ivec3().to_array()).or_insert(*k);
            let (a, b, c) = (root(&mut parent, first), root(&mut parent, *k), root(&mut parent, t[0]));
            parent[b as usize] = a;
            let c = root(&mut parent, c);
            parent[c as usize] = a;
        }
    }
    (0..v.len() as u32).map(|i| root(&mut parent, i)).collect()
}

/// Boîtes et panneaux unis ajoutés à la caisse.
#[derive(Default)]
struct Extra {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
}

impl Extra {
    fn quad(&mut self, corners: [Vec3; 4], color: [f32; 3], mat: u8) {
        let n = (corners[1] - corners[0]).cross(corners[2] - corners[0]).normalize_or(Vec3::Y);
        let base = self.vertices.len() as u32;
        // Découpée en petits carreaux, pour plier avec la tôle
        const N: usize = 5;
        for j in 0..=N {
            for i in 0..=N {
                let (u, w) = (i as f32 / N as f32, j as f32 / N as f32);
                let pos = corners[0].lerp(corners[1], u).lerp(corners[3].lerp(corners[2], u), w);
                let [r, g, b] = color.map(|c| (c * 255.0) as u8);
                let mut normal = crate::render::normal(n);
                normal[3] = 0;
                self.vertices.push(Vertex { pos, uv: Vec2::ZERO, normal, color: [r, g, b, mat] });
            }
        }
        let at = |i: usize, j: usize| base + (j * (N + 1) + i) as u32;
        for j in 0..N {
            for i in 0..N {
                self.indices.extend([at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
            }
        }
    }

    /// Cylindre fermé à son arrivée.
    fn tube(&mut self, from: Vec3, to: Vec3, r: f32, color: [f32; 3], mat: u8) {
        const SIDES: usize = 12;
        let along = (to - from).normalize_or(Vec3::Y);
        let (a, b) = along.any_orthonormal_pair();
        let around = |k: usize| {
            let (sin, cos) = (k as f32 / SIDES as f32 * std::f32::consts::TAU).sin_cos();
            a * cos + b * sin
        };
        let [red, green, blue] = color.map(|c| (c * 255.0) as u8);
        let mut point = |pos: Vec3, n: Vec3| {
            self.vertices.push(Vertex { pos, uv: Vec2::ZERO, normal: crate::render::normal(n), color: [red, green, blue, mat] });
            self.vertices.len() as u32 - 1
        };
        let mut sides = Vec::new();
        for k in 0..=SIDES {
            let n = around(k);
            sides.push([point(from + n * r, n), point(to + n * r, n), point(to + n * r, along)]);
        }
        let tip = point(to, along);
        for p in sides.windows(2) {
            self.indices.extend([p[0][0], p[1][0], p[1][1], p[0][0], p[1][1], p[0][1], p[0][2], p[1][2], tip]);
        }
    }

    /// Boîte entre deux coins ; hauteurs au-dessus du sol. Vue de l'intérieur ou de l'extérieur, au choix du shader.
    fn block(&mut self, low: Vec3, high: Vec3, color: [f32; 3], mat: u8, open: bool) {
        let p = |x: usize, y: usize, z: usize| vec3([low.x, high.x][x], [low.y, high.y][y] - RIDE, [low.z, high.z][z]);
        let mut faces = vec![
            [p(0, 0, 0), p(1, 0, 0), p(1, 0, 1), p(0, 0, 1)],
            [p(0, 0, 0), p(0, 0, 1), p(0, 1, 1), p(0, 1, 0)],
            [p(1, 0, 0), p(1, 1, 0), p(1, 1, 1), p(1, 0, 1)],
            [p(0, 0, 1), p(1, 0, 1), p(1, 1, 1), p(0, 1, 1)],
            [p(0, 0, 0), p(0, 1, 0), p(1, 1, 0), p(1, 0, 0)],
        ];
        if !open {
            faces.push([p(0, 1, 0), p(0, 1, 1), p(1, 1, 1), p(1, 1, 0)]);
        }
        faces.into_iter().for_each(|f| self.quad(f, color, mat));
    }
}

/// Ce que cachent le capot et les pare-chocs : compartiment, moteur, radiateur, poutres.
/// `surface` : hauteur de la tôle au-dessus d'un point ; `reach` : avancée du pare-chocs à une hauteur, devant ou derrière.
fn hidden(cut: &Cut, surface: impl Fn(f32, f32) -> f32, reach: impl Fn(f32, f32, f32) -> f32) -> Extra {
    let mut e = Extra::default();
    let (back, front, side) = cut.bay();
    let [(_, front_top), (rear_z, rear_top)] = cut.bumpers();
    const DARK: [f32; 3] = [0.035, 0.035, 0.04];
    let wall = side - 0.03;
    // Le bord supérieur suit le capot, juste dessous
    let under = |x: f32, z: f32| surface(x, z) - 0.035;
    let floor = 0.26 - RIDE;
    // Fond du pare-chocs : il recule vers les ailes, et ce qui est derrière avec lui
    let behind = |x: f32, s: f32| [0.30, 0.40, 0.50, 0.60].map(|h| reach(x, h, s)).into_iter().fold(f32::MAX, f32::min) - 0.14;
    const N: usize = 6;
    let end = (front - 0.06).min(behind(wall.min(0.62), 1.0) - 0.02);
    let at = |k: usize| back + 0.05 + (end - back - 0.05) * k as f32 / N as f32;
    for s in [-1.0, 1.0] {
        for k in 0..N {
            let (a, b) = (at(k), at(k + 1));
            // Les passages de roue empiètent sur le compartiment
            let x = |z: f32| if (z - 1.3).abs() < 0.42 { 0.52 } else { wall.min(0.62) };
            let (xa, xb) = (x((a + b) * 0.5) * s, x((a + b) * 0.5) * s);
            e.quad([vec3(xa, floor, a), vec3(xb, floor, b), vec3(xb, under(xb, b) - 0.04, b), vec3(xa, under(xa, a) - 0.04, a)], DARK, PLASTIC);
            // Rebord d'aile, couleur caisse
            let (oa, ob) = (wall * s, wall * s);
            e.quad([vec3(xa, under(xa, a) - 0.04, a), vec3(xb, under(xb, b) - 0.04, b), vec3(ob, under(ob, b), b), vec3(oa, under(oa, a), a)], [1.0; 3], PAINT);
        }
    }
    e.quad([vec3(-0.62, floor, at(0)), vec3(0.62, floor, at(0)), vec3(0.62, floor, at(N)), vec3(-0.62, floor, at(N))], DARK, PLASTIC);
    // Cloison du moteur, puis façade de radiateur
    let shield = |e: &mut Extra, z: &dyn Fn(f32) -> f32, low: f32, high: &dyn Fn(f32) -> f32, color, mat| {
        for k in 0..4 {
            let (a, b) = (-0.64 + 0.32 * k as f32, -0.32 + 0.32 * k as f32);
            e.quad([vec3(a, low, z(a)), vec3(b, low, z(b)), vec3(b, high(b), z(b)), vec3(a, high(a), z(a))], color, mat);
        }
    };
    shield(&mut e, &|_| at(0), floor, &|x| under(x, at(0)), DARK, PLASTIC);
    // Moteur : bloc, couvre-culasse, admission, batterie, filtre à air ; plafonnés sous le capot
    let cap = |x0: f32, x1: f32, z0: f32, z1: f32, y: f32| {
        [(x0, z0), (x1, z0), (x0, z1), (x1, z1), ((x0 + x1) * 0.5, (z0 + z1) * 0.5)].iter().map(|p| surface(p.0, p.1) + RIDE - 0.07).fold(y, f32::min)
    };
    let mut solid = |x: (f32, f32), z: (f32, f32), y: (f32, f32), color, mat| {
        let top = cap(x.0, x.1, z.0, z.1, y.1).max(y.0 + 0.05);
        e.block(vec3(x.0, y.0, z.0), vec3(x.1, top, z.1), color, mat, false);
        top
    };
    const ALLOY: [f32; 3] = [0.40, 0.41, 0.43];
    solid((-0.19, 0.19), (1.03, 1.56), (0.27, 0.56), [0.20, 0.20, 0.21], METAL);
    let head = solid((-0.15, 0.15), (1.04, 1.55), (0.54, 0.63), ALLOY, METAL);
    // Couvre-culasse : deux bossages d'arbres à cames, et les bobines entre eux
    let high = cap(-0.14, 0.14, 1.06, 1.53, 0.70);
    solid((-0.13, -0.035), (1.06, 1.53), (head - 0.02, high), [0.38, 0.03, 0.025], METAL);
    solid((0.035, 0.13), (1.06, 1.53), (head - 0.02, high), [0.38, 0.03, 0.025], METAL);
    solid((-0.03, 0.03), (1.08, 1.50), (head - 0.02, high - 0.02), [0.05, 0.05, 0.05], PLASTIC);
    let box_top = solid((0.27, 0.48), (1.56, 1.76), (0.38, 0.60), [0.05, 0.05, 0.055], PLASTIC);
    let battery = solid((-0.48, -0.30), (1.54, 1.76), (0.38, 0.58), [0.045, 0.05, 0.06], PLASTIC);
    let y = |h: f32| h - RIDE;
    // Collecteur d'admission et ses quatre conduits, puis tuyau du filtre à air
    let rail = (head - 0.07).min(cap(0.30, 0.38, 1.08, 1.50, 0.70) - 0.05);
    e.tube(vec3(0.33, y(rail), 1.08), vec3(0.33, y(rail), 1.52), 0.045, ALLOY, METAL);
    for k in 0..4 {
        let z = 1.12 + 0.12 * k as f32;
        e.tube(vec3(0.14, y(head - 0.05), z), vec3(0.32, y(rail), z), 0.022, ALLOY, METAL);
    }
    e.tube(vec3(0.33, y(rail), 1.50), vec3(0.37, y(box_top - 0.06), 1.62), 0.035, [0.03, 0.03, 0.03], PLASTIC);
    // Échappement, durites, bornes et bouchon d'huile
    e.tube(vec3(-0.24, y(0.46), 1.08), vec3(-0.24, y(0.46), 1.50), 0.05, [0.20, 0.15, 0.12], METAL);
    e.tube(vec3(-0.10, y(head - 0.05), 1.54), vec3(-0.18, y(0.55), 1.80), 0.022, [0.03, 0.03, 0.03], PLASTIC);
    e.tube(vec3(-0.44, y(battery), 1.60), vec3(-0.44, y(battery + 0.015), 1.60), 0.014, [0.5, 0.05, 0.05], PLASTIC);
    e.tube(vec3(-0.34, y(battery), 1.60), vec3(-0.34, y(battery + 0.015), 1.60), 0.014, ALLOY, METAL);
    e.tube(vec3(-0.08, y(high), 1.44), vec3(-0.08, y(high + 0.015), 1.44), 0.025, [0.05, 0.05, 0.05], PLASTIC);
    // Têtes d'amortisseurs
    for s in [-1.0, 1.0] {
        let x = 0.44 * s;
        let top = cap(x - 0.08, x + 0.08, 1.20, 1.36, 0.80) - 0.02;
        e.tube(vec3(x, y(0.40), 1.28), vec3(x, y(top - 0.02), 1.28), 0.085, DARK, PLASTIC);
        e.tube(vec3(x, y(top - 0.02), 1.28), vec3(x, y(top), 1.28), 0.045, ALLOY, METAL);
    }
    // Avant : façade, radiateur et poutre derrière le pare-chocs
    let face = |x: f32| behind(x, 1.0).min(front + 0.08);
    shield(&mut e, &face, 0.25 - RIDE, &|x| (under(x, face(x).min(front - 0.05)) - 0.02).min(front_top + 0.10 - RIDE), DARK, PLASTIC);
    let flat = |x: f32, s: f32| behind(x, s).min(behind(0.0, s));
    let z = flat(0.34, 1.0).min(front + 0.08);
    e.block(vec3(-0.34, 0.30, z), vec3(0.34, front_top.min(0.62), z + 0.025), [0.20, 0.21, 0.22], METAL, false);
    let z = flat(0.55, 1.0).min(front + 0.08);
    e.block(vec3(-0.55, 0.42, z), vec3(0.55, 0.51, z + 0.07), [0.50, 0.51, 0.53], METAL, false);
    // Arrière : panneau couleur caisse et poutre
    let tail = |x: f32| -(behind(x, -1.0).min(-rear_z + 0.04));
    shield(&mut e, &tail, 0.30 - RIDE, &|_| rear_top + 0.01 - RIDE, [0.75; 3], PAINT);
    let z = -flat(0.55, -1.0).min(-rear_z + 0.04);
    e.block(vec3(-0.55, 0.42, z - 0.07), vec3(0.55, 0.51, z), [0.50, 0.51, 0.53], METAL, false);
    e
}

/// Découpe le modèle ; `groups` : (texture, premier indice, nombre).
pub fn cut(model: u8, v: &[Vertex], i: &[u32], groups: &[(u32, i32, i32)]) -> Option<Pieces> {
    let shape = Cut::of(model)?;
    let mut vertices = v.to_vec();
    let mut indices = i.to_vec();
    let mut owner = vec![BODY as u8; v.len()];
    let mut out = Vec::new();
    // Sommets déjà recopiés pour un morceau
    let mut copies: HashMap<(usize, u32), u32> = HashMap::new();
    for &(texture, first, count) in groups {
        let source = &i[first as usize..(first + count) as usize];
        let mut lists: [Vec<u32>; PARTS] = Default::default();
        if texture == CAR_TEXTURE {
            for t in source.chunks_exact(3) {
                let whole = [t[0], t[1], t[2]].map(|k| v[k as usize]);
                let mut rest = vec![whole.to_vec()];
                let mut pieces: Vec<(usize, Vec<Vertex>)> = Vec::new();
                for part in [HOOD, FRONT, REAR] {
                    let far = whole.iter().map(|p| shape.edges(part, p.pos)).fold([f32::MIN; 4], |m, e| std::array::from_fn(|k| m[k].max(e[k])));
                    if far.iter().any(|m| *m <= 0.0) {
                        continue;
                    }
                    let mut next = Vec::new();
                    for poly in std::mem::take(&mut rest) {
                        let mut inside = poly;
                        for k in 0..4 {
                            if inside.is_empty() {
                                break;
                            }
                            let [yes, no] = split(&inside, |p| shape.edges(part, p)[k]);
                            inside = yes;
                            if !no.is_empty() {
                                next.push(no);
                            }
                        }
                        if !inside.is_empty() {
                            pieces.push((part, inside));
                        }
                    }
                    rest = next;
                }
                if pieces.is_empty() {
                    lists[BODY].extend(t);
                    continue;
                }
                if pieces.len() == 1 && rest.is_empty() {
                    let part = pieces[0].0;
                    lists[part].extend(t.iter().map(|k| copy(&mut copies, &mut vertices, &mut owner, part, *k)));
                    continue;
                }
                for (part, poly) in pieces.into_iter().chain(rest.into_iter().map(|p| (BODY, p))) {
                    let base = vertices.len() as u32;
                    lists[part].extend((1..poly.len() as u32 - 1).flat_map(|k| [base, base + k, base + k + 1]));
                    owner.resize(owner.len() + poly.len(), part as u8);
                    vertices.extend(poly);
                }
            }
        } else if texture == PLAIN || texture < CAR_TEXTURE || texture == CLEAR {
            // Accessoires : un feu, une plaque ou une grille suit la pièce qui le contient en entier
            let piece = components(v, source);
            let mut held: HashMap<u32, [bool; PARTS]> = HashMap::new();
            for k in source {
                let e = held.entry(piece[*k as usize]).or_insert([true; PARTS]);
                for part in [HOOD, FRONT, REAR] {
                    let slack = if part == HOOD { 0.015 } else { 0.035 };
                    e[part] &= shape.edges(part, v[*k as usize].pos).iter().all(|d| *d > -slack);
                }
            }
            for t in source.chunks_exact(3) {
                let h = held[&piece[t[0] as usize]];
                match [HOOD, FRONT, REAR].into_iter().find(|p| h[*p]) {
                    Some(part) => lists[part].extend(t.iter().map(|k| copy(&mut copies, &mut vertices, &mut owner, part, *k))),
                    None => lists[BODY].extend(t),
                }
            }
        } else {
            continue; // pièces mobiles : dessinées à part
        }
        for (part, list) in lists.into_iter().enumerate().filter(|(_, l)| !l.is_empty()) {
            out.push((part, texture, indices.len() as i32, list.len() as i32));
            indices.extend(list);
        }
    }
    let &(_, first, count) = groups.iter().find(|g| g.0 == CAR_TEXTURE)?;
    let skin = crate::lamps::Skin { vertices: v, indices: &i[first as usize..(first + count) as usize] };
    let surface = |x: f32, z: f32| skin.reach(glam::vec2(x, z), |p| glam::vec2(p.x, p.z), |p| p.y).unwrap_or(0.35);
    let reach = |x: f32, h: f32, s: f32| skin.reach(glam::vec2(x, h - RIDE), |p| glam::vec2(p.x, p.y), |p| p.z * s).unwrap_or(1.9).clamp(1.4, 2.3);
    let extra = hidden(shape, surface, reach);
    let base = vertices.len() as u32;
    out.push((BODY, PLAIN, indices.len() as i32, extra.indices.len() as i32));
    indices.extend(extra.indices.iter().map(|k| k + base));
    vertices.extend(extra.vertices);
    owner.resize(vertices.len(), BODY as u8);
    let bonds = bonds(model, &vertices, &owner);
    Some(Pieces { vertices, indices, bonds, groups: out })
}

fn copy(copies: &mut HashMap<(usize, u32), u32>, vertices: &mut Vec<Vertex>, owner: &mut Vec<u8>, part: usize, k: u32) -> u32 {
    *copies.entry((part, k)).or_insert_with(|| {
        vertices.push(vertices[k as usize]);
        owner.push(part as u8);
        vertices.len() as u32 - 1
    })
}

/// Attaches de tous les sommets, réparties sur plusieurs fils : il y en a des centaines de milliers.
fn bonds(model: u8, vertices: &[Vertex], owner: &[u8]) -> Vec<Bond> {
    let size = vertices.len().div_ceil(4).max(1);
    std::thread::scope(|s| {
        let work: Vec<_> = vertices.chunks(size).zip(owner.chunks(size)).map(|(v, o)| s.spawn(move || v.iter().zip(o).map(|(v, o)| bond(model, *o as usize, v.pos)).collect::<Vec<_>>())).collect();
        work.into_iter().flat_map(|w| w.join().expect("attaches")).collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cut_cars_keep_all_their_metal() {
        for model in [4u8, 6, 7, 8, 10, 16, 17] {
            let start = std::time::Instant::now();
            let (v, i, groups) = crate::render::car_mesh(model as usize);
            let loaded = start.elapsed().as_millis();
            let p = cut(model, &v, &i, &groups).unwrap();
            let area = |v: &[Vertex], i: &[u32]| i.chunks_exact(3).map(|t| { let [a, b, c] = [t[0], t[1], t[2]].map(|k| v[k as usize].pos); (b - a).cross(c - a).length() as f64 * 0.5 }).sum::<f64>();
            let &(_, first, count) = groups.iter().find(|g| g.0 == CAR_TEXTURE).unwrap();
            let before = area(&v, &i[first as usize..(first + count) as usize]);
            let each: Vec<f64> = (0..PARTS).map(|part| p.groups.iter().filter(|g| g.0 == part && g.1 == CAR_TEXTURE).map(|g| area(&p.vertices, &p.indices[g.2 as usize..(g.2 + g.3) as usize])).sum()).collect();
            println!("{model} : {} sommets, {} après découpe, tôle {before:.2} m², morceaux {each:.2?}, lecture {loaded} ms, total {} ms", v.len(), p.vertices.len(), start.elapsed().as_millis());
            assert!((each.iter().sum::<f64>() - before).abs() < 0.01 * before);
            assert!(each[HOOD] > 0.8 && (model > 15 || each[FRONT] > 0.4 && each[REAR] > 0.4));
            assert!(p.bonds.len() == p.vertices.len() && p.bonds.iter().all(|b| b.weights.iter().map(|w| *w as u32).sum::<u32>() == 65_535));
        }
    }
}
