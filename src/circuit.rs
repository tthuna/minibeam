//! Circuits fermés calculés au lancement : Spa-Francorchamps, Montréal dans son tracé de 1988, Nordschleife
//! et aller-retour sur l'Autobahn A 5.
//! Plans écrits par tools/build_circuits.py (OpenStreetMap et EU-DEM).

use crate::physics::Obb;
use crate::touge::{barrier, nearest, roadside, smoothstep, Decor, CONCRETE, PLAIN, SEATS, SIGNS};
use crate::track::{Tiles, Track, BLOCK, COLUMNS, TILE};
use macroquad::math::{vec2, vec3, Mat3, Vec2, Vec3};
use std::f32::consts::PI;

/// Maille du relief en jeu et portée des calculs autour de la piste.
const CELL: f32 = 2.5;
const REACH: f32 = 52.0;
const FOREST: u8 = 1;
const WATER: u8 = 2;

/// Ce qui distingue un circuit de l'autre.
struct Site {
    /// Distance du bord de piste aux rails : en ligne droite, et dégagement ajouté dans les virages.
    verge: f32,
    run_off: f32,
    gravel: bool,
    /// Murs de béton au lieu de glissières.
    concrete: bool,
    /// Tribunes ajoutées : abscisse, côté (1 à gauche), longueur.
    stands: &'static [(usize, f32, f32)],
    /// Niveau de l'eau, s'il y en a.
    water: Option<f32>,
    trees: (f32, f32),
    /// Vibreurs dans les virages.
    kerbs: bool,
    /// Écart des places de la grille à l'axe.
    lane: f32,
    motorway: bool,
    /// Passes de lissage du profil en long : le relief satellite est bosselé sous la forêt.
    settle: usize,
}

pub fn spa() -> Track {
    build(
        include_bytes!("../assets/spa.bin"),
        &Site { verge: 6.5, run_off: 17.0, gravel: true, concrete: false, stands: &[(1190, -1.0, 60.0)], water: None, trees: (12.0, 19.0), kerbs: true, lane: 3.2, motorway: false, settle: 700 },
    )
}

pub fn montreal() -> Track {
    let stands = &[(175, 1.0, 90.0), (90, 1.0, 60.0), (500, 1.0, 50.0), (2580, 1.0, 60.0), (2780, 1.0, 50.0)];
    build(
        include_bytes!("../assets/montreal.bin"),
        &Site { verge: 3.2, run_off: 9.0, gravel: true, concrete: true, stands, water: Some(4.6), trees: (7.0, 12.0), kerbs: true, lane: 3.2, motorway: false, settle: 700 },
    )
}

pub fn nordschleife() -> Track {
    build(
        include_bytes!("../assets/nordschleife.bin"),
        &Site { verge: 2.2, run_off: 5.0, gravel: false, concrete: false, stands: &[], water: None, trees: (11.0, 19.0), kerbs: true, lane: 2.2, motorway: false, settle: 2200 },
    )
}

pub fn autobahn() -> Track {
    build(
        include_bytes!("../assets/autobahn.bin"),
        &Site { verge: 1.4, run_off: 14.0, gravel: true, concrete: false, stands: &[], water: None, trees: (11.0, 18.0), kerbs: false, lane: 2.8, motorway: true, settle: 4000 },
    )
}

struct Plan {
    size: (usize, usize),
    step: usize,
    start: usize,
    line: Vec<Vec2>,
    /// Demi-largeur de la piste, et dévers des virages relevés (signe : 1 en tournant à droite).
    half: Vec<f32>,
    bank: Vec<f32>,
    /// Voies annexes (stands, karting) : demi-largeur et points.
    roads: Vec<(f32, Vec<Vec2>)>,
    /// Tribune ou non, centre, demi-côtés, cap, hauteur.
    houses: Vec<[f32; 7]>,
    /// Ponts au-dessus de la piste : point de passage, cap, demi-largeur, abscisse.
    bridges: Vec<[f32; 5]>,
    /// Panneaux : abscisse, côté (0 au-dessus), cadre dans la texture, largeur, hauteur, pied, écart au rail.
    signs: Vec<[f32; 10]>,
    heights: Vec<f32>,
    cover: Vec<u8>,
}

impl Plan {
    fn load(data: &[u8]) -> Self {
        let mut at = 0;
        let mut word = || {
            at += 4;
            <[u8; 4]>::try_from(&data[at - 4..at]).unwrap()
        };
        let [w, h, step, count, start, roads, houses, bridges, signs] = [(); 9].map(|_| u32::from_le_bytes(word()) as usize);
        let points = |word: &mut dyn FnMut() -> [u8; 4], n: usize| -> Vec<Vec2> {
            (0..n).map(|_| vec2(f32::from_le_bytes(word()), f32::from_le_bytes(word()))).collect()
        };
        let line = points(&mut word, count);
        let [half, bank] = [(); 2].map(|_| (0..count).map(|_| f32::from_le_bytes(word())).collect());
        let roads = (0..roads)
            .map(|_| {
                let n = u32::from_le_bytes(word()) as usize;
                (f32::from_le_bytes(word()), points(&mut word, n))
            })
            .collect();
        let houses = (0..houses).map(|_| [(); 7].map(|_| f32::from_le_bytes(word()))).collect();
        let bridges = (0..bridges).map(|_| [(); 5].map(|_| f32::from_le_bytes(word()))).collect();
        let signs = (0..signs).map(|_| [(); 10].map(|_| f32::from_le_bytes(word()))).collect();
        let cells = (w / step + 1) * (h / step + 1);
        let heights = data[at..at + cells * 2].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as f32 / 100.0);
        let cover = data[at + cells * 2..].to_vec();
        assert_eq!(cover.len(), cells);
        Plan { size: (w, h), step, start, line, half, bank, roads, houses, bridges, signs, heights: heights.collect(), cover }
    }

    fn origin(&self) -> Vec2 {
        vec2(self.size.0 as f32, self.size.1 as f32) * -0.5
    }

    /// Maille contenant `q` et position dans cette maille.
    fn cell(&self, q: Vec2) -> (usize, Vec2, usize) {
        let (w, h) = (self.size.0 / self.step + 1, self.size.1 / self.step + 1);
        let g = (q - self.origin()) / self.step as f32;
        let (i, j) = ((g.x.max(0.0) as usize).min(w - 2), (g.y.max(0.0) as usize).min(h - 2));
        (j * w + i, g - vec2(i as f32, j as f32), w)
    }

    fn height(&self, q: Vec2) -> f32 {
        let (n, f, w) = self.cell(q);
        let h = &self.heights;
        (h[n] * (1.0 - f.x) + h[n + 1] * f.x) * (1.0 - f.y) + (h[n + w] * (1.0 - f.x) + h[n + w + 1] * f.x) * f.y
    }

    fn cover(&self, q: Vec2) -> u8 {
        self.cover[self.cell(q).0]
    }
}

/// Moyenne glissante répétée sur une boucle fermée.
fn smooth(v: &mut Vec<f32>, passes: usize) {
    let n = v.len();
    for _ in 0..passes {
        let old = v.clone();
        for i in 0..n {
            v[i] = (old[(i + n - 1) % n] + old[i] * 2.0 + old[(i + 1) % n]) * 0.25;
        }
    }
}

/// Maximum sur une fenêtre allant de `back` mètres avant à `ahead` mètres après.
fn widest(v: &[f32], back: usize, ahead: usize) -> Vec<f32> {
    let n = v.len();
    (0..n).map(|i| (0..=back + ahead).step_by(2).map(|k| v[(i + n - ahead + k) % n]).fold(0.0, f32::max)).collect()
}

/// La piste et ses abords, un élément par mètre.
struct Course {
    line: Vec<Vec2>,
    y: Vec<f32>,
    /// Distance du bord de piste au rail, à droite puis à gauche.
    wall: [Vec<f32>; 2],
    /// Force des virages (courbure lissée, en 1/m), étalée sur leurs abords.
    bend: Vec<f32>,
    half: Vec<f32>,
}

impl Course {
    fn new(plan: &Plan, site: &Site) -> Self {
        let (line, n) = (plan.line.clone(), plan.line.len());
        let mut y: Vec<f32> = line.iter().map(|p| plan.height(*p)).collect();
        smooth(&mut y, site.settle);
        if site.motorway {
            // Les deux chaussées à la même hauteur de part et d'autre du terre-plein
            let twin = |i: usize| {
                let facing = (0..n).step_by(4).filter(|j| (i.abs_diff(*j)).min(n - i.abs_diff(*j)) > 300);
                facing.map(|j| (line[i].distance_squared(line[j]), j)).min_by(|a, b| a.0.total_cmp(&b.0)).filter(|t| t.0 < 30.0 * 30.0)
            };
            let level: Vec<f32> = (0..n).map(|i| twin(i).map_or(y[i], |(_, j)| (y[i] + y[j]) * 0.5)).collect();
            y = level;
            smooth(&mut y, 200);
        }
        let mut course = Course { line, y, wall: Default::default(), bend: vec![], half: plan.half.clone() };
        // Courbure signée : positive en tournant à gauche
        let mut turn: Vec<f32> =
            (0..n).map(|i| (course.tangent(i + 5) - course.tangent(i + n - 5)).dot(course.left(i)) / 10.0).collect();
        smooth(&mut turn, 20);
        course.bend = widest(&turn.iter().map(|t| t.abs()).collect::<Vec<_>>(), 14, 14);
        course.wall = [1.0, -1.0].map(|outside: f32| {
            let extra = |t: &f32| site.run_off * smoothstep(1.0 / 260.0, 1.0 / 60.0, t * outside);
            let mut wall = widest(&turn.iter().map(extra).collect::<Vec<_>>(), 20, 45);
            smooth(&mut wall, 250);
            wall.iter().map(|w| w + site.verge).collect()
        });
        course
    }

    fn at(&self, i: usize) -> Vec2 {
        self.line[i % self.line.len()]
    }

    fn tangent(&self, i: usize) -> Vec2 {
        (self.at(i + 1) - self.at(i + self.line.len() - 1)).normalize()
    }

    fn left(&self, i: usize) -> Vec2 {
        let t = self.tangent(i);
        vec2(t.y, -t.x)
    }

    fn wall(&self, i: usize, side: f32) -> f32 {
        self.wall[(side > 0.0) as usize][i % self.line.len()]
    }

    fn half(&self, i: usize) -> f32 {
        self.half[i % self.half.len()]
    }

    /// Distance de `q` au bord de la piste la plus proche.
    fn clear(&self, q: Vec2) -> f32 {
        let d = |i: &usize| self.line[*i].distance_squared(q);
        let i = (0..self.line.len()).min_by(|a, b| d(a).total_cmp(&d(b))).unwrap();
        d(&i).sqrt() - self.half[i]
    }
}

/// Coins d'un rectangle au sol, dans l'ordre.
fn corners(c: Vec2, half: Vec2, yaw: f32) -> [Vec2; 4] {
    let (s, f) = (vec2(yaw.cos(), -yaw.sin()), vec2(yaw.sin(), yaw.cos()));
    [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(a, b)| c + s * half.x * a + f * half.y * b)
}

/// Bâtiment simple : murs enduits, bandeaux de fenêtres et toit plat.
fn house(decor: &mut Decor, foot: Vec3, half: Vec2, yaw: f32, height: f32, tint: [f32; 3]) {
    let p = corners(vec2(foot.x, foot.z), half, yaw);
    let up = |q: Vec2, h: f32| vec3(q.x, foot.y + h, q.y);
    for k in 0..4 {
        let (a, b) = (p[k], p[(k + 1) % 4]);
        let d = b - a;
        let n = vec3(d.y, 0.0, -d.x);
        let u = d.length() / 4.0;
        decor.quad(CONCRETE, [up(a, -3.0), up(b, -3.0), up(b, height), up(a, height)], [n; 4], [(0.0, height / 4.0), (u, height / 4.0), (u, 0.0), (0.0, 0.0)], tint, 0);
        let out = n.normalize_or_zero() * 0.06;
        let mut floor = 1.0;
        while d.length() > 5.0 && floor + 1.6 < height {
            let (a, b) = (a + d * 0.06, b - d * 0.06);
            decor.plain([up(a, floor) + out, up(b, floor) + out, up(b, floor + 1.3) + out, up(a, floor + 1.3) + out], n, [0.05, 0.06, 0.075], 12);
            floor += 3.2;
        }
    }
    decor.plain(p.map(|q| up(q, height)), Vec3::Y, [0.16, 0.16, 0.17], 0);
}

/// Tribune dont les gradins descendent vers `front`.
fn grandstand(decor: &mut Decor, foot: Vec3, half: Vec2, front: Vec2, height: f32) {
    let side = vec2(front.y, -front.x);
    let c = vec2(foot.x, foot.z);
    let at = |s: f32, f: f32, h: f32| {
        let q = c + side * half.x * s + front * half.y * f;
        vec3(q.x, foot.y + h, q.y)
    };
    let f3 = vec3(front.x, 0.0, front.y);
    let (u, v) = (half.x * 2.0 / 8.0, 2.0);
    decor.quad(SEATS, [at(-1.0, 1.0, 1.2), at(1.0, 1.0, 1.2), at(1.0, -0.9, height), at(-1.0, -0.9, height)], [f3 * 0.5 + Vec3::Y; 4], [(0.0, v), (u, v), (u, 0.0), (0.0, 0.0)], [1.0; 3], 0);
    let grey = [0.45, 0.46, 0.48];
    decor.plain([at(-1.0, 1.0, -2.0), at(1.0, 1.0, -2.0), at(1.0, 1.0, 1.2), at(-1.0, 1.0, 1.2)], f3, grey, 0);
    decor.plain([at(-1.0, -1.0, -2.0), at(1.0, -1.0, -2.0), at(1.0, -1.0, height + 1.0), at(-1.0, -1.0, height + 1.0)], -f3, grey, 0);
    for s in [-1.0, 1.0] {
        let n = vec3(side.x, 0.0, side.y) * s;
        decor.plain([at(s, 1.0, -2.0), at(s, -1.0, -2.0), at(s, -1.0, height), at(s, 1.0, 1.2)], n, grey, 0);
    }
    // Toiture fine sur poteaux
    let roof = height + 3.2;
    decor.plain([at(-1.0, 0.6, roof), at(1.0, 0.6, roof), at(1.0, -1.1, roof - 0.5), at(-1.0, -1.1, roof - 0.5)], Vec3::Y, [0.7, 0.71, 0.73], 3);
    for k in 0..=(half.x / 5.0) as usize {
        let s = -1.0 + 2.0 * k as f32 / (half.x / 5.0).floor().max(1.0);
        decor.block(at(s, -0.95, height / 2.0 + 1.4), vec3(0.12, height / 2.0 + 1.6, 0.12), 0.0, [0.3, 0.31, 0.33], 2);
    }
}

/// Pont routier sur piles, avec ses rampes d'accès quand la place le permet.
fn bridge(decor: &mut Decor, boxes: &mut Vec<Obb>, course: &Course, ground: &dyn Fn(Vec2) -> Vec3, b: &[f32; 5]) {
    let &[x, z, yaw, wide, s] = b;
    let (c, along) = (vec2(x, z), vec2(yaw.sin(), yaw.cos()));
    let side = vec2(along.y, -along.x);
    // De part et d'autre, premier endroit dégagé derrière les rails : le tablier va d'une pile à l'autre
    let pier = |end: f32| (6..60).map(|f| f as f32 * end).find(|f| course.clear(c + along * *f) > 3.4).unwrap_or(60.0 * end);
    let piers = [pier(-1.0), pier(1.0)];
    let (c, span) = (c + along * (piers[0] + piers[1]) * 0.5, (piers[1] - piers[0]) * 0.5);
    let (deck, reach) = (course.y[s as usize] + 6.2, span + 5.0);
    let grey = [0.50, 0.50, 0.49];
    let at = |f: f32, l: f32, y: f32| {
        let q = c + along * f + side * l;
        vec3(q.x, y, q.y)
    };
    decor.block(at(0.0, 0.0, deck - 0.45), vec3(wide, 0.45, reach), yaw, grey, 0);
    for l in [-1.0, 1.0] {
        decor.block(at(0.0, l * (wide - 0.1), deck + 0.5), vec3(0.1, 0.5, reach), yaw, [0.42, 0.45, 0.47], 2);
    }
    for end in [-1.0, 1.0] {
        let foot = ground(c + along * span * end).y - 1.0;
        let (middle, half) = ((foot + deck - 0.9) / 2.0, (deck - 0.9 - foot) / 2.0);
        decor.block(at(span * end, 0.0, middle), vec3(wide * 0.8, half, 0.45), yaw, grey, 0);
        boxes.push(Obb::new(at(span * end, 0.0, middle), vec3(wide * 1.6, half * 2.0, 0.9), Mat3::from_rotation_y(yaw)));
        let (near, far) = (reach * end, (reach + 55.0) * end);
        if (0..=6).any(|k| course.clear(c + along * (near + (far - near) * k as f32 / 6.0)) < 4.0) {
            continue;
        }
        // Rampe en terre : chaussée, talus des deux côtés
        let low = ground(c + along * far).y - 0.2;
        decor.plain([at(near, -wide, deck), at(near, wide, deck), at(far, wide, low), at(far, -wide, low)], Vec3::Y, [0.075, 0.075, 0.08], 0);
        for l in [-1.0, 1.0] {
            let foot = |f: f32| at(f, l * (wide + 8.0), ground(c + along * f + side * l * (wide + 8.0)).y - 0.5);
            let n = vec3(side.x, 0.0, side.y) * l + Vec3::Y;
            decor.plain([at(near, l * wide, deck), at(far, l * wide, low), foot(far), foot(near)], n, [0.055, 0.085, 0.022], 0);
        }
        let wall = [at(near, -wide - 8.0, low - 1.0), at(near, wide + 8.0, low - 1.0), at(near, wide, deck), at(near, -wide, deck)];
        decor.plain(wall, vec3(along.x, 0.0, along.y) * -end, [0.055, 0.085, 0.022], 0);
    }
}

/// Panneau face aux voitures, sur poteaux ou sur portique.
fn sign(decor: &mut Decor, course: &Course, ground: &dyn Fn(Vec2) -> Vec3, s: &[f32; 10]) -> (Vec2, f32) {
    let &[s, side, u0, v0, u1, v1, width, height, foot, out] = s;
    let i = s as usize;
    let (t, left) = (course.tangent(i), course.left(i));
    let (t3, left3) = (vec3(t.x, 0.0, t.y), vec3(left.x, 0.0, left.y));
    let yaw = t.x.atan2(t.y);
    let steel = [0.36, 0.37, 0.39];
    let offset = if side == 0.0 { 0.0 } else { side * (course.half(i) + course.wall(i, side) + out + width / 2.0) };
    let q = course.at(i) + left * offset;
    let base = ground(q);
    let c = base.with_y(if side == 0.0 { course.y[i] } else { base.y }) + Vec3::Y * (foot + height / 2.0);
    let (a, up) = (left3 * width / 2.0, Vec3::Y * height / 2.0);
    decor.quad(SIGNS, [c + a - up, c - a - up, c - a + up, c + a + up], [-t3; 4], [(u0, v1), (u1, v1), (u1, v0), (u0, v0)], [1.0; 3], 3);
    decor.block(c + t3 * 0.06, vec3(width / 2.0, height / 2.0, 0.03), yaw, steel, 2);
    if side == 0.0 {
        let reach = [-1.0, 1.0].map(|s: f32| s * (course.half(i) + course.wall(i, s) + 0.5));
        for r in reach {
            let p = ground(course.at(i) + left * r);
            let top = c.y + 0.4 - p.y;
            decor.block(p + Vec3::Y * (top / 2.0) + t3 * 0.3, vec3(0.16, top / 2.0, 0.16), yaw, steel, 2);
        }
        for h in [-0.8, 0.4] {
            decor.block(c + t3 * 0.3 + left3 * (reach[0] + reach[1]) / 2.0 + Vec3::Y * h, vec3((reach[1] - reach[0]) / 2.0, 0.12, 0.12), yaw, steel, 2);
        }
    } else {
        let spread = if width > 2.0 { width * 0.35 } else { 0.0 };
        for l in [-spread, spread] {
            let high = (foot + height) / 2.0;
            decor.block(base + left3 * l + t3 * 0.12 + Vec3::Y * (high - 0.2), vec3(0.05, high, 0.05), yaw, steel, 2);
        }
    }
    (q, width / 2.0)
}

fn build(data: &[u8], site: &Site) -> Track {
    let plan = Plan::load(data);
    let course = Course::new(&plan, site);
    let (n, origin) = (course.line.len(), plan.origin());
    assert!(n < 32768, "abscisse codée sur 32768 m");
    let (w, h) = plan.size;

    // Relief : la piste et ses dégagements sont à niveau, le terrain réel reprend derrière les rails
    let size = ((w as f32 / CELL) as usize + 1, (h as f32 / CELL) as usize + 1);
    let mut heights = Vec::with_capacity(size.0 * size.1);
    for (k, (d, i)) in nearest(&course.line, origin, size, CELL, REACH).into_iter().enumerate() {
        let q = origin + vec2((k % size.0) as f32, (k / size.0) as f32) * CELL;
        let wild = plan.height(q);
        if d == f32::MAX {
            heights.push(wild);
            continue;
        }
        let rel = q - course.line[i];
        let slope = (course.y[(i + 1) % n] - course.y[(i + n - 1) % n]) * 0.5;
        let road = course.y[i] + slope * rel.dot(course.tangent(i)).clamp(-3.0, 3.0);
        let wall = course.wall(i, rel.dot(course.left(i)));
        // Près de la limite de portée, le raccord doit être terminé.
        let half = course.half[i];
        let part = smoothstep(wall + 1.5, (wall + 16.0).min(REACH - half - 1.0), d - half);
        // Virages en dévers : l'intérieur plonge à partir du milieu de la piste
        let inner = -rel.dot(course.left(i)) * plan.bank[i].signum();
        let road = road - plan.bank[i].abs() * 0.2 * inner.clamp(0.0, half);
        heights.push(road + (wild - road) * part);
    }
    // Loin de la piste, des blocs plats suffisent : le sol suit exactement les deux triangles qui seront dessinés
    let blocks = ((size.0 - 1) / BLOCK, (size.1 - 1) / BLOCK);
    let touched: Vec<bool> = {
        let mut touched = vec![false; blocks.0 * blocks.1];
        for p in &course.line {
            let g = (*p - origin) / (CELL * BLOCK as f32);
            let r = REACH / (CELL * BLOCK as f32) + 0.1;
            for z in (g.y - r).max(0.0) as usize..=((g.y + r) as usize).min(blocks.1 - 1) {
                for x in (g.x - r).max(0.0) as usize..=((g.x + r) as usize).min(blocks.0 - 1) {
                    touched[z * blocks.0 + x] = true;
                }
            }
        }
        touched
    };
    for (k, _) in touched.iter().enumerate().filter(|t| !t.1) {
        let first = k / blocks.0 * BLOCK * size.0 + k % blocks.0 * BLOCK;
        let [a, b, c, d] = [0, BLOCK, BLOCK * size.0, BLOCK * size.0 + BLOCK].map(|o| heights[first + o]);
        for j in 0..=BLOCK {
            for i in 0..=BLOCK {
                let (u, v) = (i as f32 / BLOCK as f32, j as f32 / BLOCK as f32);
                let (dx, dz) = if u > v { (b - a, d - b) } else { (d - c, c - a) };
                heights[first + j * size.0 + i] = a + dx * u + dz * v;
            }
        }
    }

    // Tuiles des cartes de surface : celles que touchent la piste et les voies annexes
    let count = (w.div_ceil(TILE), h.div_ceil(TILE));
    let mut index = vec![0u16; count.0 * count.1];
    let mut tiles = 1u16;
    let spots = course.line.iter().map(|p| (*p, REACH)).chain(plan.roads.iter().flat_map(|(w, r)| r.iter().map(move |p| (*p, w + 8.0))));
    for (p, r) in spots {
        let g = (p - origin) / TILE as f32;
        let r = r / TILE as f32;
        for z in (g.y - r).max(0.0) as usize..((g.y + r).max(0.0).ceil() as usize).min(count.1) {
            for x in (g.x - r).max(0.0) as usize..((g.x + r).max(0.0).ceil() as usize).min(count.0) {
                let slot = &mut index[z * count.0 + x];
                if *slot == 0 {
                    *slot = tiles;
                    tiles += 1;
                }
            }
        }
    }
    let tiles_map = Tiles { size: count, index };
    let area = (tiles as usize).div_ceil(COLUMNS) * COLUMNS * TILE * TILE;

    // Voies annexes : distance à leur bord, bornée à 8 m
    let mut other = vec![8.0f32; area];
    for (width, road) in &plan.roads {
        for p in road {
            let (c, r) = (*p - origin, width + 8.0);
            for z in (c.y - r).max(0.0) as usize..((c.y + r).max(0.0) as usize).min(h) {
                for x in (c.x - r).max(0.0) as usize..((c.x + r).max(0.0) as usize).min(w) {
                    let d = c.distance(vec2(x as f32 + 0.5, z as f32 + 0.5)) - width;
                    let k = tiles_map.pixel(x, z);
                    other[k] = other[k].min(d);
                }
            }
        }
    }

    // Cartes de surface, même codage que build_track.py
    let mut near = vec![(f32::MAX, 0usize); area];
    let (mut surface, mut along) = ([254u8, 0, 255, 255].repeat(area), vec![0u8; area * 4]);
    let coded = |v: f32| ((v.clamp(0.0, 1.0) * 65535.0) as u16).to_be_bytes();
    let byte = |v: f32| ((v.clamp(-8.0, 8.0) / 16.0 + 0.5) * 255.0) as u8;
    for (t, _) in tiles_map.index.iter().enumerate().filter(|t| *t.1 > 0) {
        let (tx, tz) = (t % count.0 * TILE, t / count.0 * TILE);
        let corner = origin + vec2(tx as f32, tz as f32);
        let (low, high) = (corner - REACH, corner + TILE as f32 + REACH);
        let part: Vec<usize> = (0..n).filter(|i| course.line[*i].cmpge(low).all() && course.line[*i].cmple(high).all()).collect();
        let points: Vec<Vec2> = part.iter().map(|i| course.line[*i]).collect();
        for (k, (d, i)) in nearest(&points, corner + 0.5, (TILE, TILE), 1.0, REACH).into_iter().enumerate() {
            let (x, z) = (tx + k % TILE, tz + k / TILE);
            let at = tiles_map.pixel(x, z);
            let far = d == f32::MAX;
            let i = if far { 0 } else { part[i] };
            near[at] = (d, i);
            let q = origin + vec2(x as f32 + 0.5, z as f32 + 0.5);
            let sd = if far { 60.0 } else { d - course.half[i] };
            let (rel, t) = (q - course.line[i], course.tangent(i));
            let (ahead, side) = (rel.dot(t), rel.dot(course.left(i)));
            let wall = course.wall(i, side);
            let trap = if site.gravel && !far && wall > site.verge + site.run_off * 0.45 { (3.5 - sd).max(sd - wall + 1.2) } else { 8.0 };
            // Pas de gravier sur les voies annexes
            let trap = trap.max(1.5 - other[at]);
            let [a, b] = coded((sd + 64.0) / 128.0);
            surface[at * 4..at * 4 + 4].copy_from_slice(&[a, b, byte(other[at]), byte(trap)]);
            // Abscisse sur 23 bits : deux octets, puis les sept bits bas du troisième, dont le premier marque les vibreurs
            let s = ((i as f32 + ahead).max(0.0) as f64 * 256.0) as u32;
            let kerb = site.kerbs && !far && course.bend[i] > 1.0 / 150.0;
            let lateral = ((side + 12.0) / 24.0 * 255.0).clamp(0.0, 255.0) as u8;
            along[at * 4..at * 4 + 4].copy_from_slice(&[(s >> 15) as u8, (s >> 7) as u8, (s & 127) as u8 | (kerb as u8) << 7, lateral]);
        }
    }

    let mut track = Track { size, cell: CELL, heights, surface, kerb: along, start: plan.start as f32, tiles: Some(tiles_map), coarse: touched.iter().map(|t| !t).collect(), motorway: site.motorway, lane: site.lane, ..Default::default() };
    let ground = |q: Vec2| vec3(q.x, track.ground(q.x, q.y).0, q.y);
    let pixel = |q: Vec2| {
        let g = (q - origin).clamp(Vec2::ZERO, vec2(w as f32 - 1.0, h as f32 - 1.0));
        track.tiles.as_ref().unwrap().pixel(g.x as usize, g.y as usize)
    };
    let (mut decor, mut boxes) = (Decor::default(), Vec::new());

    // Rails ou murs, interrompus aux voies des stands et dans les replis du tracé
    for i in (0..n).step_by(4) {
        let j = (i + 4).min(n);
        for side in [-1.0, 1.0] {
            let at = |i: usize| course.at(i) + course.left(i) * side * (course.half(i) + course.wall(i, side));
            let (a, b) = (at(i), at(j));
            let mid = a.lerp(b, 0.5);
            if course.clear(mid) < course.wall(i, side) * 0.85 || other[pixel(mid)] < 1.0 || (b - a).dot(course.tangent(i)) <= 0.5 {
                continue;
            }
            let inward = course.left(i + 2) * -side;
            let inward = vec3(inward.x, 0.0, inward.y);
            let (a, b) = (ground(a), ground(b));
            roadside(&mut decor, &mut boxes, a, b, inward, site.concrete);
            // Piles de pneus au bout des dégagements
            if course.wall(i, side) > site.verge + site.run_off * 0.7 {
                let d = b - a;
                let c = (a + b) * 0.5 + inward * 0.5 + Vec3::Y * 0.5;
                let color = if i / 4 % 2 == 0 { [0.55, 0.04, 0.03] } else { [0.72, 0.72, 0.72] };
                let (long, yaw) = (d.length() / 2.0, d.x.atan2(d.z));
                decor.block(c, vec3(0.4, 0.55, long), yaw, [0.035, 0.035, 0.038], 3);
                decor.block(c + Vec3::Y * 0.1, vec3(0.42, 0.18, long), yaw, color, 3);
                boxes.push(barrier(a + inward * 0.5, b + inward * 0.5, 1.0, 0.8));
            }
        }
    }

    // Bâtiments et tribunes relevés, sauf ceux qui mordent sur la piste
    let mut built: Vec<(Vec2, f32)> = vec![];
    let free = |c: Vec2, half: Vec2, yaw: f32, gap: f32| {
        let p = corners(c, half, yaw);
        (0..4).all(|k| (0..5).all(|s| course.clear(p[k].lerp(p[(k + 1) % 4], s as f32 / 5.0)) > gap)) && course.clear(c) > gap
    };
    let face = |c: Vec2| {
        let d = |p: &&Vec2| p.distance_squared(c);
        (*course.line.iter().min_by(|a, b| d(a).total_cmp(&d(b))).unwrap() - c).normalize()
    };
    let solid = |c: Vec2, half: Vec2, yaw: f32, height: f32| {
        let y = ground(c).y;
        Obb::new(vec3(c.x, y + height / 2.0 - 1.0, c.y), vec3(half.x * 2.0, height + 2.0, half.y * 2.0), Mat3::from_rotation_y(yaw))
    };
    for &[stand, x, z, hx, hz, yaw, height] in &plan.houses {
        let (c, size) = (vec2(x, z), vec2(hx, hz));
        if !free(c, size, yaw, site.verge + 1.0) {
            continue;
        }
        if stand > 0.5 {
            // Gradins tournés vers la piste, dans l'axe du bâtiment
            let (s, f) = (vec2(yaw.cos(), -yaw.sin()), vec2(yaw.sin(), yaw.cos()));
            let (axis, size) = if hx > hz { (f, size) } else { (s, vec2(hz, hx)) };
            let front = axis * face(c).dot(axis).signum();
            grandstand(&mut decor, ground(c), size, front, height.clamp(5.0, 11.0));
        } else {
            let tone = 0.62 + 0.3 * ((x * 0.37).sin() * (z * 0.23).cos()).abs();
            house(&mut decor, ground(c), size, yaw, height, [tone, tone * 0.97, tone * 0.91]);
        }
        boxes.push(solid(c, size, yaw, height));
        built.push((c, size.length()));
    }
    for &(i, side, length) in site.stands {
        let (f, size) = (course.left(i) * -side, vec2(length / 2.0, 6.0));
        let c = course.at(i) - f * (course.half(i) + course.wall(i, side) + 10.0);
        let yaw = f.x.atan2(f.y);
        if free(c, size, yaw, site.verge) && plan.cover(c) != WATER {
            grandstand(&mut decor, ground(c), size, f, 7.5);
            boxes.push(solid(c, size, yaw, 7.5));
            built.push((c, size.length()));
        }
    }

    // Portique au-dessus de la ligne de départ
    let (t, left) = (course.tangent(plan.start), course.left(plan.start));
    let (foot, yaw) = (ground(course.at(plan.start)), t.x.atan2(t.y));
    let reach = [-1.0, 1.0].map(|s: f32| s * (course.half(plan.start) + course.wall(plan.start, s) + 0.9));
    for r in reach {
        let p = ground(course.at(plan.start) + left * r);
        decor.block(p + Vec3::Y * 3.0, vec3(0.2, 3.4, 0.2), yaw, [0.4, 0.41, 0.43], 2);
    }
    let middle = foot + vec3(left.x, 0.0, left.y) * (reach[0] + reach[1]) / 2.0 + Vec3::Y * 6.2;
    let span = (reach[1] - reach[0]) / 2.0;
    decor.block(middle, vec3(span + 0.2, 0.45, 0.25), yaw, [0.75, 0.76, 0.78], 3);
    // Damier sur les deux faces du portique
    let across = vec3(left.x, 0.0, left.y);
    for k in 0..(span * 2.0 / 0.45) as usize {
        for row in 0..2 {
            if (k + row) % 2 == 0 {
                let c = middle + across * (k as f32 * 0.45 + 0.225 - span) + Vec3::Y * (row as f32 * 0.45 - 0.225);
                decor.block(c, vec3(0.225, 0.225, 0.27), yaw, [0.02, 0.02, 0.022], 3);
            }
        }
    }

    for b in &plan.bridges {
        bridge(&mut decor, &mut boxes, &course, &ground, b);
        let along = vec2(b[2].sin(), b[2].cos());
        built.extend((-9..=9).map(|k| (vec2(b[0], b[1]) + along * k as f32 * 10.0, b[3] + 8.0)));
    }
    for s in &plan.signs {
        built.push(sign(&mut decor, &course, &ground, s));
    }
    if site.motorway {
        // Balises blanches à bande noire tous les 50 m
        for i in (25..n).step_by(50) {
            let p = ground(course.at(i) - course.left(i) * (course.half(i) + course.wall(i, -1.0) + 0.35));
            let t = course.tangent(i);
            decor.block(p + Vec3::Y * 0.5, vec3(0.06, 0.6, 0.05), t.x.atan2(t.y), [0.85, 0.85, 0.83], 3);
            decor.block(p + Vec3::Y * 0.92, vec3(0.065, 0.1, 0.055), t.x.atan2(t.y), [0.02; 3], 3);
        }
    }

    if let Some(level) = site.water {
        const FAR: f32 = 3500.0;
        let p = [(-FAR, -FAR), (FAR, -FAR), (FAR, FAR), (-FAR, FAR)].map(|(x, z)| vec3(x, level, z));
        decor.quad(PLAIN, p, [Vec3::Y; 4], [(0.0, 0.0); 4], [0.018, 0.045, 0.055], 12);
    }

    // Arbres
    let mut seed = 58u32;
    let mut random = move |a: f32, b: f32| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        a + (b - a) * (seed >> 8) as f32 / (1 << 24) as f32
    };
    const SPACING: usize = 9;
    // Forêt clairsemée là où on ne la voit que de loin
    const WIDE: f32 = 40.0;
    let wide = (w / WIDE as usize + 1, h / WIDE as usize + 1);
    let sparse: Vec<Vec2> = course.line.iter().step_by(10).copied().collect();
    let close = nearest(&sparse, origin, wide, WIDE, 210.0);
    // Ce qui est construit, par maille : le parcourir en entier pour chaque arbre serait trop long
    let mut sites: std::collections::HashMap<(i32, i32), Vec<(Vec2, f32)>> = Default::default();
    let cell = |v: f32| (v / 50.0).floor() as i32;
    for &(c, r) in &built {
        for x in cell(c.x - r - 3.0)..=cell(c.x + r + 3.0) {
            for z in cell(c.y - r - 3.0)..=cell(c.y + r + 3.0) {
                sites.entry((x, z)).or_default().push((c, r));
            }
        }
    }
    for gz in 0..h / SPACING {
        for gx in 0..w / SPACING {
            let q = origin + vec2((gx * SPACING) as f32 + random(0.5, 8.5), (gz * SPACING) as f32 + random(0.5, 8.5));
            let (scale, kind, yaw) = (random(site.trees.0, site.trees.1), random(0.0, 4.0).floor().min(3.0), random(0.0, PI));
            let (light, luck) = (random(0.75, 1.05), random(0.0, 1.0));
            let g = ((q - origin) / WIDE).round();
            let distant = close[(g.y as usize).min(wide.1 - 1) * wide.0 + (g.x as usize).min(wide.0 - 1)].0 == f32::MAX;
            let scale = if distant { scale * 1.3 } else { scale };
            let dense = match plan.cover(q) {
                FOREST => 0.9,
                WATER => 0.0,
                _ => 0.035,
            } * if distant { 0.2 } else { 1.0 };
            let (d, i) = near[pixel(q)];
            let wall = if d == f32::MAX { 0.0 } else { course.wall(i, (q - course.line[i]).dot(course.left(i))) };
            let sd = if d == f32::MAX { 60.0 } else { d - course.half[i] };
            let blocked = sites.get(&(cell(q.x), cell(q.y))).into_iter().flatten().any(|(c, r)| c.distance(q) < r + 3.0);
            if luck > dense || sd < wall + 5.0 || other[pixel(q)] < 4.0 || blocked {
                continue;
            }
            let foot = ground(q) - Vec3::Y * 0.2;
            if site.water.is_some_and(|level| foot.y < level + 0.6) {
                continue;
            }
            decor.tree(foot, scale, kind, yaw, [light, light, light * 0.9]);
            if sd < 45.0 {
                boxes.push(Obb::new(foot + Vec3::Y * 2.0, vec3(0.5, 5.0, 0.5), Mat3::from_rotation_y(yaw)));
            }
        }
    }

    track.grid = (0..8)
        .map(|k| {
            let i = plan.start - 8 - k * 9;
            let t = course.tangent(i);
            (ground(course.at(i) + course.left(i) * if k % 2 == 0 { site.lane } else { -site.lane }), t.x.atan2(t.y))
        })
        .collect();
    track.line = course.line.iter().zip(&course.y).map(|(p, y)| vec3(p.x, *y, p.y)).collect();
    track.boxes = boxes;
    track.decor = Some(decor);
    track.sort_boxes();
    track
}

#[cfg(test)]
mod tests {
    use crate::track::{get, Surface, MAPS};
    use macroquad::math::vec2;

    #[test]
    fn circuits_have_their_real_length_and_a_free_smooth_road() {
        for (map, length, climb) in [
            (2u8, 7004.0, 90.0..115.0),
            (3, 4390.0, 0.0..3.0),
            (4, 20832.0, 270.0..320.0),
            (5, 19812.0, 5.0..30.0),
        ] {
            let (track, name) = (get(map), MAPS[map as usize].0);
            let line = &track.line;
            let heights = line.iter().map(|p| p.y);
            let rise = heights.clone().fold(f32::MIN, f32::max) - heights.fold(f32::MAX, f32::min);
            println!("{name} : {} m, dénivelé {rise:.0} m, {} obstacles", line.len(), track.boxes.len());
            assert!((line.len() as f32 / length - 1.0).abs() < 0.006);
            assert!(climb.contains(&rise), "{rise}");
            for (p, _) in &track.grid {
                assert_eq!(track.surface(p.x, p.z), Surface::Asphalt);
            }
            for (i, p) in line.iter().enumerate() {
                assert_eq!(track.surface(p.x, p.z), Surface::Asphalt);
                let (h, n) = track.ground(p.x, p.z);
                assert!((h - p.y).abs() < 0.3 && n.y > 0.95, "bosse à {i} : {h} / {}", p.y);
            }
            for b in &track.boxes {
                let d = line.iter().map(|p| vec2(p.x - b.center.x, p.z - b.center.z).length()).fold(f32::MAX, f32::min);
                let gap = match map { 4 => 5.6, 5 => 10.2, _ => 8.0 };
                assert!(d > gap, "obstacle sur la piste de {name} en {}", b.center);
            }
            let kerbs = track.kerb.chunks_exact(4).filter(|k| k[2] > 127).count();
            let gravel = track.surface.chunks_exact(4).filter(|s| s[3] < 128).count();
            println!("  vibreurs {kerbs}, gravier {gravel} m²");
            assert!(kerbs > 5000 || map == 5);
            assert!(gravel > 3000 || map == 4);
        }
    }
}
