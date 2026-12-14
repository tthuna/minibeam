//! Circuits : relief, nature du sol et obstacles.
//! Les fichiers de Magny-Cours viennent de tools/build_track.py (OpenStreetMap et IGN).

use crate::engine::Image;
use crate::physics::Obb;
use crate::props::{furnish, Spot};
use glam::{ivec2, vec3, IVec2, Mat3, Vec3};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::LazyLock;

pub static TRACK: LazyLock<Track> = LazyLock::new(|| furnish(Track::load()));
pub static TOUGE: LazyLock<Track> = LazyLock::new(|| furnish(crate::touge::build()));
pub static SPA: LazyLock<Track> = LazyLock::new(|| furnish(crate::circuit::spa()));
pub static MONTREAL: LazyLock<Track> = LazyLock::new(|| furnish(crate::circuit::montreal()));
pub static NORDSCHLEIFE: LazyLock<Track> = LazyLock::new(|| furnish(crate::circuit::nordschleife()));
pub static AUTOBAHN: LazyLock<Track> = LazyLock::new(|| furnish(crate::circuit::autobahn()));

/// Nom et description de chaque circuit ; l'indice circule sur le réseau.
pub const MAPS: [(&str, &str); 6] = [
    ("Magny-Cours", "Circuit de Nevers Magny-Cours"),
    ("Mont Haruna", "Route 33 du mont Haruna, Japon"),
    ("Spa-Francorchamps", "Circuit de Spa-Francorchamps, Belgique"),
    ("Montréal 1988", "Circuit Gilles-Villeneuve, tracé de 1988"),
    ("Nordschleife", "Nürburgring Nordschleife, Allemagne"),
    ("Autobahn A 5", "Autobahn A 5, Darmstadt - Francfort"),
];

pub fn get(map: u8) -> &'static Track {
    match map {
        0 => &TRACK,
        1 => &TOUGE,
        2 => &SPA,
        3 => &MONTREAL,
        4 => &NORDSCHLEIFE,
        _ => &AUTOBAHN,
    }
}

/// Circuit affiché par ce joueur : celui de l'hôte.
static CURRENT: AtomicU8 = AtomicU8::new(0);

pub fn current_map() -> u8 {
    CURRENT.load(Ordering::Relaxed)
}

pub fn set_current_map(map: u8) {
    CURRENT.store(map, Ordering::Relaxed);
}

pub fn current() -> &'static Track {
    get(current_map())
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Surface {
    Asphalt,
    Kerb,
    Grass,
    Gravel,
}

impl Surface {
    /// (adhérence, résistance au roulement), en fraction de la charge.
    pub fn tyre(self) -> (f32, f32) {
        match self {
            Surface::Asphalt => (1.15, 0.0),
            Surface::Kerb => (1.0, 0.0),
            Surface::Grass => (0.6, 0.05),
            Surface::Gravel => (0.55, 0.45),
        }
    }
}

/// Côté d'une tuile des cartes de surface, et nombre de tuiles par rangée de l'image.
pub const TILE: usize = 64;
pub const COLUMNS: usize = 64;
/// Côté, en mailles, des blocs de relief qui peuvent être dessinés d'un seul tenant.
pub const BLOCK: usize = 8;
/// Maille de rangement des obstacles.
const BIN: f32 = 32.0;

/// Cartes de surface découpées : seules les tuiles proches de la piste existent, les autres renvoient à la tuile 0.
pub struct Tiles {
    pub size: (usize, usize),
    pub index: Vec<u16>,
}

impl Tiles {
    /// Rang du pixel (x, z) du circuit dans l'image des tuiles.
    pub fn pixel(&self, x: usize, z: usize) -> usize {
        let tile = self.index[z / TILE * self.size.0 + x / TILE] as usize;
        (tile / COLUMNS * TILE + z % TILE) * COLUMNS * TILE + tile % COLUMNS * TILE + x % TILE
    }
}

#[derive(Default)]
pub struct Track {
    /// Nombre de points du relief en x et en z ; 0 = sol plat infini (tests).
    pub size: (usize, usize),
    pub cell: f32,
    pub heights: Vec<f32>,
    /// Blocs de relief plats, loin de la piste ; vide, tout est dessiné finement.
    pub coarse: Vec<bool>,
    /// Cartes RGBA de 1 m par pixel, lues aussi par le shader du terrain.
    pub surface: Vec<u8>,
    pub kerb: Vec<u8>,
    /// Découpage des deux cartes ; absent, elles couvrent tout le terrain.
    pub tiles: Option<Tiles>,
    pub boxes: Vec<Obb>,
    /// Obstacles à portée de chaque maille du sol ; vide, on les parcourt tous.
    pub bins: HashMap<IVec2, Vec<u32>>,
    /// Places de départ : position au sol et cap.
    pub grid: Vec<(Vec3, f32)>,
    /// Abscisse de la ligne de départ, en mètres.
    pub start: f32,
    /// Milieu de la route, un point par mètre (vide à Magny-Cours : voir `outline`).
    pub line: Vec<Vec3>,
    /// Tracé simplifié pour la mini-carte.
    pub outline: Vec<Vec3>,
    /// Route de montagne ouverte, et non circuit fermé.
    pub mountain: bool,
    /// Autoroute : marquage des voies au lieu de celui d'un circuit.
    pub motorway: bool,
    /// Écart des places de la grille à l'axe de la piste.
    pub lane: f32,
    pub decor: Option<crate::touge::Decor>,
    /// Objets à renverser, à leur place d'origine.
    pub props: Vec<Spot>,
}

impl Track {
    fn load() -> Self {
        let data = include_bytes!("../assets/track.bin");
        let mut words = data.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]);
        let size = [(); 2].map(|_| u32::from_le_bytes(words.next().unwrap()) as usize);
        let cell = f32::from_le_bytes(words.next().unwrap());
        let boxes = u32::from_le_bytes(words.next().unwrap()) as usize;
        let mut floats = words.map(f32::from_le_bytes);
        let mut take = |n: usize| -> Vec<f32> { floats.by_ref().take(n).collect() };
        let heights = take(size[0] * size[1]);
        let boxes = take(boxes * 7)
            .chunks_exact(7)
            .map(|b| Obb::new(vec3(b[0], b[1], b[2]), vec3(b[3], b[4], b[5]) * 2.0, Mat3::from_rotation_y(b[6])))
            .collect();
        let grid = take(8 * 4).chunks_exact(4).map(|g| (vec3(g[0], g[1], g[2]), g[3])).collect();
        let start = take(1)[0];
        let image = |png: &[u8]| Image::decode(png).bytes;
        let mut track = Track {
            size: (size[0], size[1]),
            cell,
            heights,
            surface: image(include_bytes!("../assets/surface.png")),
            kerb: image(include_bytes!("../assets/along.png")),
            boxes,
            grid,
            start,
            lane: 3.2,
            ..Default::default()
        };
        track.outline = track.centerline().into_iter().step_by(8).collect();
        track
    }

    /// Points du tracé à dessiner sur la mini-carte, et espacement à garder entre eux.
    pub fn path(&self) -> (&[Vec3], usize) {
        if self.line.is_empty() { (&self.outline, 1) } else { (&self.line, (self.line.len() / 700).max(8)) }
    }

    /// Range les obstacles par maille, marge d'une voiture comprise.
    pub fn sort_boxes(&mut self) {
        for (k, b) in self.boxes.iter().enumerate() {
            let r = b.half[0].max(b.half[1]).max(b.half[2]) + 8.0;
            let cell = |v: f32| (v / BIN).floor() as i32;
            for x in cell(b.center.x - r)..=cell(b.center.x + r) {
                for z in cell(b.center.z - r)..=cell(b.center.z + r) {
                    self.bins.entry(ivec2(x, z)).or_default().push(k as u32);
                }
            }
        }
    }

    /// Obstacles qui peuvent toucher une voiture centrée en `at`.
    pub fn near(&self, at: Vec3) -> Vec<Obb> {
        self.near_indices(at).map(|k| self.boxes[k as usize]).collect()
    }

    /// Rangs de ces obstacles dans `boxes`.
    pub fn near_indices(&self, at: Vec3) -> impl Iterator<Item = u32> + '_ {
        let cell = ivec2((at.x / BIN).floor() as i32, (at.z / BIN).floor() as i32);
        let all = if self.bins.is_empty() { self.boxes.len() as u32 } else { 0 };
        let close = move |k: &u32| {
            let b = &self.boxes[*k as usize];
            (b.center - at).length() < b.half[0].max(b.half[1]).max(b.half[2]) + 8.0
        };
        self.bins.get(&cell).into_iter().flatten().copied().chain(0..all).filter(close)
    }

    /// Au col et sur les circuits calculés, une voiture sortie de la route ne peut pas toujours remonter : où la reposer, et dans quel sens.
    pub fn rescue(&self, at: Vec3) -> Option<(Vec3, f32)> {
        let gap = |p: &Vec3| p.distance_squared(at);
        let i = (0..self.line.len()).min_by(|a, b| gap(&self.line[*a]).total_cmp(&gap(&self.line[*b])))?;
        let (from, to) = (self.line[i.saturating_sub(1)], self.line[(i + 1).min(self.line.len() - 1)]);
        (self.surface(at.x, at.z) != Surface::Asphalt).then(|| (self.line[i], (to.x - from.x).atan2(to.z - from.z)))
    }

    #[cfg(test)]
    pub fn flat(boxes: Vec<Obb>) -> &'static Self {
        Box::leak(Box::new(Track { boxes, ..Default::default() }))
    }

    /// Milieu de la piste relu dans les cartes, un point par mètre dans le sens de la course.
    pub fn centerline(&self) -> Vec<Vec3> {
        let (hx, hz) = self.half();
        let mut line = std::collections::BTreeMap::new();
        for (i, a) in self.kerb.chunks_exact(4).enumerate() {
            let lateral = (a[3] as f32 / 255.0 * 2.0 - 1.0) * 12.0;
            let s = ((a[0] as f32 * 256.0 + a[1] as f32) / 65535.0 * 8192.0) as usize;
            let w = (hx * 2.0) as usize;
            if lateral.abs() < 0.8 && self.surface[i * 4] < 128 {
                line.insert(s, vec3((i % w) as f32 + 0.5 - hx, 0.0, (i / w) as f32 + 0.5 - hz));
            }
        }
        line.into_values().collect()
    }

    /// Demi-étendue jouable en x et en z.
    pub fn half(&self) -> (f32, f32) {
        if self.size.0 == 0 {
            return (400.0, 400.0);
        }
        ((self.size.0 - 1) as f32 * self.cell / 2.0, (self.size.1 - 1) as f32 * self.cell / 2.0)
    }

    pub fn point(&self, i: usize, j: usize) -> Vec3 {
        let (hx, hz) = self.half();
        vec3(i as f32 * self.cell - hx, self.heights[j * self.size.0 + i], j as f32 * self.cell - hz)
    }

    /// Hauteur et normale du sol. Chaque maille est coupée en deux triangles, comme à l'écran.
    pub fn ground(&self, x: f32, z: f32) -> (f32, Vec3) {
        if self.size.0 == 0 {
            return (0.0, Vec3::Y);
        }
        let (hx, hz) = self.half();
        let gx = ((x + hx) / self.cell).clamp(0.0, (self.size.0 - 1) as f32 - 0.001);
        let gz = ((z + hz) / self.cell).clamp(0.0, (self.size.1 - 1) as f32 - 0.001);
        let (i, j, u, v) = (gx as usize, gz as usize, gx.fract(), gz.fract());
        let h = |i: usize, j: usize| self.heights[j * self.size.0 + i];
        let (a, b, c, d) = (h(i, j), h(i + 1, j), h(i, j + 1), h(i + 1, j + 1));
        let (dx, dz) = if u > v { (b - a, d - b) } else { (d - c, c - a) };
        (a + dx * u + dz * v, vec3(-dx / self.cell, 1.0, -dz / self.cell).normalize())
    }

    pub fn surface(&self, x: f32, z: f32) -> Surface {
        let (hx, hz) = self.half();
        if self.size.0 == 0 || x.abs() >= hx || z.abs() >= hz {
            return if self.size.0 == 0 { Surface::Asphalt } else { Surface::Grass };
        }
        // Cartes de 1 m par pixel ; encodage décrit dans build_track.py
        let (px, pz) = ((x + hx) as usize, (z + hz) as usize);
        let i = 4 * self.tiles.as_ref().map_or(pz * (hx * 2.0) as usize + px, |t| t.pixel(px, pz));
        let s = &self.surface[i..i + 4];
        let track = (s[0] as f32 * 256.0 + s[1] as f32) / 65535.0 * 128.0 - 64.0;
        if track < 0.0 {
            Surface::Asphalt
        } else if track < 1.1 && self.kerb[i + 2] > 127 {
            Surface::Kerb
        } else if s[2] < 128 {
            Surface::Asphalt
        } else if s[3] < 128 {
            Surface::Gravel
        } else {
            Surface::Grass
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn magny_cours_is_loaded_and_grid_is_on_asphalt() {
        assert_eq!(TRACK.half(), (512.0, 640.0));
        assert!(TRACK.boxes.len() > 2000);
        for (p, _) in &TRACK.grid {
            assert_eq!(TRACK.surface(p.x, p.z), Surface::Asphalt);
            assert!((TRACK.ground(p.x, p.z).0 - p.y).abs() < 0.02);
        }
        let gravel = (0..TRACK.surface.len() / 4).filter(|i| TRACK.surface[i * 4 + 3] < 128).count();
        assert!(gravel > 20_000, "bacs à gravier : {gravel} m²");
    }
}
