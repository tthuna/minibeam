//! Circuit de Nevers Magny-Cours : relief, nature du sol et obstacles.
//! Les fichiers viennent de tools/build_track.py (OpenStreetMap et IGN).

use crate::physics::Obb;
use macroquad::math::{vec3, Mat3, Vec3};
use macroquad::texture::Image;
use std::sync::LazyLock;

pub static TRACK: LazyLock<Track> = LazyLock::new(Track::load);
pub static SURFACE_PNG: &[u8] = include_bytes!("../assets/surface.png");
pub static ALONG_PNG: &[u8] = include_bytes!("../assets/along.png");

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

#[derive(Default)]
pub struct Track {
    /// Nombre de points du relief en x et en z ; 0 = sol plat infini (tests).
    pub size: (usize, usize),
    pub cell: f32,
    heights: Vec<f32>,
    surface: Vec<u8>,
    kerb: Vec<u8>,
    pub boxes: Vec<Obb>,
    /// Places de départ : position au sol et cap.
    pub grid: Vec<(Vec3, f32)>,
    /// Abscisse de la ligne de départ, en mètres.
    pub start: f32,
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
        let image = |png| Image::from_file_with_format(png, None).expect("carte de surface").bytes;
        Track {
            size: (size[0], size[1]),
            cell,
            heights,
            surface: image(SURFACE_PNG),
            kerb: image(ALONG_PNG),
            boxes,
            grid,
            start,
        }
    }

    #[cfg(test)]
    pub fn flat(boxes: Vec<Obb>) -> &'static Self {
        Box::leak(Box::new(Track { boxes, ..Default::default() }))
    }

    /// Milieu de la piste, un point par mètre dans le sens de la course.
    #[cfg(test)]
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
        let i = ((z + hz) as usize * (hx * 2.0) as usize + (x + hx) as usize) * 4;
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
