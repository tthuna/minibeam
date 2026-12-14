//! Fumée de pneus, poussière et traces de gomme.

use crate::physics::WHEEL_RADIUS;
use crate::render::{Vertex, MAX_SPRITES};
use crate::track::{self, Surface};
use glam::{vec2, vec3, Vec3};
use std::collections::VecDeque;

const MAX_PUFFS: usize = 700;
/// 64 places restent pour les halos des phares.
const MAX_MARKS: usize = MAX_SPRITES - MAX_PUFFS - 64;

struct Puff {
    pos: Vec3,
    vel: Vec3,
    age: f32,
    life: f32,
    color: [u8; 4],
}

#[derive(Default)]
pub struct Effects {
    puffs: VecDeque<Puff>,
    marks: VecDeque<[Vertex; 4]>,
    /// Dernier bord de trace de chaque roue, tant qu'elle glisse.
    trail: std::collections::HashMap<(usize, usize), (Vec3, Vec3)>,
}

/// Une roue au contact du sol pendant cette image.
pub struct Contact {
    pub car: usize,
    pub wheel: usize,
    pub center: Vec3,
    pub velocity: Vec3,
    /// Glissement, de 0 à 1.
    pub slip: f32,
    /// Crissement, de 0 à 1.
    pub squeal: f32,
    pub surface: Surface,
}

impl Effects {
    pub fn wheel(&mut self, c: &Contact, dt: f32) {
        let key = (c.car, c.wheel);
        let speed = c.velocity.length();
        let hard = matches!(c.surface, Surface::Asphalt | Surface::Kerb);
        // Sur terre, rouler suffit à soulever de la poussière.
        let amount = if hard { c.slip } else { (speed / 22.0).min(1.0) };
        if amount <= 0.0 || speed < 1.0 {
            self.trail.remove(&key);
            return;
        }
        if gen_range(0.0, 1.0) < amount * dt * 45.0 {
            let color = match c.surface {
                Surface::Gravel => [188, 170, 138, 120],
                Surface::Grass => [120, 108, 78, 70],
                _ => [215, 215, 220, 75],
            };
            let spread = vec3(gen_range(-0.6, 0.6), gen_range(0.4, 1.3), gen_range(-0.6, 0.6));
            let pos = c.center - Vec3::Y * (WHEEL_RADIUS * 0.7);
            self.puffs.push_back(Puff { pos, vel: c.velocity * 0.25 + spread, age: 0.0, life: gen_range(0.9, 1.9), color });
            if self.puffs.len() > MAX_PUFFS {
                self.puffs.pop_front();
            }
        }
        let side = c.velocity.cross(Vec3::Y).normalize_or_zero() * 0.10;
        let on_ground = |p: Vec3| vec3(p.x, track::current().ground(p.x, p.z).0 + 0.015, p.z);
        let edge = (on_ground(c.center - side), on_ground(c.center + side));
        let Some(last) = self.trail.get(&key).copied() else {
            self.trail.insert(key, edge);
            return;
        };
        let step = last.0.distance(edge.0);
        if step < 0.25 {
            return;
        }
        self.trail.insert(key, edge);
        // Au-delà, la roue a sauté ou la voiture est réapparue : pas de trait en travers de la piste.
        if step < 4.0 {
            let color = match c.surface {
                Surface::Gravel => [70, 60, 45, 90],
                Surface::Grass => [45, 36, 22, 90],
                _ => [8, 8, 9, (amount.min(1.0) * 150.0) as u8],
            };
            let v = |pos, x, y| Vertex { pos, uv: vec2(x, y), normal: [257, 0, 0, 0], color };
            self.marks.push_back([v(last.0, 0.0, 0.0), v(last.1, 1.0, 0.0), v(edge.1, 1.0, 1.0), v(edge.0, 0.0, 1.0)]);
            if self.marks.len() > MAX_MARKS {
                self.marks.pop_front();
            }
        }
    }

    /// Fait vieillir la fumée et renvoie les sommets à dessiner.
    pub fn sprites(&mut self, eye: Vec3, dt: f32) -> Vec<Vertex> {
        self.puffs.retain_mut(|p| {
            p.age += dt;
            p.vel *= (-1.8 * dt).exp();
            p.pos += p.vel * dt;
            p.age < p.life
        });
        let mut out: Vec<Vertex> = self.marks.iter().flatten().copied().collect();
        for p in &self.puffs {
            let t = p.age / p.life;
            let size = 0.25 + 1.5 * t;
            let view = (p.pos - eye).normalize_or_zero();
            let x = view.cross(Vec3::Y).normalize_or_zero() * size;
            let y = x.cross(view).normalize_or_zero() * size;
            let mut color = p.color;
            color[3] = (color[3] as f32 * (1.0 - t) * (t * 8.0).min(1.0)) as u8;
            let v = |pos, u, w| Vertex { pos, uv: vec2(u, w), normal: [0; 4], color };
            out.extend([v(p.pos - x - y, 0.0, 0.0), v(p.pos + x - y, 1.0, 0.0), v(p.pos + x + y, 1.0, 1.0), v(p.pos - x + y, 0.0, 1.0)]);
        }
        out
    }
}

/// Nombre au hasard entre a et b, pour varier les bouffées.
fn gen_range(a: f32, b: f32) -> f32 {
    use std::sync::atomic::{AtomicU32, Ordering};
    static SEED: AtomicU32 = AtomicU32::new(2_463_534_242);
    let next = SEED.load(Ordering::Relaxed).wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    SEED.store(next, Ordering::Relaxed);
    a + (b - a) * (next >> 8) as f32 / (1 << 24) as f32
}
