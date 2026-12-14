//! Objets à renverser au bord de la route, simulés par Rapier. Les voitures gardent leur propre
//! physique : chacune n'a dans ce monde qu'un double rigide, et l'élan qu'il y perd lui est rendu.

use crate::physics::{Car, Obb, TICK};
use crate::touge::{Decor, PLAIN};
use crate::track::{Surface, Track};
use glam::{ivec2, vec2, vec3, IVec2, Mat3, Quat, Vec2, Vec3};
use rapier3d::prelude::{
    CoefficientCombineRule, ColliderBuilder, ColliderHandle, Group, InteractionGroups, InteractionTestMode, MassProperties, PhysicsWorld, Pose,
    RigidBodyBuilder, RigidBodyHandle, Rotation, SharedShape, TriMeshFlags, Vector,
};
use std::collections::{HashSet, VecDeque};
use std::f32::consts::{PI, TAU};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Cone,
    Tyre,
    Barrier,
    Bale,
    /// Panneau annonçant un virage : une, deux ou trois bandes.
    Board(u8),
}
pub const KINDS: [Kind; 7] = [Kind::Cone, Kind::Tyre, Kind::Barrier, Kind::Bale, Kind::Board(1), Kind::Board(2), Kind::Board(3)];

/// Rayon et demi-largeur d'un pneu.
const TYRE: (f32, f32) = (0.33, 0.11);
const BALE: Vec3 = vec3(0.5, 0.23, 0.24);

impl Kind {
    /// Rang dans KINDS.
    pub fn index(self) -> usize {
        KINDS.iter().position(|k| *k == self).unwrap_or(0)
    }

    /// Masse en kilos.
    pub fn mass(self) -> f32 {
        match self {
            Kind::Cone => 4.0,
            Kind::Tyre => 9.0,
            Kind::Barrier => 28.0,
            Kind::Bale => 16.0,
            Kind::Board(_) => 7.0,
        }
    }

    /// Demi-largeur, demi-hauteur et demi-épaisseur ; l'origine est au centre de la base.
    fn half(self) -> Vec3 {
        match self {
            Kind::Cone => vec3(0.19, 0.36, 0.19),
            Kind::Tyre => vec3(TYRE.0, TYRE.1, TYRE.0),
            Kind::Barrier => vec3(0.60, 0.42, 0.22),
            Kind::Bale => BALE,
            Kind::Board(_) => vec3(0.40, 0.55, 0.22),
        }
    }

    fn shape(self) -> SharedShape {
        let h = self.half();
        let cuboid = |x: f32, y: f32, hx: f32, hy: f32, hz: f32| (Pose::translation(x, y, 0.0), SharedShape::cuboid(hx, hy, hz));
        SharedShape::compound(match self {
            Kind::Cone => vec![cuboid(0.0, 0.025, 0.15, 0.025, 0.15), (Pose::translation(0.0, 0.385, 0.0), SharedShape::cone(0.335, 0.14))],
            Kind::Tyre => vec![(Pose::translation(0.0, h.y, 0.0), SharedShape::cylinder(h.y, h.x))],
            Kind::Barrier => vec![cuboid(0.0, 0.12, h.x, 0.12, h.z), cuboid(0.0, 0.54, h.x, 0.30, 0.09)],
            Kind::Bale => vec![cuboid(0.0, h.y, h.x, h.y, h.z)],
            Kind::Board(_) => vec![cuboid(0.0, 0.72, h.x, 0.38, 0.025), cuboid(-0.3, 0.17, 0.03, 0.17, h.z), cuboid(0.3, 0.17, 0.03, 0.17, h.z)],
        })
    }

    /// Hauteur du centre de gravité : bas, pour les objets lestés.
    fn balance(self) -> f32 {
        match self {
            Kind::Cone => 0.12,
            Kind::Barrier => 0.22,
            Kind::Board(_) => 0.35,
            _ => self.half().y,
        }
    }

    /// Dessin de l'objet, dans son repère.
    pub fn model(self) -> Decor {
        const ORANGE: [f32; 3] = [0.80, 0.11, 0.01];
        const WHITE: [f32; 3] = [0.78, 0.78, 0.76];
        const RED: [f32; 3] = [0.58, 0.02, 0.015];
        const BLACK: [f32; 3] = [0.012, 0.012, 0.014];
        const SIDE: [f32; 3] = [0.022; 3];
        let mut d = Decor::default();
        match self {
            Kind::Cone => {
                d.block(vec3(0.0, 0.025, 0.0), vec3(0.175, 0.025, 0.175), 0.0, ORANGE, 3);
                let profile = [(0.140, 0.05), (0.110, 0.22), (0.085, 0.36), (0.065, 0.47), (0.045, 0.58), (0.025, 0.70), (0.0, 0.70)];
                lathe(&mut d, &profile, &[ORANGE, WHITE, ORANGE, WHITE, ORANGE, ORANGE]);
            }
            Kind::Tyre => {
                let (r, top) = (TYRE.0, TYRE.1 * 2.0);
                let outside = [(0.17, 0.03), (0.20, 0.0), (r - 0.04, 0.0), (r, 0.04), (r, top - 0.04), (r - 0.04, top), (0.20, top), (0.17, top - 0.03)];
                lathe(&mut d, &[&outside[..], &outside[..1]].concat(), &[BLACK, SIDE, SIDE, BLACK, SIDE, SIDE, BLACK, BLACK]);
            }
            Kind::Barrier => {
                for k in 0..4 {
                    let x = -0.45 + 0.3 * k as f32;
                    let color = if k % 2 == 0 { RED } else { WHITE };
                    d.block(vec3(x, 0.12, 0.0), vec3(0.15, 0.12, 0.22), 0.0, color, 3);
                    d.block(vec3(x, 0.56, 0.0), vec3(0.15, 0.28, 0.09), 0.0, color, 3);
                    for s in [-1.0, 1.0] {
                        // Pan incliné entre le pied et la paroi
                        let p = [(-0.15, 0.24, 0.22), (0.15, 0.24, 0.22), (0.15, 0.36, 0.09), (-0.15, 0.36, 0.09)];
                        d.plain(p.map(|(a, y, z)| vec3(x + a, y, z * s)), vec3(0.0, 0.7, s), color, 3);
                    }
                }
            }
            Kind::Bale => {
                d.block(vec3(0.0, BALE.y, 0.0), BALE, 0.0, [0.46, 0.32, 0.09], 3);
                for x in [-0.22, 0.22] {
                    d.block(vec3(x, BALE.y, 0.0), vec3(0.012, BALE.y + 0.006, BALE.z + 0.006), 0.0, [0.60, 0.50, 0.26], 3);
                }
                for k in 0..9 {
                    // Couches de paille en relief : elles cassent les grandes faces unies
                    let shade = if k % 2 == 0 { 0.75 } else { 1.2 };
                    let c = vec3(0.0, 0.04 + k as f32 * 0.048, 0.0);
                    d.block(c, vec3(BALE.x + 0.004, 0.008, BALE.z + 0.004), 0.0, [0.46 * shade, 0.32 * shade, 0.09 * shade], 3);
                }
            }
            Kind::Board(bars) => {
                d.block(vec3(0.0, 0.72, 0.0), vec3(0.40, 0.38, 0.02), 0.0, WHITE, 3);
                for s in [-1.0, 1.0] {
                    d.block(vec3(0.3 * s, 0.17, 0.0), vec3(0.02, 0.17, 0.02), 0.0, [0.3; 3], 3);
                    d.block(vec3(0.3 * s, 0.02, 0.0), vec3(0.03, 0.02, 0.22), 0.0, [0.3; 3], 3);
                    for k in 0..bars {
                        let x = (k as f32 - (bars - 1) as f32 / 2.0) * 0.23;
                        let p = [(x - 0.11, 0.42), (x - 0.01, 0.42), (x + 0.11, 1.02), (x + 0.01, 1.02)];
                        d.plain(p.map(|(x, y)| vec3(x, y, 0.023 * s)), vec3(0.0, 0.0, s), RED, 3);
                    }
                }
            }
        }
        d
    }
}

/// Surface de révolution autour de la verticale : profil (rayon, hauteur) et couleur de chaque tronçon.
fn lathe(d: &mut Decor, profile: &[(f32, f32)], colors: &[[f32; 3]]) {
    const SIDES: usize = 20;
    let spin = |k: usize, r: f32, y: f32| {
        let (s, c) = (k as f32 * TAU / SIDES as f32).sin_cos();
        vec3(r * c, y, r * s)
    };
    for (w, color) in profile.windows(2).zip(colors) {
        let ((r0, y0), (r1, y1)) = (w[0], w[1]);
        for k in 0..SIDES {
            let n = [k, k + 1].map(|k| spin(k, y1 - y0, r0 - r1));
            let p = [spin(k, r0, y0), spin(k + 1, r0, y0), spin(k + 1, r1, y1), spin(k, r1, y1)];
            d.quad(PLAIN, p, [n[0], n[1], n[1], n[0]], [(0.0, 0.0); 4], *color, 3);
        }
    }
}

/// Position et orientation d'un objet.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Place {
    pub pos: Vec3,
    pub rot: Quat,
}

/// Objet et sa place d'origine, les mêmes chez tous les joueurs.
#[derive(Clone, Copy, Debug)]
pub struct Spot {
    pub kind: Kind,
    pub home: Place,
}

/// Dispose les objets le long d'un circuit, toujours hors des voies de circulation.
pub fn furnish(mut track: Track) -> Track {
    if track.bins.is_empty() {
        track.sort_boxes();
    }
    let closed = !track.mountain && !track.motorway;
    let flat = |v: &[Vec3]| -> Vec<Vec2> { v.iter().map(|p| vec2(p.x, p.z)).collect() };
    let mut line = if track.line.is_empty() { flat(&track.centerline()) } else { flat(&track.line) };
    let n = line.len();
    if n < 200 {
        return track;
    }
    // Rang ramené sur le tracé, qu'il se referme ou non
    let at = |i: i32| (if closed { i.rem_euclid(n as i32) } else { i.clamp(0, n as i32 - 1) }) as usize;
    if track.line.is_empty() {
        // Tracé relu dans une image : on gomme les marches d'un pixel
        line = (0..n as i32).map(|i| (-8..=8).map(|k| line[at(i + k)]).sum::<Vec2>() / 17.0).collect();
    }
    let tangent = |i: i32| (line[at(i + 4)] - line[at(i - 4)]).normalize_or_zero();
    // Courbure mesurée sur 30 m, positive vers la gauche
    let bend: Vec<f32> = (0..n as i32).map(|i| tangent(i + 15).perp_dot(tangent(i - 15)).clamp(-1.0, 1.0).asin() / 30.0).collect();
    let mut out: Vec<Spot> = Vec::new();
    // Pose un objet au bord de la piste, du côté voulu (1 à gauche) ; `inside` : mètres gagnés sur la chaussée
    let mut put = |kind: Kind, i: i32, side: f32, inside: f32| {
        let (c, t) = (line[at(i)], tangent(i));
        let left = vec2(t.y, -t.x) * side;
        let paved = |d: f32| matches!(track.surface(c.x + left.x * d, c.y + left.y * d), Surface::Asphalt | Surface::Kerb);
        let Some(edge) = (8..100).map(|k| k as f32 * 0.25).find(|d| !paved(*d)) else { return };
        let half = kind.half();
        // Les panneaux font face aux voitures, le reste longe la route
        let facing = matches!(kind, Kind::Board(_));
        let yaw = t.x.atan2(t.y) + if facing { 0.0 } else { PI / 2.0 };
        let r = half.x.max(half.z);
        for gap in [0.2, 0.4, 0.7, 1.2, 2.0] {
            let q = c + left * (edge + if facing { half.x } else { half.z } + gap - inside);
            let (y, normal) = track.ground(q.x, q.y);
            let pos = vec3(q.x, y, q.y);
            let middle = pos + Vec3::Y * half.y;
            let blocked = |b: &Obb| b.distance(middle) < r * 0.8;
            let crowded = |s: &Spot| s.home.pos.distance(pos) < r + s.kind.half().x.max(s.kind.half().z) + 0.02;
            let busy = inside == 0.0 && track.surface(q.x, q.y) == Surface::Asphalt || track.grid.iter().any(|(g, _)| g.distance(pos) < 4.0);
            if normal.y < 0.94 || busy || track.near(pos).iter().any(blocked) || out.iter().any(crowded) {
                continue;
            }
            let rot = Quat::from_rotation_arc(Vec3::Y, normal) * Quat::from_rotation_y(yaw);
            // Les pneus s'empilent par trois
            for level in 0..if kind == Kind::Tyre { 3 } else { 1 } {
                out.push(Spot { kind, home: Place { pos: pos + normal * (TYRE.1 * 2.0 * level as f32 + 0.004), rot } });
            }
            return;
        }
    };

    // Deux rangées de cônes après la ligne de départ
    let grid = track.grid.first().map_or(line[0], |g| vec2(g.0.x, g.0.z));
    let first = (0..n as i32).min_by(|a, b| line[at(*a)].distance_squared(grid).total_cmp(&line[at(*b)].distance_squared(grid))).unwrap_or(0);
    for k in 0..6 {
        for side in [-1.0, 1.0] {
            put(Kind::Cone, first + 22 + k * 5, side, 0.0);
        }
    }
    if track.motorway {
        // Chantiers sur la bande d'arrêt d'urgence
        for (zone, start) in (900..n as i32 - 400).step_by(1500).enumerate() {
            put(Kind::Board(3), start - 60, -1.0, 0.0);
            for k in 0..14 {
                put(Kind::Cone, start + k * 6, -1.0, 0.15 * k.min(8) as f32);
            }
            for k in 0..5 {
                put([Kind::Barrier, Kind::Tyre, Kind::Bale][zone % 3], start + 92 + k * 3, -1.0, 0.0);
            }
        }
    }
    // Virages : suites de points où la route tourne assez du même côté
    let mut turns: Vec<(i32, i32, f32)> = Vec::new();
    for (i, b) in bend.iter().enumerate().filter(|(_, b)| b.abs() > 1.0 / 110.0) {
        match turns.last_mut() {
            Some((_, end, side)) if i as i32 - *end < 12 && *side == b.signum() => *end = i as i32,
            _ => turns.push((i as i32, i as i32, b.signum())),
        }
    }
    turns.retain(|(a, b, _)| b - a > 18);
    for (k, &(start, end, side)) in turns.iter().enumerate() {
        let straight = start - if k == 0 { 0 } else { turns[k - 1].1 };
        for bars in 1..=3 {
            // Panneaux à 50, 100 et 150 m, si la ligne droite est assez longue
            if straight > bars * 50 + 10 {
                put(Kind::Board(bars as u8), start - bars * 50, -side, 0.0);
            }
        }
        let middle = (start + end) / 2;
        for c in -1..=1 {
            put(Kind::Cone, middle + c * 4, side, 0.0); // à la corde
        }
        for c in 0..4 {
            put(Kind::Cone, start - 14 + c * 4, -side, 0.0); // à l'entrée, à l'extérieur
        }
        for c in 0..((end - start) / 8).clamp(3, 8) {
            put([Kind::Tyre, Kind::Bale, Kind::Barrier][k % 3], middle + 2 + c * 2, -side, 0.0); // en sortie
        }
    }
    track.props = out;
    track
}

/// Double rigide d'une voiture, pris sur ses nœuds.
pub struct Body {
    pub center: Vec3,
    pub axes: Mat3,
    pub velocity: Vec3,
    pub spin: Vec3,
    pub cells: [Obb; 6],
    pub wheels: [Vec3; 4],
}

const CAR_MASS: f32 = 1250.0;
/// Pare-chocs et bas de caisse : ce que la carrosserie descend sous les nœuds.
const SKIRT: f32 = 0.15;
/// Part de la poussée verticale rendue à la voiture : ces objets légers s'écrasent plutôt que de la soulever.
const LIFT: f32 = 0.2;
/// Un objet est « touché » tant que le dernier contact date de moins que ce nombre de ticks.
const TOUCH: u32 = 18;
/// Ticks pendant lesquels la place d'un objet arrêté est répétée, au cas où un paquet se perdrait.
const REPEAT: u16 = 40;
/// Distance à laquelle une voiture commence à compter pour les objets.
const NEAR: f32 = 8.0;
/// Pas de Rapier par tick du jeu : à 250 km/h, une voiture avance de 30 cm par pas.
const STEPS: usize = 4;
/// Côté des morceaux de sol confiés à Rapier, en mailles du relief.
const PATCH: i32 = 12;

const FIXED: Group = Group::GROUP_1;
const PROP: Group = Group::GROUP_2;
const CAR: Group = Group::GROUP_3;

fn groups(me: Group, with: Group) -> InteractionGroups {
    InteractionGroups::new(me, with, InteractionTestMode::And)
}
// Rapier utilise une autre version de glam que le jeu.
fn to(v: Vec3) -> Vector {
    Vector::from_array(v.to_array())
}
fn of(v: Vector) -> Vec3 {
    Vec3::from_array(v.to_array())
}
fn pose(pos: Vec3, rot: Quat) -> Pose {
    Pose::from_parts(to(pos), Rotation::from_array(rot.to_array()))
}
fn turned(axes: [Vec3; 3]) -> Quat {
    Quat::from_mat3(&Mat3::from_cols(axes[0], axes[1], axes[2]))
}

struct Item {
    body: RigidBodyHandle,
    /// Faux tant que l'objet est à sa place.
    moved: bool,
    /// Vrai si c'est ce joueur qui l'a déplacé en dernier : c'est à lui de l'annoncer.
    mine: bool,
    /// Tick du dernier contact avec la voiture du joueur.
    touched: Option<u32>,
    /// Ticks pendant lesquels annoncer encore sa place.
    news: u16,
}

/// Nouvelle d'un objet, d'un joueur aux autres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moved {
    pub id: u16,
    pub place: Place,
    /// Une voiture le touche en ce moment.
    pub touched: bool,
    /// De retour à sa place d'origine.
    pub home: bool,
}

struct Double {
    body: RigidBodyHandle,
    cells: Vec<ColliderHandle>,
}

/// Ce qu'une voiture a touché pendant un tick.
#[derive(Default)]
struct Hit {
    /// Somme des points de contact pondérés par leur force, et somme des forces.
    at: Vec3,
    force: f32,
    props: HashSet<RigidBodyHandle>,
}

/// Monde de Rapier : objets, doubles des voitures, et le sol autour de ce qui bouge.
pub struct Props {
    track: &'static Track,
    world: PhysicsWorld,
    items: Vec<Item>,
    doubles: Vec<Option<Double>>,
    patches: HashSet<IVec2>,
    solids: HashSet<u32>,
    /// Où le sol a été préparé pour chaque objet.
    ready: Vec<Vec3>,
    tick: u32,
    turn: usize,
}

impl Props {
    pub fn new(track: &'static Track) -> Self {
        let mut world = PhysicsWorld::new();
        world.integration_parameters.dt = TICK / STEPS as f32;
        let mut insert = |s: &Spot| {
            let (h, mass) = (s.kind.half(), s.kind.mass());
            // Inertie d'une boîte pleine de même encombrement
            let inertia = vec3(h.y * h.y + h.z * h.z, h.x * h.x + h.z * h.z, h.x * h.x + h.y * h.y) * (mass / 3.0);
            let balance = MassProperties::new(Vector::new(0.0, s.kind.balance(), 0.0), mass, to(inertia));
            let body = RigidBodyBuilder::dynamic().pose(pose(s.home.pos, s.home.rot)).linear_damping(0.05).angular_damping(0.6).sleeping(true);
            let collider = ColliderBuilder::new(s.kind.shape())
                .mass_properties(balance)
                .friction(0.75)
                .restitution(if s.kind == Kind::Tyre { 0.45 } else { 0.15 })
                .collision_groups(groups(PROP, FIXED | PROP | CAR));
            Item { body: world.insert(body, collider).0, moved: false, mine: false, touched: None, news: 0 }
        };
        let items: Vec<Item> = track.props.iter().map(&mut insert).collect();
        let ready = vec![Vec3::INFINITY; items.len()];
        Props { track, world, items, doubles: vec![], patches: HashSet::new(), solids: HashSet::new(), ready, tick: 0, turn: 0 }
    }

    pub fn place(&self, i: usize) -> Place {
        let p = self.world.bodies[self.items[i].body].position();
        Place { pos: of(p.translation), rot: Quat::from_array(p.rotation.to_array()) }
    }

    fn awake(&self, i: usize) -> bool {
        !self.world.bodies[self.items[i].body].is_sleeping()
    }

    fn held(&self, i: usize) -> bool {
        self.items[i].touched.is_some_and(|t| self.tick.wrapping_sub(t) < TOUCH)
    }

    /// Objets déplacés par ce joueur, à annoncer aux autres ; à tour de rôle s'il y en a trop.
    pub fn news(&mut self) -> Vec<Moved> {
        const MOST: usize = 150;
        self.turn = self.turn.wrapping_add(1);
        let told: Vec<usize> = (0..self.items.len()).filter(|i| self.items[*i].mine && self.items[*i].news > 0).collect();
        let from = self.turn.wrapping_mul(MOST);
        let chosen = (0..told.len().min(MOST)).map(|k| told[from.wrapping_add(k) % told.len()]);
        chosen.map(|i| Moved { id: i as u16, place: self.place(i), touched: self.held(i), home: !self.items[i].moved }).collect()
    }

    /// Place un objet déplacé par un autre joueur ; refusé si la voiture d'ici le touche.
    pub fn receive(&mut self, m: &Moved) -> bool {
        let i = m.id as usize;
        if i >= self.items.len() || self.held(i) {
            return false;
        }
        self.settle(i, m.place);
        let item = &mut self.items[i];
        (item.moved, item.mine, item.news) = (!m.home, false, 0);
        true
    }

    /// Pose un objet, immobile.
    fn settle(&mut self, i: usize, at: Place) {
        let body = &mut self.world.bodies[self.items[i].body];
        body.set_position(pose(at.pos, at.rot), false);
        body.set_linvel(Vector::ZERO, false);
        body.set_angvel(Vector::ZERO, false);
        body.sleep();
    }

    /// Donne à Rapier le sol et les obstacles fixes autour d'un objet, s'il a changé d'endroit.
    fn floor(&mut self, i: usize, at: Vec3) {
        if self.ready[i].distance_squared(at) < 1.0 {
            return;
        }
        self.ready[i] = at;
        let fixed = groups(FIXED, PROP);
        if self.track.size.0 == 0 {
            if self.patches.insert(IVec2::ZERO) {
                let flat = ColliderBuilder::cuboid(400.0, 1.0, 400.0).translation(Vector::new(0.0, -1.0, 0.0));
                self.world.insert_collider(flat.friction(0.8).collision_groups(fixed), None);
            }
        } else {
            const REACH: f32 = 4.0;
            let (hx, hz) = self.track.half();
            let side = PATCH as f32 * self.track.cell;
            let range = |v: f32, half: f32| [v - REACH, v + REACH].map(|v| ((v + half) / side).floor() as i32);
            let ([x0, x1], [z0, z1]) = (range(at.x, hx), range(at.z, hz));
            for (x, z) in (x0..=x1).flat_map(|x| (z0..=z1).map(move |z| (x, z))) {
                if x >= 0 && z >= 0 && self.patches.insert(ivec2(x, z)) {
                    self.patch(x * PATCH, z * PATCH);
                }
            }
        }
        for k in self.track.near_indices(at) {
            if self.solids.insert(k) {
                let b = &self.track.boxes[k as usize];
                let solid = ColliderBuilder::cuboid(b.half[0], b.half[1], b.half[2]).position(pose(b.center, turned(b.axes)));
                self.world.insert_collider(solid.friction(0.5).collision_groups(fixed), None);
            }
        }
    }

    /// Morceau de relief, coupé en triangles comme dans Track::ground.
    fn patch(&mut self, x: i32, z: i32) {
        let (nx, nz) = ((self.track.size.0 as i32 - 1 - x).min(PATCH), (self.track.size.1 as i32 - 1 - z).min(PATCH));
        if nx < 1 || nz < 1 {
            return;
        }
        let point = |(i, j): (i32, i32)| to(self.track.point((x + i) as usize, (z + j) as usize));
        let points = (0..=nz).flat_map(|j| (0..=nx).map(move |i| (i, j))).map(point).collect();
        let id = |i: i32, j: i32| (j * (nx + 1) + i) as u32;
        let cells = (0..nz).flat_map(|j| (0..nx).map(move |i| (i, j)));
        let faces = cells.flat_map(|(i, j)| [[id(i, j), id(i + 1, j + 1), id(i + 1, j)], [id(i, j), id(i, j + 1), id(i + 1, j + 1)]]).collect();
        if let Ok(mesh) = ColliderBuilder::trimesh_with_flags(points, faces, TriMeshFlags::FIX_INTERNAL_EDGES | TriMeshFlags::ORIENTED) {
            self.world.insert_collider(mesh.friction(0.8).collision_groups(groups(FIXED, PROP)), None);
        }
    }

    /// Cale le double d'une voiture sur elle, ou le met de côté quand rien n'est à sa portée.
    fn follow(&mut self, slot: usize, car: Option<&Body>) {
        if self.doubles.len() <= slot {
            self.doubles.resize_with(slot + 1, || None);
        }
        let world = &mut self.world;
        let Some(car) = car else {
            if let Some(d) = &self.doubles[slot] {
                world.bodies[d.body].set_enabled(false);
            }
            return;
        };
        let double = self.doubles[slot].get_or_insert_with(|| {
            // Inertie d'une voiture en tangage, lacet et roulis
            let mass = MassProperties::new(Vector::ZERO, CAR_MASS, Vector::new(1700.0, 1900.0, 450.0));
            let body = world.insert_body(RigidBodyBuilder::dynamic().additional_mass_properties(mass).gravity_scale(0.0).can_sleep(false));
            let shapes = (0..11).map(|k| if (6..10).contains(&k) { SharedShape::ball(0.29) } else { SharedShape::cuboid(0.8, 0.25, 0.4) });
            let part = |s| ColliderBuilder::new(s).density(0.0).friction(0.35).restitution(0.5).restitution_combine_rule(CoefficientCombineRule::Max).collision_groups(groups(CAR, PROP));
            Double { body, cells: shapes.map(|s| world.insert_collider(part(s), Some(body))).collect() }
        });
        let rot = Quat::from_mat3(&car.axes);
        let body = &mut world.bodies[double.body];
        body.set_enabled(true);
        body.set_position(pose(car.center, rot), true);
        body.set_linvel(to(car.velocity), true);
        body.set_angvel(to(car.spin), true);
        let back = rot.inverse();
        for (k, handle) in double.cells.iter().enumerate() {
            let part = &mut world.colliders[*handle];
            if let Some(cell) = car.cells.get(k) {
                let [x, y, z] = cell.half.map(|h| h.max(0.05));
                part.set_shape(SharedShape::cuboid(x, y, z));
                part.set_position_wrt_parent(pose(back * (cell.center - car.center), back * turned(cell.axes)));
            } else if let Some(wheel) = car.wheels.get(k - 6) {
                part.set_position_wrt_parent(pose(back * (*wheel - car.center), Quat::IDENTITY));
            } else {
                // Sous le plancher, en retrait des pare-chocs
                let (front, rear) = (&car.cells[4], &car.cells[0]);
                let [low, high] = [rear, front].map(|c| c.center - c.axes[1] * (c.half[1] + SKIRT / 2.0));
                let long = (low.distance(high) + front.half[2] + rear.half[2]) / 2.0 - 0.18;
                part.set_shape(SharedShape::cuboid(0.75, SKIRT / 2.0, long.max(0.5)));
                part.set_position_wrt_parent(pose(back * ((low + high) / 2.0 - car.center), Quat::IDENTITY));
            }
        }
    }

    /// Avance d'un tick et rend aux voitures l'élan échangé avec les objets.
    pub fn step(&mut self, cars: &mut [Option<Car>]) {
        self.tick = self.tick.wrapping_add(1);
        let here: Vec<Vec3> = self.items.iter().map(|i| of(self.world.bodies[i.body].translation())).collect();
        let close = |p: &Vec3, c: Vec3| p.distance_squared(c) < NEAR * NEAR;
        let near = |c: &&Car| here.iter().any(|p| close(p, c.center()));
        let bodies: Vec<Option<Body>> = cars.iter().map(|c| c.as_ref().filter(|c| !c.is_ghost()).filter(near).map(Car::body)).collect();
        let mut active = false;
        for (slot, body) in bodies.iter().enumerate() {
            self.follow(slot, body.as_ref());
            if let Some(body) = body {
                active = true;
                here.iter().enumerate().filter(|(_, p)| close(p, body.center)).for_each(|(i, p)| self.floor(i, *p));
            }
        }
        for (i, p) in here.iter().enumerate() {
            if self.awake(i) {
                active = true;
                self.floor(i, *p);
            }
        }
        if active {
            let speeds: Vec<Vec3> = self.items.iter().map(|i| of(self.world.bodies[i.body].linvel())).collect();
            let mut hits: Vec<Hit> = bodies.iter().map(|_| Hit::default()).collect();
            for _ in 0..STEPS {
                self.world.step();
                for (slot, hit) in hits.iter_mut().enumerate().filter(|(slot, _)| bodies[*slot].is_some()) {
                    self.contacts(slot, hit);
                }
            }
            for (slot, body) in bodies.iter().enumerate() {
                let (Some(before), Some(double), Some(car)) = (body, &self.doubles[slot], &mut cars[slot]) else { continue };
                let push = (of(self.world.bodies[double.body].linvel()) - before.velocity) * vec3(1.0, LIFT, 1.0) * CAR_MASS;
                let hit = &hits[slot];
                // Un objet coincé sous la voiture ne la retient pas plus que l'élan qu'il prend vraiment
                let touched = self.items.iter().zip(&speeds).zip(&self.track.props).filter(|((i, _), _)| hit.props.contains(&i.body));
                let taken: f32 = touched.map(|((i, v), s)| (of(self.world.bodies[i.body].linvel()) - *v).length() * s.kind.mass() + s.kind.mass() * 9.81 * TICK).sum();
                for item in self.items.iter_mut().filter(|i| hit.props.contains(&i.body)) {
                    (item.touched, item.mine) = (Some(self.tick), true);
                }
                if hit.force > 0.0 && push.is_finite() {
                    car.shove(push.clamp_length_max(taken), hit.at / hit.force);
                }
            }
        }
        self.watch(&here);
    }

    /// Ajoute à `hit` les contacts d'une voiture pendant le dernier pas.
    fn contacts(&self, slot: usize, hit: &mut Hit) {
        for part in self.doubles[slot].iter().flat_map(|d| &d.cells) {
            for pair in self.world.narrow_phase.contact_pairs_with(*part) {
                // Rapier regroupe les contacts voisins : les forces sont dans les groupes
                let [Some(a), Some(b)] = [pair.collider1, pair.collider2].map(|c| self.world.colliders[c].parent()) else { continue };
                let center = self.world.bodies[a].center_of_mass();
                for c in pair.solver_manifolds().iter().flat_map(|m| &m.points).filter(|c| c.data.impulse > 0.0) {
                    hit.at += of(center + c.data.solver_dp1) * c.data.impulse;
                    hit.force += c.data.impulse;
                    hit.props.extend([a, b]);
                }
            }
        }
    }

    /// Note ce qui a bougé ici ; un objet tombé hors du décor retrouve sa place.
    fn watch(&mut self, here: &[Vec3]) {
        for (k, from) in here.iter().enumerate() {
            self.items[k].news = self.items[k].news.saturating_sub(1);
            if !self.awake(k) && self.items[k].touched != Some(self.tick) {
                continue;
            }
            let (home, now) = (self.track.props[k].home, self.place(k));
            let lost = !now.pos.is_finite() || now.pos.y < self.track.ground(now.pos.x, now.pos.z).0 - 5.0 || now.pos.distance(*from) > 50.0;
            if lost {
                self.settle(k, home);
            }
            let item = &mut self.items[k];
            if lost || item.moved || now.pos.distance(home.pos) > 0.02 || now.rot.dot(home.rot).abs() < 0.9998 {
                (item.moved, item.mine, item.news) = (!lost, true, REPEAT);
            }
        }
    }
}

/// Choc à faire entendre.
pub struct Knock {
    pub pos: Vec3,
    pub kind: Kind,
    /// Changement de vitesse, en m/s.
    pub force: f32,
}

/// Objets vus par un joueur : leurs dernières places, et qui les annonce. Chaque joueur a son horloge.
#[derive(Default)]
pub struct Seen {
    places: Vec<(usize, VecDeque<(u32, Place)>)>,
    pub knocks: Vec<Knock>,
}

impl Seen {
    pub fn push(&mut self, track: &Track, from: usize, tick: u32, id: u16, place: Place) {
        let Some(spot) = track.props.get(id as usize) else { return };
        self.places.resize_with(track.props.len(), Default::default);
        let (owner, past) = &mut self.places[id as usize];
        if *owner != from || past.back().is_some_and(|l| tick.saturating_add(300) < l.0) {
            // Un autre joueur prend l'objet en charge : on repart de la place où il est vu.
            let shown = past.back().map(|l| l.1);
            past.clear();
            past.extend(shown.map(|p| (tick.saturating_sub(1), p)));
            *owner = from;
        }
        let last = past.back().copied().unwrap_or((tick.saturating_sub(1), spot.home));
        if !past.is_empty() && tick <= last.0 {
            return; // paquet en retard ou en double
        }
        let speed = |a: &(u32, Place), b: &(u32, Place)| (b.1.pos - a.1.pos) / ((b.0 - a.0).max(1) as f32 * TICK);
        if last.1.pos.distance(place.pos) < 3.0 && tick - last.0 < 6 {
            let before = past.len().checked_sub(2).map_or(Vec3::ZERO, |k| speed(&past[k], &last));
            let force = (speed(&last, &(tick, place)) - before).length();
            if force > 1.5 {
                self.knocks.push(Knock { pos: place.pos, kind: spot.kind, force });
            }
        }
        past.push_back((tick, place));
        if past.len() > 30 {
            past.pop_front();
        }
    }

    /// Place annoncée par l'hôte pour un objet au repos, sans mouvement à montrer.
    pub fn put(&mut self, track: &Track, id: u16, place: Place) {
        self.places.resize_with(track.props.len(), Default::default);
        let Some((_, past)) = self.places.get_mut(id as usize) else { return };
        if past.back().is_none_or(|l| l.1.pos.distance(place.pos) > 0.03 || l.1.rot.dot(place.rot).abs() < 0.999) {
            *past = [(0, place)].into();
        }
    }

    /// Place de chaque objet ; `at` : instant montré sur l'horloge de chaque joueur.
    pub fn sample(&mut self, track: &Track, at: impl Fn(usize) -> f64) -> Vec<Spot> {
        self.places.resize_with(track.props.len(), Default::default);
        let shown = |(spot, (owner, past)): (&Spot, &mut (usize, VecDeque<(u32, Place)>))| {
            if past.is_empty() {
                return *spot;
            }
            let tick = at(*owner);
            while past.len() > 1 && past[1].0 as f64 <= tick {
                past.pop_front();
            }
            let (t0, a) = past[0];
            let Some(&(t1, b)) = past.get(1) else { return Spot { home: a, ..*spot } };
            // Nouvelles trop espacées ou retour en place : pas de mouvement à inventer
            let jump = t1 - t0 > 10 || a.pos.distance(b.pos) > 2.0 * (t1 - t0) as f32;
            let t = if jump { 0.0 } else { ((tick - t0 as f64) / (t1 - t0) as f64).clamp(0.0, 1.0) as f32 };
            Spot { home: Place { pos: a.pos.lerp(b.pos, t), rot: a.rot.slerp(b.rot, t) }, ..*spot }
        };
        track.props.iter().zip(&mut self.places).map(shown).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::{Look, Sim, THROTTLE};
    use crate::track::{get, MAPS};

    /// Sol plat avec ces objets, et une voiture à l'origine tournée vers +z.
    fn scene(props: &[(Kind, Vec3)]) -> Sim {
        let props = props.iter().map(|(kind, pos)| Spot { kind: *kind, home: Place { pos: *pos, rot: Quat::IDENTITY } }).collect();
        let track = Box::leak(Box::new(Track { props, grid: vec![(Vec3::ZERO, 0.0)], ..Default::default() }));
        let mut s = Sim::new(track, 1);
        s.spawn_at_start(0, Look::default());
        s
    }
    fn run(s: &mut Sim, seconds: f32) {
        (0..(seconds / TICK) as usize).for_each(|_| s.tick());
    }
    fn speed(s: &Sim) -> f32 {
        s.cars[0].as_ref().unwrap().body().velocity.z
    }

    #[test]
    fn every_kind_stands_still_and_has_a_model() {
        for (i, kind) in KINDS.into_iter().enumerate() {
            assert_eq!(kind.index(), i);
            assert!(kind.model().groups.values().all(|v| v.len() >= 40 && v.len() % 4 == 0));
            // Réveillé près d'une voiture à l'arrêt, l'objet ne bouge pas.
            let mut s = scene(&[(kind, vec3(3.0, 0.0, 0.0))]);
            let body = s.props.items[0].body;
            s.props.world.bodies[body].wake_up(true);
            run(&mut s, 4.0);
            let p = s.props.place(0);
            println!("{kind:?} : {:?}", p.pos);
            assert!(p.pos.distance(vec3(3.0, 0.0, 0.0)) < 0.02 && (p.rot * Vec3::Y).y > 0.999);
            assert!(s.props.news().is_empty() && !s.props.awake(0));
        }
    }

    #[test]
    fn a_car_knocks_props_away_and_loses_the_momentum_it_gives() {
        for (kind, count) in [(Kind::Cone, 1), (Kind::Barrier, 1), (Kind::Barrier, 8), (Kind::Bale, 3), (Kind::Board(2), 1)] {
            let wall: Vec<_> = (0..count).map(|k| (kind, vec3((k % 2) as f32 * 1.3 - if count > 1 { 0.65 } else { 0.0 }, 0.0, 45.0 + (k / 2) as f32 * 0.6))).collect();
            let (mut s, mut free) = (scene(&wall), scene(&[]));
            for s in [&mut s, &mut free] {
                s.cars[0].as_mut().unwrap().keys = THROTTLE;
                run(s, 6.5);
            }
            let (hit, alone) = (speed(&s), speed(&free));
            let far = s.props.place(0).pos.distance(wall[0].1);
            let weight = kind.mass() * count as f32;
            println!("{count} {kind:?} : {alone:.2} -> {hit:.2} m/s, projeté à {far:.1} m");
            assert!(far > 2.0 && !s.props.news().is_empty());
            assert!(hit <= alone + 0.05 && alone - hit < alone * weight / CAR_MASS * 2.5 + 0.2);
            let up = s.cars[0].as_ref().unwrap().body().axes.y_axis.y;
            assert!(up > 0.95, "voiture renversée : {up}");
            if weight > 200.0 {
                assert!(alone - hit > 1.0);
            }
        }
    }

    #[test]
    fn a_prop_moved_by_someone_else_follows_until_this_car_touches_it() {
        let home = vec3(0.0, 0.0, 12.0);
        let mut s = scene(&[(Kind::Cone, home)]);
        let there = |z: f32| Moved { id: 0, place: Place { pos: vec3(0.0, 0.0, z), rot: Quat::IDENTITY }, touched: true, home: false };
        assert!(s.props.receive(&there(20.0)) && s.props.place(0).pos.z == 20.0);
        assert!(!s.props.receive(&Moved { id: 9, ..there(1.0) }));
        run(&mut s, 0.5);
        assert!(s.props.news().is_empty() && s.props.place(0).pos.z == 20.0); // à l'autre de l'annoncer
        s.cars[0].as_mut().unwrap().keys = THROTTLE;
        let mut refused = false;
        for _ in 0..400 {
            s.tick();
            if s.props.news().first().is_some_and(|m| m.touched && !m.home) {
                refused = !s.props.receive(&there(1.0));
                break;
            }
        }
        assert!(refused && s.props.place(0).pos.z > 19.0);
        // Arrêté, l'objet est annoncé encore un peu, puis plus rien ne circule.
        s.cars[0] = None;
        run(&mut s, 25.0);
        assert!(s.props.news().is_empty() && s.props.items[0].moved);
        assert!(s.props.receive(&Moved { place: s.track.props[0].home, home: true, ..there(0.0) }));
        assert!(s.props.place(0).pos == home && !s.props.items[0].moved);
    }

    #[test]
    fn tracks_have_props_beside_the_road_that_stay_put() {
        for map in 0..MAPS.len() as u8 {
            let track = get(map);
            let of_kind = |k: Kind| track.props.iter().filter(|s| s.kind == k).count();
            println!("{} : {} objets, {:?}", MAPS[map as usize].0, track.props.len(), KINDS.map(of_kind));
            assert!((60..3000).contains(&track.props.len()));
            for s in &track.props {
                let p = s.home.pos;
                assert!(track.motorway || track.surface(p.x, p.z) != Surface::Asphalt);
                assert!((p.y - track.ground(p.x, p.z).0).abs() < TYRE.1 * 4.0 + 0.1);
            }
            // Un échantillon réveillé loin de toute voiture tient debout sur le relief.
            let mut props = Props::new(track);
            let sample: Vec<usize> = (0..props.items.len()).step_by(props.items.len() / 40 + 1).collect();
            for i in &sample {
                let body = props.items[*i].body;
                props.world.bodies[body].wake_up(true);
            }
            (0..180).for_each(|_| props.step(&mut []));
            let mut fallen = 0;
            for i in &sample {
                let (now, home) = (props.place(*i), track.props[*i].home);
                if now.pos.distance(home.pos) > 0.10 {
                    println!("  {:?} glisse de {:.2} m", track.props[*i].kind, now.pos.distance(home.pos));
                    fallen += 1;
                }
            }
            assert!(fallen * 10 <= sample.len(), "{fallen} sur {}", sample.len());
        }
    }

    #[test]
    fn a_player_sees_smooth_movement_and_hears_shocks() {
        let s = scene(&[(Kind::Cone, Vec3::ZERO), (Kind::Tyre, Vec3::X)]);
        let mut seen = Seen::default();
        let at = |z: f32| Place { pos: vec3(0.0, 0.0, z), rot: Quat::IDENTITY };
        assert_eq!(seen.sample(s.track, |_| 5.0)[0].home.pos, Vec3::ZERO);
        for k in 0..6 {
            seen.push(s.track, 1, 100 + k, 0, at(0.2 * k as f32));
        }
        seen.push(s.track, 1, 102, 0, at(9.0)); // en retard
        seen.push(s.track, 1, 102, 99, at(9.0)); // inconnu
        let time = |t: f64| move |from: usize| if from == 1 { t } else { 0.0 };
        assert!((seen.sample(s.track, time(103.5))[0].home.pos.z - 0.7).abs() < 1e-4);
        assert!((seen.sample(s.track, time(900.0))[0].home.pos.z - 1.0).abs() < 1e-4);
        // Un autre joueur le pousse à son tour, avec sa propre horloge.
        seen.push(s.track, 2, 8, 0, at(1.02));
        assert!((seen.sample(s.track, |_| 7.5)[0].home.pos.z - 1.01).abs() < 1e-4);
        assert_eq!(seen.knocks.len(), 1);
        assert!((seen.knocks[0].force - 12.0).abs() < 0.1);
    }
}
