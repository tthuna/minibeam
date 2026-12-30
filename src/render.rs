//! Rendu 3D sur wgpu : ombres portées, reflets, terrain du circuit et voitures déformables.

use crate::engine::{bytes, color, entry, pass, Gpu, Image, SCREEN_SAMPLES};
use crate::lamps::{self, Fitted};
use crate::physics::{center, node, forward, rest_nodes, wheel_frame, Look, NODES, POINTS, SPECS};
use crate::panels::{self, Bond};
use crate::props::{Spot, KINDS};
use crate::shaders;
use crate::soft::{self, SoftState, BODY};
use crate::track::{self, Track, BLOCK, COLUMNS, MAPS, TILE};
use glam::{vec3, vec4, IVec3, Mat3, Mat4, Vec2, Vec3, Vec4};
use std::cell::RefCell;
use std::rc::Rc;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Vertex {
    pub pos: Vec3,
    pub uv: Vec2,
    /// Voir `normal` ; le quatrième : ombre des creux de 0 à 240, 255 pour une pièce mobile des phares.
    pub normal: [u16; 4],
    /// Couleur, puis identifiant de matière (ou alpha pour les sprites).
    pub color: [u8; 4],
}

/// Code une normale : n * 127 + 128, sur 16 bits. Avec 8 bits, les reflets d'une vitre ondulent.
pub fn normal(n: Vec3) -> [u16; 4] {
    let code = |v: f32| ((v * 127.0 + 128.0) * 257.0).round() as u16;
    [code(n.x), code(n.y), code(n.z), 0]
}

/// Peintures du garage, en couleur linéaire.
pub const PAINTS: [(&str, [f32; 3]); 8] = [
    ("Bleu WR", [0.008, 0.045, 0.30]),
    ("Blanc pur", [0.72, 0.73, 0.75]),
    ("Noir obsidienne", [0.006, 0.006, 0.008]),
    ("Rouge feu", [0.42, 0.010, 0.012]),
    ("Argent", [0.36, 0.38, 0.41]),
    ("Jaune éclair", [0.80, 0.50, 0.015]),
    ("Vert anglais", [0.008, 0.075, 0.030]),
    ("Orange", [0.75, 0.14, 0.008]),
];
pub const WHEELS: [&str; 12] = [
    "5 branches or", "10 branches argent", "7 branches blanches", "5 branches GT-R", "8 branches noires",
    "Impreza Type R", "Skyline R34", "180SX", "RX-7 FC3S", "RX-7 FD3S", "Volvo rayons", "Volvo 5 branches",
];

/// Réglages graphiques : nom et valeurs possibles, de la plus légère à la plus belle.
pub const GRAPHICS: [(&str, &[&str]); 6] = [
    ("Résolution 3D", &["50 %", "75 %", "100 %"]),
    ("Ombres", &["Basses", "Moyennes", "Hautes"]),
    ("Anticrénelage", &["Non", "2x", "4x"]),
    ("Occlusion ambiante", &["Non", "Oui"]),
    ("Lueur", &["Non", "Oui"]),
    ("Flou de mouvement", &["Non", "Oui"]),
];
pub type Graphics = [u8; GRAPHICS.len()];
pub const PRESETS: [(&str, Graphics); 3] =
    [("Basse", [1, 0, 0, 0, 0, 0]), ("Moyenne", [2, 1, 1, 0, 1, 1]), ("Haute", [2, 2, 2, 1, 1, 1])];

/// Demi-côté de la zone d'ombre autour de la voiture, en mètres.
const SHADOW_REACH: f32 = 55.0;
pub const MAX_SPRITES: usize = 4096;
/// Direction du soleil, lue au pixel le plus lumineux du panorama.
const SUN: Vec3 = vec3(0.552, 0.745, 0.374);

macro_rules! asset {
    ($path:literal) => {
        include_bytes!(concat!("../assets/", $path)) as &[u8]
    };
}

/// Textures du décor, dans l'ordre des constantes de build_track.py ; la troisième est blanche.
const SCENERY: [&[u8]; 8] = [
    asset!("textures/concrete.jpg"),
    asset!("textures/corrugated.jpg"),
    &[],
    asset!("textures/seats.jpg"),
    asset!("textures/ads.jpg"),
    asset!("textures/trees.png"),
    asset!("textures/facade.jpg"),
    asset!("textures/signs.png"),
];
const GROUND: [&[u8]; 6] = [
    asset!("textures/asphalt.jpg"),
    asset!("textures/asphalt_n.jpg"),
    asset!("textures/grass.jpg"),
    asset!("textures/grass_n.jpg"),
    asset!("textures/gravel.jpg"),
    asset!("textures/gravel_n.jpg"),
];
/// Maillage et carrosserie dépliée, dans l'ordre de physics::SPECS.
const CARS: [(&[u8], &[u8]); SPECS.len()] = [
    (asset!("models/impreza.mesh"), asset!("models/impreza.png")),
    (asset!("models/impreza_rallye.mesh"), asset!("models/impreza_rallye.png")),
    (asset!("models/brz.mesh"), asset!("models/brz.png")),
    (asset!("models/skyline_r32.mesh"), asset!("models/skyline_r32.png")),
    (asset!("models/skyline_r34.mesh"), asset!("models/skyline_r34.png")),
    (asset!("models/trueno_ae86.mesh"), asset!("models/trueno_ae86.png")),
    (asset!("models/impreza_coupe.mesh"), asset!("models/impreza_coupe.png")),
    (asset!("models/mazda_rx7_fc3s.mesh"), asset!("models/mazda_rx7_fc3s.png")),
    (asset!("models/mazda_rx7_fd3s.mesh"), asset!("models/mazda_rx7_fd3s.png")),
    (asset!("models/honda_nsx.mesh"), asset!("models/honda_nsx.png")),
    (asset!("models/nissan_180sx.mesh"), asset!("models/nissan_180sx.png")),
    (asset!("models/nissan_sil80.mesh"), asset!("models/nissan_sil80.png")),
    (asset!("models/citroen_bx.mesh"), asset!("models/citroen_bx.png")),
    (asset!("models/peugeot_205.mesh"), asset!("models/peugeot_205.png")),
    (asset!("models/renault_5.mesh"), asset!("models/renault_5.png")),
    (asset!("models/bmw_alpina_b6.mesh"), asset!("models/bmw_alpina_b6.png")),
    (asset!("models/volvo_240.mesh"), asset!("models/volvo_240.png")),
    (asset!("models/volvo_240_break.mesh"), asset!("models/volvo_240_break.png")),
    (asset!("models/mercedes_190_evo2.mesh"), asset!("models/mercedes_190_evo2.png")),
    (asset!("models/ferrari_f40.mesh"), asset!("models/ferrari_f40.png")),
    (asset!("models/ferrari_250_gto.mesh"), asset!("models/ferrari_250_gto.png")),
];
const RIMS: [&[u8]; WHEELS.len()] = [
    asset!("models/jante_or.mesh"),
    asset!("models/jante_argent.mesh"),
    asset!("models/jante_blanc.mesh"),
    asset!("models/jante_gtr.mesh"),
    asset!("models/jante_noir.mesh"),
    asset!("models/jante_impreza_coupe.mesh"),
    asset!("models/jante_r34.mesh"),
    asset!("models/jante_180sx.mesh"),
    asset!("models/jante_fc3s.mesh"),
    asset!("models/jante_fd3s.mesh"),
    asset!("models/jante_volvo_break.mesh"),
    asset!("models/jante_volvo.mesh"),
];
/// Groupe de texture réservé à la carrosserie (CARTEX dans build_cars.py).
pub const CAR_TEXTURE: u32 = 100;
/// Groupe des vitres et des verres d'optique, dessinés par transparence (CLEAR dans build_cars.py).
const CLEAR_PARTS: u32 = 101;
/// Pièces mobiles de l'habitacle (MOVING dans build_cars.py) : volant, aiguilles de vitesse, de régime et de turbo, rétroviseur.
const WHEEL: u32 = 110;
const REAR_VIEW: u32 = 114;
/// Distance au-delà de laquelle ces pièces ne se voient plus.
const MOVING_REACH: f32 = 35.0;
/// Voitures refaites en 0.5.4, avec habitacle : elles seules ont la peinture vernie.
const VARNISHED: [u8; 7] = [4, 6, 7, 8, 10, 16, 17];

pub struct CarView {
    pub points: [Vec3; POINTS],
    pub steer: f32,
    pub spin: [f32; 4],
    pub look: Look,
    pub brake: bool,
    /// Avancement de l'allumage des phares, de 0 à 1.
    pub lights: f32,
    /// Angle du volant, positif vers la gauche.
    pub wheel: f32,
    /// Valeurs des aiguilles : km/h, tr/min et bars.
    pub dials: [f32; 3],
    /// Carrosserie détaillée, en simulation.
    pub soft: Option<SoftState>,
}

pub struct Scene<'a> {
    pub garage: bool,
    pub night: bool,
    pub eye: Vec3,
    pub target: Vec3,
    pub fov: f32,
    /// Verticale de l'image : celle du monde, sauf à bord.
    pub up: Vec3,
    /// Voiture dans laquelle se trouve l'œil.
    pub inside: Option<usize>,
    pub cars: &'a [CarView],
    /// Objets à renverser, à leur place du moment.
    pub props: &'a [Spot],
    /// Quadrilatères, 4 sommets chacun.
    pub sprites: &'a [Vertex],
    /// Voiture à ne pas dessiner, sauf son ombre.
    pub hidden: Option<usize>,
    pub mirror: Option<Mirror>,
}

/// Vue supplémentaire, rendue dans la texture du rétroviseur.
pub struct Mirror {
    pub eye: Vec3,
    pub target: Vec3,
    /// Champ vertical, en radians.
    pub fov: f32,
    /// Voiture du joueur, qui cacherait la route.
    pub hidden: Option<usize>,
}

/// Image du rétroviseur, aux proportions de hud::MIRROR et plus grande que l'affichage, pour lisser les bords.
const MIRROR_SIZE: (u32, u32) = (1290, 324);

/// Vue en cours, lue par tous les shaders 3D.
#[repr(C)]
#[derive(Clone, Copy)]
struct ViewUniforms {
    camera: Mat4,
    rays: Mat4,
    light: Mat4,
    eye: Vec4,
    sun: Vec4,
    night: Vec4,
    /// Phares et feux de chaque voiture, voir lamps().
    lamps: [Vec4; 16],
    rest: [Vec4; NODES],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ObjectUniforms {
    mvp: Mat4,
    model: Mat4,
    opts: Vec4,
    paint: Vec4,
    hinge: Vec4,
    hole: Vec4,
    /// Pièce mobile : point fixe et angle, puis axe ; axis.w : 1 vu de l'habitacle, 2 pour la glace du rétroviseur.
    pivot: Vec4,
    axis: Vec4,
    delta: [Vec4; NODES],
}
/// Écart entre deux objets dans leur tampon : multiple de 256, comme l'exigent les cartes graphiques.
const OBJECT_STRIDE: usize = size_of::<ObjectUniforms>().next_multiple_of(256);

#[repr(C)]
#[derive(Clone, Copy)]
struct GroundUniforms {
    opts: Vec4,
    map: Vec4,
    cars: [Vec4; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PostUniforms {
    before: Mat4,
    rays: Mat4,
    eye: Vec4,
    opts: Vec4,
    cars: [Vec4; 16],
}
const POST_STRIDE: usize = size_of::<PostUniforms>().next_multiple_of(256);
/// Place d'une voiture dans le tampon des nœuds détaillés, et nombre de voitures.
const SOFT_STRIDE: usize = 256 * size_of::<Vec4>();
const MAX_SOFT: usize = 8;
/// Étapes du post-traitement : occlusion, six pour la lueur, image finale.
const POST_STEPS: usize = 8;

const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const MIRROR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// De quoi dessiner une vue dans un format d'image donné.
struct ViewPipelines {
    object: wgpu::RenderPipeline,
    terrain: wgpu::RenderPipeline,
    sky: wgpu::RenderPipeline,
    sprite: wgpu::RenderPipeline,
    glazing: wgpu::RenderPipeline,
    /// Les mêmes pour une carrosserie détaillée : opaque et vitres.
    supple: [wgpu::RenderPipeline; 2],
}

/// Cibles de rendu, recréées quand la fenêtre ou les réglages changent.
struct Targets {
    key: (u32, u32, Graphics),
    shadow: wgpu::TextureView,
    picture: wgpu::TextureView,
    /// Image à plusieurs échantillons, fondue dans `picture`.
    smooth: Option<wgpu::TextureView>,
    depth: wgpu::TextureView,
    ao: wgpu::TextureView,
    /// Lueur proche puis lointaine ; deux images chacune, pour le flou en deux temps.
    glow: [wgpu::TextureView; 4],
    pipelines: ViewPipelines,
}

struct Mesh {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    /// (texture, premier indice, nombre d'indices)
    groups: Vec<(u32, i32, i32)>,
    /// Boîte (coin bas, coin haut) qui contient chaque groupe ; vide, tout est toujours dessiné.
    areas: Vec<(Vec3, Vec3)>,
}

/// Ce qui change d'un circuit à l'autre.
struct Place {
    scenery: Mesh,
    terrain: Mesh,
    /// Réglages du terrain, et groupe qui les réunit avec les cartes et les matériaux.
    ground: (wgpu::Buffer, wgpu::BindGroup),
}

struct CarModel {
    mesh: Mesh,
    body: wgpu::BindGroup,
    lamps: Fitted,
    /// Phares escamotables.
    blocks: Option<Mesh>,
    moving: Vec<Moving>,
    /// La même découpée en morceaux, faite quand une voiture simulée apparaît.
    pieces: Option<Pieces>,
    /// Découpe en cours : elle prend plus d'une seconde, l'image n'attend pas.
    cutting: Option<std::thread::JoinHandle<Option<Cutting>>>,
}

/// Voiture découpée, et attaches de ses phares escamotables.
type Cutting = (panels::Pieces, Option<Vec<Bond>>);

struct Pieces {
    mesh: Mesh,
    bonds: wgpu::Buffer,
    /// Morceau de chaque groupe du maillage.
    owners: Vec<usize>,
    /// Attaches des phares escamotables.
    blocks: Option<wgpu::Buffer>,
}

/// Pièce mobile de l'habitacle, tirée du premier triangle de son groupe.
struct Moving {
    group: u32,
    range: std::ops::Range<u32>,
    pivot: Vec3,
    /// Vers le conducteur.
    axis: Vec3,
    /// Échelle du cadran, et course de l'aiguille en radians.
    scale: (f32, f32),
    sweep: f32,
}

impl Moving {
    fn read(v: &[Vertex], i: &[u32], &(group, first, count): &(u32, i32, i32)) -> Self {
        let [base, tip] = [0, 1].map(|k| &v[i[first as usize + k] as usize]);
        let range = first as u32 + 3..(first + count) as u32;
        Moving { group, range, pivot: base.pos, axis: (tip.pos - base.pos).normalize_or_zero(), scale: base.uv.into(), sweep: tip.uv.x }
    }

    fn angle(&self, car: &CarView) -> f32 {
        match self.group {
            WHEEL => car.wheel,
            REAR_VIEW => 0.0,
            dial => {
                let (low, high) = self.scale;
                // Vue du conducteur, l'aiguille tourne comme une montre
                -self.sweep * ((car.dials[(dial - WHEEL - 1) as usize] - low) / (high - low)).clamp(0.0, 1.0)
            }
        }
    }
}

/// Un morceau d'objet à dessiner : indices, texture, et place de ses réglages dans le tampon.
struct Call<'a> {
    mesh: &'a Mesh,
    range: std::ops::Range<u32>,
    texture: &'a wgpu::BindGroup,
    offset: u32,
    /// Attaches aux nœuds, et place de la voiture dans le tampon de ceux-ci.
    soft: Option<(&'a wgpu::Buffer, u32)>,
    clear: bool,
}

struct Layouts {
    view: wgpu::BindGroupLayout,
    object: wgpu::BindGroupLayout,
    texture: wgpu::BindGroupLayout,
    soft: wgpu::BindGroupLayout,
    ground: wgpu::BindGroupLayout,
    post: wgpu::BindGroupLayout,
}

struct Shaders {
    object: wgpu::ShaderModule,
    terrain: wgpu::ShaderModule,
    sky: wgpu::ShaderModule,
}

pub struct Renderer {
    gpu: Rc<Gpu>,
    layouts: Layouts,
    shaders: Shaders,
    /// Ombres : objets, puis carrosseries détaillées.
    shadow_pipelines: [wgpu::RenderPipeline; 2],
    /// Écarts des nœuds de chaque voiture simulée.
    softs: (wgpu::Buffer, wgpu::BindGroup),
    mirror_pipelines: ViewPipelines,
    ao_pipeline: wgpu::RenderPipeline,
    glow_pipeline: wgpu::RenderPipeline,
    final_pipeline: wgpu::RenderPipeline,
    targets: Option<Targets>,
    pub graphics: Graphics,
    /// Caméra de l'image précédente et position de l'œil, pour le flou de mouvement.
    last_camera: (Mat4, Vec3),
    mirror_image: wgpu::TextureView,
    /// La même, à poser sur la glace du rétroviseur.
    rear_view: wgpu::BindGroup,
    mirror_depth: wgpu::TextureView,
    /// Répété et net sur les surfaces rasantes ; borné ; comparaison de profondeur pour les ombres.
    samplers: [wgpu::Sampler; 3],
    /// Remplace la carte d'ombre pendant qu'on la dessine.
    no_shadow: wgpu::TextureView,
    blank: wgpu::TextureView,
    white: wgpu::BindGroup,
    sky: wgpu::TextureView,
    garage_env: wgpu::TextureView,
    scenery_textures: Vec<wgpu::BindGroup>,
    ground_textures: Vec<wgpu::TextureView>,
    /// Circuits chargés à leur première apparition.
    places: Vec<Option<Place>>,
    garage: Mesh,
    /// Sommets des sprites de l'écran puis du rétroviseur, et indices de leurs quadrilatères.
    sprites: (wgpu::Buffer, wgpu::Buffer),
    /// Réglages des vues (ombres, rétroviseur, écran), des objets et du post-traitement.
    views: [wgpu::Buffer; 3],
    objects: RefCell<(wgpu::Buffer, wgpu::BindGroup)>,
    post: wgpu::Buffer,
    /// Voitures chargées à leur première apparition : toutes ensemble, elles rempliraient la mémoire vidéo.
    cars: Vec<Option<CarModel>>,
    rims: Vec<Mesh>,
    /// Un modèle par objet, dans l'ordre de KINDS.
    props: Vec<Mesh>,
}

/// Matrice de la caméra, et passage d'un coin d'écran à sa direction de vue.
fn view_matrices(scene: &Scene, aspect: f32) -> (Mat4, Mat4) {
    // À bord, le volant et les montants sont tout près
    let near = if scene.inside.is_some() { 0.10 } else { 0.15 };
    let projection = Mat4::perspective_rh(scene.fov, aspect, near, 5000.0);
    let camera = projection * Mat4::look_at_rh(scene.eye, scene.target, scene.up);
    let ahead = (scene.target - scene.eye).normalize_or_zero();
    let right = ahead.cross(scene.up).normalize_or_zero();
    let tan = (scene.fov * 0.5).tan();
    (camera, Mat4::from_mat3(Mat3::from_cols(right * tan * aspect, right.cross(ahead) * tan, ahead)))
}

impl Layouts {
    fn new(gpu: &Gpu) -> Self {
        use wgpu::{BindingType, BufferBindingType, SamplerBindingType, ShaderStages, TextureSampleType, TextureViewDimension};
        let uniform = |size: usize, moving: bool| BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: moving, min_binding_size: std::num::NonZeroU64::new(size as u64) };
        let image = BindingType::Texture { sample_type: TextureSampleType::Float { filterable: true }, view_dimension: TextureViewDimension::D2, multisampled: false };
        let depth = BindingType::Texture { sample_type: TextureSampleType::Depth, view_dimension: TextureViewDimension::D2, multisampled: false };
        let (smooth, compare) = (BindingType::Sampler(SamplerBindingType::Filtering), BindingType::Sampler(SamplerBindingType::Comparison));
        let layout = |types: &[BindingType]| {
            let entry = |(k, ty): (usize, &BindingType)| wgpu::BindGroupLayoutEntry { binding: k as u32, visibility: ShaderStages::VERTEX_FRAGMENT, ty: *ty, count: None };
            let entries: Vec<_> = types.iter().enumerate().map(entry).collect();
            gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries })
        };
        Layouts {
            view: layout(&[uniform(size_of::<ViewUniforms>(), false), depth, image, smooth, compare]),
            object: layout(&[uniform(size_of::<ObjectUniforms>(), true)]),
            texture: layout(&[image]),
            soft: layout(&[uniform(SOFT_STRIDE, true)]),
            ground: layout(&[&[uniform(size_of::<GroundUniforms>(), false)][..], &[image; 9]].concat()),
            post: layout(&[uniform(size_of::<PostUniforms>(), true), smooth, image, image, image, image]),
        }
    }
}

/// Ce qui distingue un pipeline d'un autre.
struct Recipe<'a> {
    module: &'a wgpu::ShaderModule,
    stages: (&'a str, &'a str),
    layouts: &'a [&'a wgpu::BindGroupLayout],
    /// Lit des sommets, au lieu de couvrir toute l'image.
    mesh: bool,
    /// Lit aussi les attaches d'une carrosserie détaillée.
    supple: bool,
    color: Option<wgpu::ColorTargetState>,
    samples: u32,
    depth: Option<wgpu::DepthStencilState>,
}

fn pipeline(gpu: &Gpu, r: Recipe) -> wgpu::RenderPipeline {
    let layouts: Vec<_> = r.layouts.iter().map(|l| Some(*l)).collect();
    let layout = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &layouts, immediate_size: 0 });
    let attributes = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x2, 2 => Unorm16x4, 3 => Unorm8x4];
    let bonds = wgpu::vertex_attr_array![4 => Uint8x4, 5 => Uint8x4, 6 => Unorm16x4, 7 => Unorm16x4];
    let slot = |stride: usize, attributes| Some(wgpu::VertexBufferLayout { array_stride: stride as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes });
    let vertices = [slot(size_of::<Vertex>(), &attributes[..]), slot(size_of::<Bond>(), &bonds[..])];
    let targets = [r.color];
    gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(r.stages.1),
        layout: Some(&layout),
        vertex: wgpu::VertexState { module: r.module, entry_point: Some(r.stages.0), compilation_options: Default::default(), buffers: &vertices[..r.mesh as usize + r.supple as usize] },
        fragment: Some(wgpu::FragmentState { module: r.module, entry_point: Some(r.stages.1), compilation_options: Default::default(), targets: if targets[0].is_some() { &targets } else { &[] } }),
        primitive: Default::default(),
        depth_stencil: r.depth,
        multisample: wgpu::MultisampleState { count: r.samples, ..Default::default() },
        multiview_mask: None,
        cache: None,
    })
}

fn depth(write: bool, compare: wgpu::CompareFunction, bias: wgpu::DepthBiasState) -> Option<wgpu::DepthStencilState> {
    Some(wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(write), depth_compare: Some(compare), stencil: Default::default(), bias })
}

impl ViewPipelines {
    fn new(gpu: &Gpu, shaders: &Shaders, l: &Layouts, format: wgpu::TextureFormat, samples: u32) -> Self {
        use wgpu::{BlendComponent, BlendFactor, BlendOperation, ColorWrites, CompareFunction::*};
        let opaque = || Some(wgpu::ColorTargetState::from(format));
        let near = || depth(true, LessEqual, Default::default());
        let objects = [&l.view, &l.object, &l.texture];
        let ground = [&l.view, &l.object, &l.ground];
        // L'alpha garde la profondeur du décor sous la fumée
        let over = wgpu::BlendState {
            color: BlendComponent { src_factor: BlendFactor::SrcAlpha, dst_factor: BlendFactor::OneMinusSrcAlpha, operation: BlendOperation::Add },
            alpha: BlendComponent { src_factor: BlendFactor::Zero, dst_factor: BlendFactor::One, operation: BlendOperation::Add },
        };
        let veil = Some(wgpu::ColorTargetState { format, blend: Some(over), write_mask: ColorWrites::COLOR });
        let layered = wgpu::BlendState { color: BlendComponent { src_factor: BlendFactor::One, ..over.color }, ..over };
        let glass = Some(wgpu::ColorTargetState { format, blend: Some(layered), write_mask: ColorWrites::COLOR });
        let detailed = [&l.view, &l.object, &l.texture, &l.soft];
        ViewPipelines {
            supple: [
                pipeline(gpu, Recipe { module: &shaders.object, stages: ("supple", "surface"), layouts: &detailed, mesh: true, supple: true, color: opaque(), samples, depth: near() }),
                pipeline(gpu, Recipe { module: &shaders.object, stages: ("supple", "glazing"), layouts: &detailed, mesh: true, supple: true, color: glass.clone(), samples, depth: depth(false, LessEqual, Default::default()) }),
            ],
            object: pipeline(gpu, Recipe { module: &shaders.object, stages: ("solid", "surface"), layouts: &objects, mesh: true, supple: false, color: opaque(), samples, depth: near() }),
            terrain: pipeline(gpu, Recipe { module: &shaders.terrain, stages: ("solid", "terrain"), layouts: &ground, mesh: true, supple: false, color: opaque(), samples, depth: near() }),
            sky: pipeline(gpu, Recipe { module: &shaders.sky, stages: ("dome", "sky"), layouts: &[&l.view], mesh: false, supple: false, color: opaque(), samples, depth: depth(false, LessEqual, Default::default()) }),
            glazing: pipeline(gpu, Recipe { module: &shaders.object, stages: ("solid", "glazing"), layouts: &objects, mesh: true, supple: false, color: glass, samples, depth: depth(false, LessEqual, Default::default()) }),
            // Les bouffées de fumée sont masquées par le décor, mais ne se masquent pas entre elles.
            sprite: pipeline(gpu, Recipe { module: &shaders.sky, stages: ("puff", "sprite"), layouts: &[&l.view], mesh: true, supple: false, color: veil, samples, depth: depth(false, LessEqual, Default::default()) }),
        }
    }
}

fn group(gpu: &Gpu, layout: &wgpu::BindGroupLayout, resources: &[wgpu::BindingResource]) -> wgpu::BindGroup {
    let entries: Vec<_> = resources.iter().enumerate().map(|(k, r)| entry(k as u32, r.clone())).collect();
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &entries })
}

/// Partie d'un tampon partagé, déplacée à chaque dessin.
fn window(buffer: &wgpu::Buffer, size: usize) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer, offset: 0, size: std::num::NonZeroU64::new(size as u64) })
}

/// Texture répétée avec mipmaps.
fn texture(gpu: &Gpu, file: &[u8]) -> wgpu::TextureView {
    if file.is_empty() {
        return gpu.texture((1, 1), &[255; 4], false);
    }
    let image = Image::decode(file);
    gpu.texture((image.width, image.height), &image.bytes, true)
}

impl Targets {
    fn new(gpu: &Gpu, shaders: &Shaders, layouts: &Layouts, key: (u32, u32, Graphics)) -> Self {
        let (w, h, g) = key;
        let scaled = |v: u32| v * (g[0] as u32 + 2) / 4;
        let (w, h) = (scaled(w), scaled(h));
        let side = 1024 << g[1];
        let samples = match g[2] {
            0 => 1,
            1 if gpu.flexible => 2,
            _ => 4,
        };
        let plain = |div: u32| gpu.target((w / div, h / div), HDR, 1);
        Targets {
            key,
            shadow: gpu.target((side, side), DEPTH, 1),
            picture: plain(1),
            smooth: (samples > 1).then(|| gpu.target((w, h), HDR, samples)),
            depth: gpu.target((w, h), DEPTH, samples),
            ao: plain(2),
            glow: [4, 4, 16, 16].map(plain),
            pipelines: ViewPipelines::new(gpu, shaders, layouts, HDR, samples),
        }
    }
}

fn upload(gpu: &Gpu, v: &[Vertex], i: &[u32], groups: Vec<(u32, i32, i32)>) -> Mesh {
    Mesh { vertices: gpu.buffer(v, wgpu::BufferUsages::VERTEX), indices: gpu.buffer(i, wgpu::BufferUsages::INDEX), groups, areas: vec![] }
}

fn load_mesh(gpu: &Gpu, b: &[u8]) -> Mesh {
    let (v, i, groups) = read_mesh(b);
    upload(gpu, &v, &i, groups)
}

type Groups = Vec<(u32, i32, i32)>;

/// Maillage d'une voiture tel que le fichier le donne.
pub fn raw_mesh(model: usize) -> (Vec<Vertex>, Vec<u32>, Groups) {
    read_mesh(CARS[model].0)
}

pub fn car_mesh(model: usize) -> (Vec<Vertex>, Vec<u32>, Groups) {
    let (mut v, i, groups) = read_mesh(CARS[model].0);
    refine(&mut v, &i);
    (v, i, groups)
}

/// Le fichier arrondit les normales à un demi-degré près : on les recalcule d'après les facettes voisines,
/// sauf quand l'écart montre que le modèle voulait autre chose (arête vive, pièce tournée).
fn refine(v: &mut [Vertex], i: &[u32]) {
    let place = |p: Vec3| (p * 20_000.0).round().as_ivec3();
    let mut around: std::collections::HashMap<IVec3, Vec<Vec3>> = Default::default();
    for t in i.chunks_exact(3) {
        let [a, b, c] = [t[0], t[1], t[2]].map(|k| v[k as usize].pos);
        let face = (b - a).cross(c - a).normalize_or_zero();
        // Chaque facette compte selon son angle au sommet : le sens des diagonales ne change rien
        for (p, q, r) in [(a, b, c), (b, c, a), (c, a, b)] {
            around.entry(place(p)).or_default().push(face * (q - p).angle_between(r - p));
        }
    }
    for vertex in v {
        let old = Vec3::from_array([0, 1, 2].map(|k| (vertex.normal[k] as f32 / 257.0 - 128.0) / 127.0)).normalize_or_zero();
        let faces = around.get(&place(vertex.pos)).into_iter().flatten();
        // Le sens de rotation des triangles varie d'une pièce à l'autre
        let near = faces.map(|f| if f.dot(old) < 0.0 { -*f } else { *f }).filter(|f| f.normalize_or_zero().dot(old) > 0.88);
        let new = near.filter(|f| f.is_finite()).sum::<Vec3>().normalize_or_zero();
        if new.dot(old) > 0.9986 {
            let dark = vertex.normal[3];
            vertex.normal = normal(new);
            vertex.normal[3] = dark;
        }
    }
}

/// Lit le format écrit par tools/meshfile.py.
fn read_mesh(b: &[u8]) -> (Vec<Vertex>, Vec<u32>, Groups) {
    let word = |i: usize| u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
    let float = |i: usize| f32::from_bits(word(i));
    let (count, vertices, indices) = (word(0) as usize, word(1) as usize, word(2) as usize);
    let groups = (0..count).map(|g| (word(3 + g * 3), word(4 + g * 3) as i32, word(5 + g * 3) as i32)).collect();
    let start = 3 + count * 3;
    let v: Vec<Vertex> = (0..vertices)
        .map(|k| {
            let i = start + k * 7;
            Vertex {
                pos: vec3(float(i), float(i + 1), float(i + 2)),
                uv: Vec2::new(float(i + 3), float(i + 4)),
                normal: word(i + 5).to_le_bytes().map(|b| b as u16 * 257),
                color: word(i + 6).to_le_bytes(),
            }
        })
        .collect();
    let i: Vec<u32> = (0..indices).map(|k| word(start + vertices * 7 + k)).collect();
    (v, i, groups)
}

/// Décor calculé : des quadrilatères rangés par texture.
fn decor_mesh(gpu: &Gpu, decor: &crate::touge::Decor) -> Mesh {
    let (mut v, mut idx, mut groups) = (Vec::new(), Vec::<u32>::new(), Vec::new());
    for (texture, quads) in &decor.groups {
        let (first, base) = (idx.len() as i32, v.len() as u32);
        v.extend_from_slice(quads);
        idx.extend((0..quads.len() as u32 / 4).flat_map(|q| [0, 1, 2, 0, 2, 3].map(|k| base + q * 4 + k)));
        groups.push((*texture, first, idx.len() as i32 - first));
    }
    upload_zones(gpu, &v, &idx, &groups)
}

/// Range les triangles de chaque groupe par zones de 300 m, pour ne dessiner que celles qui sont en vue.
fn upload_zones(gpu: &Gpu, v: &[Vertex], idx: &[u32], groups: &Groups) -> Mesh {
    let (mut sorted, mut zoned, mut areas) = (Vec::with_capacity(idx.len()), Vec::new(), Vec::new());
    for &(texture, first, count) in groups {
        let mut zones = std::collections::BTreeMap::<(i32, i32), Vec<u32>>::new();
        for t in idx[first as usize..(first + count) as usize].chunks_exact(3) {
            let p = v[t[0] as usize].pos;
            zones.entry(((p.x / 300.0).floor() as i32, (p.z / 300.0).floor() as i32)).or_default().extend(t);
        }
        for zone in zones.values() {
            let corners = zone.iter().map(|i| v[*i as usize].pos);
            areas.push(corners.fold((Vec3::MAX, Vec3::MIN), |(low, high), p| (low.min(p), high.max(p))));
            zoned.push((texture, sorted.len() as i32, zone.len() as i32));
            sorted.extend(zone);
        }
    }
    Mesh { areas, ..upload(gpu, v, &sorted, zoned) }
}

/// Faux quand la boîte est tout entière d'un même côté hors du volume montré par `view`.
fn in_view(view: &Mat4, &(low, high): &(Vec3, Vec3)) -> bool {
    let w = view.row(3);
    (0..3).flat_map(|i| [w + view.row(i), w - view.row(i)]).all(|side| {
        let n = side.truncate();
        n.dot(Vec3::select(n.cmpgt(Vec3::ZERO), high, low)) + side.w >= 0.0
    })
}

fn terrain_mesh(gpu: &Gpu, track: &Track) -> Mesh {
    let (w, h) = track.size;
    let normal = |i: usize, j: usize| {
        let y = |i: usize, j: usize| track.point(i.min(w - 1), j.min(h - 1)).y;
        let (dx, dz) = (y(i + 1, j) - y(i.saturating_sub(1), j), y(i, j + 1) - y(i, j.saturating_sub(1)));
        vec3(-dx, 2.0 * track.cell, -dz).normalize()
    };
    let vertex = |pos: Vec3, n: Vec3| Vertex {
        pos,
        uv: Vec2::ZERO,
        normal: self::normal(n),
        color: [255; 4],
    };
    let (mut v, mut idx) = (Vec::new(), Vec::new());
    // Sommets créés à leur premier usage : les blocs plats, loin de la piste, n'en ont que quatre
    let mut known = vec![u32::MAX; w * h];
    let mut cell = |i: usize, j: usize, step: usize| {
        let [a, b, c, d] = [(i, j), (i + step, j), (i, j + step), (i + step, j + step)].map(|(i, j)| {
            let slot = &mut known[j * w + i];
            if *slot == u32::MAX {
                *slot = v.len() as u32;
                v.push(vertex(track.point(i, j), normal(i, j)));
            }
            *slot
        });
        // Même diagonale que Track::ground
        idx.extend([a, b, d, a, d, c]);
    };
    let blocks = (w - 1) / BLOCK;
    for j in 0..h - 1 {
        for i in 0..w - 1 {
            if !track.coarse.get(j / BLOCK * blocks + i / BLOCK).is_some_and(|c| *c) {
                cell(i, j, 1);
            } else if i % BLOCK == 0 && j % BLOCK == 0 {
                cell(i, j, BLOCK);
            }
        }
    }
    // Campagne au-delà du relief connu : le bord est prolongé sur 3 km
    let border: Vec<(usize, usize)> = (0..w - 1)
        .map(|i| (i, 0))
        .chain((0..h - 1).map(|j| (w - 1, j)))
        .chain((1..w).rev().map(|i| (i, h - 1)))
        .chain((1..h).rev().map(|j| (0, j)))
        .collect();
    let (base, inside) = (v.len() as u32, idx.len() as i32);
    for &(i, j) in &border {
        let p = track.point(i, j);
        let out = vec3(p.x, 0.0, p.z).normalize() * 3000.0;
        v.push(vertex(p, Vec3::Y));
        v.push(vertex(vec3(p.x + out.x, p.y * 0.5, p.z + out.z), Vec3::Y));
    }
    let n = border.len() as u32;
    for k in 0..n {
        let (a, b) = (base + k * 2, base + (k + 1) % n * 2);
        idx.extend([a, b, b + 1, a, b + 1, a + 1]);
    }
    // La campagne à part : ses longs triangles gonfleraient les zones du circuit
    let count = idx.len() as i32;
    upload_zones(gpu, &v, &idx, &vec![(0, 0, inside), (0, inside, count - inside)])
}

/// Repère rigide d'une voiture (cabine, peu déformable) : modèle vers monde.
pub fn car_frame(p: &[Vec3; POINTS], rest: &[Vec3; NODES]) -> Mat4 {
    const CABIN: std::ops::Range<usize> = 6..30;
    let mean = |v: &[Vec3]| v[CABIN].iter().copied().sum::<Vec3>() / CABIN.len() as f32;
    let f = forward(p);
    let side: Vec3 = CABIN.map(|i| p[i] * rest[i].x).sum();
    let x = (side - f * side.dot(f)).normalize_or_zero();
    let m = Mat3::from_cols(x, f.cross(x), f);
    Mat4::from_translation(mean(p) - m * mean(rest)) * Mat4::from_mat3(m)
}

impl Renderer {
    pub fn new() -> Self {
        // Les circuits se calculent en tâche de fond ; qui en a besoin plus tôt attend la fin du sien.
        for map in 0..MAPS.len() as u8 {
            std::thread::spawn(move || track::get(map).size);
        }
        let gpu = crate::engine::gpu();
        let layouts = Layouts::new(&gpu);
        let shaders = Shaders { object: gpu.shader(&shaders::object()), terrain: gpu.shader(&shaders::terrain()), sky: gpu.shader(&shaders::sky()) };
        let bias = wgpu::DepthBiasState { constant: 2, slope_scale: 1.5, clamp: 0.0 };
        let shadow_pipelines = [false, true].map(|supple| {
            pipeline(&gpu, Recipe {
                module: &shaders.object,
                stages: (if supple { "supple" } else { "solid" }, "silhouette"),
                layouts: &[&layouts.view, &layouts.object, &layouts.texture, &layouts.soft][..3 + supple as usize],
                mesh: true,
                supple,
                color: None,
                samples: 1,
                depth: depth(true, wgpu::CompareFunction::LessEqual, bias),
            })
        });
        let softs = gpu.empty_buffer(SOFT_STRIDE * MAX_SOFT, wgpu::BufferUsages::UNIFORM);
        let effects = gpu.shader(&shaders::post());
        let post = |stage, format: wgpu::TextureFormat, samples| {
            pipeline(&gpu, Recipe { module: &effects, stages: ("corner", stage), layouts: &[&layouts.post], mesh: false, supple: false, color: Some(format.into()), samples, depth: None })
        };
        let sampler = |wrap, sharpness: u16, compare| {
            let smooth = wgpu::FilterMode::Linear;
            gpu.device.create_sampler(&wgpu::SamplerDescriptor {
                address_mode_u: wrap,
                address_mode_v: wrap,
                mag_filter: smooth,
                min_filter: smooth,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                anisotropy_clamp: sharpness,
                compare,
                ..Default::default()
            })
        };
        use wgpu::AddressMode::{ClampToEdge, Repeat};
        let skin = |view: &wgpu::TextureView| group(&gpu, &layouts.texture, &[wgpu::BindingResource::TextureView(view)]);
        let blank = texture(&gpu, &[]);
        let quads: Vec<u32> = (0..MAX_SPRITES as u32).flat_map(|q| [0, 1, 2, 0, 2, 3].map(|k| q * 4 + k)).collect();
        let sprites = (gpu.empty_buffer(MAX_SPRITES * 4 * 2 * size_of::<Vertex>(), wgpu::BufferUsages::VERTEX), gpu.buffer(&quads, wgpu::BufferUsages::INDEX));
        let mirror_image = gpu.target(MIRROR_SIZE, MIRROR, 1);
        Renderer {
            rear_view: skin(&mirror_image),
            shadow_pipelines,
            softs: { let g = group(&gpu, &layouts.soft, &[window(&softs, SOFT_STRIDE)]); (softs, g) },
            mirror_pipelines: ViewPipelines::new(&gpu, &shaders, &layouts, MIRROR, 1),
            ao_pipeline: post("occlusion", HDR, 1),
            glow_pipeline: post("glow", HDR, 1),
            final_pipeline: post("compose", gpu.format(), SCREEN_SAMPLES),
            targets: None,
            graphics: PRESETS[2].1,
            last_camera: (Mat4::IDENTITY, Vec3::INFINITY),
            mirror_image,
            mirror_depth: gpu.target(MIRROR_SIZE, DEPTH, 1),
            samplers: [sampler(Repeat, 8, None), sampler(ClampToEdge, 1, None), sampler(ClampToEdge, 1, Some(wgpu::CompareFunction::LessEqual))],
            no_shadow: gpu.target((1, 1), DEPTH, 1),
            white: skin(&blank),
            blank,
            sky: texture(&gpu, asset!("textures/sky.jpg")),
            garage_env: texture(&gpu, asset!("textures/garage_env.jpg")),
            scenery_textures: SCENERY.iter().map(|b| skin(&texture(&gpu, b))).collect(),
            ground_textures: GROUND.iter().map(|b| texture(&gpu, b)).collect(),
            places: MAPS.iter().map(|_| None).collect(),
            garage: load_mesh(&gpu, asset!("models/garage.mesh")),
            sprites,
            views: [(); 3].map(|_| gpu.empty_buffer(size_of::<ViewUniforms>(), wgpu::BufferUsages::UNIFORM)),
            objects: RefCell::new(object_buffer(&gpu, &layouts, 1024)),
            post: gpu.empty_buffer(POST_STRIDE * POST_STEPS, wgpu::BufferUsages::UNIFORM),
            cars: CARS.iter().map(|_| None).collect(),
            rims: RIMS.iter().map(|m| load_mesh(&gpu, m)).collect(),
            props: KINDS.iter().map(|k| decor_mesh(&gpu, &k.model())).collect(),
            layouts,
            shaders,
            gpu,
        }
    }

    /// Charge les modèles de la scène ; au-delà de MAX_LOADED, libère ceux qui n'y sont plus.
    fn load_cars(&mut self, wanted: &[CarView]) {
        const MAX_LOADED: usize = 10;
        for model in wanted.iter().map(|c| c.look.model as usize % CARS.len()) {
            if self.cars[model].is_none() {
                let (v, i, mut groups) = car_mesh(model);
                let lamps = lamps::fit(model, &v, &i, &groups);
                let blocks = lamps.blocks.as_ref().map(|b| {
                    let (lid, all) = (b.lid as i32, b.indices.len() as i32);
                    upload(&self.gpu, &b.vertices, &b.indices, vec![(CAR_TEXTURE, 0, lid), (0, lid, all - lid)])
                });
                let body = group(&self.gpu, &self.layouts.texture, &[wgpu::BindingResource::TextureView(&texture(&self.gpu, CARS[model].1))]);
                let moving = groups.extract_if(.., |g| (WHEEL..=REAR_VIEW).contains(&g.0)).map(|g| Moving::read(&v, &i, &g)).collect();
                self.cars[model] = Some(CarModel { mesh: upload(&self.gpu, &v, &i, groups), body, lamps, blocks, moving, pieces: None, cutting: None });
            }
        }
        for model in wanted.iter().filter(|c| c.soft.is_some()).map(|c| c.look.model as usize % CARS.len()) {
            let Some(car) = self.cars[model].as_mut().filter(|c| c.pieces.is_none()) else { continue };
            if !soft::exists(model as u8) {
                continue;
            }
            let Some(work) = car.cutting.take() else {
                let blocks: Option<Vec<Vec3>> = car.lamps.blocks.as_ref().map(|b| b.vertices.iter().map(|v| v.pos).collect());
                car.cutting = Some(std::thread::spawn(move || {
                    let (v, i, groups) = car_mesh(model);
                    let bonds = blocks.map(|b| b.iter().map(|p| panels::bond(model as u8, BODY, *p)).collect());
                    Some((panels::cut(model as u8, &v, &i, &groups)?, bonds))
                }));
                continue;
            };
            if !work.is_finished() {
                car.cutting = Some(work);
                continue;
            }
            let Some((p, blocks)) = work.join().ok().flatten() else { continue };
            let use_ = wgpu::BufferUsages::VERTEX;
            car.pieces = Some(Pieces {
                mesh: upload(&self.gpu, &p.vertices, &p.indices, p.groups.iter().map(|g| (g.1, g.2, g.3)).collect()),
                bonds: self.gpu.buffer(&p.bonds, use_),
                owners: p.groups.iter().map(|g| g.0).collect(),
                blocks: blocks.map(|b| self.gpu.buffer(&b, use_)),
            });
        }
        for model in 0..CARS.len() {
            let used = wanted.iter().any(|c| c.look.model as usize % CARS.len() == model);
            if !used && self.cars.iter().flatten().count() > MAX_LOADED {
                self.cars[model] = None;
            }
        }
    }

    fn load_place(&self, track: &Track) -> Place {
        let gpu = &self.gpu;
        let (hx, hz) = track.half();
        let size = match &track.tiles {
            Some(_) => ((COLUMNS * TILE) as u32, (track.surface.len() / 4 / (COLUMNS * TILE)) as u32),
            None => ((hx * 2.0) as u32, (hz * 2.0) as u32),
        };
        let (count, index) = match &track.tiles {
            Some(t) => (t.size, t.index.iter().flat_map(|i| [(i >> 8) as u8, *i as u8, 0, 255]).collect()),
            None => ((1, 1), vec![0; 4]),
        };
        let maps = [gpu.texture(size, &track.surface, false), gpu.texture(size, &track.kerb, false), gpu.texture((count.0 as u32, count.1 as u32), &index, false)];
        let uniforms = gpu.empty_buffer(size_of::<GroundUniforms>(), wgpu::BufferUsages::UNIFORM);
        let images = maps.iter().chain(&self.ground_textures).map(wgpu::BindingResource::TextureView);
        let ground = group(gpu, &self.layouts.ground, &std::iter::once(uniforms.as_entire_binding()).chain(images).collect::<Vec<_>>());
        Place {
            scenery: match &track.decor {
                Some(decor) => decor_mesh(gpu, decor),
                None => {
                    let (v, i, groups) = read_mesh(asset!("models/scenery.mesh"));
                    upload_zones(gpu, &v, &i, &groups)
                }
            },
            terrain: terrain_mesh(gpu, track),
            ground: (uniforms, ground),
        }
    }

    /// Faisceaux pour les shaders (deux vecteurs par voiture) et halos des lampes tournées vers l'œil.
    fn lamps(&self, cars: &[Option<CarModel>], scene: &Scene) -> (usize, [Vec4; 16], Vec<Vertex>) {
        let (mut count, mut out, mut flares) = (0, [Vec4::ZERO; 16], Vec::new());
        let rest = rest_nodes();
        for car in scene.cars.iter().take(8) {
            let Some(model) = &cars[car.look.model as usize % CARS.len()] else { continue };
            let (_, bright) = lamps::stage(car.look.model, car.lights);
            let tail = if car.brake { 1.0 } else { bright * 0.35 };
            if tail <= 0.0 || (bright <= 0.0 && !scene.night) {
                continue;
            }
            let frame = car_frame(&car.points, &rest);
            // Les lampes suivent le pare-chocs enfoncé
            let place = |local: Vec3| {
                let corner = [0, 1].map(|y| node(if local.x < 0.0 { 0 } else { 2 }, y, if local.z < 0.0 { 0 } else { 5 }));
                let pushed: Vec3 = corner.iter().map(|&n| car.points[n] - frame.transform_point3(rest[n])).sum();
                match &car.soft {
                    Some(s) => frame.transform_point3(local + s.offset(car.look.model, local)),
                    None => frame.transform_point3(local) + pushed * 0.5,
                }
            };
            let l = model.lamps.lamp;
            let (left, right) = (place(l), place(vec3(-l.x, l.y, l.z)));
            let dir = frame.transform_vector3(vec3(0.0, -0.025, 1.0)).normalize();
            out[count * 2] = ((left + right) * 0.5).extend(left.distance(right) * 0.5);
            // Jamais nulle : les feux stop ont besoin de la direction, même phares éteints
            out[count * 2 + 1] = (dir * bright.max(0.01)).extend(if scene.night { tail } else { 0.0 });
            count += 1;

            let mut flare = |at: Vec3, dir: Vec3, [r, g, b]: [u8; 3], power: f32, size: f32| {
                let to = scene.eye - at;
                let (far, view) = (to.length(), to.normalize_or_zero());
                let alpha = power * dir.dot(view).max(0.0).powf(1.5) * if scene.night { 1.0 } else { 0.45 };
                if alpha < 0.02 {
                    return;
                }
                let x = view.cross(Vec3::Y).normalize_or_zero() * size * (1.0 + far * 0.02);
                let (y, at) = (x.cross(view), at + view * 0.12);
                let color = [r, g, b, (alpha.min(1.0) * 255.0) as u8];
                let v = |pos, u, w| Vertex { pos, uv: Vec2::new(u, w), normal: [2 * 257, 0, 0, 0], color };
                flares.extend([v(at - x - y, 0.0, 0.0), v(at + x - y, 1.0, 0.0), v(at + x + y, 1.0, 1.0), v(at - x + y, 0.0, 1.0)]);
            };
            for p in [left, right] {
                flare(p, dir, [255, 244, 214], bright, 0.42);
            }
            if scene.night {
                let t = lamps::tail(car.look.model);
                for s in [-1.0, 1.0] {
                    flare(place(vec3(t.x * s, t.y, t.z)), -dir, [255, 28, 16], tail * 0.8, 0.26);
                }
            }
        }
        (count, out, flares)
    }

    pub fn draw(&mut self, scene: &Scene, dt: f32) {
        self.load_cars(scene.cars);
        let map = track::current_map() as usize;
        if !scene.garage && self.places[map].is_none() {
            self.places[map] = Some(self.load_place(track::current()));
        }
        let (w, h) = self.gpu.size();
        let key = (w, h, self.graphics);
        if self.targets.as_ref().is_none_or(|t| t.key != key) {
            self.targets = Some(Targets::new(&self.gpu, &self.shaders, &self.layouts, key));
        }
        if let Some(targets) = &self.targets {
            let place = self.places[map].as_ref().filter(|_| !scene.garage);
            self.last_camera = (self.render(scene, dt, targets, place), scene.eye);
        }
    }

    /// Dessine ombres, rétroviseur, scène et effets ; renvoie la matrice de la caméra.
    fn render(&self, scene: &Scene, dt: f32, targets: &Targets, place: Option<&Place>) -> Mat4 {
        let (gpu, cars) = (&self.gpu, &self.cars);
        let (w, h) = gpu.size();
        let shadow_size = 1024 << self.graphics[1];
        let sun = if scene.garage { vec3(0.15, 0.98, 0.12).normalize() } else { SUN };

        // Zone d'ombre devant la caméra, calée sur la grille de texels pour ne pas scintiller
        let ahead = (scene.target - scene.eye).normalize_or_zero();
        let reach = if scene.garage { 8.0 } else { SHADOW_REACH };
        let focus = if scene.garage { Vec3::ZERO } else { scene.eye + ahead * (reach * 0.7) };
        let view = Mat4::look_at_rh(sun * 150.0, Vec3::ZERO, Vec3::Z);
        let texel = reach * 2.0 / shadow_size as f32;
        let f = (view.transform_point3(focus) / texel).round() * texel;
        let (near, far) = (-f.z - 150.0, -f.z + 150.0);
        let light = Mat4::orthographic_rh(f.x - reach, f.x + reach, f.y - reach, f.y + reach, near, far) * view;

        let aspect = w as f32 / h as f32;
        let (camera, rays) = view_matrices(scene, aspect);
        let mirror = scene.mirror.as_ref().map(|m| Scene { eye: m.eye, target: m.target, fov: m.fov, hidden: m.hidden, mirror: None, up: Vec3::Y, inside: None, ..*scene });

        for (k, soft) in scene.cars.iter().take(MAX_SOFT).enumerate().filter_map(|(k, c)| Some((k, c.soft.as_ref()?))) {
            let delta: Vec<Vec4> = soft.delta.iter().take(256).map(|d| d.extend(0.0)).collect();
            gpu.queue.write_buffer(&self.softs.0, (k * SOFT_STRIDE) as u64, bytes(&delta));
        }

        // D'abord tout ce qu'il y a à dessiner, pour n'envoyer les réglages qu'une fois
        let mut data = Vec::new();
        let shadows = self.calls(&mut data, cars, place, scene, light, true);
        let mut lists = Vec::new();
        for (slot, view) in [(1, mirror.as_ref()), (2, Some(scene))] {
            let Some(view) = view else { continue };
            let (camera, rays) = if slot == 2 { (camera, rays) } else { view_matrices(view, MIRROR_SIZE.0 as f32 / MIRROR_SIZE.1 as f32) };
            let (uniforms, flares) = self.view(cars, view, (camera, rays, light), sun);
            gpu.queue.write_buffer(&self.views[slot], 0, bytes(&[uniforms]));
            let mut sprites = [view.sprites, &flares].concat();
            sprites.truncate(MAX_SPRITES * 4);
            gpu.queue.write_buffer(&self.sprites.0, ((2 - slot) * MAX_SPRITES * 4 * size_of::<Vertex>()) as u64, bytes(&sprites));
            let calls = self.calls(&mut data, cars, place, view, camera, false);
            let ground = push(&mut data, ObjectUniforms { mvp: camera, ..still() });
            lists.push((slot, calls, ground, camera, sprites.len() as u32 / 4 * 6));
        }
        let (uniforms, _) = self.view(cars, scene, (camera, rays, light), sun);
        gpu.queue.write_buffer(&self.views[0], 0, bytes(&[uniforms]));
        if data.len() as u64 > self.objects.borrow().0.size() {
            self.objects.replace(object_buffer(gpu, &self.layouts, (data.len() / OBJECT_STRIDE).next_power_of_two()));
        }
        let (buffer, objects) = &*self.objects.borrow();
        gpu.queue.write_buffer(buffer, 0, &data);
        let mut near_cars = [Vec4::ZERO; 16];
        for (slot, car) in near_cars.chunks_exact_mut(2).zip(scene.cars) {
            let f = forward(&car.points);
            slot[0] = center(&car.points).extend(1.0);
            slot[1] = Vec2::new(f.x, f.z).normalize_or_zero().extend(0.0).extend(0.0);
        }
        if let Some(place) = place {
            let track = track::current();
            let (hx, hz) = track.half();
            let kind = if track.motorway { 2.0 } else { track.mountain as u8 as f32 };
            let ground = GroundUniforms { opts: vec4(0.0, track.tiles.is_some() as u8 as f32, track.lane, 0.0), map: vec4(hx, hz, track.start, kind), cars: near_cars };
            gpu.queue.write_buffer(&place.ground.0, 0, bytes(&[ground]));
        }

        let envmap = if scene.garage { &self.garage_env } else { &self.sky };
        let view_group = |slot: usize| {
            use wgpu::BindingResource::{Sampler, TextureView};
            let shadow = if slot == 0 { &self.no_shadow } else { &targets.shadow };
            group(gpu, &self.layouts.view, &[self.views[slot].as_entire_binding(), TextureView(shadow), TextureView(envmap), Sampler(&self.samplers[0]), Sampler(&self.samplers[2])])
        };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut p = encoder.begin_render_pass(&pass(&[], Some(&targets.shadow)));
            p.set_bind_group(0, &view_group(0), &[]);
            draw_calls(&mut p, objects, &self.softs.1, &shadows, [&self.shadow_pipelines[0], &self.shadow_pipelines[1]], false);
        }
        let far = |r| Some(wgpu::Color { r, g: 0.0, b: 0.0, a: 5000.0 });
        for (slot, calls, ground, camera, sprites) in &lists {
            let (colors, depth, pipelines) = match slot {
                1 => ([color(&self.mirror_image, None, far(0.0))], &self.mirror_depth, &self.mirror_pipelines),
                _ => {
                    let image = match &targets.smooth {
                        Some(smooth) => color(smooth, Some(&targets.picture), far(0.0)),
                        None => color(&targets.picture, None, far(0.0)),
                    };
                    ([image], &targets.depth, &targets.pipelines)
                }
            };
            let mut p = encoder.begin_render_pass(&pass(&colors, Some(depth)));
            p.set_bind_group(0, &view_group(*slot), &[]);
            draw_calls(&mut p, objects, &self.softs.1, calls, [&pipelines.object, &pipelines.supple[0]], false);
            if let Some(place) = place {
                p.set_pipeline(&pipelines.terrain);
                p.set_bind_group(1, objects, &[*ground]);
                p.set_bind_group(2, &place.ground.1, &[]);
                p.set_vertex_buffer(0, place.terrain.vertices.slice(..));
                p.set_index_buffer(place.terrain.indices.slice(..), wgpu::IndexFormat::Uint32);
                for k in visible(&place.terrain, camera) {
                    let (_, first, count) = place.terrain.groups[k];
                    p.draw_indexed(first as u32..(first + count) as u32, 0, 0..1);
                }
                // Le ciel après le décor : il n'est calculé que là où il se voit.
                p.set_pipeline(&pipelines.sky);
                p.draw(0..3, 0..1);
            }
            draw_calls(&mut p, objects, &self.softs.1, calls, [&pipelines.glazing, &pipelines.supple[1]], true);
            if *sprites > 0 {
                p.set_pipeline(&pipelines.sprite);
                p.set_vertex_buffer(0, self.sprites.0.slice(..));
                p.set_index_buffer(self.sprites.1.slice(..), wgpu::IndexFormat::Uint32);
                p.draw_indexed(0..*sprites, ((2 - slot) * MAX_SPRITES * 4) as i32, 0..1);
            }
        }

        let [.., with_ao, with_glow, with_blur] = self.graphics.map(|v| v > 0);
        // Pose de 1/120 s quelle que soit la cadence ; rien après une réapparition ni au garage.
        let jumped = scene.garage || self.last_camera.1.distance(scene.eye) > 12.0;
        let blur = if with_blur && !jumped { (1.0 / 120.0 / dt.max(0.001)).min(2.0) } else { 0.0 };
        let flag = |b: bool| b as u8 as f32;
        let uniforms = PostUniforms { before: self.last_camera.0, rays, eye: scene.eye.extend(0.0), opts: Vec4::ZERO, cars: near_cars };
        let mut steps = Vec::new();
        let mut step = |to: &wgpu::TextureView, pipeline: &wgpu::RenderPipeline, from: [&wgpu::TextureView; 4], opts: Vec4| {
            let offset = (steps.len() * POST_STRIDE) as u32;
            steps.push(PostUniforms { opts, ..uniforms });
            let [a, b, c, d] = from.map(wgpu::BindingResource::TextureView);
            let inputs = group(gpu, &self.layouts.post, &[window(&self.post, size_of::<PostUniforms>()), wgpu::BindingResource::Sampler(&self.samplers[1]), a, b, c, d]);
            let mut p = encoder.begin_render_pass(&pass(&[color(to, None, Some(wgpu::Color::BLACK))], None));
            p.set_pipeline(pipeline);
            p.set_bind_group(0, &inputs, &[offset]);
            p.draw(0..3, 0..1);
        };
        let blank = &self.blank;
        let (picture, ao, glow) = (&targets.picture, &targets.ao, &targets.glow);
        if with_ao {
            step(ao, &self.ao_pipeline, [picture, blank, blank, blank], Vec4::ZERO);
        }
        if with_glow {
            let (across, down) = (vec4(2.0, 1.0, 0.0, 0.0), vec4(2.0, 0.0, 1.0, 0.0));
            for (to, from, opts) in [
                (&glow[0], picture, Vec4::ZERO),
                (&glow[1], &glow[0], across),
                (&glow[0], &glow[1], down),
                (&glow[2], &glow[0], vec4(1.0, 0.0, 0.0, 0.0)),
                (&glow[3], &glow[2], across),
                (&glow[2], &glow[3], down),
            ] {
                step(to, &self.glow_pipeline, [from, blank, blank, blank], opts);
            }
        }
        let opts = vec4(flag(with_ao), flag(with_glow), blur, scene.cars.len().min(8) as f32);
        step(&gpu.screen(), &self.final_pipeline, [picture, ao, &glow[0], &glow[2]], opts);
        for (k, s) in steps.iter().enumerate() {
            gpu.queue.write_buffer(&self.post, (k * POST_STRIDE) as u64, bytes(std::slice::from_ref(s)));
        }
        gpu.queue.submit([encoder.finish()]);
        gpu.painted.set(true);
        camera
    }

    /// Image du rétroviseur, rendue avec la dernière scène.
    pub fn mirror(&self) -> &wgpu::TextureView {
        &self.mirror_image
    }

    /// Réglages d'une vue, et halos des phares vus de son œil.
    fn view(&self, cars: &[Option<CarModel>], scene: &Scene, (camera, rays, light): (Mat4, Mat4, Mat4), sun: Vec3) -> (ViewUniforms, Vec<Vertex>) {
        let (count, lamps, flares) = self.lamps(cars, scene);
        let night = vec4((scene.night && !scene.garage) as u8 as f32, count as f32, 0.0, 0.0);
        let sun = sun.extend(scene.garage as u8 as f32);
        (ViewUniforms { camera, rays, light, eye: scene.eye.extend(0.0), sun, night, lamps, rest: rest_nodes().map(|p| p.extend(0.0)) }, flares)
    }

    /// Objets d'une vue : décor, objets à renverser et voitures ; leurs réglages s'ajoutent à `data`.
    fn calls<'a>(&'a self, data: &mut Vec<u8>, cars: &'a [Option<CarModel>], place: Option<&'a Place>, scene: &Scene, base: Mat4, shadow: bool) -> Vec<Call<'a>> {
        let mut calls = Vec::new();
        let rest = rest_nodes();
        let flag = |b: bool| b as u8 as f32;
        let fixed = ObjectUniforms { mvp: base, ..still() };
        let scenery = |t: u32| &self.scenery_textures[t as usize];
        // Dans le garage, le plafond cacherait la lumière.
        if let Some(place) = place {
            add(&mut calls, &place.scenery, push(data, fixed), scenery, &base);
        } else if !shadow {
            add(&mut calls, &self.garage, push(data, fixed), scenery, &base);
        }
        let ahead = (scene.target - scene.eye).normalize_or_zero();
        for prop in scene.props {
            let d = prop.home.pos - scene.eye;
            let far = if shadow { SHADOW_REACH * 2.0 } else { 260.0 };
            if d.length_squared() > far * far || !shadow && d.dot(ahead) < -2.0 {
                continue;
            }
            let model = Mat4::from_rotation_translation(prop.home.rot, prop.home.pos);
            add(&mut calls, &self.props[prop.kind.index()], push(data, ObjectUniforms { mvp: base * model, model, ..fixed }), scenery, &(base * model));
        }
        for (id, car) in scene.cars.iter().enumerate() {
            if scene.hidden == Some(id) && !shadow {
                continue;
            }
            let Some(CarModel { mesh, body, lamps, blocks, moving, pieces, .. }) = &cars[car.look.model as usize % CARS.len()] else { continue };
            let model = car_frame(&car.points, &rest);
            let inverse = model.inverse();
            let paint = PAINTS[car.look.paint as usize % PAINTS.len()].1;
            let (raised, bright) = lamps::stage(car.look.model, car.lights);
            let mut uniforms = ObjectUniforms {
                mvp: base * model,
                model,
                opts: vec4(1.0, flag(car.brake), flag(VARNISHED.contains(&car.look.model)), bright),
                paint: vec4(paint[0], paint[1], paint[2], 1.0),
                delta: std::array::from_fn(|i| (inverse.transform_point3(car.points[i]) - rest[i]).extend(0.0)),
                axis: Vec4::W * flag(scene.inside == Some(id)),
                ..fixed
            };
            let skin = |t| if t == CAR_TEXTURE { body } else { &self.white };
            // Fermés, les blocs ne sont pas dessinés : la carrosserie est entière
            let lifted = lamps.blocks.as_ref().zip(blocks.as_ref()).filter(|_| raised > 0.0);
            if let Some((b, _)) = lifted {
                uniforms.hinge = vec4(b.hinge.x, b.hinge.y, 0.0, 1.0);
                uniforms.hole = Vec4::from_array(b.rect);
            }
            // Voiture simulée : chaque morceau à sa place, avec ses propres nœuds
            let soft = car.soft.as_ref().zip(pieces.as_ref()).filter(|(s, _)| id < MAX_SOFT && soft::template(car.look.model).is_some_and(|t| t.count() == s.delta.len()));
            let slot = (id * SOFT_STRIDE) as u32;
            let mesh = soft.map_or(mesh, |s| &s.1.mesh);
            let bonds = soft.map(|s| (&s.1.bonds, slot));
            if let Some((state, pieces)) = soft {
                let mut offsets = [None; soft::PARTS];
                for (&(texture, first, count), &part) in pieces.mesh.groups.iter().zip(&pieces.owners) {
                    let offset = *offsets[part].get_or_insert_with(|| {
                        let model = state.place[part].map_or(model, |p| p.matrix(model));
                        push(data, ObjectUniforms { mvp: base * model, model, ..uniforms })
                    });
                    calls.push(Call { mesh: &pieces.mesh, range: first as u32..(first + count) as u32, texture: skin(texture), offset, soft: bonds, clear: texture == CLEAR_PARTS });
                }
            } else {
                add(&mut calls, mesh, push(data, uniforms), skin, &base);
            }
            if let Some((b, blocks)) = lifted {
                uniforms.hinge = vec4(b.hinge.x, b.hinge.y, b.angle * raised, 0.0);
                let from = calls.len();
                add(&mut calls, blocks, push(data, uniforms), skin, &base);
                let bonds = soft.and_then(|s| Some((s.1.blocks.as_ref()?, slot)));
                calls[from..].iter_mut().for_each(|c| c.soft = bonds);
            }
            let near = center(&car.points).distance_squared(scene.eye) < MOVING_REACH * MOVING_REACH;
            for part in moving.iter().filter(|m| near && (!shadow || m.group == WHEEL)) {
                // La vraie image de l'arrière dans la glace, pour qui est assis dans la voiture
                let live = part.group == REAR_VIEW && scene.inside == Some(id) && scene.mirror.is_some();
                uniforms.pivot = part.pivot.extend(part.angle(car));
                uniforms.axis = part.axis.extend(if live { 2.0 } else { flag(scene.inside == Some(id)) });
                let texture = if live { &self.rear_view } else { &self.white };
                calls.push(Call { mesh, range: part.range.clone(), texture, offset: push(data, uniforms), soft: bonds, clear: false });
            }

            let rim = &self.rims[car.look.wheels as usize % self.rims.len()];
            for wheel in 0..4 {
                let (fwd, up) = wheel_frame(&car.points, wheel, car.steer);
                let (sin, cos) = car.spin[wheel].sin_cos();
                let mut left = up.cross(fwd);
                let mut up = up;
                let mut fwd = fwd;
                if let Some(s) = &car.soft {
                    // Roue simulée : son axe est connu, même tordu ou arraché
                    let axle = if s.lost[wheel] { s.axles[wheel] } else { model.transform_vector3(s.axles[wheel]) };
                    left = axle * if wheel % 2 == 1 { 1.0 } else { -1.0 };
                    fwd = left.cross(if s.lost[wheel] { Vec3::Y } else { up }).try_normalize().unwrap_or(left.any_orthonormal_vector());
                    up = fwd.cross(left);
                }
                let out = if wheel % 2 == 1 { left } else { -left };
                let y = up * cos + fwd * sin;
                let model = Mat4::from_translation(car.points[NODES + wheel]) * Mat4::from_mat3(Mat3::from_cols(out, y, out.cross(y)));
                add(&mut calls, rim, push(data, ObjectUniforms { mvp: base * model, model, ..fixed }), |_| &self.white, &base);
            }
        }
        calls
    }
}

/// Dessine les morceaux opaques, ou les transparents.
/// `pipelines` : pour les objets rigides ou de l'ancien moteur, puis pour les carrosseries détaillées.
fn draw_calls(p: &mut wgpu::RenderPass, objects: &wgpu::BindGroup, softs: &wgpu::BindGroup, calls: &[Call], pipelines: [&wgpu::RenderPipeline; 2], clear: bool) {
    let mut current = None;
    for c in calls.iter().filter(|c| c.clear == clear) {
        if current != Some(c.soft.is_some()) {
            current = Some(c.soft.is_some());
            p.set_pipeline(pipelines[c.soft.is_some() as usize]);
        }
        if let Some((bonds, offset)) = c.soft {
            p.set_vertex_buffer(1, bonds.slice(..));
            p.set_bind_group(3, softs, &[offset]);
        }
        p.set_bind_group(1, objects, &[c.offset]);
        p.set_bind_group(2, c.texture, &[]);
        p.set_vertex_buffer(0, c.mesh.vertices.slice(..));
        p.set_index_buffer(c.mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
        p.draw_indexed(c.range.clone(), 0, 0..1);
    }
}

/// Objet fixe, sans peinture ni déformation, posé à l'origine.
fn still() -> ObjectUniforms {
    ObjectUniforms { mvp: Mat4::IDENTITY, model: Mat4::IDENTITY, opts: Vec4::ZERO, paint: Vec4::ZERO, hinge: Vec4::ZERO, hole: Vec4::ZERO, pivot: Vec4::ZERO, axis: Vec4::ZERO, delta: [Vec4::ZERO; NODES] }
}

/// Ajoute les réglages d'un objet au tampon et renvoie leur place.
fn push(data: &mut Vec<u8>, uniforms: ObjectUniforms) -> u32 {
    let offset = data.len();
    data.extend(bytes(&[uniforms]));
    data.resize(offset + OBJECT_STRIDE, 0);
    offset as u32
}

fn object_buffer(gpu: &Gpu, layouts: &Layouts, count: usize) -> (wgpu::Buffer, wgpu::BindGroup) {
    let buffer = gpu.empty_buffer(count * OBJECT_STRIDE, wgpu::BufferUsages::UNIFORM);
    let binding = group(gpu, &layouts.object, &[window(&buffer, size_of::<ObjectUniforms>())]);
    (buffer, binding)
}

/// Morceaux d'un modèle visibles par `view`, qui va de son repère à l'image.
fn visible(mesh: &Mesh, view: &Mat4) -> Vec<usize> {
    let mut order: Vec<usize> = (0..mesh.groups.len()).filter(|k| mesh.areas.get(*k).is_none_or(|a| in_view(view, a))).collect();
    if !mesh.areas.is_empty() {
        // Du plus proche au plus lointain : ce qui est caché n'est pas calculé.
        // Texture par texture : au loin, une fenêtre ne l'emporte sur son mur que dessinée après lui.
        let depth = |k: &usize| view.row(3).dot(((mesh.areas[*k].0 + mesh.areas[*k].1) * 0.5).extend(1.0));
        for run in order.chunk_by_mut(|a, b| mesh.groups[*a].0 == mesh.groups[*b].0) {
            run.sort_by(|a, b| depth(a).total_cmp(&depth(b)));
        }
    }
    order
}

/// Ajoute les morceaux visibles d'un modèle ; `texture` : image de chaque groupe.
fn add<'a>(calls: &mut Vec<Call<'a>>, mesh: &'a Mesh, offset: u32, texture: impl Fn(u32) -> &'a wgpu::BindGroup, view: &Mat4) {
    for (t, first, count) in visible(mesh, view).into_iter().map(|k| mesh.groups[k]) {
        calls.push(Call { mesh, range: first as u32..(first + count) as u32, texture: texture(t), offset, soft: None, clear: t == CLEAR_PARTS });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cabins_have_a_wheel_a_mirror_and_true_dials() {
        for model in 0..CARS.len() {
            let (v, i, groups) = read_mesh(CARS[model].0);
            let parts: Vec<Moving> = groups.iter().filter(|g| (WHEEL..=REAR_VIEW).contains(&g.0)).map(|g| Moving::read(&v, &i, g)).collect();
            if !crate::cabin::exists(model as u8) {
                assert!(parts.is_empty());
                continue;
            }
            assert_eq!(parts.iter().map(|p| p.group).collect::<Vec<_>>(), [110, 111, 112, 113, 114]);
            let full = [0.0, crate::physics::REDLINE, SPECS[model].boost];
            let car = |dials, wheel| CarView { points: [Vec3::ZERO; POINTS], steer: 0.0, spin: [0.0; 4], look: Look::default(), brake: false, lights: 0.0, wheel, dials, soft: None };
            assert_eq!((parts[0].angle(&car(full, 1.2)), parts[4].angle(&car(full, 1.2))), (1.2, 0.0));
            for p in &parts[1..4] {
                let k = (p.group - WHEEL - 1) as usize;
                assert!(p.axis.z < -0.9 && p.scale.0 <= 0.0 && p.scale.1 > full[k], "{model} {}", p.group);
                // À mi-échelle l'aiguille a fait la moitié de sa course, dans le sens d'une montre
                let half = car([(p.scale.0 + p.scale.1) / 2.0; 3], 0.0);
                assert!((p.angle(&half) + p.sweep / 2.0).abs() < 1e-3 && (p.sweep - 270f32.to_radians()).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn only_boxes_out_of_view_are_skipped() {
        let view = Mat4::perspective_rh(1.0, 1.5, 0.15, 5000.0) * Mat4::look_at_rh(Vec3::ZERO, Vec3::Z, Vec3::Y);
        let seen = |x: f32, y: f32, z: f32, r: f32| in_view(&view, &(vec3(x - r, y - r, z - r), vec3(x + r, y + r, z + r)));
        assert!(seen(0.0, 0.0, 50.0, 1.0) && seen(0.0, 0.0, 0.0, 300.0)); // devant, puis autour de l'œil
        assert!(seen(50.0, 0.0, 50.0, 20.0) && !seen(90.0, 0.0, 50.0, 20.0)); // à cheval sur le bord, puis dehors
        assert!(!seen(0.0, 0.0, -50.0, 10.0) && !seen(0.0, 90.0, 50.0, 20.0) && !seen(0.0, 0.0, 6000.0, 10.0));
    }
}
