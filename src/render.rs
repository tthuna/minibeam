//! Rendu 3D en miniquad direct : ombres portées, reflets, terrain du circuit et voitures déformables.

use crate::physics::{center, forward, rest_nodes, wheel_frame, Look, NODES, POINTS, SPECS};
use crate::shaders;
use crate::track::{ALONG_PNG, SURFACE_PNG, TRACK};
use macroquad::miniquad::*;
use macroquad::prelude::{get_internal_gl, vec3, vec4, Color, Image, Mat3, Mat4, Vec2, Vec3, Vec4};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Vertex {
    pub pos: Vec3,
    pub uv: Vec2,
    /// Octets : n * 127 + 128 ; le quatrième est libre.
    pub normal: [u8; 4],
    /// Couleur, puis identifiant de matière (ou alpha pour les sprites).
    pub color: [u8; 4],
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
pub const WHEELS: [&str; 3] = ["5 branches or", "10 branches argent", "7 branches blanches"];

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
const SCENERY: [&[u8]; 7] = [
    asset!("textures/concrete.jpg"),
    asset!("textures/corrugated.jpg"),
    &[],
    asset!("textures/seats.jpg"),
    asset!("textures/ads.jpg"),
    asset!("textures/trees.png"),
    asset!("textures/facade.jpg"),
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
];
const RIMS: [&[u8]; 3] =
    [asset!("models/jante_or.mesh"), asset!("models/jante_argent.mesh"), asset!("models/jante_blanc.mesh")];
/// Groupe de texture réservé à la carrosserie (CARTEX dans build_cars.py).
const CAR_TEXTURE: u32 = 100;

pub struct CarView {
    pub points: [Vec3; POINTS],
    pub steer: f32,
    pub spin: f32,
    pub look: Look,
    pub brake: bool,
}

pub struct Scene<'a> {
    pub garage: bool,
    pub eye: Vec3,
    pub target: Vec3,
    pub fov: f32,
    pub cars: &'a [CarView],
    /// Quadrilatères, 4 sommets chacun.
    pub sprites: &'a [Vertex],
}

#[repr(C)]
struct Frame {
    mvp: Mat4,
    model: Mat4,
    light: Mat4,
    eye: Vec4,
    sun: Vec4,
}

#[repr(C)]
struct ObjectUniforms {
    frame: Frame,
    opts: Vec4,
    paint: Vec4,
    rest: [Vec4; NODES],
    delta: [Vec4; NODES],
}

#[repr(C)]
struct TerrainUniforms {
    frame: Frame,
    opts: Vec4,
    map: Vec4,
    cars: [Vec4; 16],
}

#[repr(C)]
struct PostUniforms {
    frame: Frame,
    opts: Vec4,
    cars: [Vec4; 16],
}

/// Passe et image qu'elle produit.
type Target = (RenderPass, TextureId);

/// Cibles de rendu, recréées quand la fenêtre ou les réglages changent.
struct Targets {
    key: (u32, u32, Graphics),
    shadow: Target,
    scene: Target,
    ao: Target,
    /// Lueur proche puis lointaine ; deux images chacune, pour le flou en deux temps.
    glow: [Target; 4],
}

struct Mesh {
    vertices: BufferId,
    indices: BufferId,
    /// (texture, premier indice, nombre d'indices)
    groups: Vec<(u32, i32, i32)>,
}

pub struct Renderer {
    object: Pipeline,
    object_shadow: Pipeline,
    terrain_pipeline: Pipeline,
    sky_pipeline: Pipeline,
    sprite_pipeline: Pipeline,
    ao_pipeline: Pipeline,
    glow_pipeline: Pipeline,
    final_pipeline: Pipeline,
    targets: Option<Targets>,
    pub graphics: Graphics,
    /// Caméra de l'image précédente et position de l'œil, pour le flou de mouvement.
    last_camera: (Mat4, Vec3),
    white: TextureId,
    sky: TextureId,
    garage_env: TextureId,
    scenery_textures: Vec<TextureId>,
    ground_textures: Vec<TextureId>,
    scenery: Mesh,
    garage: Mesh,
    terrain: Mesh,
    screen: Mesh,
    sprites: Mesh,
    cars: Vec<(Mesh, TextureId)>,
    rims: Vec<Mesh>,
}

fn pipeline(
    ctx: &mut dyn RenderingBackend,
    (vs, fs): (&str, &str),
    lit: bool,
    images: &[&str],
    extra: &[UniformDesc],
    params: PipelineParams,
) -> Pipeline {
    let mut uniforms = vec![
        UniformDesc::new("mvp", UniformType::Mat4),
        UniformDesc::new("model", UniformType::Mat4),
        UniformDesc::new("light", UniformType::Mat4),
        UniformDesc::new("eye", UniformType::Float4),
        UniformDesc::new("sun", UniformType::Float4),
    ];
    uniforms.extend_from_slice(extra);
    let meta = ShaderMeta {
        images: images.iter().map(|s| s.to_string()).collect(),
        uniforms: UniformBlockLayout { uniforms },
    };
    let (vertex, fragment) = (shaders::source(vs, false), shaders::source(fs, lit));
    let shader = ctx
        .new_shader(ShaderSource::Glsl { vertex: &vertex, fragment: &fragment }, meta)
        .unwrap_or_else(|e| panic!("shader : {e}"));
    let attributes = [
        VertexAttribute::new("pos", VertexFormat::Float3),
        VertexAttribute::new("uv", VertexFormat::Float2),
        VertexAttribute::new("normal", VertexFormat::Byte4),
        VertexAttribute::new("color", VertexFormat::Byte4),
    ];
    ctx.new_pipeline(&[BufferLayout::default()], &attributes, shader, params)
}

/// Texture répétée avec mipmaps et filtrage anisotrope ; `exact` : données lues au texel près.
fn texture(ctx: &mut dyn RenderingBackend, bytes: &[u8], exact: bool) -> TextureId {
    let image = if bytes.is_empty() {
        Image::gen_image_color(1, 1, Color::new(1.0, 1.0, 1.0, 1.0))
    } else {
        Image::from_file_with_format(bytes, None).expect("texture embarquée")
    };
    let filter = if exact { FilterMode::Nearest } else { FilterMode::Linear };
    let id = ctx.new_texture(
        TextureAccess::Static,
        TextureSource::Bytes(&image.bytes),
        TextureParams {
            width: image.width as u32,
            height: image.height as u32,
            format: TextureFormat::RGBA8,
            wrap: if exact { TextureWrap::Clamp } else { TextureWrap::Repeat },
            min_filter: filter,
            mag_filter: filter,
            mipmap_filter: if exact { MipmapFilterMode::None } else { MipmapFilterMode::Linear },
            allocate_mipmaps: !exact,
            ..Default::default()
        },
    );
    if !exact {
        ctx.texture_generate_mipmaps(id);
        const MAX_ANISOTROPY: u32 = 0x84FE;
        // Sans l'extension, OpenGL ignore le réglage.
        unsafe {
            let RawId::OpenGl(raw) = ctx.texture_raw_id(id);
            gl::glBindTexture(gl::GL_TEXTURE_2D, raw);
            gl::glTexParameteri(gl::GL_TEXTURE_2D, MAX_ANISOTROPY, 8);
        }
    }
    id
}

fn target(ctx: &mut dyn RenderingBackend, w: u32, h: u32, format: TextureFormat, samples: i32) -> TextureId {
    // Profondeur lue au texel près : la comparaison des ombres n'accepte pas d'interpolation.
    let filter = if matches!(format, TextureFormat::Depth32) { FilterMode::Nearest } else { FilterMode::Linear };
    ctx.new_render_texture(TextureParams {
        width: w.max(1),
        height: h.max(1),
        format,
        min_filter: filter,
        mag_filter: filter,
        sample_count: samples,
        ..Default::default()
    })
}

impl Targets {
    fn new(ctx: &mut dyn RenderingBackend, key: (u32, u32, Graphics)) -> Self {
        const HDR: TextureFormat = TextureFormat::RGBA16F;
        let (w, h, g) = key;
        let scaled = |v: u32| v * (g[0] as u32 + 2) / 4;
        let (w, h) = (scaled(w), scaled(h));
        let side = 1024 << g[1];
        let shadow_map = target(ctx, side, side, TextureFormat::Depth32, 1);
        // Couleur inutilisée : sans elle, certains pilotes refusent le framebuffer.
        let unused = target(ctx, side, side, TextureFormat::RGBA8, 1);
        let shadow = (ctx.new_render_pass(unused, Some(shadow_map)), shadow_map);

        let samples = 1 << g[2];
        let image = target(ctx, w, h, HDR, 1);
        let depth = target(ctx, w, h, TextureFormat::Depth32, samples);
        let pass = if samples > 1 {
            let smooth = target(ctx, w, h, HDR, samples);
            ctx.new_render_pass_mrt(&[smooth], Some(&[image]), Some(depth))
        } else {
            ctx.new_render_pass(image, Some(depth))
        };
        let mut plain = |div: u32| {
            let t = target(ctx, w / div, h / div, HDR, 1);
            (ctx.new_render_pass(t, None), t)
        };
        Targets { key, shadow, scene: (pass, image), ao: plain(2), glow: [4, 4, 16, 16].map(&mut plain) }
    }

    fn delete(self, ctx: &mut dyn RenderingBackend) {
        // Une passe supprime ses propres images, sauf celle où l'anticrénelage est fondu.
        if self.key.2[2] > 0 {
            ctx.delete_texture(self.scene.1);
        }
        for (pass, _) in [self.shadow, self.scene, self.ao].into_iter().chain(self.glow) {
            ctx.delete_render_pass(pass);
        }
    }
}

fn upload(ctx: &mut dyn RenderingBackend, v: &[Vertex], i: &[u32], groups: Vec<(u32, i32, i32)>) -> Mesh {
    Mesh {
        vertices: ctx.new_buffer(BufferType::VertexBuffer, BufferUsage::Immutable, BufferSource::slice(v)),
        indices: ctx.new_buffer(BufferType::IndexBuffer, BufferUsage::Immutable, BufferSource::slice(i)),
        groups,
    }
}

/// Lit le format écrit par tools/meshfile.py.
fn load_mesh(ctx: &mut dyn RenderingBackend, b: &[u8]) -> Mesh {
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
                normal: word(i + 5).to_le_bytes(),
                color: word(i + 6).to_le_bytes(),
            }
        })
        .collect();
    let i: Vec<u32> = (0..indices).map(|k| word(start + vertices * 7 + k)).collect();
    upload(ctx, &v, &i, groups)
}

fn terrain_mesh(ctx: &mut dyn RenderingBackend) -> Mesh {
    let (w, h) = TRACK.size;
    let normal = |i: usize, j: usize| {
        let y = |i: usize, j: usize| TRACK.point(i.min(w - 1), j.min(h - 1)).y;
        let (dx, dz) = (y(i + 1, j) - y(i.saturating_sub(1), j), y(i, j + 1) - y(i, j.saturating_sub(1)));
        vec3(-dx, 2.0 * TRACK.cell, -dz).normalize()
    };
    let vertex = |pos: Vec3, n: Vec3| Vertex {
        pos,
        uv: Vec2::ZERO,
        normal: [n.x, n.y, n.z, 0.0].map(|v| (v * 127.0 + 128.0) as u8),
        color: [255; 4],
    };
    let (mut v, mut idx) = (Vec::new(), Vec::new());
    for j in 0..h {
        for i in 0..w {
            v.push(vertex(TRACK.point(i, j), normal(i, j)));
        }
    }
    for j in 0..h - 1 {
        for i in 0..w - 1 {
            let a = (j * w + i) as u32;
            let (b, c, d) = (a + 1, a + w as u32, a + w as u32 + 1);
            // Même diagonale que Track::ground
            idx.extend([a, b, d, a, d, c]);
        }
    }
    // Campagne au-delà du relief connu : le bord est prolongé sur 3 km
    let border: Vec<(usize, usize)> = (0..w - 1)
        .map(|i| (i, 0))
        .chain((0..h - 1).map(|j| (w - 1, j)))
        .chain((1..w).rev().map(|i| (i, h - 1)))
        .chain((1..h).rev().map(|j| (0, j)))
        .collect();
    let base = v.len() as u32;
    for &(i, j) in &border {
        let p = TRACK.point(i, j);
        let out = vec3(p.x, 0.0, p.z).normalize() * 3000.0;
        v.push(vertex(p, Vec3::Y));
        v.push(vertex(vec3(p.x + out.x, p.y * 0.5, p.z + out.z), Vec3::Y));
    }
    let n = border.len() as u32;
    for k in 0..n {
        let (a, b) = (base + k * 2, base + (k + 1) % n * 2);
        idx.extend([a, b, b + 1, a, b + 1, a + 1]);
    }
    let count = idx.len() as i32;
    upload(ctx, &v, &idx, vec![(0, 0, count)])
}

/// Repère rigide d'une voiture (cabine, peu déformable) : modèle vers monde.
fn car_frame(p: &[Vec3; POINTS], rest: &[Vec3; NODES]) -> Mat4 {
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
        let ctx: &mut dyn RenderingBackend = unsafe { get_internal_gl().quad_context };
        let solid = || PipelineParams {
            depth_test: Comparison::LessOrEqual,
            depth_write: true,
            ..Default::default()
        };
        let float4 = |name: &str| UniformDesc::new(name, UniformType::Float4);
        let object_uniforms =
            [float4("opts"), float4("paint"), float4("rest").array(NODES), float4("delta").array(NODES)];
        let object_images = ["tex", "shadowmap", "envmap"];
        let object_source = (shaders::OBJECT_VS, shaders::OBJECT_FS);
        let object = pipeline(ctx, object_source, true, &object_images, &object_uniforms, solid());
        let offset = PipelineParams { depth_write_offset: Some((1.5, 2.0)), ..solid() };
        let object_shadow = pipeline(ctx, object_source, true, &object_images, &object_uniforms, offset);
        let terrain_images = [
            "shadowmap", "envmap", "surfacemap", "alongmap", "asphaltTex", "asphaltNormal", "grassTex",
            "grassNormal", "gravelTex", "gravelNormal",
        ];
        let terrain_uniforms = [float4("opts"), float4("map"), float4("cars").array(16)];
        let terrain_source = (shaders::OBJECT_VS, shaders::TERRAIN_FS);
        let terrain_pipeline = pipeline(ctx, terrain_source, true, &terrain_images, &terrain_uniforms, solid());
        let sky_source = (shaders::SKY_VS, shaders::SKY_FS);
        let sky_pipeline = pipeline(ctx, sky_source, true, &["shadowmap", "envmap"], &[], PipelineParams::default());
        let blend = PipelineParams {
            color_write: (true, true, true, false), // l'alpha garde la profondeur du décor
            color_blend: Some(BlendState::new(
                Equation::Add,
                BlendFactor::Value(BlendValue::SourceAlpha),
                BlendFactor::OneMinusValue(BlendValue::SourceAlpha),
            )),
            ..solid()
        };
        let sprite_pipeline = pipeline(ctx, (shaders::SPRITE_VS, shaders::SPRITE_FS), false, &[], &[], blend);

        let mut post = |fs, images: &[&str]| {
            let uniforms = [float4("opts"), float4("cars").array(16)];
            pipeline(ctx, (shaders::POST_VS, fs), false, images, &uniforms, PipelineParams::default())
        };
        let ao_pipeline = post(shaders::AO_FS, &["scene"]);
        let glow_pipeline = post(shaders::GLOW_FS, &["scene"]);
        let final_pipeline = post(shaders::FINAL_FS, &["scene", "aomap", "glowNear", "glowFar"]);

        let mut ground_textures = vec![texture(ctx, SURFACE_PNG, true), texture(ctx, ALONG_PNG, true)];
        ground_textures.extend(GROUND.map(|b| texture(ctx, b, false)));
        let corner = |x: f32, y: f32| Vertex { pos: vec3(x, y, 1.0), uv: Vec2::ZERO, normal: [0; 4], color: [0; 4] };
        let triangle = [corner(-1.0, -1.0), corner(3.0, -1.0), corner(-1.0, 3.0)];
        let quads: Vec<u32> = (0..MAX_SPRITES as u32).flat_map(|q| [0, 1, 2, 0, 2, 3].map(|k| q * 4 + k)).collect();
        let room = BufferSource::empty::<Vertex>(MAX_SPRITES * 4);
        Renderer {
            object,
            object_shadow,
            terrain_pipeline,
            sky_pipeline,
            sprite_pipeline,
            ao_pipeline,
            glow_pipeline,
            final_pipeline,
            targets: None,
            graphics: PRESETS[2].1,
            last_camera: (Mat4::IDENTITY, Vec3::INFINITY),
            white: texture(ctx, &[], false),
            sky: texture(ctx, asset!("textures/sky.jpg"), false),
            garage_env: texture(ctx, asset!("textures/garage_env.jpg"), false),
            scenery_textures: SCENERY.iter().map(|b| texture(ctx, b, false)).collect(),
            ground_textures,
            scenery: load_mesh(ctx, asset!("models/scenery.mesh")),
            garage: load_mesh(ctx, asset!("models/garage.mesh")),
            terrain: terrain_mesh(ctx),
            screen: upload(ctx, &triangle, &[0, 1, 2], vec![(0, 0, 3)]),
            sprites: Mesh {
                vertices: ctx.new_buffer(BufferType::VertexBuffer, BufferUsage::Stream, room),
                indices: ctx.new_buffer(BufferType::IndexBuffer, BufferUsage::Immutable, BufferSource::slice(&quads)),
                groups: vec![],
            },
            cars: CARS.iter().map(|(m, t)| (load_mesh(ctx, m), texture(ctx, t, false))).collect(),
            rims: RIMS.iter().map(|m| load_mesh(ctx, m)).collect(),
        }
    }

    pub fn draw(&mut self, scene: &Scene, dt: f32) {
        let mut gl = unsafe { get_internal_gl() };
        gl.flush();
        let ctx: &mut dyn RenderingBackend = gl.quad_context;
        let (w, h) = window::screen_size();
        let key = (w as u32, h as u32, self.graphics);
        if self.targets.as_ref().is_none_or(|t| t.key != key) {
            if let Some(old) = self.targets.take() {
                old.delete(ctx);
            }
        }
        let targets = self.targets.get_or_insert_with(|| Targets::new(ctx, key));
        let (shadow, picture, ao, glow) = (targets.shadow, targets.scene, targets.ao, targets.glow);
        let shadow_size = 1024 << self.graphics[1];
        let projection = Mat4::perspective_rh_gl(scene.fov, w / h, 0.15, 5000.0);
        let camera = projection * Mat4::look_at_rh(scene.eye, scene.target, Vec3::Y);
        let sun = if scene.garage { vec3(0.15, 0.98, 0.12).normalize() } else { SUN };

        // Zone d'ombre devant la caméra, calée sur la grille de texels pour ne pas scintiller
        let ahead = (scene.target - scene.eye).normalize_or_zero();
        let reach = if scene.garage { 8.0 } else { SHADOW_REACH };
        let focus = if scene.garage { Vec3::ZERO } else { scene.eye + ahead * (reach * 0.7) };
        let view = Mat4::look_at_rh(sun * 150.0, Vec3::ZERO, Vec3::Z);
        let texel = reach * 2.0 / shadow_size as f32;
        let f = (view.transform_point3(focus) / texel).round() * texel;
        let (near, far) = (-f.z - 150.0, -f.z + 150.0);
        let light = Mat4::orthographic_rh_gl(f.x - reach, f.x + reach, f.y - reach, f.y + reach, near, far) * view;

        let frame = |base: Mat4, model: Mat4| Frame {
            mvp: base * model,
            model,
            light,
            eye: scene.eye.extend(0.0),
            sun: sun.extend(scene.garage as u8 as f32),
        };
        let envmap = if scene.garage { self.garage_env } else { self.sky };

        ctx.begin_pass(Some(shadow.0), PassAction::clear_color(1.0, 1.0, 1.0, 1.0));
        ctx.apply_pipeline(&self.object_shadow);
        // La carte d'ombre est la cible de cette passe : on lie du blanc à sa place.
        self.draw_objects(ctx, scene, &frame, light, true, self.white, envmap);
        ctx.end_render_pass();

        if !scene.sprites.is_empty() {
            ctx.buffer_update(self.sprites.vertices, BufferSource::slice(scene.sprites));
        }
        // Coin d'écran vers direction de vue
        let right = ahead.cross(Vec3::Y).normalize_or_zero();
        let tan = (scene.fov * 0.5).tan();
        let rays = Mat4::from_mat3(Mat3::from_cols(right * tan * w / h, right.cross(ahead) * tan, ahead));
        let mut cars = [Vec4::ZERO; 16];
        for (slot, car) in cars.chunks_exact_mut(2).zip(scene.cars) {
            let f = forward(&car.points);
            slot[0] = center(&car.points).extend(1.0);
            slot[1] = Vec2::new(f.x, f.z).normalize_or_zero().extend(0.0).extend(0.0);
        }
        ctx.begin_pass(Some(picture.0), PassAction::clear_color(0.0, 0.0, 0.0, 5000.0));
        if !scene.garage {
            // Le ciel d'abord : miniquad coupe le test de profondeur quand on n'écrit pas la profondeur.
            ctx.apply_pipeline(&self.sky_pipeline);
            draw_mesh(ctx, &self.screen, &frame(camera, rays), |_| vec![shadow.1, envmap]);
        }
        ctx.apply_pipeline(&self.object);
        self.draw_objects(ctx, scene, &frame, camera, false, shadow.1, envmap);
        if !scene.garage {
            ctx.apply_pipeline(&self.terrain_pipeline);
            let mut images = vec![shadow.1, envmap];
            images.extend(&self.ground_textures);
            let (hx, hz) = TRACK.half();
            let uniforms = TerrainUniforms {
                frame: frame(camera, Mat4::IDENTITY),
                opts: Vec4::ZERO,
                map: vec4(hx, hz, TRACK.start, 0.0),
                cars,
            };
            draw_mesh(ctx, &self.terrain, &uniforms, |_| images.clone());
        }
        if !scene.sprites.is_empty() {
            ctx.apply_pipeline(&self.sprite_pipeline);
            ctx.apply_bindings(&Bindings {
                vertex_buffers: vec![self.sprites.vertices],
                index_buffer: self.sprites.indices,
                images: vec![],
            });
            ctx.apply_uniforms(UniformsSource::table(&frame(camera, Mat4::IDENTITY)));
            // Les bouffées de fumée sont masquées par le décor, mais ne se masquent pas entre elles.
            unsafe { gl::glDepthMask(0) };
            ctx.draw(0, scene.sprites.len() as i32 / 4 * 6, 1);
            unsafe { gl::glDepthMask(1) };
        }
        ctx.end_render_pass();

        let [.., with_ao, with_glow, with_blur] = self.graphics.map(|v| v > 0);
        // Pose de 1/120 s quelle que soit la cadence ; rien après une réapparition ni au garage.
        let jumped = scene.garage || self.last_camera.1.distance(scene.eye) > 12.0;
        let blur = if with_blur && !jumped { (1.0 / 120.0 / dt.max(0.001)).min(2.0) } else { 0.0 };
        let flag = |b: bool| b as u8 as f32;
        let mut uniforms = PostUniforms {
            frame: Frame { mvp: self.last_camera.0, ..frame(camera, rays) },
            opts: Vec4::ZERO,
            cars,
        };
        self.last_camera = (camera, scene.eye);
        let mut step = |to: Target, pipeline: &Pipeline, from: TextureId, opts: Vec4| {
            uniforms.opts = opts;
            ctx.begin_pass(Some(to.0), PassAction::Nothing);
            ctx.apply_pipeline(pipeline);
            draw_mesh(ctx, &self.screen, &uniforms, |_| vec![from]);
            ctx.end_render_pass();
        };
        if with_ao {
            step(ao, &self.ao_pipeline, picture.1, Vec4::ZERO);
        }
        if with_glow {
            let (across, down) = (vec4(2.0, 1.0, 0.0, 0.0), vec4(2.0, 0.0, 1.0, 0.0));
            step(glow[0], &self.glow_pipeline, picture.1, Vec4::ZERO);
            step(glow[1], &self.glow_pipeline, glow[0].1, across);
            step(glow[0], &self.glow_pipeline, glow[1].1, down);
            step(glow[2], &self.glow_pipeline, glow[0].1, vec4(1.0, 0.0, 0.0, 0.0));
            step(glow[3], &self.glow_pipeline, glow[2].1, across);
            step(glow[2], &self.glow_pipeline, glow[3].1, down);
        }
        uniforms.opts = vec4(flag(with_ao), flag(with_glow), blur, scene.cars.len().min(8) as f32);
        ctx.begin_default_pass(PassAction::clear_color(0.0, 0.0, 0.0, 1.0));
        ctx.apply_pipeline(&self.final_pipeline);
        draw_mesh(ctx, &self.screen, &uniforms, |_| vec![picture.1, ao.1, glow[0].1, glow[2].1]);
        ctx.end_render_pass();
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_objects(
        &self,
        ctx: &mut dyn RenderingBackend,
        scene: &Scene,
        frame: &dyn Fn(Mat4, Mat4) -> Frame,
        base: Mat4,
        shadow: bool,
        shadow_map: TextureId,
        envmap: TextureId,
    ) {
        let rest = rest_nodes();
        let flag = |b: bool| b as u8 as f32;
        let mut uniforms = ObjectUniforms {
            frame: frame(base, Mat4::IDENTITY),
            opts: vec4(0.0, 0.0, flag(shadow), 0.0),
            paint: Vec4::ZERO,
            rest: rest.map(|p| p.extend(0.0)),
            delta: [Vec4::ZERO; NODES],
        };
        // Dans le garage, le plafond cacherait la lumière.
        if !(scene.garage && shadow) {
            let place = if scene.garage { &self.garage } else { &self.scenery };
            draw_mesh(ctx, place, &uniforms, |t| vec![self.scenery_textures[t as usize], shadow_map, envmap]);
        }
        for car in scene.cars {
            let model = car_frame(&car.points, &rest);
            let inverse = model.inverse();
            let paint = PAINTS[car.look.paint as usize % PAINTS.len()].1;
            uniforms.frame = frame(base, model);
            uniforms.opts = vec4(1.0, flag(car.brake), flag(shadow), 0.0);
            uniforms.paint = vec4(paint[0], paint[1], paint[2], 1.0);
            uniforms.delta = std::array::from_fn(|i| (inverse.transform_point3(car.points[i]) - rest[i]).extend(0.0));
            let (mesh, body) = &self.cars[car.look.model as usize % self.cars.len()];
            let skin = |t| if t == CAR_TEXTURE { *body } else { self.white };
            draw_mesh(ctx, mesh, &uniforms, |t| vec![skin(t), shadow_map, envmap]);

            let rim = &self.rims[car.look.wheels as usize % self.rims.len()];
            for wheel in 0..4 {
                let (fwd, up) = wheel_frame(&car.points, wheel, car.steer);
                let (sin, cos) = car.spin.sin_cos();
                let left = up.cross(fwd);
                let out = if wheel % 2 == 1 { left } else { -left };
                let y = up * cos + fwd * sin;
                let m = Mat3::from_cols(out, y, out.cross(y));
                uniforms.frame = frame(base, Mat4::from_translation(car.points[NODES + wheel]) * Mat4::from_mat3(m));
                uniforms.opts.x = 0.0;
                uniforms.paint.w = 0.0;
                draw_mesh(ctx, rim, &uniforms, |_| vec![self.white, shadow_map, envmap]);
            }
        }
    }
}

fn draw_mesh<U>(ctx: &mut dyn RenderingBackend, mesh: &Mesh, uniforms: &U, images: impl Fn(u32) -> Vec<TextureId>) {
    for &(texture, first, count) in &mesh.groups {
        ctx.apply_bindings(&Bindings {
            vertex_buffers: vec![mesh.vertices],
            index_buffer: mesh.indices,
            images: images(texture),
        });
        ctx.apply_uniforms(UniformsSource::table(uniforms));
        ctx.draw(first, count, 1);
    }
}
