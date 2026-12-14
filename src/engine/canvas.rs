//! Interface : formes, textes et images, en pixels, par-dessus la 3D.

use super::gpu::{bytes, color, entry, pass, Gpu, FULLSCREEN, SCREEN_SAMPLES};
use super::with;
use glam::{vec2, Vec2};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Color {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl Color {
    pub const fn new(r: f32, g: f32, b: f32, a: f32) -> Self {
        Color { r, g, b, a }
    }
}

pub const WHITE: Color = Color::new(1.0, 1.0, 1.0, 1.0);
pub const BLACK: Color = Color::new(0.0, 0.0, 0.0, 1.0);

/// Rectangle, pour savoir si la souris est dessus.
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Rect { x, y, w, h }
    }

    pub fn contains(&self, p: Vec2) -> bool {
        (self.x..self.x + self.w).contains(&p.x) && (self.y..self.y + self.h).contains(&p.y)
    }
}

pub struct Font {
    font: fontdue::Font,
    /// Distingue les lettres de chaque police dans la planche commune.
    id: usize,
}

pub fn load_ttf_font_from_bytes(file: &[u8]) -> Result<Font, &'static str> {
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    Ok(Font { font: fontdue::Font::from_bytes(file, Default::default())?, id: COUNT.fetch_add(1, Ordering::Relaxed) })
}

#[derive(Clone, Copy)]
pub struct TextParams<'a> {
    pub font: Option<&'a Font>,
    pub font_size: u16,
    pub color: Color,
}

impl Default for TextParams<'_> {
    fn default() -> Self {
        TextParams { font: None, font_size: 20, color: WHITE }
    }
}

pub struct TextDimensions {
    pub width: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Vertex {
    pos: Vec2,
    uv: Vec2,
    color: [u8; 4],
}

/// Lettre rangée dans la planche : coin, taille, décalage et avance, en pixels.
#[derive(Clone, Copy)]
struct Glyph {
    at: Vec2,
    size: Vec2,
    offset: Vec2,
    advance: f32,
}

/// Côté de la planche des lettres.
const SHEET: u32 = 2048;

/// Lettres déjà dessinées ; le premier pixel, blanc, sert aux formes unies.
struct Sheet {
    texture: wgpu::Texture,
    glyphs: HashMap<(usize, char, u16), Glyph>,
    /// Prochaine place libre et hauteur de la rangée en cours.
    next: (u32, u32),
    row: u32,
    full: bool,
}

pub struct Canvas {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    /// Image à utiliser à partir de ce rang dans `indices` ; None : la planche des lettres.
    batches: Vec<(usize, Option<wgpu::BindGroup>)>,
    background: Color,
    sheet: Sheet,
    pipelines: [wgpu::RenderPipeline; 2],
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    letters: wgpu::BindGroup,
    buffers: Option<(wgpu::Buffer, wgpu::Buffer)>,
}

impl Sheet {
    fn new(gpu: &Gpu) -> Self {
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: SHEET, height: SHEET, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let sheet = Sheet { texture, glyphs: HashMap::new(), next: (4, 0), row: 4, full: false };
        sheet.write(gpu, (0, 0), (2, 2), &[255; 4]);
        sheet
    }

    fn write(&self, gpu: &Gpu, (x, y): (u32, u32), (width, height): (u32, u32), coverage: &[u8]) {
        let place = wgpu::TexelCopyTextureInfo { origin: wgpu::Origin3d { x, y, z: 0 }, ..self.texture.as_image_copy() };
        let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width), rows_per_image: None };
        gpu.queue.write_texture(place, coverage, layout, wgpu::Extent3d { width, height, depth_or_array_layers: 1 });
    }

    /// Dessine la lettre à sa première utilisation.
    fn glyph(&mut self, gpu: &Gpu, font: &Font, letter: char, size: u16) -> Glyph {
        if let Some(g) = self.glyphs.get(&(font.id, letter, size)) {
            return *g;
        }
        let (m, coverage) = font.font.rasterize(letter, size as f32);
        let (w, h) = (m.width as u32, m.height as u32);
        if self.next.0 + w + 1 > SHEET {
            self.next = (0, self.next.1 + self.row);
            self.row = 0;
        }
        let fits = self.next.1 + h < SHEET;
        self.full |= !fits;
        let at = if fits { self.next } else { (0, 0) };
        if fits && w > 0 && h > 0 {
            self.write(gpu, at, (w, h), &coverage);
            (self.next.0, self.row) = (at.0 + w + 1, self.row.max(h + 1));
        }
        let shown = if fits { vec2(w as f32, h as f32) } else { Vec2::ZERO };
        let offset = vec2(m.xmin as f32, -(m.height as f32) - m.ymin as f32);
        let g = Glyph { at: vec2(at.0 as f32, at.1 as f32), size: shown, offset, advance: m.advance_width };
        self.glyphs.insert((font.id, letter, size), g);
        g
    }
}

impl Canvas {
    pub fn new(gpu: &Gpu) -> Self {
        let module = gpu.shader(&format!(
            "{FULLSCREEN}
            struct Ink {{ @builtin(position) at: vec4f, @location(0) uv: vec2f, @location(1) color: vec4f }}
            @group(0) @binding(0) var image: texture_2d<f32>;
            @group(0) @binding(1) var smooth_: sampler;
            @vertex fn place(@location(0) at: vec2f, @location(1) uv: vec2f, @location(2) color: vec4f) -> Ink {{
                return Ink(vec4f(at, 0.0, 1.0), uv, color);
            }}
            @fragment fn letters(v: Ink) -> @location(0) vec4f {{ return vec4f(v.color.rgb, v.color.a * textureSample(image, smooth_, v.uv).r); }}
            @fragment fn picture(v: Ink) -> @location(0) vec4f {{ return vec4f(v.color.rgb * textureSample(image, smooth_, v.uv).rgb, v.color.a); }}"
        ));
        use wgpu::{BindingType, SamplerBindingType, ShaderStages, TextureSampleType, TextureViewDimension, VertexFormat};
        let slot = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: ShaderStages::FRAGMENT, ty, count: None };
        let layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                slot(0, BindingType::Texture { sample_type: TextureSampleType::Float { filterable: true }, view_dimension: TextureViewDimension::D2, multisampled: false }),
                slot(1, BindingType::Sampler(SamplerBindingType::Filtering)),
            ],
        });
        let shared = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let attributes = wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2, 2 => Unorm8x4];
        debug_assert_eq!(attributes[2].format, VertexFormat::Unorm8x4);
        let pipelines = ["letters", "picture"].map(|fragment| {
            gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None,
                layout: Some(&shared),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("place"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout { array_stride: size_of::<Vertex>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &attributes })],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fragment),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: gpu.format(), blend: Some(wgpu::BlendState::ALPHA_BLENDING), write_mask: wgpu::ColorWrites::ALL })],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState { count: SCREEN_SAMPLES, ..Default::default() },
                multiview_mask: None,
                cache: None,
            })
        });
        let sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor { min_filter: wgpu::FilterMode::Linear, mag_filter: wgpu::FilterMode::Linear, ..Default::default() });
        let sheet = Sheet::new(gpu);
        let letters = image_group(gpu, &layout, &sampler, &sheet.texture.create_view(&Default::default()));
        Canvas { vertices: vec![], indices: vec![], batches: vec![], background: BLACK, sheet, pipelines, layout, sampler, letters, buffers: None }
    }

    /// Polygone convexe ; chaque sommet en pixels, avec sa place dans l'image.
    fn polygon(&mut self, points: impl IntoIterator<Item = (Vec2, Vec2)>, color: Color) {
        let first = self.vertices.len() as u32;
        let color = [color.r, color.g, color.b, color.a].map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8);
        self.vertices.extend(points.into_iter().map(|(pos, uv)| Vertex { pos, uv, color }));
        let count = self.vertices.len() as u32 - first;
        self.indices.extend((2..count).flat_map(|k| [first, first + k - 1, first + k]));
    }

    /// Forme unie.
    fn solid(&mut self, points: impl IntoIterator<Item = Vec2>, color: Color) {
        self.polygon(points.into_iter().map(|p| (p, Vec2::splat(1.0 / SHEET as f32))), color);
    }

    /// Envoie l'interface à la carte graphique et affiche l'image ; faux si la fenêtre est cachée.
    pub fn present(&mut self, gpu: &Gpu, capture: Option<&Path>) -> bool {
        let (w, h) = gpu.size();
        let half = vec2(w as f32, h as f32) * 0.5;
        for v in &mut self.vertices {
            let p = v.pos / half;
            v.pos = vec2(p.x - 1.0, 1.0 - p.y);
        }
        let painted = gpu.painted.replace(false);
        let image = gpu.next_image();
        if let Some(image) = &image {
            self.upload(gpu);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let (screen, window) = (gpu.screen(), image.texture.create_view(&Default::default()));
            let b = self.background;
            let clear = (!painted).then_some(wgpu::Color { r: b.r as f64, g: b.g as f64, b: b.b as f64, a: 1.0 });
            let mut p = encoder.begin_render_pass(&pass(&[color(&screen, Some(&window), clear)], None));
            if let Some((vertices, indices)) = self.buffers.as_ref().filter(|_| !self.indices.is_empty()) {
                p.set_vertex_buffer(0, vertices.slice(..));
                p.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
                let ends = self.batches.iter().skip(1).map(|b| b.0).chain([self.indices.len()]);
                for ((from, picture), to) in self.batches.iter().zip(ends) {
                    p.set_pipeline(&self.pipelines[picture.is_some() as usize]);
                    p.set_bind_group(0, picture.as_ref().unwrap_or(&self.letters), &[]);
                    p.draw_indexed(*from as u32..to as u32, 0, 0..1);
                }
            }
            drop(p);
            gpu.queue.submit([encoder.finish()]);
            if let Some(path) = capture {
                let t = &image.texture;
                image::save_buffer(path, &gpu.read(t), t.width(), t.height(), image::ColorType::Rgba8).expect("capture");
            }
        }
        self.vertices.clear();
        self.indices.clear();
        self.batches.clear();
        if self.sheet.full {
            // Trop de tailles différentes, après de nombreux redimensionnements : on repart d'une planche vide.
            self.sheet = Sheet::new(gpu);
            self.letters = image_group(gpu, &self.layout, &self.sampler, &self.sheet.texture.create_view(&Default::default()));
        }
        let shown = image.is_some();
        if let Some(image) = image {
            gpu.queue.present(image);
        }
        shown
    }

    fn upload(&mut self, gpu: &Gpu) {
        let (v, i) = (bytes(&self.vertices), bytes(&self.indices));
        if self.buffers.as_ref().is_none_or(|(a, b)| a.size() < v.len() as u64 || b.size() < i.len() as u64) {
            let room = |n: usize| n.next_power_of_two().max(1 << 16);
            self.buffers = Some((gpu.empty_buffer(room(v.len()), wgpu::BufferUsages::VERTEX), gpu.empty_buffer(room(i.len()), wgpu::BufferUsages::INDEX)));
        }
        if let Some((a, b)) = &self.buffers {
            gpu.queue.write_buffer(a, 0, v);
            gpu.queue.write_buffer(b, 0, i);
        }
    }

    fn batch(&mut self, picture: Option<wgpu::BindGroup>) {
        let same = self.batches.last().is_some_and(|(_, now)| now.is_none() && picture.is_none());
        if !same {
            self.batches.push((self.indices.len(), picture));
        }
    }
}

fn image_group(gpu: &Gpu, layout: &wgpu::BindGroupLayout, sampler: &wgpu::Sampler, view: &wgpu::TextureView) -> wgpu::BindGroup {
    let entries = [entry(0, wgpu::BindingResource::TextureView(view)), entry(1, wgpu::BindingResource::Sampler(sampler))];
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &entries })
}

/// Dessine une forme unie.
fn shape(points: impl IntoIterator<Item = Vec2>, color: Color) {
    with(|e| {
        e.canvas.batch(None);
        e.canvas.solid(points, color);
    });
}

/// Couleur de fond, quand aucune scène 3D ne remplit l'image.
pub fn clear_background(color: Color) {
    with(|e| e.canvas.background = color);
}

pub fn draw_rectangle(x: f32, y: f32, w: f32, h: f32, color: Color) {
    shape([vec2(x, y), vec2(x + w, y), vec2(x + w, y + h), vec2(x, y + h)], color);
}

pub fn draw_line(x1: f32, y1: f32, x2: f32, y2: f32, thickness: f32, color: Color) {
    let (a, b) = (vec2(x1, y1), vec2(x2, y2));
    let side = (b - a).perp().normalize_or_zero() * thickness * 0.5;
    shape([a + side, b + side, b - side, a - side], color);
}

pub fn draw_triangle(a: Vec2, b: Vec2, c: Vec2, color: Color) {
    shape([a, b, c], color);
}

pub fn draw_circle(x: f32, y: f32, r: f32, color: Color) {
    let sides = (r as usize * 2).clamp(20, 96);
    shape((0..sides).map(|k| vec2(x, y) + Vec2::from_angle(k as f32 / sides as f32 * std::f32::consts::TAU) * r), color);
}

/// Cercle vide, de rayon intérieur `r`.
pub fn draw_ring(x: f32, y: f32, r: f32, thickness: f32, color: Color) {
    const SIDES: usize = 96;
    let dir = |k: usize| Vec2::from_angle(k as f32 / SIDES as f32 * std::f32::consts::TAU);
    let c = vec2(x, y);
    for k in 0..SIDES {
        let (a, b) = (dir(k), dir(k + 1));
        shape([c + a * r, c + a * (r + thickness), c + b * (r + thickness), c + b * r], color);
    }
}

pub fn measure_text(text: &str, font: Option<&Font>, size: u16, _scale: f32) -> TextDimensions {
    let width = with(|e| font.map_or(0.0, |f| text.chars().map(|c| e.canvas.sheet.glyph(&e.gpu, f, c, size).advance).sum()));
    TextDimensions { width }
}

/// Écrit un texte ; (x, y) : début de la ligne de base.
pub fn draw_text_ex(text: &str, x: f32, y: f32, params: TextParams) {
    let Some(font) = params.font else { return };
    with(|e| {
        e.canvas.batch(None);
        let mut pen = vec2(x, y);
        for c in text.chars() {
            let g = e.canvas.sheet.glyph(&e.gpu, font, c, params.font_size);
            if g.size.x > 0.0 {
                let (p, k) = (pen + g.offset, 1.0 / SHEET as f32);
                let corners = [vec2(0.0, 0.0), vec2(g.size.x, 0.0), g.size, vec2(0.0, g.size.y)];
                e.canvas.polygon(corners.map(|c| (p + c, (g.at + c) * k)), params.color);
            }
            pen.x += g.advance;
        }
    });
}

/// Image retournée comme dans un miroir.
pub fn draw_mirrored(view: &wgpu::TextureView, x: f32, y: f32, w: f32, h: f32) {
    with(|e| {
        let group = image_group(&e.gpu, &e.canvas.layout, &e.canvas.sampler, view);
        e.canvas.batch(Some(group));
        let corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
        e.canvas.polygon(corners.map(|(u, v)| (vec2(x + w * u, y + h * v), vec2(1.0 - u, v))), WHITE);
    });
}
