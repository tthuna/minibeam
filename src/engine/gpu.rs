//! Carte graphique : ouverture, image de la fenêtre, textures et tampons.

use std::cell::{Cell, RefCell};
use std::future::Future;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};
use wgpu::util::DeviceExt;
use winit::window::Window;

/// Lissage des bords de l'interface.
pub const SCREEN_SAMPLES: u32 = 4;

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    surface: wgpu::Surface<'static>,
    config: RefCell<wgpu::SurfaceConfiguration>,
    /// Image de la fenêtre avant lissage ; recréée quand la taille change.
    screen: RefCell<wgpu::TextureView>,
    /// Vrai quand la 3D a déjà rempli l'image en cours.
    pub painted: Cell<bool>,
    /// Anticrénelage 2x possible sur toutes les images (4x l'est toujours).
    pub flexible: bool,
    shrink: Shrink,
}

/// Réduction d'une image de moitié, pour fabriquer les mipmaps.
struct Shrink {
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
}

/// Attend une réponse de la carte graphique.
fn wait<F: Future>(f: F) -> F::Output {
    let mut f = std::pin::pin!(f);
    loop {
        if let Poll::Ready(v) = f.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
            return v;
        }
        std::thread::yield_now();
    }
}

/// Octets d'une suite de valeurs simples (nombres et structures `repr(C)` sans trou).
pub fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size_of_val(v)) }
}

pub const FULLSCREEN: &str = "
struct Corner { @builtin(position) at: vec4f, @location(0) uv: vec2f }
// Triangle qui couvre toute l'image ; uv part du coin haut gauche
@vertex fn corner(@builtin(vertex_index) i: u32) -> Corner {
    let p = vec2f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0);
    return Corner(vec4f(p, 0.0, 1.0), vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5));
}
";

impl Gpu {
    pub fn new(window: Arc<Window>) -> Result<Self, String> {
        let size = window.inner_size();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let surface = instance.create_surface(window).map_err(|e| e.to_string())?;
        let wanted = wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, compatible_surface: Some(&surface), ..Default::default() };
        let adapter = wait(instance.request_adapter(&wanted)).map_err(|e| e.to_string())?;
        let extra = wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES & adapter.features();
        let device = wgpu::DeviceDescriptor { required_features: extra, required_limits: wgpu::Limits::default().using_resolution(adapter.limits()), ..Default::default() };
        let (device, queue) = wait(adapter.request_device(&device)).map_err(|e| e.to_string())?;
        if cfg!(debug_assertions) {
            let info = adapter.get_info();
            println!("{} ({:?})", info.name, info.backend);
        }

        let can = surface.get_capabilities(&adapter);
        let mut config = surface.get_default_config(&adapter, size.width.max(1), size.height.max(1)).ok_or("affichage incompatible")?;
        // Les shaders livrent des couleurs déjà prêtes pour l'écran : pas de seconde conversion.
        config.format = can.formats.iter().copied().find(|f| f.remove_srgb_suffix() == *f).unwrap_or(config.format);
        // Image suivante dès qu'elle est prête, sans déchirure ; à défaut, au rythme de l'écran.
        config.present_mode = if can.present_modes.contains(&wgpu::PresentMode::Mailbox) { wgpu::PresentMode::Mailbox } else { wgpu::PresentMode::AutoVsync };
        if can.usages.contains(wgpu::TextureUsages::COPY_SRC) {
            config.usage |= wgpu::TextureUsages::COPY_SRC;
        }
        surface.configure(&device, &config);

        let code = format!(
            "{FULLSCREEN}
            @group(0) @binding(0) var image: texture_2d<f32>;
            @group(0) @binding(1) var smooth_: sampler;
            @fragment fn shrink(v: Corner) -> @location(0) vec4f {{ return textureSampleLevel(image, smooth_, v.uv, 0.0); }}"
        );
        let module = shader(&device, &code);
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState { module: &module, entry_point: Some("corner"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("shrink"), compilation_options: Default::default(), targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())] }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        // Au niveau 0, c'est le filtre d'agrandissement qui sert : il doit aussi faire la moyenne.
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
        let screen = RefCell::new(screen_image(&device, &config));
        Ok(Gpu { device, queue, surface, config: RefCell::new(config), screen, painted: Cell::new(false), flexible: !extra.is_empty(), shrink: Shrink { pipeline, sampler } })
    }

    pub fn size(&self) -> (u32, u32) {
        let c = self.config.borrow();
        (c.width, c.height)
    }

    /// Format des images destinées à la fenêtre.
    pub fn format(&self) -> wgpu::TextureFormat {
        self.config.borrow().format
    }

    /// Image de la fenêtre où dessiner, à SCREEN_SAMPLES échantillons.
    pub fn screen(&self) -> wgpu::TextureView {
        self.screen.borrow().clone()
    }

    pub fn resize(&self, width: u32, height: u32) {
        let mut config = self.config.borrow_mut();
        if width == 0 || height == 0 || (width, height) == (config.width, config.height) {
            return; // fenêtre réduite : on garde l'ancienne taille
        }
        (config.width, config.height) = (width, height);
        self.surface.configure(&self.device, &config);
        self.screen.replace(screen_image(&self.device, &config));
    }

    /// Image suivante de la fenêtre ; rien tant qu'elle est cachée.
    pub fn next_image(&self) -> Option<wgpu::SurfaceTexture> {
        use wgpu::CurrentSurfaceTexture::*;
        match self.surface.get_current_texture() {
            Success(image) | Suboptimal(image) => Some(image),
            Outdated | Lost => {
                self.surface.configure(&self.device, &self.config.borrow());
                None
            }
            _ => None,
        }
    }

    pub fn shader(&self, code: &str) -> wgpu::ShaderModule {
        shader(&self.device, code)
    }

    pub fn buffer<T: Copy>(&self, data: &[T], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytes(data), usage })
    }

    pub fn empty_buffer(&self, size: usize, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: size as u64, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
    }

    /// Image vide où dessiner, et qu'un shader peut relire si elle n'a qu'un échantillon.
    pub fn target(&self, (width, height): (u32, u32), format: wgpu::TextureFormat, samples: u32) -> wgpu::TextureView {
        use wgpu::TextureUsages as Use;
        let usage = Use::RENDER_ATTACHMENT | if samples == 1 { Use::TEXTURE_BINDING } else { Use::empty() };
        texture(&self.device, (width, height), format, usage, 1, samples).create_view(&Default::default())
    }

    /// Texture à partir de pixels RGBA ; `mipmaps` : versions réduites pour le lointain.
    pub fn texture(&self, size: (u32, u32), rgba: &[u8], mipmaps: bool) -> wgpu::TextureView {
        use wgpu::TextureUsages as Use;
        let levels = if mipmaps { size.0.max(size.1).ilog2() + 1 } else { 1 };
        let usage = Use::TEXTURE_BINDING | Use::COPY_DST | if mipmaps { Use::RENDER_ATTACHMENT } else { Use::empty() };
        let t = texture(&self.device, size, wgpu::TextureFormat::Rgba8Unorm, usage, levels, 1);
        let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(size.0 * 4), rows_per_image: None };
        self.queue.write_texture(t.as_image_copy(), rgba, layout, t.size());
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let level = |k: u32| t.create_view(&wgpu::TextureViewDescriptor { base_mip_level: k, mip_level_count: Some(1), ..Default::default() });
        for k in 1..levels {
            let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.shrink.pipeline.get_bind_group_layout(0),
                entries: &[entry(0, wgpu::BindingResource::TextureView(&level(k - 1))), entry(1, wgpu::BindingResource::Sampler(&self.shrink.sampler))],
            });
            let mut pass = encoder.begin_render_pass(&pass(&[color(&level(k), None, Some(wgpu::Color::BLACK))], None));
            pass.set_pipeline(&self.shrink.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit([encoder.finish()]);
        t.create_view(&Default::default())
    }

    /// Pixels RGBA d'une image de la fenêtre.
    pub fn read(&self, t: &wgpu::Texture) -> Vec<u8> {
        let (w, h) = (t.width(), t.height());
        let row = (w * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = self.empty_buffer((row * h) as usize, wgpu::BufferUsages::MAP_READ);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None };
        encoder.copy_texture_to_buffer(t.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &buffer, layout }, t.size());
        self.queue.submit([encoder.finish()]);
        buffer.map_async(wgpu::MapMode::Read, .., |r| r.expect("lecture de l'image"));
        self.device.poll(wgpu::PollType::wait_indefinitely()).expect("lecture de l'image");
        let data = buffer.get_mapped_range(..).expect("lecture de l'image");
        let blue_first = matches!(t.format(), wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb);
        let lines = data.chunks_exact(row as usize).flat_map(|l| l[..w as usize * 4].chunks_exact(4));
        lines.flat_map(|p| if blue_first { [p[2], p[1], p[0], 255] } else { [p[0], p[1], p[2], 255] }).collect()
    }
}

fn shader(device: &wgpu::Device, code: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(code.into()) })
}

fn texture(device: &wgpu::Device, (width, height): (u32, u32), format: wgpu::TextureFormat, usage: wgpu::TextureUsages, levels: u32, samples: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: width.max(1), height: height.max(1), depth_or_array_layers: 1 },
        mip_level_count: levels,
        sample_count: samples,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

fn screen_image(device: &wgpu::Device, config: &wgpu::SurfaceConfiguration) -> wgpu::TextureView {
    texture(device, (config.width, config.height), config.format, wgpu::TextureUsages::RENDER_ATTACHMENT, 1, SCREEN_SAMPLES).create_view(&Default::default())
}

pub fn entry(binding: u32, resource: wgpu::BindingResource) -> wgpu::BindGroupEntry {
    wgpu::BindGroupEntry { binding, resource }
}

/// Image où dessine une passe ; `clear` : couleur de fond, sinon ce qui s'y trouve est gardé.
pub fn color<'a>(view: &'a wgpu::TextureView, resolve: Option<&'a wgpu::TextureView>, clear: Option<wgpu::Color>) -> Option<wgpu::RenderPassColorAttachment<'a>> {
    let load = clear.map_or(wgpu::LoadOp::Load, wgpu::LoadOp::Clear);
    Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: resolve, ops: wgpu::Operations { load, store: wgpu::StoreOp::Store } })
}

pub fn pass<'a>(colors: &'a [Option<wgpu::RenderPassColorAttachment<'a>>], depth: Option<&'a wgpu::TextureView>) -> wgpu::RenderPassDescriptor<'a> {
    wgpu::RenderPassDescriptor {
        label: None,
        color_attachments: colors,
        depth_stencil_attachment: depth.map(|view| wgpu::RenderPassDepthStencilAttachment {
            view,
            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
            stencil_ops: None,
        }),
        ..Default::default()
    }
}

/// Image décodée, en RGBA.
pub struct Image {
    pub bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

impl Image {
    /// Lit un PNG ou un JPEG embarqué.
    pub fn decode(file: &[u8]) -> Self {
        let image = image::load_from_memory(file).expect("image embarquée").into_rgba8();
        let (width, height) = image.dimensions();
        Image { bytes: image.into_raw(), width, height }
    }
}
