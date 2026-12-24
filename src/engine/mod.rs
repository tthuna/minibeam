//! Fenêtre, clavier, souris et dessin en deux dimensions, sur winit et wgpu.
//! Le jeu est une seule fonction asynchrone : chaque `next_frame().await` affiche une image.

mod canvas;
mod gpu;
mod keys;
mod windows;

pub use canvas::*;
pub use gpu::*;
pub use keys::{KeyCode, MouseButton};
pub use windows::clipboard;

use glam::{vec2, Vec2};
use std::cell::RefCell;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::PhysicalKey;
use winit::window::{Fullscreen, Window, WindowId};

/// Taille de la fenêtre au lancement et au sortir du plein écran.
const SIZE: (u32, u32) = (1280, 720);

/// Commandes reçues ; les listes « pressed » ne valent que pour l'image en cours.
#[derive(Default)]
struct Input {
    down: Vec<KeyCode>,
    pressed: Vec<KeyCode>,
    chars: Vec<char>,
    buttons: Vec<MouseButton>,
    clicked: Vec<MouseButton>,
    mouse: Vec2,
    wheel: f32,
}

struct Engine {
    window: Arc<Window>,
    gpu: Rc<Gpu>,
    canvas: Canvas,
    input: Input,
    started: Instant,
    last: Instant,
    delta: f32,
    /// Images affichées depuis le début de la mesure, et cadence précédente.
    count: (u32, Instant, i32),
    capture: Option<PathBuf>,
    /// Durée minimale d'une image et heure de la prochaine.
    pace: Duration,
    due: Instant,
    full_rate: bool,
}

thread_local! {
    static ENGINE: RefCell<Option<Engine>> = const { RefCell::new(None) };
}

fn with<T>(f: impl FnOnce(&mut Engine) -> T) -> T {
    ENGINE.with_borrow_mut(|e| f(e.as_mut().expect("fenêtre ouverte")))
}

struct App {
    title: &'static str,
    /// Création du jeu, puis le jeu lui-même.
    start: Option<Box<dyn FnOnce() -> Pin<Box<dyn Future<Output = ()>>>>>,
    main: Option<Pin<Box<dyn Future<Output = ()>>>>,
}

/// Ouvre la fenêtre et fait tourner `main` jusqu'à sa fin.
pub fn run<F: Future<Output = ()> + 'static>(title: &'static str, main: impl FnOnce() -> F + 'static) {
    let events = EventLoop::new().expect("boucle d'événements");
    events.set_control_flow(ControlFlow::Poll);
    let mut app = App { title, start: Some(Box::new(|| Box::pin(main()))), main: None };
    events.run_app(&mut app).expect("boucle d'événements");
    // La carte graphique doit être libérée avant la fin du programme.
    app.main = None;
    ENGINE.with_borrow_mut(Option::take);
}

impl ApplicationHandler for App {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        let Some(start) = self.start.take() else { return };
        let attributes = Window::default_attributes().with_title(self.title);
        // Les captures automatiques ont toujours la même taille, quel que soit le réglage de Windows.
        let fixed = cfg!(debug_assertions) && std::env::var_os("MINIBEAM_SHOT").is_some();
        // MINIBEAM_SIZE=1920x1080 pour mesurer à une autre taille.
        let asked = std::env::var("MINIBEAM_SIZE").ok().and_then(|s| s.split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?))));
        let (w, h) = asked.unwrap_or(SIZE);
        let attributes = if fixed { attributes.with_inner_size(PhysicalSize::new(w, h)) } else { attributes.with_inner_size(LogicalSize::new(SIZE.0, SIZE.1)) };
        // MINIBEAM_AT=-1900,20 pour ouvrir les essais sur un autre écran, sans prendre le clavier.
        let place = std::env::var("MINIBEAM_AT").ok().filter(|_| cfg!(debug_assertions)).and_then(|s| s.split_once(',').and_then(|(x, y)| Some((x.parse::<i32>().ok()?, y.parse::<i32>().ok()?))));
        let attributes = match place {
            Some((x, y)) => attributes.with_position(PhysicalPosition::new(x, y)).with_active(false),
            None => attributes,
        };
        let window = Arc::new(events.create_window(attributes).expect("fenêtre"));
        let gpu = match Gpu::new(window.clone()) {
            Ok(gpu) => Rc::new(gpu),
            Err(e) => {
                windows::alert(self.title, &format!("Carte graphique inutilisable.\nMiniBeam demande DirectX 12 ou Vulkan : mets à jour le pilote graphique.\n\n{e}"));
                return events.exit();
            }
        };
        let now = Instant::now();
        let canvas = Canvas::new(&gpu);
        ENGINE.set(Some(Engine { window, gpu, canvas, input: Input::default(), started: now, last: now, delta: 1.0 / 60.0, count: (0, now, 60), capture: None, pace: Duration::ZERO, due: now, full_rate: false }));
        self.main = Some(start());
    }

    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => events.exit(),
            WindowEvent::Resized(size) => with(|e| e.gpu.resize(size.width, size.height)),
            WindowEvent::Focused(false) => with(|e| {
                // Une touche relâchée dans une autre fenêtre ne serait jamais annoncée.
                e.input.down.clear();
                e.input.buttons.clear();
            }),
            WindowEvent::KeyboardInput { event, .. } => with(|e| {
                let input = &mut e.input;
                if event.state == ElementState::Pressed {
                    input.chars.extend(event.text.iter().flat_map(|t| t.chars()));
                }
                let PhysicalKey::Code(code) = event.physical_key else { return };
                let Some(key) = keys::translate(code) else { return };
                if event.state == ElementState::Released {
                    input.down.retain(|k| *k != key);
                } else if !event.repeat && !input.down.contains(&key) {
                    input.down.push(key);
                    input.pressed.push(key);
                }
            }),
            WindowEvent::MouseInput { state, button, .. } => with(|e| {
                let Some(button) = keys::button(button) else { return };
                e.input.buttons.retain(|b| *b != button);
                if state == ElementState::Pressed {
                    e.input.buttons.push(button);
                    e.input.clicked.push(button);
                }
            }),
            WindowEvent::CursorMoved { position, .. } => with(|e| e.input.mouse = vec2(position.x as f32, position.y as f32)),
            WindowEvent::MouseWheel { delta, .. } => with(|e| {
                e.input.wheel += match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                }
            }),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, events: &ActiveEventLoop) {
        let Some(main) = &mut self.main else { return };
        with(|e| {
            let now = Instant::now();
            e.delta = (now - e.last).as_secs_f32();
            e.last = now;
            e.count.0 += 1;
            let span = (now - e.count.1).as_secs_f32();
            if span > 0.5 {
                e.count = (0, now, (e.count.0 as f32 / span).round() as i32);
                // Relu de temps en temps : la fenêtre peut changer d'écran.
                let hertz = e.window.current_monitor().and_then(|m| m.refresh_rate_millihertz()).unwrap_or(60_000) as f32 / 1000.0;
                // Les captures automatiques mesurent la cadence libre, sauf avec MINIBEAM_PACE.
                let free = cfg!(debug_assertions) && std::env::var_os("MINIBEAM_SHOT").is_some() && std::env::var_os("MINIBEAM_PACE").is_none();
                e.pace = if free { Duration::ZERO } else { Duration::from_secs_f32(interval(hertz, e.full_rate) as f32 / hertz) };
            }
        });
        if main.as_mut().poll(&mut Context::from_waker(Waker::noop())).is_ready() {
            return events.exit();
        }
        let shown = with(|e| {
            let captured = e.capture.take();
            let shown = e.canvas.present(&e.gpu, captured.as_deref());
            if let Some(path) = captured {
                println!("{} : {} images/s", path.display(), e.count.2);
                if std::env::var_os("MINIBEAM_EVERY").is_none() {
                    std::process::exit(0);
                }
            }
            let input = &mut e.input;
            input.pressed.clear();
            input.chars.clear();
            input.clicked.clear();
            input.wheel = 0.0;
            shown
        });
        if !shown {
            // Fenêtre réduite : la partie continue, sans faire tourner la carte graphique.
            std::thread::sleep(Duration::from_millis(10));
        }
        let rest = with(|e| {
            let now = Instant::now();
            // En retard, on repart de maintenant au lieu de rattraper d'un coup.
            e.due = (e.due + e.pace).max(now);
            e.due - now
        });
        std::thread::sleep(rest);
    }
}

/// Rafraîchissements de l'écran par image : tous, ou assez peu pour rester à 60 images/s ou juste au-dessus.
/// Le +1 rattrape les fréquences arrondies, comme 119,88 Hz.
fn interval(hertz: f32, full_rate: bool) -> u32 {
    if full_rate { 1 } else { ((hertz + 1.0) / 60.0).max(1.0) as u32 }
}

/// Affiche ce qui a été dessiné et attend l'image suivante.
pub fn next_frame() -> impl Future<Output = ()> {
    let mut waited = false;
    std::future::poll_fn(move |_| {
        if std::mem::replace(&mut waited, true) { Poll::Ready(()) } else { Poll::Pending }
    })
}

/// Enregistre l'image en cours puis quitte le jeu (captures automatiques).
#[cfg(debug_assertions)]
pub fn capture(path: &str) {
    with(|e| e.capture = Some(path.into()));
}

pub fn gpu() -> Rc<Gpu> {
    with(|e| e.gpu.clone())
}

pub fn screen_width() -> f32 {
    with(|e| e.gpu.size().0 as f32)
}

pub fn screen_height() -> f32 {
    with(|e| e.gpu.size().1 as f32)
}

/// Secondes écoulées depuis le lancement.
pub fn get_time() -> f64 {
    with(|e| e.started.elapsed().as_secs_f64())
}

/// Durée de l'image précédente, en secondes.
pub fn get_frame_time() -> f32 {
    with(|e| e.delta)
}

pub fn get_fps() -> i32 {
    with(|e| e.count.2)
}

/// Autant d'images que l'écran, au lieu de 60 à 119 par seconde.
pub fn set_full_rate(full: bool) {
    with(|e| e.full_rate = full);
}

pub fn full_rate() -> bool {
    with(|e| e.full_rate)
}

pub fn set_fullscreen(full: bool) {
    // Windows peut annoncer la nouvelle taille aussitôt : le moteur doit être libre à ce moment-là.
    let window = with(|e| e.window.clone());
    window.set_fullscreen(full.then_some(Fullscreen::Borderless(None)));
    if !full {
        let _ = window.request_inner_size(LogicalSize::new(SIZE.0, SIZE.1));
        window.set_outer_position(PhysicalPosition::new(80, 60));
    }
}

pub fn is_key_down(key: KeyCode) -> bool {
    with(|e| e.input.down.contains(&key))
}

pub fn is_key_pressed(key: KeyCode) -> bool {
    with(|e| e.input.pressed.contains(&key))
}

pub fn get_last_key_pressed() -> Option<KeyCode> {
    with(|e| e.input.pressed.last().copied())
}

/// Caractères tapés pendant cette image, dans l'ordre.
pub fn get_char_pressed() -> Option<char> {
    with(|e| (!e.input.chars.is_empty()).then(|| e.input.chars.remove(0)))
}

pub fn is_mouse_button_down(button: MouseButton) -> bool {
    with(|e| e.input.buttons.contains(&button))
}

pub fn is_mouse_button_pressed(button: MouseButton) -> bool {
    with(|e| e.input.clicked.contains(&button))
}

pub fn mouse_position() -> (f32, f32) {
    with(|e| e.input.mouse.into())
}

/// Mouvement de la molette pendant cette image, en crans.
pub fn mouse_wheel() -> f32 {
    with(|e| e.input.wheel)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_never_fall_below_sixty_and_divide_the_refresh_rate() {
        let every = [50.0, 59.94, 60.0, 75.0, 119.88, 120.0, 143.9, 165.0, 240.0].map(|h| interval(h, false));
        assert_eq!(every, [1, 1, 1, 1, 2, 2, 2, 2, 4]);
        assert_eq!(interval(240.0, true), 1);
    }
}
