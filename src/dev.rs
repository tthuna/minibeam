//! Captures automatiques pour vérifier le rendu (versions de débogage seulement).
//! MINIBEAM_SHOT=fichier.png  MINIBEAM_FRAMES=120  MINIBEAM_KEYS=1  MINIBEAM_PAGE=garage

use macroquad::prelude::*;
use std::env::var;
use std::sync::atomic::{AtomicU32, Ordering};

fn number(name: &str) -> Option<u32> {
    var(name).ok()?.parse().ok()
}

pub fn page() -> String {
    var("MINIBEAM_PAGE").unwrap_or_default()
}

pub fn keys() -> u8 {
    number("MINIBEAM_KEYS").unwrap_or(0) as u8
}

/// Angle de caméra autour de la voiture, en degrés (MINIBEAM_VIEW).
pub fn view() -> f32 {
    (number("MINIBEAM_VIEW").unwrap_or(0) as f32).to_radians()
}

pub fn shot() {
    static FRAME: AtomicU32 = AtomicU32::new(0);
    let Ok(path) = var("MINIBEAM_SHOT") else { return };
    if FRAME.fetch_add(1, Ordering::Relaxed) == number("MINIBEAM_FRAMES").unwrap_or(120) {
        unsafe { get_internal_gl().flush() };
        get_screen_data().export_png(&path);
        println!("{path} : {} images/s", get_fps());
        std::process::exit(0);
    }
}
