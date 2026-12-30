//! Captures automatiques pour vérifier le rendu (versions de débogage seulement).
//! MINIBEAM_SHOT=fichier.png  MINIBEAM_FRAMES=120  MINIBEAM_KEYS=1  MINIBEAM_PAGE=garage

// Moteur du programme qui inclut ce fichier : engine pour le jeu, macroquad pour le lanceur.
use super::*;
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

/// Phares allumés d'office (MINIBEAM_LIGHTS=1).
pub fn lights() -> bool {
    number("MINIBEAM_LIGHTS") == Some(1)
}

/// Phares arrêtés à ce pourcentage de leur course (MINIBEAM_RAISE).
pub fn raise() -> Option<f32> {
    Some(number("MINIBEAM_RAISE")? as f32 / 100.0)
}

/// Angle de la voiture au garage, en degrés (MINIBEAM_VIEW).
pub fn turntable() -> Option<f32> {
    number("MINIBEAM_VIEW").map(|_| view())
}

/// Départ au mètre MINIBEAM_SPOT du col, pour photographier un virage.
pub fn spot(line: &[Vec3]) -> Option<(Vec3, f32)> {
    let i = number("MINIBEAM_SPOT")? as usize;
    let (p, q) = (*line.get(i)?, *line.get(i + 2)?);
    Some((p, (q.x - p.x).atan2(q.z - p.z)))
}

/// Choc d'essai après quatre secondes : MINIBEAM_RAM="km/h, degrés, mètres vers la gauche, roue à arracher".
pub fn ram(player: usize) -> Option<(f32, f32, f32, Option<f32>)> {
    static TICKS: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];
    if TICKS[player].fetch_add(1, Ordering::Relaxed) != 240 {
        return None;
    }
    let text = var("MINIBEAM_RAM").ok()?;
    let mut n = text.split(',').filter_map(|v| v.trim().parse::<f32>().ok());
    Some((n.next()? / 3.6, n.next()?.to_radians(), n.next().unwrap_or(0.0), n.next()))
}

/// Photo à l'image MINIBEAM_FRAMES, puis MINIBEAM_SHOTS autres, toutes les MINIBEAM_EVERY images, si ce réglage est donné ; vrai quand elle est prise.
pub fn shot() -> bool {
    static FRAME: AtomicU32 = AtomicU32::new(0);
    let Ok(path) = var("MINIBEAM_SHOT") else { return false };
    let (now, first) = (FRAME.fetch_add(1, Ordering::Relaxed), number("MINIBEAM_FRAMES").unwrap_or(120));
    match number("MINIBEAM_EVERY") {
        Some(every) if now > first + every * number("MINIBEAM_SHOTS").unwrap_or(8) => std::process::exit(0),
        Some(every) if now >= first && (now - first) % every == 0 => {
            capture(&path.replace(".png", &format!("_{}.png", (now - first) / every)));
            true
        }
        None if now == first => {
            capture(&path);
            true
        }
        _ => false,
    }
}
