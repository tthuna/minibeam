//! Conduite automatique pour les essais (versions de débogage seulement) : MINIBEAM_PILOT=1.

use crate::physics::*;
use crate::track;
use glam::Vec3;

/// Touches qui suivent la ligne de la piste ; None quand le pilote est coupé.
pub fn keys(p: &[Vec3; POINTS], speed: f32, steer: f32) -> Option<u8> {
    std::env::var_os("MINIBEAM_PILOT")?;
    let track = track::current();
    let line = if track.line.is_empty() { &track.outline } else { &track.line };
    if line.is_empty() {
        return None;
    }
    let (middle, f) = (center(p), forward(p));
    let near = (0..line.len()).min_by(|a, b| line[*a].distance_squared(middle).total_cmp(&line[*b].distance_squared(middle)))?;
    let at = |i: usize| line[i % line.len()];
    let turn = |k: usize| (at(k + 36) - at(k + 18)).normalize_or_zero().angle_between((at(k + 18) - at(k)).normalize_or_zero()) / 18.0;
    // Virage le plus serré sur la distance de freinage
    let limit = (0..(40.0 + speed * speed / 12.0) as usize).step_by(4).map(|k| (5.0 / turn(near + k).max(1e-3) + (k as f32 - 12.0).max(0.0) * 6.0).sqrt()).fold(60.0, f32::min);
    let to = at(near + 6 + (speed.abs() * 0.45) as usize) - middle.with_y(0.0);
    let wanted = ((f.z * to.x - f.x * to.z) / to.length_squared().max(1.0) * 5.8).clamp(-0.6, 0.6);
    let pedal = if speed < limit { THROTTLE } else if speed > limit + 1.5 { BRAKE } else { 0 };
    Some(pedal | if wanted > steer + 0.01 { LEFT } else if wanted < steer - 0.01 { RIGHT } else { 0 })
}

/// Joueurs d'essai qui foncent droit devant : MINIBEAM_BOTS="modèle modèle ...".
pub fn bots(host: std::net::SocketAddr, physics: u8) {
    let models = std::env::var("MINIBEAM_BOTS").unwrap_or_default();
    for (k, model) in models.split_whitespace().filter_map(|m| m.parse().ok()).enumerate() {
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(400 * (k as u64 + 1)));
            let Ok(mut play) = crate::session::Session::new(host, Look { model, paint: k as u8 + 3, wheels: 5 }) else { return };
            let setup = crate::session::Setup { physics, assist: 10, grip: 10, ..Default::default() };
            let mut last = std::time::Instant::now();
            loop {
                std::thread::sleep(std::time::Duration::from_millis(8));
                let dt = last.elapsed().as_secs_f32();
                last = std::time::Instant::now();
                play.receive();
                play.advance(dt, crate::dev::keys(), &setup);
            }
        });
    }
}
