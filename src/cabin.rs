//! Vue intérieure : place du conducteur, et tête qui bouge avec la voiture.

use crate::physics::{NODES, POINTS};
use crate::render::car_frame;
use crate::soft::SoftState;
use glam::{vec3, Mat3, Quat, Vec3};

/// Hauteur du plancher physique au-dessus du sol (RIDE dans build_cars.py).
const RIDE: f32 = 0.352;

/// Œil du conducteur dans les voitures qui ont un habitacle : x vers la gauche, hauteur au-dessus du sol, z vers l'avant.
const DRIVERS: [(u8, Vec3); 7] = [
    (4, vec3(-0.36, 1.100, -0.32)),   // R34
    (6, vec3(-0.36, 1.100, -0.12)),   // Impreza coupé
    (7, vec3(-0.35, 1.030, -0.37)),   // RX-7 FC3S
    (8, vec3(-0.335, 1.015, -0.39)),  // RX-7 FD3S
    (10, vec3(-0.36, 1.055, -0.32)),  // 180SX
    (16, vec3(0.365, 1.200, -0.28)),  // Volvo 240
    (17, vec3(0.365, 1.200, -0.28)),  // Volvo 240 break
];

fn driver(model: u8) -> Option<Vec3> {
    DRIVERS.iter().find(|d| d.0 == model).map(|d| d.1 - Vec3::Y * RIDE)
}

/// Vrai pour les voitures où l'on peut s'asseoir.
pub fn exists(model: u8) -> bool {
    driver(model).is_some()
}

/// Tête du conducteur, tirée par les accélérations.
#[derive(Default)]
pub struct Head {
    /// Vitesse lissée : l'écart avec la vraie donne l'accélération.
    slow: Vec3,
    /// Écart de la tête, dans le repère de la voiture.
    lean: Vec3,
}

/// Secousses oubliées en 1/PACE seconde ; déplacement par m/s², en mètres, et son maximum.
const PACE: f32 = 5.0;
const GIVE: f32 = 0.0035;
const REACH: f32 = 0.045;

impl Head {
    fn feel(&mut self, velocity: Vec3, axes: Mat3, dt: f32) {
        let pull = axes.transpose() * (velocity - self.slow) * PACE;
        self.slow = velocity.lerp(self.slow, (-PACE * dt).exp());
        let wanted = (pull * -GIVE).clamp_length_max(REACH);
        self.lean = wanted.lerp(self.lean, (-8.0 * dt).exp());
    }

    /// Œil, point visé et verticale du conducteur ; `yaw` et `pitch` : regard tourné à la souris.
    pub fn view(&mut self, model: u8, p: &[Vec3; POINTS], soft: Option<&SoftState>, rest: &[Vec3; NODES], velocity: Vec3, (yaw, pitch): (f32, f32), dt: f32) -> Option<(Vec3, Vec3, Vec3)> {
        let seat = driver(model)?;
        let frame = car_frame(p, rest);
        let axes = Mat3::from_mat4(frame);
        self.feel(velocity, axes, dt);
        // La tête suit la tôle pliée, avec les mêmes poids que le shader
        let (mut sum, mut total) = (Vec3::ZERO, 0.0);
        for (now, before) in p.iter().zip(rest) {
            let near = (seat.distance_squared(*before) + 0.015).recip().powi(2);
            sum += (*now - frame.transform_point3(*before)) * near;
            total += near;
        }
        let pushed = soft.map_or(sum / total, |s| frame.transform_vector3(s.offset(model, seat)));
        let eye = frame.transform_point3(seat + self.lean) + pushed;
        let high = (-0.10 - pitch).clamp(-1.2, 1.2);
        // Regard un peu tourné vers le milieu de la voiture, comme au volant
        let ahead = Quat::from_rotation_y((yaw - seat.x * 0.20).clamp(-2.0, 2.0)) * vec3(0.0, high.sin(), high.cos());
        Some((eye, eye + axes * ahead * 10.0, axes.y_axis))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::rest_nodes;

    fn parked() -> [Vec3; POINTS] {
        let rest = rest_nodes();
        std::array::from_fn(|i| rest.get(i).copied().unwrap_or(Vec3::ZERO))
    }

    #[test]
    fn driver_sits_on_the_right_side_and_looks_ahead() {
        let rest = rest_nodes();
        for (model, seat) in DRIVERS {
            let (eye, target, up) = Head::default().view(model, &parked(), None, &rest, Vec3::ZERO, (0.0, 0.0), 0.016).unwrap();
            assert!(eye.distance(seat - Vec3::Y * RIDE) < 1e-3 && up.y > 0.999);
            assert!((target - eye).normalize().z > 0.98);
            assert_eq!(eye.x > 0.0, model >= 16); // volant à gauche pour les Volvo seulement
        }
        assert!(!exists(0) && !exists(5) && exists(4));
    }

    #[test]
    fn head_goes_back_under_power_and_returns() {
        let (rest, mut head, mut speed) = (rest_nodes(), Head::default(), 0.0);
        let mut run = |push: f32, time: f32| {
            for _ in 0..(time * 60.0) as usize {
                speed += push / 60.0;
                head.view(4, &parked(), None, &rest, Vec3::Z * speed, (0.0, 0.0), 1.0 / 60.0);
            }
            head.lean
        };
        let back = run(8.0, 1.5);
        assert!(back.z < -0.015 && back.z > -REACH - 1e-4, "{back}");
        assert!(run(0.0, 2.0).length() < 0.002);
        let front = run(-60.0, 0.6);
        assert!(front.z > 0.03 && front.length() < REACH + 1e-4, "{front}");
    }
}
