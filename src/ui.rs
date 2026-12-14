//! Polices, couleurs et texte, communs au jeu et au lanceur.

// Le jeu dessine avec engine, le lanceur avec macroquad : chacun fournit les mêmes noms.
use super::*;

pub const YELLOW: Color = Color::new(1.0, 0.78, 0.12, 1.0);
pub const DIM: Color = Color::new(0.72, 0.77, 0.85, 1.0);

pub struct Ui {
    pub bold: Font,
    pub medium: Font,
}

impl Ui {
    pub fn new() -> Self {
        let load = |b: &[u8]| load_ttf_font_from_bytes(b).expect("police embarquée");
        Ui {
            bold: load(include_bytes!("../assets/fonts/Bold.ttf")),
            medium: load(include_bytes!("../assets/fonts/SemiBold.ttf")),
        }
    }

    /// Échelle de l'interface : 1 pour une fenêtre de 720 pixels de haut.
    pub fn scale() -> f32 {
        (screen_height() / 720.0).min(screen_width() / 1000.0)
    }

    /// Texte placé en unités d'interface ; `align` : 0 à gauche, 0.5 centré, 1 à droite.
    pub fn text(&self, font: &Font, s: &str, (x, y): (f32, f32), size: f32, align: f32, color: Color) {
        let k = Ui::scale();
        let px = (size * k).round().max(1.0) as u16;
        let width = measure_text(s, Some(font), px, 1.0).width;
        let params = TextParams { font: Some(font), font_size: px, color, ..Default::default() };
        draw_text_ex(s, (x * k - width * align).round(), (y * k).round(), params);
    }
}
