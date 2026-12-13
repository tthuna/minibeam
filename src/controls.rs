//! Touches configurables et choix de la boîte de vitesses.

use crate::physics::{BRAKE, HANDBRAKE, LEFT, RESET, RIGHT, THROTTLE};
use macroquad::prelude::{is_key_down, is_key_pressed, KeyCode};

/// Nom de chaque action et touche par défaut.
/// miniquad lit la position physique : W/A/Q sont les touches Z/Q/A d'un clavier AZERTY.
pub const ACTIONS: [(&str, KeyCode); 9] = [
    ("Accélérer", KeyCode::W),
    ("Freiner / reculer", KeyCode::S),
    ("Gauche", KeyCode::A),
    ("Droite", KeyCode::D),
    ("Frein à main", KeyCode::Space),
    ("Réparer", KeyCode::R),
    ("Rapport supérieur", KeyCode::E),
    ("Rapport inférieur", KeyCode::Q),
    ("Changer de vue", KeyCode::C),
];
/// Bits envoyés à l'hôte pour les premières actions ; les rapports sont gérés à part.
const BITS: [u8; 6] = [THROTTLE, BRAKE, LEFT, RIGHT, HANDBRAKE, RESET];
const UP: usize = 6;
const DOWN: usize = 7;
const VIEW: usize = 8;

/// Les flèches conduisent aussi, tant qu'elles ne servent pas à autre chose.
const ARROWS: [(KeyCode, u8); 4] =
    [(KeyCode::Up, THROTTLE), (KeyCode::Down, BRAKE), (KeyCode::Left, LEFT), (KeyCode::Right, RIGHT)];

/// Touches utilisables et leur nom sur un clavier AZERTY.
const KEYS: &[(KeyCode, &str)] = &[
    (KeyCode::Q, "A"),
    (KeyCode::W, "Z"),
    (KeyCode::E, "E"),
    (KeyCode::R, "R"),
    (KeyCode::T, "T"),
    (KeyCode::Y, "Y"),
    (KeyCode::U, "U"),
    (KeyCode::I, "I"),
    (KeyCode::O, "O"),
    (KeyCode::P, "P"),
    (KeyCode::LeftBracket, "^"),
    (KeyCode::RightBracket, "$"),
    (KeyCode::A, "Q"),
    (KeyCode::S, "S"),
    (KeyCode::D, "D"),
    (KeyCode::F, "F"),
    (KeyCode::G, "G"),
    (KeyCode::H, "H"),
    (KeyCode::J, "J"),
    (KeyCode::K, "K"),
    (KeyCode::L, "L"),
    (KeyCode::Semicolon, "M"),
    (KeyCode::Apostrophe, "ù"),
    (KeyCode::Backslash, "*"),
    (KeyCode::Z, "W"),
    (KeyCode::X, "X"),
    (KeyCode::C, "C"),
    (KeyCode::V, "V"),
    (KeyCode::B, "B"),
    (KeyCode::N, "N"),
    (KeyCode::M, ","),
    (KeyCode::Comma, ";"),
    (KeyCode::Period, ":"),
    (KeyCode::Slash, "!"),
    (KeyCode::Key1, "1"),
    (KeyCode::Key2, "2"),
    (KeyCode::Key3, "3"),
    (KeyCode::Key4, "4"),
    (KeyCode::Key5, "5"),
    (KeyCode::Key6, "6"),
    (KeyCode::Key7, "7"),
    (KeyCode::Key8, "8"),
    (KeyCode::Key9, "9"),
    (KeyCode::Key0, "0"),
    (KeyCode::Minus, ")"),
    (KeyCode::Equal, "="),
    (KeyCode::Space, "Espace"),
    (KeyCode::Tab, "Tab"),
    (KeyCode::Backspace, "Retour arrière"),
    (KeyCode::LeftShift, "Maj gauche"),
    (KeyCode::RightShift, "Maj droite"),
    (KeyCode::LeftControl, "Ctrl gauche"),
    (KeyCode::RightControl, "Ctrl droite"),
    (KeyCode::Up, "Flèche haut"),
    (KeyCode::Down, "Flèche bas"),
    (KeyCode::Left, "Flèche gauche"),
    (KeyCode::Right, "Flèche droite"),
    (KeyCode::PageUp, "Page haut"),
    (KeyCode::PageDown, "Page bas"),
    (KeyCode::Home, "Début"),
    (KeyCode::End, "Fin"),
    (KeyCode::Insert, "Inser"),
    (KeyCode::Delete, "Suppr"),
    (KeyCode::Kp0, "Pavé 0"),
    (KeyCode::Kp1, "Pavé 1"),
    (KeyCode::Kp2, "Pavé 2"),
    (KeyCode::Kp3, "Pavé 3"),
    (KeyCode::Kp4, "Pavé 4"),
    (KeyCode::Kp5, "Pavé 5"),
    (KeyCode::Kp6, "Pavé 6"),
    (KeyCode::Kp7, "Pavé 7"),
    (KeyCode::Kp8, "Pavé 8"),
    (KeyCode::Kp9, "Pavé 9"),
    (KeyCode::KpAdd, "Pavé +"),
    (KeyCode::KpSubtract, "Pavé -"),
];

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Controls {
    pub manual: bool,
    keys: [KeyCode; ACTIONS.len()],
}

impl Default for Controls {
    fn default() -> Self {
        Controls { manual: false, keys: ACTIONS.map(|a| a.1) }
    }
}

impl Controls {
    /// Boîte manuelle puis code de chaque touche ; touches par défaut si l'une est inconnue ou en double.
    pub fn parse(mut numbers: impl Iterator<Item = Option<u16>>) -> Self {
        let mut c = Controls { manual: numbers.next().flatten() == Some(1), ..Default::default() };
        // Une action ajoutée depuis l'enregistrement n'a pas de code : elle prend sa touche par défaut.
        let mut read = |default: KeyCode| match numbers.next() {
            None => Some(default),
            Some(code) => KEYS.iter().find(|k| Some(k.0 as u16) == code).map(|k| k.0),
        };
        let keys = ACTIONS.map(|a| read(a.1));
        let valid = keys.iter().enumerate().all(|(i, k)| k.is_some() && !keys[..i].contains(k));
        if valid {
            c.keys = keys.map(|k| k.unwrap());
        }
        c
    }

    pub fn save(&self) -> String {
        let codes = self.keys.map(|k| (k as u16).to_string());
        format!("{} {}", self.manual as u8, codes.join(" "))
    }

    pub fn reset_keys(&mut self) {
        self.keys = Controls::default().keys;
    }

    /// Nom de la touche d'une action.
    pub fn name(&self, action: usize) -> &'static str {
        KEYS.iter().find(|k| k.0 == self.keys[action]).map_or("?", |k| k.1)
    }

    /// Associe une touche ; si elle servait déjà, les deux actions échangent leurs touches.
    /// Renvoie faux si la touche n'est pas utilisable.
    pub fn assign(&mut self, action: usize, key: KeyCode) -> bool {
        if !KEYS.iter().any(|k| k.0 == key) {
            return false;
        }
        if let Some(other) = self.keys.iter().position(|k| *k == key) {
            self.keys[other] = self.keys[action];
        }
        self.keys[action] = key;
        true
    }

    /// Touches de conduite enfoncées, sous forme de bits.
    pub fn held(&self) -> u8 {
        let main = self.keys.iter().zip(BITS).filter(|(k, _)| is_key_down(**k)).map(|(_, bit)| bit);
        let arrows = ARROWS.iter().filter(|(k, _)| !self.keys.contains(k) && is_key_down(*k)).map(|(_, bit)| *bit);
        main.chain(arrows).fold(0, |all, bit| all | bit)
    }

    /// Changement de rapport demandé à cette image : 1, -1 ou 0.
    pub fn shift(&self) -> i32 {
        is_key_pressed(self.keys[UP]) as i32 - is_key_pressed(self.keys[DOWN]) as i32
    }

    pub fn next_view(&self) -> bool {
        is_key_pressed(self.keys[VIEW])
    }

    /// Rappel des touches, affiché en début de partie.
    pub fn help(&self) -> Vec<String> {
        let n = |i: usize| self.name(i);
        let mut lines = vec![format!(
            "{} {} {} {} : conduire    {} : frein à main    {} : réparer    {} : changer de vue    Échap : menu",
            n(0), n(2), n(1), n(3), n(4), n(5), n(VIEW)
        )];
        if self.manual {
            lines.push(format!("Boîte manuelle    {} : rapport supérieur    {} : rapport inférieur", n(UP), n(DOWN)));
        }
        lines
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Controls {
        Controls::parse(text.split_whitespace().map(|w| w.parse().ok()))
    }

    #[test]
    fn default_shift_keys_are_a_and_e_on_azerty() {
        let c = Controls::default();
        assert_eq!((c.name(UP), c.name(DOWN)), ("E", "A"));
        assert_eq!([0, 2, 1, 3].map(|i| c.name(i)), ["Z", "Q", "S", "D"]);
    }

    #[test]
    fn controls_survive_saving_and_damaged_files() {
        let mut c = Controls { manual: true, ..Default::default() };
        assert!(c.assign(UP, KeyCode::PageUp));
        assert_eq!(parse(&c.save()), c);
        assert_eq!(parse(""), Controls::default());
        assert_eq!(parse("1 87 87 87"), Controls { manual: true, ..Default::default() });
        // Fichier d'avant l'ajout de « Changer de vue » : les touches choisies sont gardées.
        let old = c.save();
        let old = old.rsplit_once(' ').unwrap().0;
        assert_eq!(parse(old), c);
    }

    #[test]
    fn a_key_never_drives_two_actions() {
        let mut c = Controls::default();
        assert!(c.assign(UP, KeyCode::W));
        assert_eq!((c.name(UP), c.name(0)), ("Z", "E"));
        assert!(!c.assign(0, KeyCode::Escape) && c.name(0) == "E");
    }
}
