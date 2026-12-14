//! Touches configurables et choix de la boîte de vitesses.

use crate::physics::{BRAKE, HANDBRAKE, LEFT, RESET, RIGHT, THROTTLE};
use crate::engine::{is_key_down, is_key_pressed, KeyCode};

/// Nom de chaque action et touche par défaut.
/// Les touches sont lues par leur position : W/A/Q sont les touches Z/Q/A d'un clavier AZERTY.
pub const ACTIONS: [(&str, KeyCode); 12] = [
    ("Accélérer", KeyCode::W),
    ("Freiner / reculer", KeyCode::S),
    ("Gauche", KeyCode::A),
    ("Droite", KeyCode::D),
    ("Frein à main", KeyCode::Space),
    ("Réparer", KeyCode::R),
    ("Rapport supérieur", KeyCode::E),
    ("Rapport inférieur", KeyCode::Q),
    ("Changer de vue", KeyCode::C),
    ("Phares", KeyCode::F),
    ("Recentrer la caméra", KeyCode::V),
    ("Embrayage", KeyCode::LeftShift),
];
/// Bits envoyés à l'hôte pour les premières actions ; les rapports sont gérés à part.
const BITS: [u8; 6] = [THROTTLE, BRAKE, LEFT, RIGHT, HANDBRAKE, RESET];
const UP: usize = 6;
const DOWN: usize = 7;
const VIEW: usize = 8;
const LIGHTS: usize = 9;
const CENTER: usize = 10;
const CLUTCH: usize = 11;

/// Boîtes proposées ; la dernière demande de débrayer pour changer de rapport.
pub const GEARBOXES: [&str; 3] = ["Automatique", "Manuelle", "Manuelle + embrayage"];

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
    /// Boîte choisie, indice dans GEARBOXES.
    pub gearbox: u8,
    keys: [KeyCode; ACTIONS.len()],
}

impl Default for Controls {
    fn default() -> Self {
        Controls { gearbox: 0, keys: ACTIONS.map(|a| a.1) }
    }
}

impl Controls {
    /// Boîte choisie puis code de chaque touche ; touches par défaut si l'une est inconnue ou en double.
    pub fn parse(mut numbers: impl Iterator<Item = Option<u16>>) -> Self {
        let mut c = Controls { gearbox: numbers.next().flatten().filter(|b| (*b as usize) < GEARBOXES.len()).unwrap_or(0) as u8, ..Default::default() };
        // Une action ajoutée depuis l'enregistrement n'a pas de code : elle prend sa touche par défaut,
        // ou la première libre si le joueur avait donné celle-ci à autre chose.
        let mut keys = [None; ACTIONS.len()];
        for i in 0..keys.len() {
            keys[i] = match numbers.next() {
                None => {
                    let free = |k: &KeyCode| !keys.contains(&Some(*k)) && !ACTIONS[i + 1..].iter().any(|a| a.1 == *k);
                    std::iter::once(ACTIONS[i].1).chain(KEYS.iter().map(|k| k.0)).find(free)
                }
                Some(code) => KEYS.iter().find(|k| Some(k.0 as u16) == code).map(|k| k.0),
            };
        }
        let valid = keys.iter().enumerate().all(|(i, k)| k.is_some() && !keys[..i].contains(k));
        if valid {
            c.keys = keys.map(|k| k.unwrap());
        }
        c
    }

    pub fn save(&self) -> String {
        let codes = self.keys.map(|k| (k as u16).to_string());
        format!("{} {}", self.gearbox, codes.join(" "))
    }

    pub fn manual(&self) -> bool {
        self.gearbox > 0
    }

    /// Boîte manuelle complète, avec la pédale d'embrayage.
    pub fn full(&self) -> bool {
        self.gearbox == 2
    }

    /// Pédale d'embrayage enfoncée.
    pub fn clutch(&self) -> bool {
        self.full() && is_key_down(self.keys[CLUTCH])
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

    pub fn toggle_lights(&self) -> bool {
        is_key_pressed(self.keys[LIGHTS])
    }

    pub fn recenter(&self) -> bool {
        is_key_pressed(self.keys[CENTER])
    }

    /// Rappel des touches, affiché en début de partie.
    /// `gears` : nombre de rapports de la voiture.
    pub fn help(&self, gears: u8) -> Vec<String> {
        let n = |i: usize| self.name(i);
        let mut lines = vec![format!(
            "{} {} {} {} : conduire    {} : frein à main    {} : réparer    {} : changer de vue    {} : phares    Échap : pause",
            n(0), n(2), n(1), n(3), n(4), n(5), n(VIEW), n(LIGHTS)
        )];
        if self.manual() {
            let clutch = if self.full() { format!("    {} : embrayage, à tenir pour changer", n(CLUTCH)) } else { String::new() };
            let gears: Vec<_> = (1..=gears).map(|g| g.to_string()).collect();
            lines.push(format!("Boîte manuelle : R N {}    {} : monter    {} : descendre{clutch}", gears.join(" "), n(UP), n(DOWN)));
        }
        lines.push(format!("Souris : clic maintenu pour tourner la caméra, molette pour l'éloigner    {} : recentrer", n(CENTER)));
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
        let mut c = Controls { gearbox: 2, ..Default::default() };
        assert!(c.assign(UP, KeyCode::PageUp));
        assert_eq!(parse(&c.save()), c);
        assert_eq!(parse(""), Controls::default());
        assert_eq!(parse("1 87 87 87"), Controls { gearbox: 1, ..Default::default() });
        assert_eq!(parse("9"), Controls::default());
        // Fichier d'avant l'ajout de « Phares », « Recentrer » et « Embrayage » : les touches choisies sont gardées.
        let old = c.save();
        let old = old.rsplitn(4, ' ').last().unwrap();
        assert_eq!(parse(old), c);
        // La touche par défaut des phares servait déjà : ils en prennent une libre.
        let busy = old.replace(&(KeyCode::C as u16).to_string(), &(KeyCode::F as u16).to_string());
        let c = parse(&busy);
        assert_eq!((c.name(VIEW), c.name(UP)), ("F", "Page haut"));
        assert_ne!(c.name(LIGHTS), "F");
    }

    #[test]
    fn a_key_never_drives_two_actions() {
        let mut c = Controls::default();
        assert!(c.assign(UP, KeyCode::W));
        assert_eq!((c.name(UP), c.name(0)), ("Z", "E"));
        assert!(!c.assign(0, KeyCode::Escape) && c.name(0) == "E");
    }
}
