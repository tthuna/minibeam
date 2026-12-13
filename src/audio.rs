//! Sons du jeu (ElevenLabs, voir tools/build_sounds.py). Sans périphérique audio, le jeu reste muet.

use crate::net::MAX_PLAYERS;
use crate::physics::SPECS;
use kira::sound::static_sound::{StaticSoundData, StaticSoundHandle};
use kira::{AudioManager, AudioManagerSettings, Decibels, DefaultBackend, Panning, StartTime, Tween};
use macroquad::math::Vec3;
use std::io::Cursor;
use std::time::Duration;

macro_rules! sounds {
    ($($name:ident $file:literal),*) => {
        #[derive(Clone, Copy)]
        pub enum Sound { $($name),* }
        const FILES: &[&[u8]] = &[$(include_bytes!(concat!("../assets/sounds/", $file, ".ogg"))),*];
    };
}
sounds!(
    Idle "idle", Mid "mid", High "high", Skid "skid", Wind "wind", Gravel "gravel", Ambience "ambience",
    Crash "crash", Bump "bump", Blowoff "blowoff", Shift "shift", Click "click", Ratchet "ratchet"
);

/// Réglages de volume, de 0 à 10 ; le premier s'applique à tout.
pub const VOLUMES: [&str; 4] = ["Volume général", "Moteur", "Pneus et chocs", "Vent et ambiance"];

/// Réglage propre à un son, en plus du volume général (0 : aucun autre).
fn channel(sound: Sound) -> usize {
    match sound {
        Sound::Idle | Sound::Mid | Sound::High | Sound::Blowoff | Sound::Shift => 1,
        Sound::Skid | Sound::Crash | Sound::Bump => 2,
        Sound::Wind | Sound::Gravel | Sound::Ambience => 3,
        Sound::Click | Sound::Ratchet => 0,
    }
}

/// Enregistrements du moteur et régime auquel chacun sonne juste.
const ENGINE: [(Sound, f32); 3] = [(Sound::Idle, 1100.0), (Sound::Mid, 2600.0), (Sound::High, 4900.0)];

pub struct CarSound {
    pub id: usize,
    pub model: u8,
    pub pos: Vec3,
    pub rpm: f32,
    pub throttle: bool,
    /// Crissement, de 0 à 1.
    pub skid: f32,
}

/// Ce qu'entend le joueur : sa voiture, et d'où il écoute.
pub struct Listener {
    pub me: usize,
    pub ear: Vec3,
    pub right: Vec3,
    pub speed: f32,
    pub gravel: f32,
}

#[derive(Default)]
struct Voice {
    engine: Vec<StaticSoundHandle>,
    skid: Option<StaticSoundHandle>,
    load: f32,
}

pub struct Audio {
    manager: Option<AudioManager<DefaultBackend>>,
    data: Vec<StaticSoundData>,
    voices: [Voice; MAX_PLAYERS],
    /// Vent, gravier, ambiance
    surround: Vec<StaticSoundHandle>,
    sample: Option<StaticSoundHandle>,
    pub volumes: [u8; VOLUMES.len()],
}

fn db(volume: f32) -> Decibels {
    Decibels(20.0 * volume.max(0.001).log10())
}

fn tween(ms: u64) -> Tween {
    Tween { duration: Duration::from_millis(ms), ..Default::default() }
}

/// Dosage des trois enregistrements moteur selon le régime ; la somme vaut 1.
fn engine_mix(rpm: f32) -> [f32; 3] {
    let ramp = |a: f32, b: f32| ((rpm - a) / (b - a)).clamp(0.0, 1.0);
    let (up, top) = (ramp(1200.0, 2100.0), ramp(3400.0, 4800.0));
    [1.0 - up, up * (1.0 - top), top]
}

impl Audio {
    pub fn new() -> Self {
        let data = FILES.iter().map(|f| StaticSoundData::from_cursor(Cursor::new(*f)).expect("son embarqué")).collect();
        Audio {
            manager: AudioManager::new(AudioManagerSettings::default()).ok(),
            data,
            voices: Default::default(),
            surround: vec![],
            sample: None,
            volumes: [10; VOLUMES.len()],
        }
    }

    /// Facteur dû aux réglages ; au carré, car l'oreille n'est pas linéaire.
    fn level(&self, sound: Sound) -> f32 {
        let of = |c: usize| (self.volumes[c] as f32 / 10.0).powi(2);
        let c = channel(sound);
        of(0) * if c == 0 { 1.0 } else { of(c) }
    }

    /// Court extrait, pour entendre le volume qu'on vient de régler.
    pub fn preview(&mut self, volume: usize) {
        let (sound, loud) = [(Sound::Click, 0.6), (Sound::Mid, 0.75), (Sound::Skid, 0.55), (Sound::Wind, 0.5)][volume];
        if let Some(mut old) = self.sample.take() {
            old.stop(tween(40));
        }
        let data = self.data[sound as usize].volume(db(loud * self.level(sound)));
        self.sample = self.manager.as_mut().and_then(|m| m.play(data).ok());
        if let Some(s) = &mut self.sample {
            s.stop(Tween { start_time: StartTime::Delayed(Duration::from_millis(900)), ..tween(300) });
        }
    }

    pub fn play(&mut self, sound: Sound, volume: f32) {
        let data = self.data[sound as usize].volume(db(volume * self.level(sound)));
        if let Some(m) = &mut self.manager {
            let _ = m.play(data);
        }
    }

    fn start(&mut self, sound: Sound) -> Option<StaticSoundHandle> {
        let data = self.data[sound as usize].loop_region(0.0..).volume(Decibels::SILENCE);
        self.manager.as_mut()?.play(data).ok()
    }

    /// Coupe toutes les boucles : retour au menu.
    pub fn stop(&mut self) {
        let voices = std::mem::take(&mut self.voices);
        let loops = voices.into_iter().flat_map(|v| v.engine.into_iter().chain(v.skid));
        for mut s in loops.chain(self.surround.drain(..)) {
            s.stop(tween(300));
        }
    }

    pub fn update(&mut self, cars: &[CarSound], at: &Listener, dt: f32) {
        if self.surround.is_empty() {
            let loops = [Sound::Wind, Sound::Gravel, Sound::Ambience];
            self.surround = loops.into_iter().filter_map(|s| self.start(s)).collect();
        }
        let (engine, tyres, around) = (self.level(Sound::Mid), self.level(Sound::Skid), self.level(Sound::Wind));
        let wind = (at.speed / 60.0).clamp(0.0, 1.0).powf(1.5) * 0.5;
        for (s, volume) in self.surround.iter_mut().zip([wind, at.gravel * 0.8, 0.10]) {
            s.set_volume(db(volume * around), tween(40));
        }
        for id in 0..MAX_PLAYERS {
            let Some(car) = cars.iter().find(|c| c.id == id) else {
                let gone = std::mem::take(&mut self.voices[id]);
                for mut s in gone.engine.into_iter().chain(gone.skid) {
                    s.stop(tween(40));
                }
                continue;
            };
            if self.voices[id].engine.is_empty() {
                let engine = ENGINE.into_iter().filter_map(|(s, _)| self.start(s)).collect();
                let skid = self.start(Sound::Skid);
                self.voices[id] = Voice { engine, skid, load: 0.0 };
            }
            let voice = &mut self.voices[id];
            voice.load += (car.throttle as u8 as f32 - voice.load) * (dt * 10.0).min(1.0);
            let away = car.pos - at.ear;
            // Sa propre voiture ne s'éloigne pas avec la caméra.
            let (gain, pan) = if id == at.me {
                (1.0, 0.0)
            } else {
                (1.0 / (1.0 + (away.length() / 9.0).powi(2)), away.normalize_or_zero().dot(at.right) * 0.7)
            };
            // Le boxer atmosphérique sonne plus aigu et moins fort que les turbos.
            let (tone, level) = if SPECS[car.model as usize].boost > 0.0 { (1.0, 0.75) } else { (1.12, 0.62) };
            let mix = engine_mix(car.rpm);
            for ((s, (_, nominal)), share) in voice.engine.iter_mut().zip(ENGINE).zip(mix) {
                s.set_volume(db(share.sqrt() * level * gain * (0.45 + 0.55 * voice.load) * engine), tween(40));
                s.set_playback_rate((car.rpm / nominal * tone) as f64, tween(40));
                s.set_panning(Panning(pan), tween(40));
            }
            if let Some(s) = &mut voice.skid {
                s.set_volume(db(car.skid * 0.55 * gain * tyres), tween(40));
                s.set_panning(Panning(pan), tween(40));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volumes_combine_and_can_mute() {
        let mut a = Audio { manager: None, data: vec![], voices: Default::default(), surround: vec![], sample: None, volumes: [10; 4] };
        assert_eq!((a.level(Sound::Crash), a.level(Sound::Click)), (1.0, 1.0));
        a.volumes = [5, 10, 0, 10];
        assert_eq!((a.level(Sound::Mid), a.level(Sound::Crash), a.level(Sound::Click)), (0.25, 0.0, 0.25));
        assert_eq!(db(0.0), Decibels::SILENCE);
    }

    #[test]
    fn sounds_decode_and_engine_mix_is_continuous() {
        for f in FILES {
            assert!(StaticSoundData::from_cursor(Cursor::new(*f)).unwrap().duration().as_secs_f32() > 0.3);
        }
        for rpm in (900..7300).step_by(10) {
            let (a, b) = (engine_mix(rpm as f32), engine_mix(rpm as f32 + 10.0));
            assert!((a.iter().sum::<f32>() - 1.0).abs() < 1e-4);
            assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 0.05));
        }
    }
}
