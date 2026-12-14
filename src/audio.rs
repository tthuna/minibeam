//! Sons du jeu (ElevenLabs, voir tools/build_sounds.py et tools/build_engines.py). Sans périphérique audio, le jeu reste muet.

use crate::net::MAX_PLAYERS;
use crate::physics::{REDLINE, SPECS};
use kira::sound::static_sound::{StaticSoundData, StaticSoundHandle};
use kira::effect::filter::{FilterBuilder, FilterHandle};
use kira::track::{TrackBuilder, TrackHandle};
use kira::{AudioManager, AudioManagerSettings, Decibels, DefaultBackend, Panning, StartTime, Tween};
use glam::Vec3;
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
    Skid "skid", Wind "wind", Gravel "gravel", Ambience "ambience",
    Crash "crash", Bump "bump", Spool "spool", Blowoff "blowoff_0", Puff "blowoff_1", Shift "shift", Click "click", Ratchet "ratchet"
);

/// Régime de chaque palier enregistré, le même pour tous les moteurs.
const LEVELS: [f32; 6] = [900.0, 1900.0, 3100.0, 4400.0, 5800.0, 7200.0];
macro_rules! engines {
    ($($name:ident $file:literal),*) => {
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Engine { $($name),* }
        const ENGINES: &[[&[u8]; LEVELS.len()]] = &[$([
            include_bytes!(concat!("../assets/sounds/", $file, "_0.ogg")), include_bytes!(concat!("../assets/sounds/", $file, "_1.ogg")),
            include_bytes!(concat!("../assets/sounds/", $file, "_2.ogg")), include_bytes!(concat!("../assets/sounds/", $file, "_3.ogg")),
            include_bytes!(concat!("../assets/sounds/", $file, "_4.ogg")), include_bytes!(concat!("../assets/sounds/", $file, "_5.ogg")),
        ]),*];
    };
}
engines!(
    BoxerTurbo "boxer_turbo", Boxer "boxer_na", Four "four_na", FourTurbo "four_turbo", Six "six_na", SixTurbo "six_turbo",
    Rotary "rotary", V6 "v6", V8 "v8", V12 "v12"
);

/// Moteur de chaque voiture de SPECS, et hauteur de son échappement : deux voitures au même moteur se distinguent.
const VOICES: [(Engine, f32); SPECS.len()] = [
    (Engine::BoxerTurbo, 1.0),  // Impreza WRX STi
    (Engine::BoxerTurbo, 1.04), // Impreza Rallye
    (Engine::Boxer, 1.0),       // BRZ
    (Engine::SixTurbo, 0.98),   // GT-R R32
    (Engine::SixTurbo, 1.02),   // GT-R R34
    (Engine::Four, 1.04),       // AE86
    (Engine::BoxerTurbo, 1.02), // Impreza STi Type R
    (Engine::Rotary, 0.97),     // RX-7 FC3S
    (Engine::Rotary, 1.03),     // RX-7 FD3S
    (Engine::V6, 1.0),          // NSX
    (Engine::FourTurbo, 1.0),   // 180SX
    (Engine::FourTurbo, 1.03),  // Sil80
    (Engine::Four, 0.96),       // BX 16 soupapes
    (Engine::Four, 0.98),       // 205 GTI
    (Engine::FourTurbo, 1.08),  // Super 5 GT Turbo
    (Engine::Six, 1.0),         // Alpina B6
    (Engine::FourTurbo, 0.92),  // Volvo 240
    (Engine::FourTurbo, 0.91),  // Volvo 240 break
    (Engine::Four, 1.01),       // 190 E Evo II
    (Engine::V8, 1.0),          // F40
    (Engine::V12, 1.0),         // 250 GTO
];

/// Réglages de volume, de 0 à 10 ; le premier s'applique à tout.
pub const VOLUMES: [&str; 4] = ["Volume général", "Moteur", "Pneus et chocs", "Vent et ambiance"];

/// Réglage propre à un son, en plus du volume général (0 : aucun autre).
fn channel(sound: Sound) -> usize {
    match sound {
        Sound::Spool | Sound::Blowoff | Sound::Puff | Sound::Shift => 1,
        Sound::Skid | Sound::Crash | Sound::Bump => 2,
        Sound::Wind | Sound::Gravel | Sound::Ambience => 3,
        Sound::Click | Sound::Ratchet => 0,
    }
}

pub struct CarSound {
    pub id: usize,
    pub model: u8,
    pub pos: Vec3,
    pub rpm: f32,
    pub throttle: bool,
    /// Pression du turbo, de 0 à 1.
    pub boost: f32,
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
    /// Piste du moteur : l'étouffer quand on lâche les gaz ou que la voiture s'éloigne.
    track: Option<(TrackHandle, FilterHandle)>,
    model: u8,
    engine: Vec<StaticSoundHandle>,
    spool: Option<StaticSoundHandle>,
    skid: Option<StaticSoundHandle>,
    load: f32,
    /// Temps passé au rupteur, en secondes.
    limit: f32,
}

impl Voice {
    fn stop(self) {
        for mut s in self.engine.into_iter().chain(self.spool).chain(self.skid) {
            s.stop(tween(60));
        }
    }
}

/// Fréquence au-delà de laquelle le moteur est étouffé : pied à fond, et gaz relâchés.
const OPEN: f64 = 15_000.0;
const SHUT: f64 = 900.0;

pub struct Audio {
    manager: Option<AudioManager<DefaultBackend>>,
    data: Vec<StaticSoundData>,
    /// Moteurs déjà entendus ; les autres restent compressés.
    engines: Vec<Vec<StaticSoundData>>,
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

/// Dosage des paliers du moteur selon le régime : deux voisins au plus, de somme 1.
fn engine_mix(rpm: f32) -> [f32; LEVELS.len()] {
    let mut mix = [0.0; LEVELS.len()];
    let up = LEVELS.partition_point(|l| *l <= rpm).clamp(1, LEVELS.len() - 1);
    let (a, b) = (LEVELS[up - 1], LEVELS[up]);
    let t = ((rpm / a).ln() / (b / a).ln()).clamp(0.0, 1.0);
    // Chaque palier reste seul sur une bonne part de sa plage : moins de mélange, un timbre plus net
    let t = ((t - 0.2) / 0.6).clamp(0.0, 1.0);
    (mix[up - 1], mix[up]) = (1.0 - t, t);
    mix
}

fn decode(file: &'static [u8]) -> StaticSoundData {
    StaticSoundData::from_cursor(Cursor::new(file)).expect("son embarqué")
}

impl Audio {
    pub fn new() -> Self {
        let data = FILES.iter().map(|f| decode(f)).collect();
        Audio {
            manager: AudioManager::new(AudioManagerSettings::default()).ok(),
            data,
            engines: vec![vec![]; ENGINES.len()],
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
        if let Some(mut old) = self.sample.take() {
            old.stop(tween(40));
        }
        let (sound, loud) = [(Sound::Click, 0.6), (Sound::Spool, 0.75), (Sound::Skid, 0.55), (Sound::Wind, 0.5)][volume];
        let level = db(loud * self.level(sound));
        let data = if volume == 1 { self.engine(Engine::SixTurbo)[2].clone() } else { self.data[sound as usize].clone() };
        self.sample = self.manager.as_mut().and_then(|m| m.play(data.volume(level)).ok());
        if let Some(s) = &mut self.sample {
            s.stop(Tween { start_time: StartTime::Delayed(Duration::from_millis(900)), ..tween(300) });
        }
    }

    pub fn play(&mut self, sound: Sound, volume: f32) {
        self.play_at(sound, volume, 1.0);
    }

    /// Joue un son plus aigu (`pitch` > 1) ou plus grave.
    pub fn play_at(&mut self, sound: Sound, volume: f32, pitch: f64) {
        let data = self.data[sound as usize].volume(db(volume * self.level(sound))).playback_rate(pitch);
        if let Some(m) = &mut self.manager {
            let _ = m.play(data);
        }
    }

    /// Paliers d'un moteur, décompressés à la première demande.
    fn engine(&mut self, kind: Engine) -> &[StaticSoundData] {
        let known = &mut self.engines[kind as usize];
        if known.is_empty() {
            *known = ENGINES[kind as usize].iter().map(|f| decode(f)).collect();
        }
        known
    }

    /// Prépare les boucles d'une voiture.
    fn voice(&mut self, model: u8) -> Voice {
        let skid = self.start(Sound::Skid);
        let mut spool = self.data[Sound::Spool as usize].loop_region(0.0..).volume(Decibels::SILENCE);
        let mut loops = self.engine(VOICES[model as usize].0).to_vec();
        loops.iter_mut().for_each(|l| *l = l.loop_region(0.0..).volume(Decibels::SILENCE));
        let mut builder = TrackBuilder::new();
        let filter = builder.add_effect(FilterBuilder::new().cutoff(OPEN));
        let Some(mut track) = self.manager.as_mut().and_then(|m| m.add_sub_track(builder).ok()) else { return Voice { model, ..Default::default() } };
        let engine = loops.into_iter().filter_map(|l| track.play(l).ok()).collect();
        // Le sifflement du turbo commence ailleurs dans sa boucle pour chaque modèle
        spool = spool.start_position((model as f64 * 0.37) % 3.0);
        let spool = Some(spool).filter(|_| SPECS[model as usize].boost > 0.0).and_then(|s| track.play(s).ok());
        Voice { track: Some((track, filter)), model, engine, spool, skid, load: 0.0, limit: 0.0 }
    }

    fn start(&mut self, sound: Sound) -> Option<StaticSoundHandle> {
        let data = self.data[sound as usize].loop_region(0.0..).volume(Decibels::SILENCE);
        self.manager.as_mut()?.play(data).ok()
    }

    /// Coupe toutes les boucles : retour au menu.
    pub fn stop(&mut self) {
        let voices = std::mem::take(&mut self.voices);
        voices.into_iter().for_each(|v| v.stop());
        for mut s in self.surround.drain(..) {
            s.stop(tween(300));
        }
    }

    pub fn update(&mut self, cars: &[CarSound], at: &Listener, dt: f32) {
        if self.surround.is_empty() {
            let loops = [Sound::Wind, Sound::Gravel, Sound::Ambience];
            self.surround = loops.into_iter().filter_map(|s| self.start(s)).collect();
        }
        let (engine, tyres, around) = (self.level(Sound::Spool), self.level(Sound::Skid), self.level(Sound::Wind));
        let wind = (at.speed / 60.0).clamp(0.0, 1.0).powf(1.5) * 0.5;
        for (s, volume) in self.surround.iter_mut().zip([wind, at.gravel * 0.8, 0.10]) {
            s.set_volume(db(volume * around), tween(40));
        }
        for id in 0..MAX_PLAYERS {
            let Some(car) = cars.iter().find(|c| c.id == id) else {
                std::mem::take(&mut self.voices[id]).stop();
                continue;
            };
            if self.voices[id].engine.is_empty() || self.voices[id].model != car.model {
                let new = self.voice(car.model);
                std::mem::replace(&mut self.voices[id], new).stop();
            }
            let voice = &mut self.voices[id];
            voice.load += (car.throttle as u8 as f32 - voice.load) * (dt * if car.throttle { 14.0 } else { 9.0 }).min(1.0);
            let away = car.pos - at.ear;
            // Sa propre voiture ne s'éloigne pas avec la caméra.
            let (gain, pan) = if id == at.me {
                (1.0, 0.0)
            } else {
                (1.0 / (1.0 + (away.length() / 9.0).powi(2)), away.normalize_or_zero().dot(at.right) * 0.7)
            };
            let tone = VOICES[car.model as usize].1;
            // Au rupteur, l'allumage coupe une quinzaine de fois par seconde.
            voice.limit = if car.throttle && car.rpm > REDLINE - 60.0 { voice.limit + dt } else { 0.0 };
            let cut = if voice.limit > 0.25 && (voice.limit * 15.0).fract() > 0.6 { 0.35 } else { 1.0 };
            if let Some((track, filter)) = &mut voice.track {
                let far = if id == at.me { 1.0 } else { 1.0 / (1.0 + away.length() as f64 / 60.0) };
                filter.set_cutoff(SHUT * (OPEN / SHUT).powf(voice.load as f64) * far, tween(30));
                track.set_volume(db(gain * engine), tween(40));
            }
            for ((s, nominal), share) in voice.engine.iter_mut().zip(LEVELS).zip(engine_mix(car.rpm)) {
                s.set_volume(db(share.sqrt() * 0.72 * cut * (0.55 + 0.45 * voice.load)), tween(25));
                s.set_playback_rate((car.rpm / nominal * tone) as f64, tween(30));
                s.set_panning(Panning(pan), tween(40));
            }
            if let Some(s) = &mut voice.spool {
                // Le compresseur siffle d'autant plus haut qu'il souffle fort et que le moteur l'entraîne.
                s.set_volume(db(car.boost.powf(1.4) * (0.25 + 0.75 * voice.load) * 0.34), tween(50));
                s.set_playback_rate((0.48 + 0.42 * car.boost + 0.35 * car.rpm / REDLINE) as f64, tween(60));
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
        let mut a = Audio { manager: None, data: vec![], engines: vec![], voices: Default::default(), surround: vec![], sample: None, volumes: [10; 4] };
        assert_eq!((a.level(Sound::Crash), a.level(Sound::Click)), (1.0, 1.0));
        a.volumes = [5, 10, 0, 10];
        assert_eq!((a.level(Sound::Spool), a.level(Sound::Crash), a.level(Sound::Click)), (0.25, 0.0, 0.25));
        assert_eq!(db(0.0), Decibels::SILENCE);
    }

    #[test]
    fn sounds_decode_and_engine_mix_is_continuous() {
        let mut audio = Audio::new();
        assert!(audio.data.iter().all(|d| d.duration().as_secs_f32() > 0.1));
        for (spec, (engine, tone)) in SPECS.iter().zip(VOICES) {
            let loops = audio.engine(engine);
            assert!(loops.len() == LEVELS.len() && loops.iter().all(|d| (3.0..3.5).contains(&d.duration().as_secs_f32())));
            // Un moteur turbo a une voix de turbo, les autres non
            let turbo = matches!(engine, Engine::BoxerTurbo | Engine::FourTurbo | Engine::SixTurbo | Engine::Rotary | Engine::V8);
            assert!(turbo == (spec.boost > 0.0) && (0.9..1.1).contains(&tone), "{} : {engine:?}", spec.name);
        }
        let mut last = engine_mix(850.0);
        for rpm in (850..7400).step_by(10) {
            let mix = engine_mix(rpm as f32);
            assert!((mix.iter().sum::<f32>() - 1.0).abs() < 1e-5);
            assert!(mix.iter().zip(last).all(|(a, b)| (a - b).abs() < 0.04));
            last = mix;
        }
        assert_eq!((engine_mix(900.0)[0], engine_mix(7200.0)[5]), (1.0, 1.0));
    }
}
