//! Réseau UDP. L'hôte simule tout dans un thread ; chaque joueur (hôte compris)
//! envoie ses touches et reçoit la position des nœuds de chaque voiture.

use crate::physics::{Car, Look, Sim, POINTS, RESET, REVERSE, SPECS, TICK};
use crate::track::{self, MAPS};
use macroquad::math::{vec3, Vec3};
use std::io::ErrorKind;
use std::net::{SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::time::{Duration, Instant};

/// Port distinct en débogage, pour tester à côté du vrai jeu.
pub const PORT: u16 = if cfg!(debug_assertions) { 7778 } else { 7777 };
pub const MAX_PLAYERS: usize = 8;
const MAGIC: &[u8; 3] = b"MBD";
/// Bit ajouté au rapport quand les phares sont allumés, et au circuit quand il fait nuit.
const LIT: u8 = 128;
/// Bit ajouté au rapport en conduite réaliste.
const REAL: u8 = 64;
/// Bits ajoutés au rapport : boîte manuelle complète, et pédale d'embrayage enfoncée.
const FULL: u8 = 16;
const CLUTCH: u8 = 32;
/// Magie, joueur, voiture, tick, braquage, touches, rapport, circuit, apparence, roues à la limite, turbo, rapport engagé, couple avant
const HEADER: usize = 3 + 1 + 1 + 4 + 4 + 1 + 1 + 1 + 3 + 1 + 1 + 1 + 1;
const SNAPSHOT_LEN: usize = HEADER + 12 + POINTS * 6;

/// Circuit de la partie hébergée ici ; le changer remet tout le monde au départ.
pub static HOST_MAP: AtomicU8 = AtomicU8::new(0);
pub static HOST_NIGHT: AtomicBool = AtomicBool::new(false);
/// Pause demandée par l'hôte ; sans effet dès qu'un autre joueur est là.
pub static HOST_PAUSE: AtomicBool = AtomicBool::new(false);

pub struct Snapshot {
    /// Voiture du joueur qui reçoit ce paquet.
    pub you: usize,
    pub car: usize,
    pub tick: u32,
    pub steer: f32,
    pub keys: u8,
    /// 0 : boîte automatique ; sinon rapport choisi.
    pub gear: u8,
    pub lights: bool,
    pub map: u8,
    pub night: bool,
    pub look: Look,
    /// Voir Car::limits.
    pub limits: u8,
    /// Pression du turbo, de 0 à 1.
    pub boost: f32,
    /// Rapport engagé, 0 pour la première, et passage automatique en cours.
    pub engaged: u8,
    pub shifting: bool,
    pub clutch: bool,
    /// Couple aux roues avant, en kg·m.
    pub front_torque: f32,
    pub points: [Vec3; POINTS],
}

fn encode(you: usize, id: usize, tick: u32, map: u8, car: &Car) -> Vec<u8> {
    let points = car.points();
    let mut out = Vec::with_capacity(SNAPSHOT_LEN);
    out.extend(MAGIC);
    out.extend([you as u8, id as u8]);
    out.extend(tick.to_le_bytes());
    out.extend(car.steer.to_le_bytes());
    out.extend([car.keys, car.gear | car.lights as u8 * LIT, map, car.look.model, car.look.paint, car.look.wheels, car.limits, (car.boost * 255.0) as u8, car.engaged | car.is_shifting() as u8 * LIT | car.clutch as u8 * CLUTCH, (car.front_torque * 4.0) as u8]);
    for v in points[0].to_array() {
        out.extend(v.to_le_bytes());
    }
    // Écarts au premier nœud, en millimètres
    for p in points {
        for v in (p - points[0]).to_array() {
            out.extend(((v * 1000.0) as i16).to_le_bytes());
        }
    }
    out
}

/// Les octets viennent du réseau : tout modèle inconnu est refusé.
fn look(b: &[u8]) -> Option<Look> {
    let &[model, paint, wheels] = b else { return None };
    ((model as usize) < SPECS.len()).then_some(Look { model, paint, wheels })
}

pub fn decode(b: &[u8]) -> Option<Snapshot> {
    if b.len() != SNAPSHOT_LEN || &b[..3] != MAGIC {
        return None;
    }
    let (you, car) = (b[3] as usize, b[4] as usize);
    if you >= MAX_PLAYERS || car >= MAX_PLAYERS {
        return None;
    }
    let word = |i: usize| [b[i], b[i + 1], b[i + 2], b[i + 3]];
    let float = |i: usize| f32::from_le_bytes(word(i));
    let origin = vec3(float(HEADER), float(HEADER + 4), float(HEADER + 8));
    let mm = |i: usize| i16::from_le_bytes([b[i], b[i + 1]]) as f32 / 1000.0;
    Some(Snapshot {
        you,
        car,
        tick: u32::from_le_bytes(word(5)),
        steer: float(9),
        keys: b[13],
        gear: (b[14] & !LIT).min(REVERSE),
        lights: b[14] & LIT != 0,
        night: b[15] & LIT != 0,
        map: Some(b[15] & !LIT).filter(|m| (*m as usize) < MAPS.len())?,
        look: look(&b[16..19])?,
        limits: b[19],
        boost: b[20] as f32 / 255.0,
        engaged: (b[21] & !(LIT | CLUTCH)).min(REVERSE - 1),
        clutch: b[21] & CLUTCH != 0,
        shifting: b[21] & LIT != 0,
        front_torque: b[22] as f32 / 4.0,
        points: std::array::from_fn(|p| {
            let i = HEADER + 12 + p * 6;
            origin + vec3(mm(i), mm(i + 2), mm(i + 4))
        }),
    })
}

/// Réglages du joueur, joints à ses touches.
#[derive(Clone, Copy, Default)]
pub struct Setup {
    /// 0 : boîte automatique ; sinon rapport choisi.
    pub gear: u8,
    /// Boîte manuelle complète, et pédale d'embrayage enfoncée.
    pub full: bool,
    pub clutch: bool,
    pub lights: bool,
    pub realistic: bool,
    /// Aide au redressement, de 0 à 10.
    pub assist: u8,
    /// Adhérence, voir Prefs::grip.
    pub grip: u8,
}

pub fn send_keys(socket: &UdpSocket, host: SocketAddr, keys: u8, setup: Setup, look: Look) {
    let gear = setup.gear | setup.lights as u8 * LIT | setup.realistic as u8 * REAL | setup.full as u8 * FULL | setup.clutch as u8 * CLUTCH;
    // Une perte est sans effet : l'état complet repart à l'image suivante.
    let _ = socket.send_to(&[MAGIC[0], MAGIC[1], MAGIC[2], keys, gear, setup.assist, setup.grip, look.model, look.paint, look.wheels], host);
}

/// Vide la file de réception d'un socket non bloquant.
pub fn receive(socket: &UdpSocket, mut handle: impl FnMut(&[u8], SocketAddr)) {
    let mut buf = [0; 1500];
    // Borné pour qu'un flot de paquets ne gèle pas la boucle.
    for _ in 0..1000 {
        match socket.recv_from(&mut buf) {
            Ok((n, from)) => handle(&buf[..n], from),
            Err(e) if e.kind() == ErrorKind::WouldBlock => break,
            // Windows signale ici (10054) qu'un destinataire précédent a disparu.
            Err(_) => {}
        }
    }
}

pub fn start_host(port: u16) -> std::io::Result<()> {
    let socket = UdpSocket::bind(("0.0.0.0", port))?;
    socket.set_nonblocking(true)?;
    std::thread::spawn(move || serve(socket));
    Ok(())
}

fn serve(socket: UdpSocket) {
    let mut map = HOST_MAP.load(Ordering::Relaxed);
    let mut sim = Sim { track: track::get(map), cars: (0..MAX_PLAYERS).map(|_| None).collect() };
    let mut clients: [Option<(SocketAddr, Instant)>; MAX_PLAYERS] = [None; MAX_PLAYERS];
    let period = Duration::from_secs_f32(TICK);
    let mut next = Instant::now();
    let mut tick = 0u32;
    loop {
        let wanted = HOST_MAP.load(Ordering::Relaxed);
        if wanted != map {
            map = wanted;
            sim.track = track::get(map);
            let looks: Vec<_> = sim.cars.iter_mut().map(|c| c.take().map(|c| c.look)).collect();
            for (slot, look) in looks.into_iter().enumerate() {
                if let Some(look) = look {
                    sim.spawn_at_start(slot, look);
                }
            }
        }
        receive(&socket, |data, from| {
            let Some(&[keys, gear, assist, grip, ref rest @ ..]) = data.strip_prefix(MAGIC) else { return };
            let Some(look) = look(rest) else { return };
            let known = clients.iter().position(|c| c.is_some_and(|c| c.0 == from));
            let Some(slot) = known.or_else(|| clients.iter().position(|c| c.is_none())) else { return };
            if known.is_none() {
                sim.spawn_at_start(slot, look);
            }
            clients[slot] = Some((from, Instant::now()));
            let before = sim.cars[slot].as_ref().map_or(0, |c| c.keys);
            if keys & !before & RESET != 0 {
                sim.reset(slot);
            }
            if let Some(car) = &mut sim.cars[slot] {
                car.keys = keys;
                car.gear = (gear & !(LIT | REAL | FULL | CLUTCH)).min(REVERSE);
                (car.full, car.clutch) = (gear & FULL != 0, gear & FULL != 0 && gear & CLUTCH != 0);
                car.realistic = gear & REAL != 0;
                car.assist = assist.min(10) as f32 / 10.0;
                car.grip = 0.5 + grip.min(20) as f32 * 0.05;
                car.lights = gear & LIT != 0;
            }
        });
        for (slot, client) in clients.iter_mut().enumerate() {
            if client.is_some_and(|c| c.1.elapsed() > Duration::from_secs(3)) {
                *client = None;
                sim.cars[slot] = None;
            }
        }

        // En pause, le même instant est renvoyé : le joueur sait que l'hôte répond toujours.
        if !HOST_PAUSE.load(Ordering::Relaxed) || clients.iter().flatten().count() > 1 {
            sim.tick();
            tick += 1;
        }
        let place = map | HOST_NIGHT.load(Ordering::Relaxed) as u8 * LIT;
        for (you, client) in clients.iter().enumerate() {
            let Some((addr, _)) = client else { continue };
            for (id, car) in sim.cars.iter().enumerate() {
                if let Some(car) = car {
                    let _ = socket.send_to(&encode(you, id, tick, place, car), addr);
                }
            }
        }

        next += period;
        let now = Instant::now();
        if next > now {
            std::thread::sleep(next - now);
        } else if now - next > Duration::from_millis(250) {
            next = now; // trop de retard : on ralentit au lieu de rattraper
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::THROTTLE;
    use crate::track::{TOUGE, TRACK};

    #[test]
    fn two_clients_see_each_other_drive_over_udp() {
        start_host(17777).unwrap();
        let host: SocketAddr = "127.0.0.1:17777".parse().unwrap();
        let sockets = [(); 2].map(|_| {
            let s = UdpSocket::bind("127.0.0.1:0").unwrap();
            s.set_nonblocking(true).unwrap();
            s
        });
        sockets[0].send_to(b"n'importe quoi", host).unwrap();
        let mut last: [[Option<Snapshot>; 2]; 2] = Default::default();
        for _ in 0..180 {
            send_keys(&sockets[0], host, THROTTLE, Setup { gear: 2, full: true, clutch: false, lights: true, realistic: true, assist: 10, grip: 10 }, Look { model: 2, paint: 3, wheels: 1 });
            send_keys(&sockets[1], host, 0, Setup::default(), Look::default());
            for (s, seen) in sockets.iter().zip(&mut last) {
                receive(s, |d, _| {
                    let snap = decode(d).expect("paquet valide");
                    let car = snap.car;
                    seen[car] = Some(snap);
                });
            }
            std::thread::sleep(Duration::from_millis(16));
        }
        let get = |viewer: usize, car: usize| last[viewer][car].as_ref().unwrap();
        assert_ne!(get(0, 0).you, get(1, 0).you);
        let driver = get(0, 0).you;
        // Le second joueur voit avancer la voiture du premier, pas la sienne.
        let moved = |car: usize| crate::physics::center(&get(1, car).points).distance(TRACK.grid[car].0);
        assert!(moved(driver) > 5.0 && moved(1 - driver) < 1.5);
        assert_eq!(get(1, driver).look, Look { model: 2, paint: 3, wheels: 1 });
        assert_eq!((get(1, driver).keys, get(1, driver).gear), (THROTTLE, 2));
        assert_eq!((get(0, 1 - driver).gear, get(1, driver).engaged, get(1, driver).shifting), (0, 1, false));
        assert_eq!((get(1, driver).lights, get(0, 1 - driver).lights, get(1, driver).night), (true, false, false));
        assert!(decode(b"MB2").is_none());

        // L'hôte change de circuit : chacun repart de la grille du col.
        assert_eq!(get(1, driver).map, 0);
        HOST_MAP.store(1, Ordering::Relaxed);
        HOST_NIGHT.store(true, Ordering::Relaxed);
        let mut latest = None;
        for _ in 0..90 {
            send_keys(&sockets[1], host, 0, Setup::default(), Look::default());
            receive(&sockets[1], |d, _| latest = decode(d).filter(|s| s.car == s.you).or(latest.take()));
            std::thread::sleep(Duration::from_millis(16));
        }
        let s = latest.unwrap();
        assert_eq!((s.map, s.night), (1, true));
        assert!(crate::physics::center(&s.points).distance(TOUGE.grid[s.you].0) < 1.5);

        // L'autre joueur parti, la pause fige la partie, puis elle reprend.
        let ticks_in = |pause: bool, rounds: u32| {
            HOST_PAUSE.store(pause, Ordering::Relaxed);
            let mut seen = Vec::new();
            for _ in 0..rounds {
                send_keys(&sockets[1], host, 0, Setup::default(), Look::default());
                receive(&sockets[1], |d, _| seen.extend(decode(d).map(|s| s.tick)));
                std::thread::sleep(Duration::from_millis(16));
            }
            (seen[seen.len() / 2], *seen.last().unwrap())
        };
        ticks_in(false, 130);
        let (a, b) = ticks_in(true, 40);
        assert_eq!(a, b);
        assert!(ticks_in(false, 40).1 > b + 20);
    }
}
