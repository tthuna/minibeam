//! Réseau UDP. Chaque joueur calcule sa propre voiture et envoie la position de ses nœuds ;
//! l'hôte ne fait que transmettre, attribuer les places et se souvenir des objets renversés.

use crate::physics::{Car, Look, POINTS, REVERSE, SPECS};
use crate::props::{Moved, Place};
use crate::soft::{self, SoftState, PARTS};
use crate::track::{self, MAPS};
use glam::{vec3, Quat, Vec3};
use std::collections::HashMap;
use std::io::ErrorKind;
use std::net::{SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::time::{Duration, Instant};

/// Port distinct en débogage, pour tester à côté du vrai jeu.
pub const PORT: u16 = if cfg!(debug_assertions) { 7778 } else { 7777 };
pub const MAX_PLAYERS: usize = 8;
/// Rang qui désigne l'hôte lui-même, quand il annonce la place d'un objet.
pub const HOST: usize = MAX_PLAYERS;
const MAGIC: &[u8; 3] = b"MBG";
/// Octet qui suit la magie : nature du paquet.
const JOIN: u8 = b'J';
const WELCOME: u8 = b'W';
const STATE: u8 = b'S';
const PROPS: u8 = b'O';
const BLOW: u8 = b'C';
/// Début d'un paquet d'objets, taille d'un objet, et nombre par paquet.
const PROPS_HEAD: usize = 3 + 1 + 1 + 1 + 4;
const PROP_LEN: usize = 2 + 1 + 12 + 8;
const PROPS_MAX: usize = 50;
const TOUCHED: u8 = 1;
const HOME: u8 = 2;
/// Bit ajouté au rapport quand les phares sont allumés, et au circuit quand il fait nuit.
const LIT: u8 = 128;
/// Bit ajouté au rapport engagé : pédale d'embrayage enfoncée.
const CLUTCH: u8 = 32;
/// Magie, nature, joueur, tick, braquage, touches, rapport, circuit, apparence, roues à la limite, turbo, rapport engagé, couple avant, aller-retour
const HEADER: usize = 3 + 1 + 1 + 4 + 4 + 1 + 1 + 1 + 3 + 1 + 1 + 1 + 1 + 1;
const STATE_LEN: usize = HEADER + 12 + POINTS * 6;

/// Circuit de la partie hébergée ici ; le changer remet tout le monde au départ.
pub static HOST_MAP: AtomicU8 = AtomicU8::new(0);
pub static HOST_NIGHT: AtomicBool = AtomicBool::new(false);

/// Une voiture à un instant, sur l'horloge du joueur qui la conduit.
#[derive(Clone)]
pub struct Snapshot {
    pub car: usize,
    pub tick: u32,
    pub steer: f32,
    pub keys: u8,
    /// 0 : boîte automatique ; sinon rapport choisi.
    pub gear: u8,
    pub lights: bool,
    pub map: u8,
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
    /// Aller-retour entre ce joueur et l'hôte, en secondes.
    pub ping: f32,
    pub points: [Vec3; POINTS],
    /// Carrosserie détaillée, en simulation.
    pub soft: Option<SoftState>,
}

impl Snapshot {
    pub fn of(car: &Car, id: usize, tick: u32, map: u8, ping: f32) -> Self {
        Snapshot {
            car: id,
            tick,
            steer: car.steer,
            keys: car.keys,
            gear: car.gear,
            lights: car.lights,
            map,
            look: car.look,
            limits: car.limits,
            boost: car.boost,
            engaged: car.engaged,
            shifting: car.is_shifting(),
            clutch: car.clutch,
            front_torque: car.front_torque,
            ping,
            points: car.points(),
            soft: car.soft_state(),
        }
    }
}

fn packet(kind: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(STATE_LEN);
    out.extend(MAGIC);
    out.push(kind);
    out
}

pub fn encode(s: &Snapshot) -> Vec<u8> {
    let mut out = packet(STATE);
    out.push(s.car as u8);
    out.extend(s.tick.to_le_bytes());
    out.extend(s.steer.to_le_bytes());
    out.extend([s.keys, s.gear | s.lights as u8 * LIT, s.map, s.look.model, s.look.paint, s.look.wheels, s.limits, (s.boost * 255.0) as u8]);
    out.extend([s.engaged | s.shifting as u8 * LIT | s.clutch as u8 * CLUTCH, (s.front_torque * 4.0) as u8, (s.ping * 500.0) as u8]);
    for v in s.points[0].to_array() {
        out.extend(v.to_le_bytes());
    }
    // Écarts au premier nœud, en millimètres
    for p in s.points {
        for v in (p - s.points[0]).to_array() {
            out.extend(((v * 1000.0) as i16).to_le_bytes());
        }
    }
    if let Some(soft) = &s.soft {
        encode_soft(soft, &s.points, &mut out);
    }
    out
}

/// Écarts plus petits que celui-ci : invisibles, ils ne sont pas envoyés.
const SLIGHT: f32 = 0.0015;
/// Pas des grands écarts, en millimètres : ils tiennent aussi sur un octet.
const COARSE: f32 = 7.0;

/// Carrosserie détaillée : roues arrachées, moteur, place des morceaux ouverts, axes des roues, puis écart des
/// nœuds en millimètres, sur zéro, un ou deux octets par axe selon leur ampleur. Une voiture intacte tient en quelques octets.
fn encode_soft(s: &SoftState, points: &[Vec3; POINTS], out: &mut Vec<u8>) {
    let short = |v: f32| ((v * 32767.0) as i16).to_le_bytes();
    out.extend([(0..4).map(|w| (s.lost[w] as u8) << w).sum(), (s.health * 255.0) as u8]);
    for p in &s.place[1..] {
        out.push(p.map_or(0, |p| 1 + p.loose as u8));
        if let Some(p) = p {
            p.at.to_array().iter().for_each(|v| out.extend(v.to_le_bytes()));
            p.turn.to_array().iter().for_each(|v| out.extend(short(*v)));
        }
    }
    s.axles.iter().flat_map(|a| a.to_array()).for_each(|v| out.extend(short(v)));
    // Une roue arrachée peut être loin de la voiture
    for w in (0..4).filter(|w| s.lost[*w]) {
        points[POINTS - 4 + w].to_array().iter().for_each(|v| out.extend(v.to_le_bytes()));
    }
    out.push(s.delta.len() as u8);
    let size = |d: &Vec3| match d.abs().max_element() {
        m if m < SLIGHT => 0u8,
        m if m < 0.127 => 1,
        m if m < 0.127 * COARSE => 2,
        _ => 3,
    };
    out.extend(s.delta.chunks(4).map(|c| c.iter().enumerate().map(|(k, d)| size(d) << (2 * k)).sum::<u8>()));
    for d in &s.delta {
        for v in d.to_array().map(|v| v * 1000.0) {
            match size(d) {
                0 => {}
                1 => out.push(v.round() as i8 as u8),
                2 => out.push((v / COARSE).round() as i8 as u8),
                _ => out.extend((v as i16).to_le_bytes()),
            }
        }
    }
}

/// Lit `encode_soft` ; rien si la suite d'octets n'est pas exactement celle attendue.
fn decode_soft(b: &[u8], points: &mut [Vec3; POINTS]) -> Option<SoftState> {
    let mut at = 0;
    let mut take = |n: usize| {
        at += n;
        b.get(at - n..at)
    };
    let short = |b: &[u8]| i16::from_le_bytes([b[0], b[1]]) as f32;
    let head = take(2)?;
    let mut s = SoftState { lost: std::array::from_fn(|w| head[0] >> w & 1 != 0), health: head[1] as f32 / 255.0, ..Default::default() };
    for part in 1..PARTS {
        let kind = take(1)?[0];
        if kind > 0 {
            let at = vector(take(12)?, 0)?;
            let q = take(8)?;
            let turn = Quat::from_xyzw(short(q), short(&q[2..]), short(&q[4..]), short(&q[6..])) / 32767.0;
            s.place[part] = (turn.length() > 0.5).then(|| soft::Place { loose: kind == 2, at, turn: turn.normalize() });
        }
    }
    for axle in &mut s.axles {
        let a = take(6)?;
        *axle = (vec3(short(a), short(&a[2..]), short(&a[4..])) / 32767.0).try_normalize()?;
    }
    for w in 0..4 {
        if s.lost[w] {
            points[POINTS - 4 + w] = vector(take(12)?, 0)?;
        }
    }
    let count = take(1)?[0] as usize;
    let sizes = take(count.div_ceil(4))?;
    for i in 0..count {
        s.delta.push(match sizes[i / 4] >> (2 * (i % 4)) & 3 {
            0 => Vec3::ZERO,
            size @ 1..=2 => Vec3::from_array(take(3)?.first_chunk::<3>()?.map(|v| v as i8 as f32 / 1000.0)) * if size == 2 { COARSE } else { 1.0 },
            _ => {
                let d = take(6)?;
                vec3(short(d), short(&d[2..]), short(&d[4..])) / 1000.0
            }
        });
    }
    (at == b.len()).then_some(s)
}

/// Les octets viennent du réseau : tout modèle inconnu est refusé.
fn look(b: &[u8]) -> Option<Look> {
    let &[model, paint, wheels] = b else { return None };
    ((model as usize) < SPECS.len()).then_some(Look { model, paint, wheels })
}

fn word(b: &[u8], i: usize) -> [u8; 4] {
    [b[i], b[i + 1], b[i + 2], b[i + 3]]
}

fn float(b: &[u8], i: usize) -> f32 {
    f32::from_le_bytes(word(b, i))
}

fn vector(b: &[u8], i: usize) -> Option<Vec3> {
    let v = vec3(float(b, i), float(b, i + 4), float(b, i + 8));
    (v.is_finite() && v.length() < 1e5).then_some(v)
}

fn known_map(m: u8) -> Option<u8> {
    ((m as usize) < MAPS.len()).then_some(m)
}

fn decode(b: &[u8]) -> Option<Snapshot> {
    if b.len() < STATE_LEN || b[4] as usize >= MAX_PLAYERS {
        return None;
    }
    let origin = vector(b, HEADER)?;
    let mm = |i: usize| i16::from_le_bytes([b[i], b[i + 1]]) as f32 / 1000.0;
    let mut points = std::array::from_fn(|p| {
        let i = HEADER + 12 + p * 6;
        origin + vec3(mm(i), mm(i + 2), mm(i + 4))
    });
    let soft = if b.len() > STATE_LEN { Some(decode_soft(&b[STATE_LEN..], &mut points)?) } else { None };
    Some(Snapshot {
        points,
        soft,
        car: b[4] as usize,
        tick: u32::from_le_bytes(word(b, 5)),
        steer: Some(float(b, 9)).filter(|s| s.abs() < 2.0)?,
        keys: b[13],
        gear: (b[14] & !LIT).min(REVERSE),
        lights: b[14] & LIT != 0,
        map: known_map(b[15])?,
        look: look(&b[16..19])?,
        limits: b[19],
        boost: b[20] as f32 / 255.0,
        engaged: (b[21] & !(LIT | CLUTCH)).min(REVERSE - 1),
        clutch: b[21] & CLUTCH != 0,
        shifting: b[21] & LIT != 0,
        front_torque: b[22] as f32 / 4.0,
        ping: b[23] as f32 / 500.0,
    })
}

/// Objets déplacés par un joueur : circuit et tick, puis rang, état, position et orientation de chacun.
pub fn encode_props(from: usize, map: u8, tick: u32, items: &[Moved]) -> Vec<Vec<u8>> {
    let pack = |items: &[Moved]| {
        let mut out = packet(PROPS);
        out.extend([from as u8, map]);
        out.extend(tick.to_le_bytes());
        for m in items {
            out.extend(m.id.to_le_bytes());
            out.push(m.touched as u8 * TOUCHED | m.home as u8 * HOME);
            m.place.pos.to_array().iter().for_each(|v| out.extend(v.to_le_bytes()));
            m.place.rot.to_array().iter().for_each(|v| out.extend(((v * 32767.0) as i16).to_le_bytes()));
        }
        out
    };
    items.chunks(PROPS_MAX).map(pack).collect()
}

fn decode_props(b: &[u8]) -> Option<News> {
    let (head, items) = b.split_at_checked(PROPS_HEAD)?;
    let item = |b: &[u8]| {
        let short = |i: usize| i16::from_le_bytes([b[i], b[i + 1]]) as f32 / 32767.0;
        let rot = Quat::from_xyzw(short(15), short(17), short(19), short(21));
        let place = Place { pos: vector(b, 3)?, rot: rot.normalize() };
        (rot.length() > 0.5).then_some(Moved { id: u16::from_le_bytes([b[0], b[1]]), place, touched: b[2] & TOUCHED != 0, home: b[2] & HOME != 0 })
    };
    if items.len() % PROP_LEN != 0 || head[4] as usize > HOST {
        return None;
    }
    let items = items.chunks_exact(PROP_LEN).map(item).collect::<Option<_>>()?;
    Some(News::Props { from: head[4] as usize, map: known_map(head[5])?, tick: u32::from_le_bytes(word(head, 6)), items })
}

/// Demande d'entrée, répétée pendant toute la partie ; `stamp` revient tel quel et mesure l'aller-retour.
pub fn join(stamp: u32) -> Vec<u8> {
    let mut out = packet(JOIN);
    out.extend(stamp.to_le_bytes());
    out
}

/// Choc donné à un autre joueur : élan transmis, et point touché par rapport au centre de sa voiture.
pub fn blow(to: usize, impulse: Vec3, at: Vec3) -> Vec<u8> {
    let mut out = packet(BLOW);
    out.push(to as u8);
    impulse.to_array().iter().chain(&at.to_array()).for_each(|v| out.extend(v.to_le_bytes()));
    out
}

/// Élan maximal accepté d'un choc reçu, en N·s par tick : au-delà, le paquet est faux.
const HARDEST: f32 = 80_000.0;

/// Ce qu'un paquet apprend à celui qui le reçoit.
pub enum News {
    Join { stamp: u32 },
    Welcome { you: usize, map: u8, night: bool, stamp: u32 },
    Car(Box<Snapshot>),
    Props { from: usize, map: u8, tick: u32, items: Vec<Moved> },
    /// `with` : joueur visé à l'aller, joueur qui a heurté au retour.
    Blow { with: usize, impulse: Vec3, at: Vec3 },
}

/// Rien si le paquet vient d'ailleurs ou n'est pas valide.
pub fn read(b: &[u8]) -> Option<News> {
    let rest = b.strip_prefix(MAGIC)?;
    match (*rest.first()?, rest.len()) {
        (JOIN, 5) => Some(News::Join { stamp: u32::from_le_bytes(word(b, 4)) }),
        (WELCOME, 7) => {
            let you = Some(b[4] as usize).filter(|y| *y < MAX_PLAYERS)?;
            Some(News::Welcome { you, map: known_map(b[5] & !LIT)?, night: b[5] & LIT != 0, stamp: u32::from_le_bytes(word(b, 6)) })
        }
        (STATE, _) => decode(b).map(|s| News::Car(Box::new(s))),
        (PROPS, _) => decode_props(b),
        (BLOW, 26) => {
            let (with, impulse, at) = (b[4] as usize, vector(b, 5)?, vector(b, 17)?);
            (with < MAX_PLAYERS && impulse.length() < HARDEST && at.length() < 10.0).then_some(News::Blow { with, impulse, at })
        }
        _ => None,
    }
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
    // Un paquet réveille l'hôte aussitôt ; l'attente ne sert qu'à faire le ménage sans nouvelles.
    socket.set_read_timeout(Some(Duration::from_millis(5)))?;
    std::thread::spawn(move || serve(socket));
    Ok(())
}

/// Un objet renversé retrouve sa place après ce délai, si personne n'est dans les parages.
const TIDY: Duration = Duration::from_secs(25);
const CLEAR: f32 = 70.0;
/// Retours en place annoncés pendant ce délai.
const RETURNING: Duration = Duration::from_secs(4);

struct Client {
    addr: SocketAddr,
    heard: Instant,
    /// Centre de sa voiture, une fois connue.
    at: Option<Vec3>,
}

/// Objet qui n'est plus à sa place, et joueur qui l'a déplacé en dernier.
struct Stray {
    place: Place,
    owner: usize,
    updated: Instant,
    touched: Option<Instant>,
}

/// Partie vue par l'hôte : il transmet, sans rien calculer des voitures.
struct Host {
    map: u8,
    clients: [Option<Client>; MAX_PLAYERS],
    strays: HashMap<u16, Stray>,
    returning: HashMap<u16, Instant>,
    turn: usize,
}

impl Host {
    /// Retient les objets que ce joueur a le droit de déplacer, et rend ceux-là.
    fn accept(&mut self, slot: usize, items: Vec<Moved>, now: Instant) -> Vec<Moved> {
        let recent = |t: Instant, ms: u64| now.duration_since(t) < Duration::from_millis(ms);
        let count = track::get(self.map).props.len();
        let mut allowed = |m: &Moved| {
            if m.id as usize >= count {
                return false;
            }
            if let Some(s) = self.strays.get(&m.id).filter(|s| s.owner != slot) {
                // Le premier qui touche un objet le garde tant qu'il le touche.
                let free = if m.touched { !s.touched.is_some_and(|t| recent(t, 300)) } else { !recent(s.updated, 500) };
                if !free {
                    return false;
                }
            }
            if m.home {
                self.strays.remove(&m.id);
                self.returning.insert(m.id, now);
            } else {
                let before = self.strays.get(&m.id).filter(|s| s.owner == slot).and_then(|s| s.touched);
                self.strays.insert(m.id, Stray { place: m.place, owner: slot, updated: now, touched: if m.touched { Some(now) } else { before } });
                self.returning.remove(&m.id);
            }
            true
        };
        items.into_iter().filter(|m| allowed(m)).collect()
    }

    /// Remet en place ce qui traîne loin de tout le monde.
    fn tidy(&mut self, now: Instant) {
        let props = &track::get(self.map).props;
        let cars: Vec<Vec3> = self.clients.iter().flatten().filter_map(|c| c.at).collect();
        let alone = |p: Vec3| !cars.iter().any(|c| c.distance(p) < CLEAR);
        let back: Vec<u16> = self.strays.iter().filter(|(id, s)| now.duration_since(s.updated) > TIDY && alone(s.place.pos) && alone(props[**id as usize].home.pos)).map(|(id, _)| *id).collect();
        for id in back {
            self.strays.remove(&id);
            self.returning.insert(id, now);
        }
        self.returning.retain(|_, t| now.duration_since(*t) < RETURNING);
    }

    /// Objets au repos à rappeler à un joueur, à tour de rôle : il a pu arriver après, ou perdre un paquet.
    fn reminders(&self, slot: usize, now: Instant) -> Vec<Moved> {
        const MOST: usize = 12;
        let props = &track::get(self.map).props;
        let still = self.strays.iter().filter(|(_, s)| s.owner != slot && now.duration_since(s.updated) > Duration::from_millis(1200));
        let mut all: Vec<Moved> = still.map(|(id, s)| Moved { id: *id, place: s.place, touched: false, home: false }).collect();
        all.extend(self.returning.keys().map(|id| Moved { id: *id, place: props[*id as usize].home, touched: false, home: true }));
        all.sort_unstable_by_key(|m| m.id);
        let from = self.turn.wrapping_mul(MOST);
        (0..all.len().min(MOST)).map(|k| all[from.wrapping_add(k) % all.len()]).collect()
    }
}

fn serve(socket: UdpSocket) {
    let mut host = Host { map: HOST_MAP.load(Ordering::Relaxed), clients: Default::default(), strays: HashMap::new(), returning: HashMap::new(), turn: 0 };
    let mut chores = Instant::now();
    let mut buf = [0; 1500];
    loop {
        let got = socket.recv_from(&mut buf);
        let now = Instant::now();
        let wanted = HOST_MAP.load(Ordering::Relaxed);
        if wanted != host.map {
            (host.map, host.strays, host.returning) = (wanted, HashMap::new(), HashMap::new());
            host.clients.iter_mut().flatten().for_each(|c| c.at = None);
        }
        if let Ok((n, from)) = got {
            handle(&mut host, &socket, &mut buf[..n], from, now);
        }
        if now.duration_since(chores) < Duration::from_millis(50) {
            continue;
        }
        chores = now;
        for client in &mut host.clients {
            if client.as_ref().is_some_and(|c| now.duration_since(c.heard) > Duration::from_secs(3)) {
                *client = None;
            }
        }
        host.tidy(now);
        host.turn = host.turn.wrapping_add(1);
        for (slot, client) in host.clients.iter().enumerate() {
            let Some(client) = client else { continue };
            for packet in encode_props(HOST, host.map, 0, &host.reminders(slot, now)) {
                let _ = socket.send_to(&packet, client.addr);
            }
        }
    }
}

fn handle(host: &mut Host, socket: &UdpSocket, data: &mut [u8], from: SocketAddr, now: Instant) {
    let Some(news) = read(data) else { return };
    let known = host.clients.iter().position(|c| c.as_ref().is_some_and(|c| c.addr == from));
    if let News::Join { stamp } = news {
        let Some(slot) = known.or_else(|| host.clients.iter().position(|c| c.is_none())) else { return };
        host.clients[slot].get_or_insert(Client { addr: from, heard: now, at: None }).heard = now;
        let mut out = packet(WELCOME);
        out.extend([slot as u8, host.map | HOST_NIGHT.load(Ordering::Relaxed) as u8 * LIT]);
        out.extend(stamp.to_le_bytes());
        let _ = socket.send_to(&out, from);
        return;
    }
    let Some(slot) = known else { return };
    let others = |host: &Host, packet: &[u8]| {
        for (_, c) in host.clients.iter().enumerate().filter(|(id, _)| *id != slot) {
            let _ = c.as_ref().map(|c| socket.send_to(packet, c.addr));
        }
    };
    match news {
        News::Car(s) if s.map == host.map => {
            if let Some(c) = &mut host.clients[slot] {
                (c.heard, c.at) = (now, Some(s.points[0]));
            }
            data[4] = slot as u8;
            others(host, data);
        }
        News::Props { map, tick, items, .. } if map == host.map => {
            let items = host.accept(slot, items, now);
            encode_props(slot, map, tick, &items).iter().for_each(|p| others(host, p));
        }
        News::Blow { with, .. } => {
            if let Some(c) = host.clients[with].as_ref().filter(|_| with != slot) {
                data[4] = slot as u8;
                let _ = socket.send_to(data, c.addr);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::{Sim, TICK};
    use crate::track::TRACK;

    #[test]
    fn packets_come_back_identical_and_garbage_is_refused() {
        let mut sim = Sim::new(&TRACK, 1);
        sim.spawn_at_start(0, Look { model: 2, paint: 3, wheels: 1 });
        (0..(0.5 / TICK) as u32).for_each(|_| sim.tick());
        let car = sim.cars[0].as_ref().unwrap();
        let s = Snapshot { lights: true, gear: 2, clutch: true, ..Snapshot::of(car, 5, 77, 1, 0.084) };
        let Some(News::Car(d)) = read(&encode(&s)) else { panic!() };
        assert_eq!((d.car, d.tick, d.map, d.look, d.gear, d.lights, d.clutch, d.shifting), (5, 77, 1, s.look, 2, true, true, false));
        assert!((d.ping - 0.084).abs() < 0.003 && d.points.iter().zip(&s.points).all(|(a, b)| a.distance(*b) < 0.003));
        // Circuit, modèle ou longueur impossibles
        for (at, value) in [(15, 99), (16, 200), (4, 8), (0, b'X')] {
            let mut bad = encode(&s);
            bad[at] = value;
            assert!(read(&bad).is_none());
        }
        assert!(read(&encode(&s)[..60]).is_none() && read(b"MBG").is_none() && read(b"").is_none());
        assert!(read(&blow(1, Vec3::splat(f32::NAN), Vec3::ZERO)).is_none() && read(&blow(1, Vec3::X * 9e4, Vec3::ZERO)).is_none());
        assert!(matches!(read(&blow(1, Vec3::X * 9e3, Vec3::Y)), Some(News::Blow { with: 1, .. })));
        let moved = |id: u16| Moved { id, place: Place { pos: vec3(1.5, 2.0, -300.25), rot: Quat::from_rotation_y(0.7) }, touched: id % 2 == 0, home: id == 3 };
        let sent: Vec<Moved> = (0..120).map(moved).collect();
        let packets = encode_props(3, 1, 1234, &sent);
        assert!(packets.len() == 3 && packets.iter().all(|p| p.len() < 1300));
        let mut back = Vec::new();
        for p in &packets {
            let Some(News::Props { from: 3, map: 1, tick: 1234, items }) = read(p) else { panic!() };
            back.extend(items);
        }
        assert!(sent.iter().zip(&back).all(|(a, b)| (a.id, a.touched, a.home, a.place.pos) == (b.id, b.touched, b.home, b.place.pos) && a.place.rot.dot(b.place.rot) > 0.99999));
        assert!(read(&packets[0][..40]).is_none());
    }

    #[test]
    fn a_wrecked_car_travels_whole_in_one_packet() {
        use crate::physics::Obb;
        let wall = Obb::new(vec3(0.7, 1.0, 9.0), vec3(1.6, 4.0, 1.0), glam::Mat3::IDENTITY);
        let mut sim = Sim::new(crate::track::Track::flat(vec![wall]), 1);
        sim.drop_at(0, Vec3::ZERO, Vec3::Z);
        let intact = {
            let car = sim.cars[0].as_mut().unwrap();
            car.look.model = 4;
            car.set_physics(2);
            encode(&Snapshot::of(car, 0, 1, 0, 0.0)).len()
        };
        sim.cars[0].as_mut().unwrap().throw(Vec3::Z * 40.0);
        let mut largest = 0;
        for tick in 0..240 {
            sim.tick();
            let s = Snapshot::of(sim.cars[0].as_ref().unwrap(), 0, tick, 0, 0.0);
            let sent = encode(&s);
            largest = largest.max(sent.len());
            let Some(News::Car(d)) = read(&sent) else { panic!("tick {tick}") };
            let (a, b) = (s.soft.unwrap(), d.soft.unwrap());
            assert!(a.delta.iter().zip(&b.delta).all(|(a, b)| a.distance(*b) < 0.007) && a.lost == b.lost);
            assert!(a.place.iter().zip(&b.place).all(|(a, b)| a.is_some() == b.is_some() && a.zip(*b).is_none_or(|(a, b)| a.loose == b.loose && a.at.distance(b.at) < 1e-3 && a.turn.dot(b.turn).abs() > 0.9999)));
            assert!(s.points.iter().zip(&d.points).all(|(a, b)| a.distance(*b) < 0.004));
            assert!(read(&sent[..sent.len() - 1]).is_none());
        }
        let car = sim.cars[0].as_ref().unwrap().soft_state().unwrap();
        println!("paquet : {intact} octets intacte, {largest} au plus ; détachés {:?}, roues {:?}", car.place.map(|p| p.is_some_and(|p| p.loose)), car.lost);
        assert!(intact < 420 && largest < 1400 && car.place.iter().flatten().count() > 0);
    }

    #[test]
    fn host_lets_the_first_to_touch_keep_a_prop_then_puts_it_back() {
        let mut host = Host { map: 0, clients: Default::default(), strays: HashMap::new(), returning: HashMap::new(), turn: 0 };
        let home = TRACK.props[4].home;
        let there = |x: f32, touched: bool| vec![Moved { id: 4, place: Place { pos: home.pos + Vec3::X * x, ..home }, touched, home: false }];
        let t = Instant::now();
        let ms = |n: u64| t + Duration::from_millis(n);
        assert_eq!(host.accept(0, there(1.0, true), ms(0)).len(), 1);
        assert!(host.accept(1, there(2.0, true), ms(100)).is_empty()); // déjà touché par un autre
        assert_eq!(host.accept(0, there(3.0, false), ms(200)).len(), 1); // il roule sur son élan
        assert!(host.accept(1, there(4.0, false), ms(400)).is_empty());
        assert_eq!(host.accept(1, there(5.0, true), ms(450)).len(), 1); // touché à son tour
        assert!(host.accept(1, vec![Moved { id: 60_000, ..there(0.0, true)[0] }], ms(460)).is_empty());
        // Rappelé aux autres une fois au repos, pas à celui qui l'a déplacé
        assert!(host.reminders(0, ms(500)).is_empty() && host.reminders(0, ms(3000)).len() == 1 && host.reminders(1, ms(3000)).is_empty());
        host.clients[0] = Some(Client { addr: "127.0.0.1:9".parse().unwrap(), heard: t, at: Some(home.pos) });
        host.tidy(ms(40_000));
        assert_eq!(host.strays.len(), 1); // quelqu'un est là
        host.clients[0] = None;
        host.tidy(ms(40_000));
        let back = host.reminders(1, ms(40_100));
        assert!(host.strays.is_empty() && back.len() == 1 && back[0].home && back[0].place == home);
        host.tidy(ms(50_000));
        assert!(host.reminders(1, ms(50_000)).is_empty());
    }
}
