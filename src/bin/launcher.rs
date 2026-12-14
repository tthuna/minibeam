//! Lanceur : liste les versions publiées, les installe, les supprime et démarre le jeu.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[cfg(debug_assertions)]
#[allow(dead_code)]
#[path = "../dev.rs"]
mod dev;
#[path = "../ui.rs"]
mod ui;

use macroquad::prelude::*;
use std::fs;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc::{channel, Sender};
use ui::{Ui, DIM, YELLOW};

/// Publications GitHub, remplies par tools/publish.py.
const SOURCE: &str = "https://github.com/tthuna/minibeam/releases";
const EXE: &str = "MiniBeam.exe";
/// À augmenter à chaque changement du lanceur : les anciens se remplacent d'eux-mêmes.
const LAUNCHER: u32 = 3;
const LAUNCHER_EXE: &str = "MiniBeam-Launcher.exe";
/// Passé au lanceur fraîchement remplacé, pour ne jamais tourner en boucle.
const UPDATED: &str = "--updated";
const VISIBLE: usize = 5;

/// Enregistre l'image en cours puis quitte (captures automatiques).
#[cfg(debug_assertions)]
fn capture(path: &str) {
    unsafe { get_internal_gl().flush() };
    get_screen_data().export_png(path);
    std::process::exit(0);
}

/// Trois nombres, puis la lettre de révision : 0 sans lettre, 1 pour « a », 2 pour « b »...
type Id = [u32; 4];

struct Version {
    id: Id,
    /// Vide et nul pour une version installée mais absente de la liste en ligne.
    size: u64,
    date: String,
    notes: String,
}

enum Event {
    List(Result<String, String>),
    Installed(Id, Result<(), String>),
    Replaced(Result<(), String>),
}

fn label(id: Id) -> String {
    let letter = char::from_digit(id[3] + 9, 36).filter(|_| id[3] > 0);
    format!("{}.{}.{}{}", id[0], id[1], id[2], letter.map(String::from).unwrap_or_default())
}

/// Trois nombres et au plus une lettre minuscule : le texte vient du réseau et finit dans un chemin de fichier.
fn parse_id(s: &str) -> Option<Id> {
    let letter = s.chars().last().filter(char::is_ascii_lowercase);
    let numbers = if letter.is_some() { &s[..s.len() - 1] } else { s };
    let mut parts: Vec<u32> = numbers.split('.').map(|n| n.parse().ok()).collect::<Option<_>>()?;
    parts.push(letter.map_or(0, |c| c as u32 - 'a' as u32 + 1));
    parts.try_into().ok()
}

/// Une version par ligne : « 0.3.0 46429184 2026-12-12 Notes libres ».
fn parse_list(text: &str) -> Vec<Version> {
    let line = |l: &str| {
        let mut w = l.trim().splitn(4, ' ');
        let (id, size) = (parse_id(w.next()?)?, w.next()?.parse().ok()?);
        Some(Version { id, size, date: w.next()?.into(), notes: w.next().unwrap_or_default().into() })
    };
    let mut list: Vec<_> = text.lines().filter_map(line).collect();
    list.sort_by(|a, b| b.id.cmp(&a.id));
    list
}

/// Numéro et taille du dernier lanceur : ligne « launcher 2 1339392 ... ».
fn parse_launcher(text: &str) -> Option<(u32, u64)> {
    let mut w = text.lines().find_map(|l| l.strip_prefix("launcher "))?.split_whitespace();
    Some((w.next()?.parse().ok()?, w.next()?.parse().ok()?))
}

fn source() -> String {
    #[cfg(debug_assertions)]
    if let Ok(s) = std::env::var("MINIBEAM_SOURCE") {
        return s;
    }
    SOURCE.into()
}

fn folder() -> PathBuf {
    #[cfg(debug_assertions)]
    if let Some(d) = std::env::var_os("MINIBEAM_DIR") {
        return d.into();
    }
    PathBuf::from(std::env::var_os("LOCALAPPDATA").unwrap_or_default()).join("MiniBeam").join("versions")
}

/// curl est fourni avec Windows 10 et 11 ; chemin complet pour ne pas lancer un homonyme.
fn curl(url: &str, extra: &[&std::ffi::OsStr]) -> Result<Vec<u8>, String> {
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let root = std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".into());
    let protocols = if cfg!(debug_assertions) { "=http,https" } else { "=https" };
    let out = Command::new(format!("{root}\\System32\\curl.exe"))
        .args(["--fail", "--location", "--silent", "--show-error", "--proto", protocols, "--proto-redir", protocols])
        .args(["--connect-timeout", "10", "--speed-limit", "1000", "--speed-time", "20"])
        .args(extra)
        .arg(url)
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| format!("curl introuvable : {e}"))?;
    if out.status.success() {
        return Ok(out.stdout);
    }
    Err(String::from_utf8_lossy(&out.stderr).trim().into())
}

fn part(dir: &Path, id: Id) -> PathBuf {
    dir.join(label(id)).join(format!("{}.part", std::process::id()))
}

fn fetch(url: &str, to: &Path, size: u64) -> Result<(), String> {
    curl(url, &["--output".as_ref(), to.as_os_str()])?;
    let got = fs::metadata(to).map_err(disk)?.len();
    if got != size {
        return Err(format!("Fichier incomplet : {got} octets sur {size}"));
    }
    Ok(())
}

fn disk(e: std::io::Error) -> String {
    format!("Écriture impossible : {e}")
}

/// Remplace l'exe en cours : Windows interdit de l'écraser, mais pas de le renommer.
fn replace(source: &str, me: &Path, size: u64) -> Result<(), String> {
    let (new, old) = (me.with_extension("new"), me.with_extension("old"));
    let done = fetch(&format!("{source}/latest/download/{LAUNCHER_EXE}"), &new, size).and_then(|_| {
        fs::rename(me, &old).map_err(disk)?;
        fs::rename(&new, me).map_err(|e| {
            let _ = fs::rename(&old, me);
            disk(e)
        })
    });
    if done.is_err() {
        let _ = fs::remove_file(&new);
    }
    done
}

fn install(source: &str, dir: &Path, id: Id, size: u64) -> Result<(), String> {
    let (home, part) = (dir.join(label(id)), part(dir, id));
    fs::create_dir_all(&home).map_err(disk)?;
    // Restes d'un téléchargement interrompu ; un fichier en cours d'écriture refuse la suppression.
    for old in fs::read_dir(&home).map_err(disk)?.flatten().filter(|f| f.path().extension().is_some_and(|e| e == "part")) {
        let _ = fs::remove_file(old.path());
    }
    let url = format!("{source}/download/v{}/{EXE}", label(id));
    let done = fetch(&url, &part, size).and_then(|_| fs::rename(&part, home.join(EXE)).map_err(disk));
    if done.is_err() {
        let _ = fs::remove_file(&part);
        let _ = fs::remove_dir(&home); // seulement si vide
    }
    done
}

fn installed(dir: &Path) -> Vec<Id> {
    let entries = fs::read_dir(dir).into_iter().flatten().flatten();
    entries.filter(|e| e.path().join(EXE).is_file()).filter_map(|e| parse_id(e.file_name().to_str()?)).collect()
}

fn remove(dir: &Path, id: Id) -> Result<(), String> {
    let home = dir.join(label(id));
    // L'exe d'abord : s'il tourne, Windows refuse et la version reste entière.
    fs::remove_file(home.join(EXE)).map_err(|e| format!("Suppression impossible, ferme d'abord le jeu : {e}"))?;
    let _ = fs::remove_dir_all(home);
    Ok(())
}

fn refresh(tx: &Sender<Event>) {
    let tx = tx.clone();
    std::thread::spawn(move || {
        let text = curl(&format!("{}/latest/download/versions.txt", source()), &["--max-time".as_ref(), "20".as_ref()]);
        let _ = tx.send(Event::List(text.map(|t| String::from_utf8_lossy(&t).into_owned())));
    });
}

/// Rectangle cliquable ; renvoie (survolé, cliqué).
fn button(x: f32, y: f32, w: f32, h: f32, fill: Color) -> (bool, bool) {
    let k = Ui::scale();
    draw_rectangle(x * k, y * k, w * k, h * k, fill);
    let over = Rect::new(x * k, y * k, w * k, h * k).contains(mouse_position().into());
    (over, over && is_mouse_button_pressed(MouseButton::Left))
}

fn window() -> Conf {
    Conf {
        window_title: "MiniBeam - Lanceur".into(),
        window_width: 900,
        window_height: 648,
        sample_count: 4,
        ..Default::default()
    }
}

#[macroquad::main(window)]
async fn main() {
    const SOFT: Color = Color::new(1.0, 1.0, 1.0, 0.07);
    const INK: Color = Color::new(0.03, 0.05, 0.10, 1.0);
    let (ui, dir) = (Ui::new(), folder());
    let (tx, rx) = channel();
    refresh(&tx);
    let mut list: Vec<Version> = Vec::new();
    let mut local = installed(&dir);
    let (mut online, mut status) = (false, "Recherche de mises à jour...".to_string());
    let (mut selected, mut first) = (0usize, 0usize);
    let mut busy: Option<(Id, u64)> = None;
    // Remplacement du lanceur : en cours, puis inutile ou déjà tenté.
    let (mut replacing, mut settled) = (false, std::env::args().any(|a| a == UPDATED));
    if cfg!(debug_assertions) && std::env::var_os("MINIBEAM_SOURCE").is_none() {
        settled = true; // `cargo run` ne doit pas se faire remplacer par la version publiée
    }
    let me = std::env::current_exe().unwrap_or_default();
    loop {
        let mut play = None;
        for event in rx.try_iter() {
            match event {
                Event::List(Ok(text)) => {
                    (list, online, status, selected) = (parse_list(&text), true, String::new(), 0);
                    let _ = fs::remove_file(me.with_extension("old")); // laissé par un remplacement
                    if let Some((_, size)) = parse_launcher(&text).filter(|l| l.0 > LAUNCHER && !settled && busy.is_none()) {
                        (replacing, settled, status) = (true, true, "Mise à jour du lanceur...".into());
                        let (tx, me) = (tx.clone(), me.clone());
                        std::thread::spawn(move || {
                            let _ = tx.send(Event::Replaced(replace(&source(), &me, size)));
                        });
                    }
                }
                Event::Replaced(done) => {
                    replacing = false;
                    match done.and_then(|_| Command::new(&me).arg(UPDATED).spawn().map_err(|e| e.to_string())) {
                        Ok(_) => return,
                        Err(e) => status = format!("Mise à jour du lanceur ratée, le jeu reste utilisable. {e}"),
                    }
                }
                Event::List(Err(e)) => status = format!("Liste en ligne indisponible. {e}"),
                Event::Installed(id, done) => {
                    busy = None;
                    local = installed(&dir);
                    match done {
                        Ok(()) => play = Some(id),
                        Err(e) => status = format!("Téléchargement raté. {e}"),
                    }
                }
            }
        }
        // Les versions installées restent jouables hors ligne ou après retrait de la liste.
        for id in &local {
            if !list.iter().any(|v| v.id == *id) {
                list.push(Version { id: *id, size: 0, date: String::new(), notes: "Installée sur ce PC".into() });
                list.sort_by(|a, b| b.id.cmp(&a.id));
            }
        }
        list.retain(|v| v.size > 0 || local.contains(&v.id));

        clear_background(Color::new(0.02, 0.035, 0.07, 1.0));
        let k = Ui::scale();
        ui.text(&ui.bold, "MINIBEAM", (48.0, 92.0), 78.0, 0.0, WHITE);
        ui.text(&ui.medium, "Même version pour tous les joueurs d'une partie", (52.0, 124.0), 22.0, 0.0, YELLOW);
        if button(790.0, 52.0, 160.0, 44.0, SOFT).1 && busy.is_none() && !replacing {
            status = "Recherche de mises à jour...".into();
            refresh(&tx);
        }
        ui.text(&ui.bold, "Actualiser", (870.0, 82.0), 24.0, 0.5, WHITE);

        let last = list.len().saturating_sub(1);
        selected = (selected + is_key_pressed(KeyCode::Down) as usize).saturating_sub(is_key_pressed(KeyCode::Up) as usize).min(last);
        let wheel = mouse_wheel().1;
        first = (first + (wheel < 0.0) as usize).saturating_sub((wheel > 0.0) as usize).min(list.len().saturating_sub(VISIBLE));
        if is_key_pressed(KeyCode::Down) || is_key_pressed(KeyCode::Up) {
            first = first.clamp((selected + 1).saturating_sub(VISIBLE), selected);
        }
        let mut delete = None;
        for (row, (i, v)) in list.iter().enumerate().skip(first).take(VISIBLE).enumerate() {
            let (y, on, here) = (160.0 + row as f32 * 76.0, i == selected, local.contains(&v.id));
            let (_, clicked) = button(50.0, y, 900.0, 66.0, if on { YELLOW } else { SOFT });
            let (ink, soft) = if on { (INK, INK) } else { (WHITE, DIM) };
            ui.text(&ui.bold, &label(v.id), (70.0, y + 43.0), 34.0, 0.0, ink);
            ui.text(&ui.medium, &v.notes, (190.0, y + 30.0), 21.0, 0.0, ink);
            let state = if here { "installée" } else { "non installée" };
            let newest = if online && i == 0 { "dernière version  ·  " } else { "" };
            ui.text(&ui.medium, &format!("{newest}{state}  {}", v.date), (190.0, y + 54.0), 18.0, 0.0, soft);
            let mut deleted = false;
            if here && busy.is_none() {
                deleted = button(810.0, y + 13.0, 124.0, 40.0, Color::new(0.0, 0.0, 0.0, 0.25)).1;
                ui.text(&ui.medium, "Supprimer", (872.0, y + 40.0), 20.0, 0.5, if on { INK } else { WHITE });
            }
            if deleted {
                delete = Some(v.id);
            } else if clicked {
                selected = i;
            }
        }
        if let Some(id) = delete {
            status = remove(&dir, id).err().unwrap_or_default();
            local = installed(&dir);
        }

        if let Some((id, size)) = busy {
            let got = fs::metadata(part(&dir, id)).map_or(0, |m| m.len());
            let ratio = (got as f32 / size.max(1) as f32).min(1.0);
            draw_rectangle(50.0 * k, 570.0 * k, 900.0 * k, 70.0 * k, SOFT);
            draw_rectangle(50.0 * k, 570.0 * k, 900.0 * ratio * k, 70.0 * k, Color::new(1.0, 0.78, 0.12, 0.45));
            let text = format!("Téléchargement de {}  ·  {:.0} %", label(id), ratio * 100.0);
            ui.text(&ui.bold, &text, (500.0, 616.0), 32.0, 0.5, WHITE);
        } else if let Some(v) = list.get(selected).filter(|_| delete.is_none() && !replacing) {
            let here = local.contains(&v.id);
            let update = selected == 0 && !local.is_empty();
            let text = if here { "Jouer" } else if update { "Mettre à jour et jouer" } else { "Installer et jouer" };
            let (_, clicked) = button(50.0, 570.0, 900.0, 70.0, YELLOW);
            ui.text(&ui.bold, text, (500.0, 617.0), 36.0, 0.5, INK);
            let go = clicked || is_key_pressed(KeyCode::Enter) || is_key_pressed(KeyCode::KpEnter);
            #[cfg(debug_assertions)]
            let go = go || (dev::page() == "play" && online);
            if go && here {
                play = Some(v.id);
            } else if go {
                status.clear();
                busy = Some((v.id, v.size));
                let (tx, dir, id, size) = (tx.clone(), dir.clone(), v.id, v.size);
                std::thread::spawn(move || {
                    let _ = tx.send(Event::Installed(id, install(&source(), &dir, id, size)));
                });
            }
        }
        ui.text(&ui.medium, &status, (50.0, 680.0), 19.0, 0.0, DIM);

        if let Some(id) = play {
            let home = dir.join(label(id));
            match Command::new(home.join(EXE)).current_dir(&home).spawn() {
                Ok(_) => return,
                Err(e) => status = format!("Lancement impossible : {e}"),
            }
        }
        #[cfg(debug_assertions)]
        dev::shot();
        next_frame().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    #[test]
    fn list_is_sorted_and_rejects_hostile_lines() {
        let list = parse_list("0.2.0 10 2026-12-12 Magny-Cours\r\n../../x 5 d n\n0.10.0 7 2026-12-13\n1.2 3 d\n\n");
        assert_eq!(list.iter().map(|v| v.id).collect::<Vec<_>>(), [[0, 10, 0, 0], [0, 2, 0, 0]]);
        assert_eq!((list[1].size, list[1].notes.as_str()), (10, "Magny-Cours"));
    }

    #[test]
    fn a_letter_marks_a_revision_newer_than_the_bare_number() {
        let list = parse_list("0.5.1 1 d n\n0.5.2 1 d n\n0.5.1b 1 d n\n0.5.1bb 1 d n\n0.5.b 1 d n\n0.5.1B 1 d n\nb 1 d n\n");
        assert_eq!(list.iter().map(|v| label(v.id)).collect::<Vec<_>>(), ["0.5.2", "0.5.1b", "0.5.1"]);
        assert_eq!(parse_id("0.5.1z").map(label).as_deref(), Some("0.5.1z"));
    }

    #[test]
    fn launcher_line_is_read_and_is_not_a_game_version() {
        let text = "launcher 2 1339392 abc\n0.4.0 10 2026-12-12 Notes\n";
        assert_eq!(parse_launcher(text), Some((2, 1339392)));
        assert_eq!(parse_list(text).len(), 1);
        assert_eq!(parse_launcher("launcher x 3\n"), None);
        assert_eq!(parse_launcher("0.4.0 10 d n"), None);
    }

    #[test]
    fn installs_checks_size_then_removes() {
        let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let source = format!("http://{}", server.local_addr().unwrap());
        std::thread::spawn(move || {
            for mut s in server.incoming().flatten() {
                let n = s.read(&mut [0; 2048]).unwrap();
                assert!(n > 0);
                s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\njeu!").unwrap();
            }
        });
        let dir = std::env::temp_dir().join(format!("minibeam-test-{}", std::process::id()));
        assert!(install(&source, &dir, [0, 1, 0, 0], 99).unwrap_err().contains("incomplet"));
        assert!(installed(&dir).is_empty() && !dir.join("0.1.0").exists());
        install(&source, &dir, [0, 1, 0, 0], 4).unwrap();
        assert_eq!(installed(&dir), [[0, 1, 0, 0]]);
        remove(&dir, [0, 1, 0, 0]).unwrap();
        assert!(installed(&dir).is_empty());
        fs::remove_dir(&dir).unwrap();
    }
}
