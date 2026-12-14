//! Presse-papiers et boîte de dialogue, appelés directement dans Windows.

use std::ffi::c_void;

#[link(name = "user32")]
unsafe extern "system" {
    fn OpenClipboard(owner: *mut c_void) -> i32;
    fn CloseClipboard() -> i32;
    fn GetClipboardData(format: u32) -> *mut c_void;
    fn MessageBoxW(owner: *mut c_void, text: *const u16, title: *const u16, kind: u32) -> i32;
}
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GlobalLock(memory: *mut c_void) -> *mut c_void;
    fn GlobalUnlock(memory: *mut c_void) -> i32;
    fn GlobalSize(memory: *mut c_void) -> usize;
}

/// Texte copié par le joueur.
pub fn clipboard() -> Option<String> {
    const UNICODE: u32 = 13;
    // Le bloc rendu par Windows n'est lu que verrouillé, presse-papiers ouvert, et dans sa taille annoncée.
    unsafe {
        if OpenClipboard(std::ptr::null_mut()) == 0 {
            return None;
        }
        let memory = GetClipboardData(UNICODE);
        let data = if memory.is_null() { std::ptr::null_mut() } else { GlobalLock(memory) };
        let text = (!data.is_null()).then(|| {
            let all = std::slice::from_raw_parts(data as *const u16, GlobalSize(memory) / 2);
            let end = all.iter().position(|c| *c == 0).unwrap_or(all.len());
            let text = String::from_utf16_lossy(&all[..end]);
            GlobalUnlock(memory);
            text
        });
        CloseClipboard();
        text
    }
}

/// Message d'erreur quand aucune image ne peut être affichée.
pub fn alert(title: &str, text: &str) {
    const ERROR: u32 = 0x10;
    let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let (text, title) = (wide(text), wide(title));
    unsafe { MessageBoxW(std::ptr::null_mut(), text.as_ptr(), title.as_ptr(), ERROR) };
}
