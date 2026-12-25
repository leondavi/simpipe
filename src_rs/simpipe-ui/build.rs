//! Windows resources of simpipe-ui.exe: the icon that Explorer, the Start
//! menu, the taskbar and Alt+Tab show, and the version information that the
//! file's Properties and Task Manager show ("simpipe" rather than the file
//! name).
//!
//! The resources are written as a compiled resource file (`.res`) in plain
//! Rust, with no resource compiler, and handed to the MSVC linker (link.exe
//! or lld-link, which both accept `.res` files). Other targets build
//! without it.

use std::path::{Path, PathBuf};

fn main() {
    let ico = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packaging/assets/simpipe.ico");
    println!("cargo:rerun-if-changed={}", ico.display());
    println!("cargo:rerun-if-changed=build.rs");
    let var = |k: &str| std::env::var(k).unwrap_or_default();
    if var("CARGO_CFG_TARGET_OS") != "windows" || var("CARGO_CFG_TARGET_ENV") != "msvc" {
        return;
    }
    let icon = match std::fs::read(&ico) {
        Ok(d) => d,
        Err(e) => {
            println!("cargo:warning=no window icon resource: {}: {e}", ico.display());
            return;
        }
    };
    let version = var("CARGO_PKG_VERSION");
    let res = match resources(&icon, &version) {
        Ok(r) => r,
        Err(e) => {
            println!("cargo:warning=no window icon resource: {}: {e}", ico.display());
            return;
        }
    };
    let out = PathBuf::from(var("OUT_DIR")).join("simpipe-ui.res");
    std::fs::write(&out, res).expect("write the resource file");
    println!("cargo:rustc-link-arg-bins={}", out.display());
}

const RT_ICON: u16 = 3;
const RT_GROUP_ICON: u16 = 14;
const RT_VERSION: u16 = 16;
/// Language-neutral resources, found whatever the user's language.
const LANG_NEUTRAL: u16 = 0;

/// The `.res` file: every image of the `.ico` file `ico` as an icon (ids 1,
/// 2, ...), the icon group (id 1, the one Windows shows for the file), and
/// the version information (id 1) for `version` (`major.minor.patch`).
fn resources(ico: &[u8], version: &str) -> Result<Vec<u8>, String> {
    let rd16 = |o: usize| ico.get(o..o + 2).map(|b| u16::from_le_bytes([b[0], b[1]])).ok_or("truncated");
    let rd32 = |o: usize| ico.get(o..o + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).ok_or("truncated");
    if rd16(0)? != 0 || rd16(2)? != 1 {
        return Err("not an icon file".into());
    }
    let count = rd16(4)? as usize;
    if count == 0 {
        return Err("an icon file without images".into());
    }
    // A 32-bit resource file starts with an empty entry.
    let mut res = entry(0, 0, 0, &[]);
    let mut group = Vec::new();
    group.extend_from_slice(&[0, 0, 1, 0]);
    group.extend_from_slice(&(count as u16).to_le_bytes());
    for i in 0..count {
        let e = 6 + 16 * i;
        let head = ico.get(e..e + 12).ok_or("truncated")?;
        let (size, offset) = (rd32(e + 8)? as usize, rd32(e + 12)? as usize);
        let image = ico.get(offset..offset + size).ok_or("an image outside the file")?;
        let id = (i + 1) as u16;
        res.extend(entry(RT_ICON, id, 0x1010, image));
        // GRPICONDIRENTRY: the ICONDIRENTRY's first 12 bytes, then the id.
        group.extend_from_slice(head);
        group.extend_from_slice(&id.to_le_bytes());
    }
    res.extend(entry(RT_GROUP_ICON, 1, 0x1030, &group));
    res.extend(entry(RT_VERSION, 1, 0x0030, &version_info(version)));
    Ok(res)
}

/// One resource with an ordinal type and name.
fn entry(kind: u16, name: u16, flags: u16, data: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(32 + data.len() + 3);
    v.extend_from_slice(&(data.len() as u32).to_le_bytes());
    v.extend_from_slice(&32u32.to_le_bytes());
    for w in [0xFFFF, kind, 0xFFFF, name] {
        v.extend_from_slice(&u16::to_le_bytes(w));
    }
    v.extend_from_slice(&0u32.to_le_bytes()); // DataVersion
    v.extend_from_slice(&flags.to_le_bytes());
    v.extend_from_slice(&if kind == 0 { 0 } else { LANG_NEUTRAL }.to_le_bytes());
    v.extend_from_slice(&0u32.to_le_bytes()); // Version
    v.extend_from_slice(&0u32.to_le_bytes()); // Characteristics
    v.extend_from_slice(data);
    pad4(&mut v);
    v
}

fn pad4(v: &mut Vec<u8>) {
    while !v.len().is_multiple_of(4) {
        v.push(0);
    }
}

fn utf16z(s: &str) -> Vec<u8> {
    s.encode_utf16().chain([0]).flat_map(u16::to_le_bytes).collect()
}

/// A block of the version information: its key, its value (`value_len` in
/// the units the block type counts: bytes for binary, characters for text)
/// and its children, each on a 4-byte boundary.
fn block(key: &str, value: &[u8], value_len: u16, text: bool, children: &[Vec<u8>]) -> Vec<u8> {
    let mut v = vec![0, 0];
    v.extend_from_slice(&value_len.to_le_bytes());
    v.extend_from_slice(&u16::from(text).to_le_bytes());
    v.extend(utf16z(key));
    pad4(&mut v);
    v.extend_from_slice(value);
    for c in children {
        pad4(&mut v);
        v.extend_from_slice(c);
    }
    let len = v.len() as u16;
    v[..2].copy_from_slice(&len.to_le_bytes());
    v
}

/// VS_VERSIONINFO for simpipe-ui `version`.
fn version_info(version: &str) -> Vec<u8> {
    let mut n = version.split(['.', '-', '+']).map(|p| p.parse::<u16>().unwrap_or(0));
    let (a, b, c) = (n.next().unwrap_or(0), n.next().unwrap_or(0), n.next().unwrap_or(0));
    let ms = (u32::from(a) << 16) | u32::from(b);
    let ls = u32::from(c) << 16;
    let mut fixed = Vec::with_capacity(52);
    for d in [
        0xFEEF_04BD, // signature
        0x0001_0000, // structure version
        ms,
        ls, // file version
        ms,
        ls,          // product version
        0x3F,        // flags mask
        0,           // flags
        0x0004_0004, // VOS_NT_WINDOWS32
        1,           // VFT_APP
        0,
        0,
        0,
    ] {
        fixed.extend_from_slice(&u32::to_le_bytes(d));
    }
    let string = |k: &str, val: &str| {
        let chars = val.encode_utf16().count() as u16 + 1;
        block(k, &utf16z(val), chars, true, &[])
    };
    let strings = [
        string("CompanyName", "David Leon"),
        string("FileDescription", "simpipe"),
        string("FileVersion", version),
        string("InternalName", "simpipe-ui"),
        string("LegalCopyright", "Copyright (C) David Leon. GPL-3.0-or-later"),
        string("OriginalFilename", "simpipe-ui.exe"),
        string("ProductName", "simpipe"),
        string("ProductVersion", version),
    ];
    // U.S. English, Unicode (code page 1200).
    let table = block("040904B0", &[], 0, true, &strings);
    let string_info = block("StringFileInfo", &[], 0, true, &[table]);
    let translation = block("Translation", &[0x09, 0x04, 0xB0, 0x04], 4, false, &[]);
    let var_info = block("VarFileInfo", &[], 0, true, &[translation]);
    block("VS_VERSION_INFO", &fixed, 52, false, &[string_info, var_info])
}
