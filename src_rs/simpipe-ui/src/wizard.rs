//! Import wizard: a guided, four-step flow for bringing a new program into
//! simpipe (Choose, Inspect, Configure, Review).
//!
//! The analysis is done by pure functions ([`inspect_path`], [`inspect_asm`],
//! [`elf_facts`], ...) so it is unit-testable; the functional "dry run" runs
//! on a background thread so the UI never blocks.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use eframe::egui::{
    self, pos2, vec2, Align, Align2, Color32, CornerRadius, FontId, Key, Layout, Margin, Rect, RichText, Sense, Stroke,
    StrokeKind, UiBuilder,
};
use simpipe_core::config;
use simpipe_core::gpu;
use simpipe_core::isa::{run_functional, Frontend};
use simpipe_core::loader;
use simpipe_core::mem::GuestMemory;
use simpipe_core::sim::Program;
use simpipe_core::trace::Gem5CsvTrace;

use crate::theme;
use crate::widgets::{self, Icon, Kind};

// =================================================================== model

/// What kind of input the user chose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportKind {
    Elf,
    X86Object,
    Asm,
    Trace,
    Checkpoint,
    Simt,
    OpenCl,
    Spirv,
    Plan,
    Unknown,
}

impl ImportKind {
    pub fn title(self) -> &'static str {
        match self {
            ImportKind::Elf => "Static ELF executable",
            ImportKind::X86Object => "x86-64 relocatable object",
            ImportKind::Asm => "RISC-V assembly",
            ImportKind::Trace => "gem5 CSV trace",
            ImportKind::Checkpoint => "Checkpoint",
            ImportKind::Simt => "SIMT GPU kernel",
            ImportKind::OpenCl => "OpenCL C GPU kernel",
            ImportKind::Spirv => "SPIR-V GPU kernel",
            ImportKind::Plan => "GPU launch plan",
            ImportKind::Unknown => "Unrecognized file",
        }
    }
    pub fn icon(self) -> Icon {
        match self {
            ImportKind::Elf | ImportKind::X86Object => Icon::Cpu,
            ImportKind::Asm => Icon::Code,
            ImportKind::Trace => Icon::Wave,
            ImportKind::Checkpoint => Icon::Cpu,
            ImportKind::Simt | ImportKind::OpenCl | ImportKind::Spirv | ImportKind::Plan => Icon::Gpu,
            ImportKind::Unknown => Icon::File,
        }
    }
    pub fn is_gpu(self) -> bool {
        matches!(self, ImportKind::Simt | ImportKind::OpenCl | ImportKind::Spirv | ImportKind::Plan)
    }

    /// The kind as the saved program metadata names it.
    pub fn key(self) -> &'static str {
        match self {
            ImportKind::Elf => "elf",
            ImportKind::X86Object => "x86-object",
            ImportKind::Asm => "riscv-asm",
            ImportKind::Trace => "gem5-trace",
            ImportKind::Checkpoint => "checkpoint",
            ImportKind::Simt => "simt",
            ImportKind::OpenCl => "opencl",
            ImportKind::Spirv => "spirv",
            ImportKind::Plan => "plan",
            ImportKind::Unknown => "unknown",
        }
    }

    pub fn from_key(k: &str) -> ImportKind {
        [
            ImportKind::Elf,
            ImportKind::X86Object,
            ImportKind::Asm,
            ImportKind::Trace,
            ImportKind::Checkpoint,
            ImportKind::Simt,
            ImportKind::OpenCl,
            ImportKind::Spirv,
            ImportKind::Plan,
        ]
        .into_iter()
        .find(|x| x.key() == k)
        .unwrap_or(ImportKind::Unknown)
    }
}

/// Where the program comes from.
#[derive(Clone, Debug, PartialEq)]
pub enum ImportSource {
    File(PathBuf),
    Pasted(String),
}

impl ImportSource {
    pub fn name(&self) -> String {
        match self {
            ImportSource::File(p) => {
                p.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_else(|| p.display().to_string())
            }
            ImportSource::Pasted(_) => "pasted.s".to_string(),
        }
    }
}

/// Severity of one inspection finding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lv {
    Ok,
    Info,
    Warn,
    Err,
}

impl Lv {
    fn style(self) -> (Color32, Icon) {
        match self {
            Lv::Ok => (theme::SUCCESS, Icon::Check),
            Lv::Info => (theme::ACCENT, Icon::Info),
            Lv::Warn => (theme::WARN, Icon::Warn),
            Lv::Err => (theme::ERROR, Icon::Warn),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Check {
    pub lv: Lv,
    pub title: String,
    pub detail: String,
    /// A command or snippet that fixes the problem (copyable).
    pub fix: Option<String>,
}

fn chk(lv: Lv, title: impl Into<String>, detail: impl Into<String>) -> Check {
    Check { lv, title: title.into(), detail: detail.into(), fix: None }
}

fn chk_fix(lv: Lv, title: impl Into<String>, detail: impl Into<String>, fix: impl Into<String>) -> Check {
    Check { lv, title: title.into(), detail: detail.into(), fix: Some(fix.into()) }
}

/// A short source or listing excerpt.
#[derive(Clone, Debug, Default)]
pub struct Preview {
    pub title: String,
    pub lines: Vec<String>,
    /// 1-based number of the first line shown.
    pub first: usize,
    /// 1-based line to highlight (an error).
    pub highlight: Option<usize>,
}

/// Result of analysing an input.
#[derive(Clone, Debug)]
pub struct Inspection {
    pub kind: ImportKind,
    pub name: String,
    pub isa: String,
    pub size: u64,
    pub checks: Vec<Check>,
    pub facts: Vec<(String, String)>,
    pub preview: Option<Preview>,
}

impl Inspection {
    fn new(kind: ImportKind, name: &str, size: u64) -> Self {
        Inspection {
            kind,
            name: name.to_string(),
            isa: String::new(),
            size,
            checks: Vec::new(),
            facts: Vec::new(),
            preview: None,
        }
    }
    pub fn ok(&self) -> bool {
        !self.checks.iter().any(|c| c.lv == Lv::Err)
    }
    pub fn first_error(&self) -> Option<&Check> {
        self.checks.iter().find(|c| c.lv == Lv::Err)
    }
    fn fact(&mut self, k: &str, v: impl Into<String>) {
        self.facts.push((k.to_string(), v.into()));
    }
}

// ============================================================ ELF analysis

pub const EM_X86_64: u16 = 62;
pub const EM_RISCV: u16 = 243;

/// Header facts of an ELF file (enough to explain what is wrong with it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElfFacts {
    pub class64: bool,
    pub little: bool,
    pub etype: u16,
    pub machine: u16,
    pub entry: u64,
    /// PT_INTERP present: needs a dynamic loader.
    pub interp: bool,
    /// PT_DYNAMIC present.
    pub dynamic: bool,
}

fn rd16(d: &[u8], o: usize, le: bool) -> Option<u16> {
    let b: [u8; 2] = d.get(o..o + 2)?.try_into().ok()?;
    Some(if le { u16::from_le_bytes(b) } else { u16::from_be_bytes(b) })
}
fn rd32(d: &[u8], o: usize, le: bool) -> Option<u32> {
    let b: [u8; 4] = d.get(o..o + 4)?.try_into().ok()?;
    Some(if le { u32::from_le_bytes(b) } else { u32::from_be_bytes(b) })
}
fn rd64(d: &[u8], o: usize, le: bool) -> Option<u64> {
    let b: [u8; 8] = d.get(o..o + 8)?.try_into().ok()?;
    Some(if le { u64::from_le_bytes(b) } else { u64::from_be_bytes(b) })
}

/// Parse the ELF header and program headers.
pub fn elf_facts(d: &[u8]) -> Result<ElfFacts, String> {
    if !loader::is_elf(d) {
        return Err("not an ELF file".into());
    }
    let class64 = match d.get(4) {
        Some(1) => false,
        Some(2) => true,
        _ => return Err("invalid ELF class byte".into()),
    };
    let little = match d.get(5) {
        Some(1) => true,
        Some(2) => false,
        _ => return Err("invalid ELF data-encoding byte".into()),
    };
    let short = || "truncated ELF header".to_string();
    let etype = rd16(d, 16, little).ok_or_else(short)?;
    let machine = rd16(d, 18, little).ok_or_else(short)?;
    let (entry, phoff, phentsize, phnum) = if class64 {
        (
            rd64(d, 0x18, little).ok_or_else(short)?,
            rd64(d, 0x20, little).ok_or_else(short)? as usize,
            rd16(d, 0x36, little).ok_or_else(short)? as usize,
            rd16(d, 0x38, little).ok_or_else(short)? as usize,
        )
    } else {
        (
            rd32(d, 0x18, little).ok_or_else(short)? as u64,
            rd32(d, 0x1c, little).ok_or_else(short)? as usize,
            rd16(d, 0x2a, little).ok_or_else(short)? as usize,
            rd16(d, 0x2c, little).ok_or_else(short)? as usize,
        )
    };
    let (mut interp, mut dynamic) = (false, false);
    if phoff != 0 && phentsize >= 4 {
        for i in 0..phnum.min(512) {
            match rd32(d, phoff + i * phentsize, little) {
                Some(3) => interp = true,
                Some(2) => dynamic = true,
                _ => {}
            }
        }
    }
    Ok(ElfFacts { class64, little, etype, machine, entry, interp, dynamic })
}

/// The allocated sections of a 64-bit little-endian ELF file (name, size),
/// in file order; empty when the section table does not read.
pub fn elf_sections(d: &[u8]) -> Vec<(String, u64)> {
    let le = true;
    if d.get(4) != Some(&2) || d.get(5) != Some(&1) {
        return vec![];
    }
    let (Some(shoff), Some(shentsize), Some(shnum), Some(shstrndx)) =
        (rd64(d, 0x28, le), rd16(d, 0x3a, le), rd16(d, 0x3c, le), rd16(d, 0x3e, le))
    else {
        return vec![];
    };
    let (shoff, shentsize) = (shoff as usize, shentsize as usize);
    if shoff == 0 || shentsize < 0x40 || shnum == 0 || shstrndx >= shnum {
        return vec![];
    }
    let hdr = |i: usize| shoff.checked_add(i.checked_mul(shentsize)?);
    let Some(strtab) = hdr(shstrndx as usize).and_then(|h| rd64(d, h + 0x18, le)) else { return vec![] };
    let mut out = Vec::new();
    for i in 0..(shnum as usize).min(4096) {
        let Some(h) = hdr(i) else { break };
        let (Some(name), Some(flags), Some(size)) = (rd32(d, h, le), rd64(d, h + 8, le), rd64(d, h + 0x20, le)) else {
            break;
        };
        // SHF_ALLOC: the section is loaded.
        if flags & 2 == 0 || size == 0 {
            continue;
        }
        let at = strtab as usize + name as usize;
        let n: String =
            d.get(at..).unwrap_or(&[]).iter().take_while(|b| **b != 0).take(64).map(|b| *b as char).collect();
        out.push((n, size));
    }
    out
}

fn machine_name(m: u16) -> String {
    match m {
        EM_RISCV => "RISC-V".into(),
        EM_X86_64 => "x86-64".into(),
        3 => "x86 (32-bit i386)".into(),
        40 => "ARM (32-bit)".into(),
        183 => "AArch64 (ARM64)".into(),
        8 => "MIPS".into(),
        20 => "PowerPC".into(),
        21 => "PowerPC64".into(),
        o => format!("machine {o}"),
    }
}

/// Build command for a target triple.
pub fn build_cmd(target: &str) -> String {
    format!("python -m ziglang cc -target {target} -static -O2 -o prog prog.c")
}

pub fn fmt_bytes(n: u64) -> String {
    if n >= 1 << 20 {
        format!("{:.1} MiB", n as f64 / (1u64 << 20) as f64)
    } else if n >= 1 << 10 {
        format!("{:.1} KiB", n as f64 / 1024.0)
    } else {
        format!("{n} B")
    }
}

/// Analyse an ELF image.
pub fn inspect_elf(name: &str, data: &[u8]) -> Inspection {
    let mut ins = Inspection::new(ImportKind::Elf, name, data.len() as u64);
    let f = match elf_facts(data) {
        Ok(f) => f,
        Err(e) => {
            ins.checks.push(chk(Lv::Err, "Unreadable ELF file", e));
            return ins;
        }
    };
    ins.isa = machine_name(f.machine);
    ins.fact(
        "Format",
        format!("ELF{}, {}", if f.class64 { 64 } else { 32 }, if f.little { "little-endian" } else { "big-endian" }),
    );
    ins.fact("Machine", machine_name(f.machine));
    let target = if f.machine == EM_X86_64 { "x86_64-linux-musl" } else { "riscv64-linux-musl" };
    if !f.class64 {
        ins.checks.push(chk_fix(
            Lv::Err,
            "32-bit program (ELF32)",
            "simpipe simulates 64-bit programs: RISC-V RV64GC and x86-64. RV32 and i386 binaries are not \
             supported. Rebuild for a 64-bit target:",
            build_cmd(if f.machine == 3 { "x86_64-linux-musl" } else { "riscv64-linux-musl" }),
        ));
        return ins;
    }
    if !f.little {
        ins.checks.push(chk(Lv::Err, "Big-endian program", "Only little-endian ELF files are supported."));
        return ins;
    }
    match f.machine {
        EM_RISCV => ins.checks.push(chk(
            Lv::Ok,
            "RISC-V program, 64-bit",
            "Runs on the RV64GC frontend (with the Zba, Zbb and Zicond extensions).",
        )),
        EM_X86_64 => {
            ins.checks.push(chk(Lv::Ok, "x86-64 program", "Runs on the x86-64 frontend (integer, SSE and SSE2)."))
        }
        m => {
            ins.checks.push(chk_fix(
                Lv::Err,
                format!("Unsupported architecture: {}", machine_name(m)),
                "simpipe runs RISC-V (RV64GC) and x86-64 programs. Rebuild for one of them:",
                build_cmd("riscv64-linux-musl"),
            ));
            return ins;
        }
    }
    match f.etype {
        2 => ins.fact("Type", "executable"),
        3 if !f.interp => {
            ins.fact("Type", "static PIE");
            ins.checks.push(chk(
                Lv::Info,
                "Static position-independent executable",
                "It is loaded at a fixed base address; this is fine.",
            ));
        }
        3 => ins.fact("Type", "PIE (dynamic)"),
        1 if f.machine == EM_X86_64 => {
            ins.kind = ImportKind::X86Object;
            ins.fact("Type", "relocatable object");
            ins.checks.push(chk(
                Lv::Info,
                "Relocatable object (.o)",
                "simpipe links it in place when loading. Execution starts at _start (or main); the object \
                 must be self-contained (no calls into libc).",
            ));
        }
        1 => {
            ins.checks.push(chk_fix(
                Lv::Err,
                "Relocatable RISC-V object",
                "RISC-V objects must be linked into a static executable first:",
                build_cmd(target),
            ));
            return ins;
        }
        t => {
            ins.checks.push(chk(Lv::Err, "Unsupported ELF type", format!("ELF type {t} cannot be executed.")));
            return ins;
        }
    }
    if f.interp {
        ins.checks.push(chk_fix(
            Lv::Err,
            "Dynamically linked: rebuild with -static",
            "The program needs a dynamic loader and shared libraries, which simpipe does not emulate. \
             Rebuild it as a static executable:",
            build_cmd(target),
        ));
        return ins;
    }
    // Load it for real to report symbols, entry and code size.
    let mut mem = GuestMemory::new();
    match loader::load_elf(data, &mut mem) {
        Ok(img) => {
            let code: u64 = img.text_ranges.iter().map(|(a, b)| b.saturating_sub(*a)).sum();
            let has = |n: &str| img.symbols.iter().any(|s| s.name == n);
            let entry_name = img
                .symbols
                .iter()
                .find(|s| s.addr == img.entry && !s.name.is_empty())
                .map(|s| format!(" ({})", s.name))
                .unwrap_or_default();
            ins.fact("Entry point", format!("0x{:x}{entry_name}", img.entry));
            ins.fact("Code size", fmt_bytes(code));
            ins.fact("Symbols", widgets::fmt_sep(img.symbols.len() as u64));
            let secs = elf_sections(data);
            if !secs.is_empty() {
                let main: Vec<String> = secs
                    .iter()
                    .filter(|(n, _)| {
                        [".text", ".rodata", ".data", ".bss", ".sdata", ".sbss", ".tdata", ".tbss"]
                            .contains(&n.as_str())
                    })
                    .map(|(n, sz)| format!("{n} {}", fmt_bytes(*sz)))
                    .collect();
                let shown = if main.is_empty() {
                    secs.iter().take(6).map(|(n, sz)| format!("{n} {}", fmt_bytes(*sz))).collect()
                } else {
                    main
                };
                ins.fact("Sections", format!("{} ({} loaded)", shown.join(", "), secs.len()));
            }
            if ins.kind == ImportKind::Elf {
                ins.checks.push(chk(
                    Lv::Ok,
                    "Statically linked",
                    "Everything the program needs is inside the file; Linux system calls are emulated.",
                ));
            } else {
                ins.checks.push(chk(Lv::Ok, "Linked in place", "All relocations were resolved."));
            }
            if img.symbols.is_empty() {
                ins.checks.push(chk(
                    Lv::Info,
                    "No symbol table (stripped)",
                    "The Code view will show addresses instead of function names. Build without -s to keep them.",
                ));
            } else if has("main") || has("_start") {
                let which = if has("main") { "main" } else { "_start" };
                ins.checks.push(chk(
                    Lv::Ok,
                    format!("Entry point and {which} found"),
                    format!(
                        "Execution starts at 0x{:x}; {} symbols give the Code view function names.",
                        img.entry,
                        widgets::fmt_sep(img.symbols.len() as u64)
                    ),
                ));
            } else {
                ins.checks.push(chk(
                    Lv::Warn,
                    "No main or _start symbol",
                    format!("Execution starts at the ELF entry point 0x{:x}.", img.entry),
                ));
            }
        }
        Err(e) => {
            let msg = e.to_string();
            ins.checks.push(chk(
                Lv::Err,
                "The program could not be loaded",
                msg.trim_start_matches("load error: ").to_string(),
            ));
        }
    }
    ins
}

/// Extract the 1-based line number from an assembler message (`line N: ...`).
pub fn error_line(msg: &str) -> Option<usize> {
    let i = msg.find("line ")?;
    let digits: String = msg[i + 5..].chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

fn excerpt(text: &str, around: Option<usize>, n: usize) -> (Vec<String>, usize) {
    let all: Vec<&str> = text.lines().collect();
    let start = match around {
        Some(l) => l.saturating_sub(n / 2 + 1),
        None => 0,
    };
    let end = (start + n).min(all.len());
    let start = start.min(end);
    (all[start..end].iter().map(|s| s.to_string()).collect(), start + 1)
}

/// Analyse RISC-V assembly text.
pub fn inspect_asm(name: &str, text: &str) -> Inspection {
    let mut ins = Inspection::new(ImportKind::Asm, name, text.len() as u64);
    ins.isa = "RISC-V".into();
    ins.fact("Source lines", widgets::fmt_sep(text.lines().count() as u64));
    if text.trim().is_empty() {
        ins.checks.push(chk(Lv::Err, "Empty program", "Write or paste some RISC-V assembly first."));
        return ins;
    }
    match simpipe_core::isa::riscv::asm::assemble(text) {
        Ok(p) => {
            let code: usize = p.sections.iter().filter(|s| s.2).map(|s| s.1.len()).sum();
            let data: usize = p.sections.iter().filter(|s| !s.2).map(|s| s.1.len()).sum();
            let mut entry_sym: Vec<&String> = p.symbols.iter().filter(|(_, &a)| a == p.entry).map(|(n, _)| n).collect();
            entry_sym.sort();
            ins.fact("Code", format!("{} ({} instructions)", fmt_bytes(code as u64), code / 4));
            ins.fact("Data", fmt_bytes(data as u64));
            ins.fact("Labels", p.symbols.len().to_string());
            ins.fact(
                "Entry point",
                format!("0x{:x}{}", p.entry, entry_sym.first().map(|s| format!(" ({s})")).unwrap_or_default()),
            );
            ins.checks.push(chk(
                Lv::Ok,
                "Assembled successfully",
                format!("{} instructions of code and {} of data.", code / 4, fmt_bytes(data as u64)),
            ));
            let lower = text.to_lowercase();
            if !lower.contains("ecall") && !lower.contains("ebreak") {
                ins.checks.push(chk_fix(
                    Lv::Warn,
                    "No exit found",
                    "There is no ecall or ebreak, so the program may run past its last instruction. \
                     End it with the exit system call:",
                    "li a0, 0\nli a7, 93\necall",
                ));
            }
            let (l, first) = excerpt(text, None, 14);
            ins.preview = Some(Preview { title: "Source".into(), lines: l, first, highlight: None });
        }
        Err(e) => {
            let msg = e.to_string();
            let line = error_line(&msg);
            ins.checks.push(chk(
                Lv::Err,
                match line {
                    Some(l) => format!("Assembler error on line {l}"),
                    None => "Assembler error".to_string(),
                },
                msg.trim_start_matches("assembler error: ").to_string(),
            ));
            let (l, first) = excerpt(text, line, 12);
            ins.preview = Some(Preview { title: "Source".into(), lines: l, first, highlight: line });
        }
    }
    ins
}

/// Analyse a SIMT kernel.
pub fn inspect_simt(name: &str, text: &str) -> Inspection {
    let mut ins = Inspection::new(ImportKind::Simt, name, text.len() as u64);
    ins.isa = "SIMT".into();
    match gpu::Gpu::assemble(text) {
        Ok(k) => {
            ins.fact("Kernel", k.name.clone());
            ins.fact("Instructions", k.instrs.len().to_string());
            ins.fact("Registers / thread", k.regs_used.to_string());
            ins.fact("Local memory", fmt_bytes(k.shared_bytes as u64));
            ins.fact("Parameters", k.params_used.to_string());
            ins.checks.push(chk(
                Lv::Ok,
                format!("Kernel `{}` assembled", k.name),
                "Reconvergence points of divergent branches were computed automatically.",
            ));
            ins.checks.push(chk(
                Lv::Info,
                "Launched from the GPU Launch tab",
                "Grid, Work-Group (WG) size and buffer arguments are set in the Launch tab after import.",
            ));
            let (l, first) = excerpt(&k.disasm(), None, 14);
            ins.preview = Some(Preview { title: "Listing".into(), lines: l, first, highlight: None });
        }
        Err(e) => {
            let msg = e.to_string();
            let line = error_line(&msg);
            ins.checks.push(chk(
                Lv::Err,
                match line {
                    Some(l) => format!("Kernel error on line {l}"),
                    None => "Kernel error".to_string(),
                },
                msg.trim_start_matches("assembler error: ").to_string(),
            ));
            let (l, first) = excerpt(text, line, 12);
            ins.preview = Some(Preview { title: "Source".into(), lines: l, first, highlight: line });
        }
    }
    ins
}

fn open_trace(path: &Path) -> Result<Gem5CsvTrace, String> {
    let s = path.to_string_lossy();
    if path.is_dir() {
        Gem5CsvTrace::from_path(&s, "histtab_tid_")
            .or_else(|_| Gem5CsvTrace::from_path(&s, ""))
            .map_err(|e| e.to_string())
    } else {
        Gem5CsvTrace::from_path(&s, "").map_err(|e| e.to_string())
    }
}

/// Analyse a gem5 trace file or directory.
pub fn inspect_trace(path: &Path) -> Inspection {
    let name = path.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
    let size = if path.is_file() { path.metadata().map(|m| m.len()).unwrap_or(0) } else { 0 };
    let mut ins = Inspection::new(ImportKind::Trace, &name, size);
    ins.isa = "RISC-V trace".into();
    match open_trace(path) {
        Ok(mut t) => {
            ins.fact("Rows", widgets::fmt_sep(t.len() as u64));
            if path.is_dir() {
                let files = std::fs::read_dir(path)
                    .map(|rd| {
                        rd.filter_map(|e| e.ok())
                            .filter(|e| simpipe_core::hostpath::has_extension(e.file_name(), "csv"))
                            .count()
                    })
                    .unwrap_or(0);
                ins.fact("CSV files", files.to_string());
            }
            let mut buf = Vec::new();
            let (mut bad, mut checked) = (0usize, 0usize);
            let mut first = Vec::new();
            for _ in 0..t.len().min(5000) {
                buf.clear();
                match t.step(&mut buf) {
                    Ok(true) => {
                        checked += 1;
                        if first.len() < 8 {
                            if let Some(u) = buf.first() {
                                let pc = u.pc;
                                let (d, _) = t.disasm(pc);
                                first.push(format!("0x{pc:08x}  {d}"));
                            }
                        }
                    }
                    Ok(false) => break,
                    Err(_) => bad += 1,
                }
            }
            if bad == 0 {
                ins.checks.push(chk(
                    Lv::Ok,
                    "Trace decodes cleanly",
                    format!("The first {} instructions decoded without errors.", widgets::fmt_sep(checked as u64)),
                ));
            } else {
                ins.checks.push(chk(
                    Lv::Warn,
                    "Some rows did not decode",
                    format!("{bad} of the first {} rows contain unknown instruction words.", checked + bad),
                ));
            }
            ins.checks.push(chk(
                Lv::Info,
                "Traces carry no memory addresses",
                "Loads and stores are timed as L1 hits; register dependencies and branches are exact.",
            ));
            ins.preview = Some(Preview { title: "First instructions".into(), lines: first, first: 1, highlight: None });
        }
        Err(e) => {
            ins.checks.push(chk(Lv::Err, "Not a readable trace", e.trim_start_matches("load error: ").to_string()))
        }
    }
    ins
}

/// Analyse a checkpoint written by `simpipe checkpoint`.
pub fn inspect_checkpoint(name: &str, data: &[u8]) -> Inspection {
    let mut ins = Inspection::new(ImportKind::Checkpoint, name, data.len() as u64);
    match simpipe_core::checkpoint::Checkpoint::from_bytes(data) {
        Ok(c) => {
            let m = &c.meta;
            ins.isa = match c.isa() {
                Ok(simpipe_core::types::Isa::X86) => "x86-64".into(),
                Ok(_) => "RISC-V".into(),
                Err(_) => m.isa.clone(),
            };
            ins.fact("ISA", ins.isa.clone());
            ins.fact("Program", m.program.name.clone());
            ins.fact("Taken after", format!("{} instructions", widgets::fmt_sep(m.instret)));
            if !m.args.is_empty() {
                ins.fact("Arguments", m.args.join(" "));
            }
            ins.fact("Written by", format!("simpipe {}", m.simpipe));
            ins.checks.push(chk(
                Lv::Ok,
                "Checkpoint reads",
                "The program continues from its saved state: memory, registers, open files and arguments.",
            ));
            ins.checks.push(chk(
                Lv::Info,
                "Arguments are part of the checkpoint",
                "The arguments, input and environment of the run that wrote it apply; the ones set here are ignored.",
            ));
        }
        Err(e) => ins.checks.push(chk(
            Lv::Err,
            "Not a readable checkpoint",
            e.to_string().trim_start_matches("load error: ").to_string(),
        )),
    }
    ins
}

/// The title of the check for an OpenCL C kernel without a compiler (it
/// offers to set up OpenCL support).
pub const OPENCL_NEEDED: &str = "This kernel needs OpenCL support";

/// Analyse an OpenCL C or SPIR-V kernel, or a launch plan: translated to
/// SIMT, then inspected as a SIMT kernel.
pub fn inspect_gpu_file(path: &Path, name: &str, size: u64) -> Inspection {
    let lower = name.to_lowercase();
    let kind = if lower.ends_with(".spv") {
        ImportKind::Spirv
    } else if lower.ends_with(".cl") {
        ImportKind::OpenCl
    } else {
        ImportKind::Plan
    };
    match crate::programs::load_gpu_file(path, None) {
        Ok(g) => {
            let mut ins = inspect_simt(name, &g.simt);
            ins.kind = kind;
            ins.size = size;
            ins.isa = match kind {
                ImportKind::Spirv => "SPIR-V (translated to SIMT)".into(),
                ImportKind::OpenCl => "OpenCL C (translated to SIMT)".into(),
                _ => "SIMT launch plan".into(),
            };
            if let Some(n) = g.note {
                ins.checks.push(chk(Lv::Info, "A plan opens as its first kernel", n));
            }
            ins
        }
        Err(e) => {
            let mut ins = Inspection::new(kind, name, size);
            if e.contains(simpipe_core::gpu::opencl::NO_COMPILER) {
                ins.checks.push(chk(
                    Lv::Err,
                    OPENCL_NEEDED,
                    "OpenCL C is compiled to SPIR-V by clang, and there is none on this computer yet. simpipe can \
                     set one up for you, or show you how to install it yourself.",
                ));
            } else {
                ins.checks.push(chk(Lv::Err, "The kernel does not translate", e));
            }
            ins
        }
    }
}

/// Detect the kind of a file and analyse it.
pub fn inspect_path(path: &Path) -> Inspection {
    let name = path.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_else(|| path.display().to_string());
    if path.is_dir() {
        return inspect_trace(path);
    }
    let data = match simpipe_core::hostpath::read_input(path, simpipe_core::hostpath::MAX_PROGRAM_BYTES) {
        Ok(d) => d,
        Err(e) => {
            let mut ins = Inspection::new(ImportKind::Unknown, &name, 0);
            ins.checks.push(chk(Lv::Err, "Cannot read the file", e.to_string()));
            return ins;
        }
    };
    if loader::is_elf(&data) {
        return inspect_elf(&name, &data);
    }
    if simpipe_core::checkpoint::Checkpoint::is_checkpoint(&data) {
        return inspect_checkpoint(&name, &data);
    }
    let lower = name.to_lowercase();
    if lower.ends_with(".spv") || lower.ends_with(".cl") || (lower.ends_with(".toml") && crate::programs::is_plan(path))
    {
        return inspect_gpu_file(path, &name, data.len() as u64);
    }
    if lower.ends_with(".csv") {
        return inspect_trace(path);
    }
    let size = data.len() as u64;
    let text = match String::from_utf8(data) {
        Ok(t) => t,
        Err(_) => {
            let mut ins = Inspection::new(ImportKind::Unknown, &name, size);
            ins.checks.push(chk(
                Lv::Err,
                "Unrecognized binary format",
                "This is neither an ELF executable nor a text file. simpipe accepts static ELF executables \
                 (RISC-V or x86-64), x86-64 .o files, RISC-V assembly, gem5 CSV traces and SIMT kernels.",
            ));
            return ins;
        }
    };
    if lower.ends_with(".simt") {
        return inspect_simt(&name, &text);
    }
    inspect_asm(&name, &text)
}

/// Split a command line like a POSIX shell (single/double quotes, backslash escapes).
pub fn split_args(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut have = false;
    let mut quote: Option<char> = None;
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        match (quote, c) {
            (None, '\'' | '"') => {
                quote = Some(c);
                have = true;
            }
            (Some(q), c) if c == q => quote = None,
            (Some('\''), c) => cur.push(c),
            (_, '\\') => {
                if let Some(n) = chars.next() {
                    cur.push(n);
                    have = true;
                }
            }
            (None, c) if c.is_whitespace() => {
                if have {
                    out.push(std::mem::take(&mut cur));
                    have = false;
                }
            }
            (_, c) => {
                cur.push(c);
                have = true;
            }
        }
    }
    if have {
        out.push(cur);
    }
    out
}

fn human_secs(s: f64) -> String {
    if s < 1.0 {
        "under a second".to_string()
    } else if s < 90.0 {
        format!("about {:.0} s", s.ceil())
    } else if s < 5400.0 {
        format!("about {:.0} min", (s / 60.0).ceil())
    } else {
        format!("about {:.1} h", s / 3600.0)
    }
}

/// Human estimate of how long a simulation takes.
pub fn estimate(insts: Option<u64>, ooo: bool, max_insts: u64, sampling: Option<(u64, u64)>, watch: bool) -> String {
    let Some(mut n) = insts else {
        return "Use Dry run in the Inspect step to measure the program and get a time estimate.".into();
    };
    if max_insts > 0 {
        n = n.min(max_insts);
    }
    let detailed = if ooo { 5.0e6 } else { 10.0e6 };
    let secs = match sampling {
        Some((unit, interval)) if interval > 0 => {
            let frac = (unit as f64 / interval as f64).min(1.0);
            n as f64 * frac / detailed + n as f64 * (1.0 - frac) / 100.0e6
        }
        _ => n as f64 / detailed,
    };
    let mut out = format!(
        "{} instructions on the {} model: {} at full speed.",
        widgets::fmt_count(n),
        if ooo { "out-of-order" } else { "in-order" },
        human_secs(secs)
    );
    if watch {
        let watch_s = n as f64 / WATCH_SPEED as f64;
        if watch_s > 120.0 {
            out.push_str(&format!(
                " At the watchable speed it would take {}; switch to Max in the top bar any time.",
                human_secs(watch_s)
            ));
        }
    }
    out
}

/// Cycles per second of the "watchable" start speed.
pub const WATCH_SPEED: u64 = 10_000;
const WATCH_LABEL: &str = "10K cycles/s";

// ================================================================ dry run

#[derive(Clone, Debug, Default)]
pub struct DryState {
    pub running: bool,
    pub insts: u64,
    pub secs: f64,
    pub exit: Option<i64>,
    /// The program finished on its own.
    pub ended: bool,
    /// Stopped at the instruction or time cap.
    pub capped: bool,
    pub cancelled: bool,
    pub error: Option<String>,
    pub output: String,
}

pub const DRY_MAX_INSTS: u64 = 50_000_000;
pub const DRY_MAX_SECS: f64 = 2.0;

pub struct DryRun {
    pub state: Arc<Mutex<DryState>>,
    cancel: Arc<AtomicBool>,
    /// The arguments and inputs it ran with.
    pub inputs: (Vec<String>, crate::worker::RunSpec),
}

impl DryRun {
    pub fn snapshot(&self) -> DryState {
        self.state.lock().map(|s| s.clone()).unwrap_or_default()
    }
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

fn frontend_for(
    src: &ImportSource,
    kind: ImportKind,
    args: &[String],
    io: &crate::worker::RunSpec,
) -> Result<Box<dyn Frontend>, String> {
    // The same standard input, environment and files as the real run.
    let io = io.build()?;
    match (src, kind) {
        (ImportSource::Pasted(t), _) => {
            Program::RiscvAsm(t.clone()).frontend_io(args, &io, false).map(|f| f.0).map_err(|e| e.to_string())
        }
        (ImportSource::File(p), ImportKind::Trace) => open_trace(p).map(|t| Box::new(t) as Box<dyn Frontend>),
        (ImportSource::File(p), _) => Program::from_file(&p.to_string_lossy())
            .and_then(|prog| prog.frontend_io(args, &io, false))
            .map(|f| f.0)
            .map_err(|e| e.to_string()),
    }
}

fn first_lines(s: &str, n: usize) -> String {
    let mut out: String = s.lines().take(n).collect::<Vec<_>>().join("\n");
    if s.lines().count() > n {
        out.push_str("\n...");
    }
    out.chars().take(2000).collect()
}

/// The dry run itself, on its thread (see [`start_dry_run`]).
fn dry_run_body(
    st: &Mutex<DryState>,
    cn: &AtomicBool,
    src: &ImportSource,
    kind: ImportKind,
    args: &[String],
    io: &crate::worker::RunSpec,
    repaint: &dyn Fn(),
) {
    let t0 = Instant::now();
    let finish = |f: &mut dyn FnMut(&mut DryState)| {
        if let Ok(mut s) = st.lock() {
            f(&mut s);
            s.running = false;
            s.secs = t0.elapsed().as_secs_f64();
        }
    };
    let mut fe = match frontend_for(src, kind, args, io) {
        Ok(f) => f,
        Err(e) => {
            finish(&mut |s| s.error = Some(e.trim_start_matches("load error: ").to_string()));
            repaint();
            return;
        }
    };
    let chunk = 200_000u64;
    let mut total = 0u64;
    loop {
        match run_functional(fe.as_mut(), chunk) {
            Ok(n) => {
                total += n;
                if let Ok(mut s) = st.lock() {
                    s.insts = total;
                    s.secs = t0.elapsed().as_secs_f64();
                }
                if n < chunk || fe.exit_code().is_some() {
                    let out = first_lines(&String::from_utf8_lossy(fe.output()), 10);
                    let exit = fe.exit_code();
                    finish(&mut |s| {
                        s.ended = true;
                        s.exit = exit;
                        s.output = out.clone();
                    });
                    break;
                }
                if cn.load(Ordering::Relaxed) {
                    finish(&mut |s| s.cancelled = true);
                    break;
                }
                if total >= DRY_MAX_INSTS || t0.elapsed().as_secs_f64() >= DRY_MAX_SECS {
                    let out = first_lines(&String::from_utf8_lossy(fe.output()), 10);
                    finish(&mut |s| {
                        s.capped = true;
                        s.output = out.clone();
                    });
                    break;
                }
            }
            Err(e) => {
                let msg = format!("{e} at pc 0x{:x} after {} instructions", fe.pc(), widgets::fmt_sep(fe.instret()));
                let out = first_lines(&String::from_utf8_lossy(fe.output()), 10);
                let n = fe.instret();
                finish(&mut |s| {
                    s.error = Some(msg.clone());
                    s.output = out.clone();
                    s.insts = n;
                });
                break;
            }
        }
        repaint();
    }
    repaint();
}

/// Run the program functionally on a background thread.
pub fn start_dry_run(
    src: ImportSource,
    kind: ImportKind,
    args: Vec<String>,
    io: crate::worker::RunSpec,
    repaint: impl Fn() + Send + 'static,
) -> DryRun {
    let inputs = (args.clone(), io.clone());
    let state = Arc::new(Mutex::new(DryState { running: true, ..Default::default() }));
    let cancel = Arc::new(AtomicBool::new(false));
    let (st, cn) = (state.clone(), cancel.clone());
    let spawned = std::thread::Builder::new().name("simpipe-dryrun".into()).spawn(move || {
        // A panic in the simulator ends the dry run with an error instead of
        // leaving it "running".
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            dry_run_body(&st, &cn, &src, kind, &args, &io, &repaint)
        }));
        if let Err(p) = r {
            let mut s = st.lock().unwrap_or_else(|e| e.into_inner());
            s.running = false;
            s.error = Some(format!("internal error: {}", crate::worker::panic_text(&*p)));
            drop(s);
            repaint();
        }
    });
    if spawned.is_err() {
        if let Ok(mut s) = state.lock() {
            s.running = false;
            s.error = Some("could not start a background thread".into());
        }
    }
    DryRun { state, cancel, inputs }
}

// ================================================================== wizard

/// What the wizard asks the app to do this frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WizardAction {
    None,
    Browse,
    BrowseStdin,
    BrowseDir,
    OpenExamples,
    OpenDirect,
    Run,
    LoadOnly,
}

pub const STEPS: [&str; 4] = ["Choose", "Inspect", "Configure", "Review"];
const W: f32 = 780.0;
const H: f32 = 680.0;
const HEADER_H: f32 = 118.0;
const FOOTER_H: f32 = 62.0;
pub const EXAMPLE_ASM: &str = "# Sum 1..100 and exit with the result (5050) in a0.
    .text
    .globl _start
_start:
    li   t0, 1
    li   t1, 100
    li   a0, 0
loop:
    add  a0, a0, t0
    addi t0, t0, 1
    ble  t0, t1, loop
    li   a7, 93          # exit(a0)
    ecall
";

pub struct Wizard {
    pub open: bool,
    pub step: usize,
    step_changed: f64,
    forward: bool,
    pub source: Option<ImportSource>,
    pub inspection: Option<Inspection>,
    /// The inspection's "Set up OpenCL support" was clicked.
    pub opencl_setup: bool,
    pub paste_mode: bool,
    pub paste: String,
    pub dry: Option<DryRun>,
    pub args: String,
    /// The name shown in the menu ("Your programs") and the title bar.
    pub name: String,
    /// What the program does, in the user's words (optional).
    pub description: String,
    /// Standard-input file (empty: none).
    pub stdin: String,
    /// `KEY=VALUE` lines.
    pub env: String,
    /// `guest=host` lines.
    pub files: String,
    /// Save the import into "Your programs".
    pub save: bool,
    /// The saved program being edited (its metadata file), if any.
    pub editing: Option<PathBuf>,
    /// Opened in GPU mode: GPU kernels are offered first.
    pub gpu: bool,
    /// The Standard input "Choose..." button was pressed.
    browse_stdin: bool,
    pub preset: String,
    pub gpu_preset: String,
    pub watchable: bool,
    pub max_insts: u64,
    pub warmup: u64,
    pub roi_only: bool,
    pub sampling: bool,
    pub unit: u64,
    pub interval: u64,
    pub pipeview: u32,
    pub last_dir: Option<PathBuf>,
    help_open: bool,
    copied: Option<(u64, Instant)>,
    focus_next: bool,
    repaint: Option<egui::Context>,
}

impl Default for Wizard {
    fn default() -> Self {
        Wizard {
            open: false,
            step: 0,
            step_changed: 0.0,
            forward: true,
            source: None,
            inspection: None,
            opencl_setup: false,
            paste_mode: false,
            paste: String::new(),
            dry: None,
            args: String::new(),
            name: String::new(),
            description: String::new(),
            stdin: String::new(),
            env: String::new(),
            files: String::new(),
            save: true,
            editing: None,
            browse_stdin: false,
            gpu: false,
            preset: "ooo-medium".into(),
            gpu_preset: "edu-small".into(),
            watchable: true,
            max_insts: 0,
            warmup: 0,
            roi_only: false,
            sampling: false,
            unit: 10_000,
            interval: 1_000_000,
            pipeview: 4096,
            last_dir: None,
            help_open: false,
            copied: None,
            focus_next: false,
            repaint: None,
        }
    }
}

impl Wizard {
    /// Open at the first step (options from earlier imports are kept).
    pub fn open_fresh(&mut self) {
        self.cancel_dry();
        self.open = true;
        self.source = None;
        self.inspection = None;
        self.dry = None;
        self.paste_mode = false;
        self.go(0, true);
    }

    /// Open with a file already chosen (drag and drop), at the Inspect step.
    pub fn open_with(&mut self, path: &Path) {
        self.open = true;
        self.set_file(path);
        self.go(1, true);
    }

    /// Choose a file (step 1) and analyse it.
    pub fn set_file(&mut self, path: &Path) {
        self.cancel_dry();
        self.paste_mode = false;
        self.source = Some(ImportSource::File(path.to_path_buf()));
        self.inspection = Some(inspect_path(path));
        self.dry = None;
        self.args.clear();
        self.name = self.source.as_ref().map(|s| s.name()).unwrap_or_default();
        self.description.clear();
        self.stdin.clear();
        self.env.clear();
        self.files.clear();
        self.editing = None;
        self.last_dir = path.parent().map(|p| p.to_path_buf());
        self.focus_next = true;
    }

    fn set_paste(&mut self) {
        self.cancel_dry();
        self.source = Some(ImportSource::Pasted(self.paste.clone()));
        self.inspection = Some(inspect_asm("pasted.s", &self.paste));
        self.dry = None;
        if self.name.is_empty() {
            self.name = "pasted.s".into();
        }
    }

    fn cancel_dry(&self) {
        if let Some(d) = &self.dry {
            d.cancel();
        }
    }

    pub fn go(&mut self, step: usize, forward: bool) {
        self.forward = forward;
        self.step = step.min(3);
        self.step_changed = -1.0;
        self.focus_next = true;
    }

    /// The step transition (and the window's fade-in) has finished.
    pub fn settled(&self, now: f64) -> bool {
        self.step_changed >= 0.0 && now - self.step_changed > 0.4
    }

    pub fn kind(&self) -> ImportKind {
        self.inspection.as_ref().map(|i| i.kind).unwrap_or(ImportKind::Unknown)
    }

    /// Program arguments (argv[1..]).
    pub fn argv(&self) -> Vec<String> {
        split_args(&self.args)
    }

    /// The standard input, environment and files typed in Configure.
    pub fn run_spec(&self) -> Result<crate::worker::RunSpec, String> {
        let lines = |t: &str| t.lines().map(str::trim).filter(|l| !l.is_empty()).map(String::from).collect::<Vec<_>>();
        let mut spec = crate::worker::RunSpec {
            stdin: Some(self.stdin.trim()).filter(|s| !s.is_empty()).map(PathBuf::from),
            env: lines(&self.env),
            files: Vec::new(),
        };
        for kv in &spec.env {
            if !kv.contains('=') || kv.starts_with('=') {
                return Err(format!("environment: `{kv}` is not KEY=VALUE"));
            }
        }
        for l in lines(&self.files) {
            let (g, h) = l.split_once('=').ok_or_else(|| format!("files: `{l}` is not guest=host"))?;
            let (g, h) = (g.trim(), h.trim());
            if !g.starts_with('/') {
                return Err(format!("files: the guest path `{g}` must start with /"));
            }
            if !Path::new(h).exists() {
                return Err(format!("files: {h} does not exist"));
            }
            spec.files.push((g.to_string(), PathBuf::from(h)));
        }
        if let Some(p) = &spec.stdin {
            if !p.is_file() {
                return Err(format!("standard input: {} is not a file", p.display()));
            }
        }
        Ok(spec)
    }

    /// Fill the input fields from a saved run specification.
    pub fn set_run_spec(&mut self, spec: &crate::worker::RunSpec) {
        self.stdin = spec.stdin.as_ref().map(|p| p.display().to_string()).unwrap_or_default();
        self.env = spec.env.join("\n");
        self.files = spec.files.iter().map(|(g, h)| format!("{g}={}", h.display())).collect::<Vec<_>>().join("\n");
    }

    pub fn dry_insts(&self) -> Option<u64> {
        let d = self.dry.as_ref()?.snapshot();
        (d.ended || d.capped).then_some(d.insts)
    }

    /// Why Next is disabled (None = enabled).
    pub fn blocked(&self) -> Option<&'static str> {
        match self.step {
            0 if self.paste_mode && self.paste.trim().is_empty() => Some("Write or paste some assembly first"),
            0 if !self.paste_mode && self.source.is_none() => Some("Choose a file first"),
            1 => match &self.inspection {
                Some(i) if !i.ok() => Some("Fix the errors listed above, or choose another file"),
                None => Some("Choose a file first"),
                _ => None,
            },
            2 if self.run_spec().is_err() => Some("Fix the input, environment or files above"),
            _ => None,
        }
    }

    pub fn next(&mut self) {
        if self.blocked().is_some() || self.step >= 3 {
            return;
        }
        if self.step == 0 && self.paste_mode {
            self.set_paste();
        }
        // Review: a dry run of other arguments or inputs measures again.
        if self.step == 2 && self.dry.as_ref().is_some_and(|d| d.inputs != self.dry_inputs()) {
            self.start_dry();
        }
        self.go(self.step + 1, true);
    }

    /// The arguments (argv[0] included) and inputs a dry run would use now.
    pub fn dry_inputs(&self) -> (Vec<String>, crate::worker::RunSpec) {
        let mut argv = vec![self.source.as_ref().map(|s| s.name()).unwrap_or_default()];
        argv.extend(self.argv());
        (argv, self.run_spec().unwrap_or_default())
    }

    fn back(&mut self) {
        if self.step > 0 {
            self.go(self.step - 1, false);
        }
    }

    pub fn start_dry(&mut self) {
        let Some(src) = self.source.clone() else { return };
        self.cancel_dry();
        let ctx = self.repaint.clone();
        let mut argv = vec![src.name()];
        argv.extend(self.argv());
        // Inputs that do not read yet run without them (Configure says why).
        let io = self.run_spec().unwrap_or_default();
        self.dry = Some(start_dry_run(src, self.kind(), argv, io, move || {
            if let Some(c) = &ctx {
                c.request_repaint();
            }
        }));
    }

    pub fn close(&mut self) {
        self.cancel_dry();
        self.open = false;
    }

    /// Show the wizard; returns the requested action.
    pub fn show(&mut self, ctx: &egui::Context) -> WizardAction {
        if !self.open {
            return WizardAction::None;
        }
        self.repaint = Some(ctx.clone());
        let now = ctx.input(|i| i.time);
        if self.step_changed < 0.0 {
            self.step_changed = now;
        }
        let mut action = WizardAction::None;
        // Fit small windows.
        let screen = ctx.content_rect();
        let w = W.min(screen.width() - 40.0);
        let h = H.min(screen.height() - 40.0);
        let frame = egui::Frame::new()
            .fill(theme::CARD)
            .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
            .corner_radius(CornerRadius::same(14))
            .shadow(egui::Shadow { offset: [0, 16], blur: 48, spread: 0, color: Color32::from_black_alpha(160) })
            .inner_margin(Margin::ZERO);
        let resp = egui::Modal::new(egui::Id::unique("import_wizard"))
            .backdrop_color(Color32::from_black_alpha(160))
            .frame(frame)
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                ui.set_width(w);
                ui.set_height(h);
                self.header(ui, w, &mut action);
                let body_h = h - HEADER_H - FOOTER_H;
                let (rect, _) = ui.allocate_exact_size(vec2(w, body_h), Sense::hover());
                // Slide and fade between steps.
                let t = if theme::reduced_motion() {
                    1.0
                } else {
                    ((now - self.step_changed) as f32 / 0.24).clamp(0.0, 1.0)
                };
                let e = 1.0 - (1.0 - t).powi(3);
                if t < 1.0 {
                    ctx.request_repaint();
                }
                let dx = (1.0 - e) * 36.0 * if self.forward { 1.0 } else { -1.0 };
                let inner = Rect::from_min_max(rect.min + vec2(28.0, 16.0), rect.max - vec2(14.0, 0.0))
                    .translate(vec2(dx, 0.0));
                let mut child = ui.new_child(UiBuilder::new().max_rect(inner).layout(Layout::top_down(Align::Min)));
                child.set_clip_rect(rect);
                child.multiply_opacity(e.max(0.02));
                child.spacing_mut().item_spacing.y = 6.0;
                egui::ScrollArea::vertical()
                    .id_salt(("wizard_body", self.step))
                    .auto_shrink([false, false])
                    .max_height(inner.height())
                    .show(&mut child, |ui| {
                        ui.set_width(inner.width() - 16.0);
                        match self.step {
                            0 => self.step_choose(ui, &mut action),
                            1 => self.step_inspect(ui),
                            2 => self.step_configure(ui),
                            _ => self.step_review(ui),
                        }
                        ui.add_space(14.0);
                    });
                self.footer(ui, w, &mut action);
            });
        if std::mem::take(&mut self.browse_stdin) {
            action = WizardAction::BrowseStdin;
        }
        // Keyboard: Enter = Next / Run (not while typing in a text field), Esc = Cancel.
        let typing = ctx.egui_wants_keyboard_input();
        let (enter, esc) = ctx.input_mut(|i| {
            (
                !typing && i.consume_key(egui::Modifiers::NONE, Key::Enter),
                resp.is_top_modal && !resp.any_popup_open && i.consume_key(egui::Modifiers::NONE, Key::Escape),
            )
        });
        if esc {
            self.close();
        } else if enter {
            if self.step == 3 {
                action = WizardAction::Run;
            } else {
                self.next();
            }
        }
        if self.dry.as_ref().map(|d| d.snapshot().running).unwrap_or(false) {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        action
    }

    // ------------------------------------------------------------- chrome
    fn header(&mut self, ui: &mut egui::Ui, w: f32, action: &mut WizardAction) {
        let (rect, _) = ui.allocate_exact_size(vec2(w, HEADER_H), Sense::hover());
        let p = ui.painter().clone();
        p.rect_filled(rect, CornerRadius { nw: 14, ne: 14, sw: 0, se: 0 }, theme::SURFACE);
        // Title with an icon tile.
        let tile = Rect::from_min_size(rect.min + vec2(28.0, 20.0), vec2(36.0, 36.0));
        p.rect_filled(tile, CornerRadius::same(9), theme::mix(theme::SURFACE, theme::ACCENT, 0.16));
        widgets::paint_icon(&p, tile.shrink(10.0), Icon::Upload, theme::ACCENT);
        p.text(
            pos2(tile.right() + 14.0, tile.top() - 1.0),
            Align2::LEFT_TOP,
            if self.gpu { "Import a GPU kernel" } else { "Import a program" },
            FontId::new(18.0, theme::semibold()),
            theme::TEXT,
        );
        let sub = match self.step {
            0 if self.gpu => "Choose a SIMT, OpenCL C or SPIR-V kernel, or a launch plan.",
            0 => "Choose a program file, or write RISC-V assembly directly.",
            1 => "simpipe checked the program. Review the findings and try a quick dry run.",
            2 => "Pick the machine to simulate and how the run should start.",
            _ => "Everything is ready. Review the summary and start the simulation.",
        };
        p.text(
            pos2(tile.right() + 14.0, tile.top() + 22.0),
            Align2::LEFT_TOP,
            sub,
            FontId::proportional(13.0),
            theme::TEXT_2,
        );
        // Close button.
        let cr = Rect::from_center_size(pos2(rect.right() - 30.0, rect.top() + 30.0), vec2(28.0, 28.0));
        let cresp = ui.interact(cr, ui.scope_id().with("wiz_close"), Sense::click());
        if cresp.hovered() {
            p.rect_filled(cr, CornerRadius::same(6), theme::HOVER);
        }
        widgets::paint_icon(&p, cr.shrink(8.0), Icon::Close, if cresp.hovered() { theme::TEXT } else { theme::TEXT_2 });
        if cresp.on_hover_text("Cancel (Esc)").clicked() {
            self.close();
            *action = WizardAction::None;
        }
        // Step indicator with an animated progress line.
        let y = rect.top() + 90.0;
        let x0 = rect.left() + 28.0;
        let span = (w - 56.0) / 4.0;
        let prog =
            ui.ctx().animate_value_with_time(ui.scope_id().with("wiz_prog"), self.step as f32, theme::motion(0.3));
        let font = FontId::new(13.0, theme::semibold());
        for (i, label) in STEPS.iter().enumerate() {
            let cx = x0 + i as f32 * span + 12.0;
            if i + 1 < STEPS.len() {
                let lw = p.layout_no_wrap(label.to_string(), font.clone(), theme::TEXT).size().x;
                let xa = cx + 20.0 + lw + 12.0;
                let xb = x0 + (i + 1) as f32 * span - 6.0;
                if xb > xa {
                    p.line_segment([pos2(xa, y), pos2(xb, y)], Stroke::new(2.0, theme::BORDER_STRONG));
                    let f = (prog - i as f32).clamp(0.0, 1.0);
                    if f > 0.0 {
                        p.line_segment([pos2(xa, y), pos2(xa + (xb - xa) * f, y)], Stroke::new(2.0, theme::ACCENT));
                    }
                }
            }
            let c = pos2(cx, y);
            let done = i < self.step;
            let cur = i == self.step;
            if done {
                p.circle_filled(c, 11.0, theme::ACCENT_FILL);
                widgets::paint_icon(&p, Rect::from_center_size(c, vec2(11.0, 11.0)), Icon::Check, theme::ON_FILL);
            } else if cur {
                p.circle_stroke(c, 14.5, Stroke::new(3.0, theme::mix(theme::SURFACE, theme::ACCENT, 0.35)));
                p.circle_filled(c, 11.0, theme::ACCENT_FILL);
                p.text(
                    c,
                    Align2::CENTER_CENTER,
                    (i + 1).to_string(),
                    FontId::new(12.0, theme::semibold()),
                    theme::ON_FILL,
                );
            } else {
                p.circle_stroke(c, 10.5, Stroke::new(1.5, theme::BORDER_STRONG));
                p.text(
                    c,
                    Align2::CENTER_CENTER,
                    (i + 1).to_string(),
                    FontId::new(12.0, theme::semibold()),
                    theme::TEXT_3,
                );
            }
            let col = if cur {
                theme::TEXT
            } else if done {
                theme::TEXT_2
            } else {
                theme::TEXT_3
            };
            p.text(pos2(cx + 20.0, y), Align2::LEFT_CENTER, *label, font.clone(), col);
        }
        p.line_segment([rect.left_bottom(), rect.right_bottom()], Stroke::new(1.0, theme::BORDER));
    }

    fn footer(&mut self, ui: &mut egui::Ui, w: f32, action: &mut WizardAction) {
        let (rect, _) = ui.allocate_exact_size(vec2(w, FOOTER_H), Sense::hover());
        let p = ui.painter();
        p.rect_filled(rect, CornerRadius { nw: 0, ne: 0, sw: 14, se: 14 }, theme::SURFACE);
        p.line_segment([rect.left_top(), rect.right_top()], Stroke::new(1.0, theme::BORDER));
        let inner = rect.shrink2(vec2(28.0, 0.0));
        let mut child = ui.new_child(UiBuilder::new().max_rect(inner).layout(Layout::left_to_right(Align::Center)));
        child.spacing_mut().item_spacing.x = 10.0;
        if widgets::button_sized(&mut child, None, "Cancel", Kind::Ghost, 34.0)
            .on_hover_text("Close the wizard (Esc)")
            .clicked()
        {
            self.close();
        }
        child.label(theme::hint(format!("Step {} of 4", self.step + 1)));
        child.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if self.step == 3 {
                let run = widgets::button_sized(ui, Some(Icon::Play), "Run now", Kind::Run, 34.0)
                    .on_hover_text("Load the program and start simulating (Enter)");
                if self.focus_next {
                    run.request_focus();
                    self.focus_next = false;
                }
                if run.clicked() {
                    *action = WizardAction::Run;
                }
                if widgets::button_sized(ui, Some(Icon::Check), "Load only", Kind::Secondary, 34.0)
                    .on_hover_text("Load the program without starting it")
                    .clicked()
                {
                    *action = WizardAction::LoadOnly;
                }
            } else {
                let blocked = self.blocked();
                let r = ui
                    .add_enabled_ui(blocked.is_none(), |ui| {
                        widgets::button_sized(ui, Some(Icon::ArrowRight), "Next", Kind::Primary, 34.0)
                    })
                    .inner;
                let r = match blocked {
                    Some(why) => r.on_disabled_hover_text(why),
                    None => r.on_hover_text("Continue (Enter)"),
                };
                if r.clicked() {
                    self.next();
                }
                if let Some(why) = blocked {
                    ui.label(RichText::new(why).size(12.0).color(theme::TEXT_3));
                }
            }
            if self.step > 0
                && widgets::button_sized(ui, Some(Icon::ArrowLeft), "Back", Kind::Secondary, 34.0).clicked()
            {
                self.back();
            }
        });
    }

    // ------------------------------------------------------- step 1: choose
    fn step_choose(&mut self, ui: &mut egui::Ui, action: &mut WizardAction) {
        if self.gpu {
            self.paste_mode = false;
        } else {
            let sel = usize::from(self.paste_mode);
            if let Some(i) = widgets::segmented(ui, "wiz_src", &["From a file", "Write assembly"], sel, 30.0) {
                self.paste_mode = i == 1;
            }
            ui.add_space(8.0);
        }
        if self.paste_mode {
            ui.label(theme::dim(
                "Write RISC-V assembly for the built-in assembler: no toolchain needed. \
                 End the program with the exit system call (a7 = 93).",
            ));
            ui.add_space(4.0);
            egui::Frame::new()
                .fill(theme::BG)
                .stroke(Stroke::new(1.0, theme::BORDER))
                .corner_radius(8)
                .inner_margin(Margin::same(8))
                .show(ui, |ui| {
                    let r = ui.add(
                        egui::TextEdit::multiline(&mut self.paste)
                            .code_editor()
                            .frame(egui::Frame::NONE)
                            .desired_rows(16)
                            .desired_width(f32::INFINITY)
                            .hint_text(RichText::new(EXAMPLE_ASM).color(theme::TEXT_3).monospace()),
                    );
                    if self.focus_next {
                        r.request_focus();
                        self.focus_next = false;
                    }
                });
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if widgets::button(ui, Some(Icon::Code), "Insert example", Kind::Secondary).clicked() {
                    self.paste = EXAMPLE_ASM.to_string();
                }
                ui.label(theme::hint(
                    "Labels, pseudo-instructions (li, la, call, ret) and data directives are supported.",
                ));
            });
            return;
        }
        // Drop zone.
        let hovering_files = ui.ctx().input(|i| !i.raw.hovered_files.is_empty());
        let (zone, zresp) = ui.allocate_exact_size(vec2(ui.available_width(), 116.0), Sense::click());
        let p = ui.painter().clone();
        let hot = hovering_files || zresp.hovered();
        let a = ui.ctx().animate_bool_with_time(ui.scope_id().with("wiz_drop_hot"), hot, theme::motion(0.15));
        p.rect_filled(zone, CornerRadius::same(12), theme::mix(theme::BG, theme::ACCENT, 0.03 + 0.07 * a));
        dashed_rect(&p, zone.shrink(1.0), theme::mix(theme::BORDER_STRONG, theme::ACCENT, a));
        let c = zone.center();
        let ic = pos2(c.x, zone.top() + 32.0);
        p.circle_filled(ic, 21.0, theme::mix(theme::BG, theme::ACCENT, 0.14 + 0.08 * a));
        widgets::paint_icon(
            &p,
            Rect::from_center_size(ic - vec2(0.0, 2.0 * a), vec2(20.0, 20.0)),
            Icon::Upload,
            theme::ACCENT,
        );
        p.text(
            pos2(c.x, zone.top() + 67.0),
            Align2::CENTER_CENTER,
            if hovering_files { "Release to import" } else { "Drop a file here, or click to browse" },
            FontId::new(14.5, theme::semibold()),
            theme::TEXT,
        );
        p.text(
            pos2(c.x, zone.top() + 89.0),
            Align2::CENTER_CENTER,
            if self.gpu {
                "SIMT .simt, OpenCL C .cl, SPIR-V .spv kernel or a .toml launch plan"
            } else {
                "ELF executable, x86-64 .o, RISC-V .s, a checkpoint or a gem5 .csv trace"
            },
            FontId::proportional(12.5),
            theme::TEXT_3,
        );
        if zresp.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
            *action = WizardAction::Browse;
        }
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if widgets::button(ui, Some(Icon::Open), "Browse...", Kind::Primary).clicked() {
                *action = WizardAction::Browse;
            }
            if !self.gpu
                && widgets::button(ui, Some(Icon::Wave), "Trace directory...", Kind::Secondary)
                    .on_hover_text("Choose a directory of histtab_tid_*.csv gem5 traces")
                    .clicked()
            {
                *action = WizardAction::BrowseDir;
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .link(RichText::new("Open a file without the wizard").size(12.5))
                    .on_hover_text("The plain file dialog; loads with the current settings")
                    .clicked()
                {
                    *action = WizardAction::OpenDirect;
                }
            });
        });
        // Selected file.
        if let (Some(ImportSource::File(path)), Some(ins)) = (&self.source, &self.inspection) {
            ui.add_space(6.0);
            let (lv, msg) = match ins.first_error() {
                Some(e) => (Lv::Err, e.title.clone()),
                None => (Lv::Ok, "Ready: press Next for details".to_string()),
            };
            egui::Frame::new()
                .fill(theme::RAISED)
                .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
                .corner_radius(10)
                .inner_margin(Margin::symmetric(14, 10))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        icon_tile(ui, ins.kind.icon(), 36.0, theme::RAISED);
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 2.0;
                            ui.label(RichText::new(&ins.name).family(theme::semibold()).size(14.0).color(theme::TEXT));
                            let shown = shorten_path(&path.display().to_string(), 64);
                            ui.label(RichText::new(shown).size(11.5).color(theme::TEXT_3));
                        });
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            status_pill(ui, lv, &msg);
                        });
                    });
                });
        }
        ui.add_space(10.0);
        ui.label(theme::caption("Supported inputs"));
        let formats: [(Icon, &str, &str, &str); 6] = if self.gpu {
            [
                (
                    Icon::Gpu,
                    "SIMT GPU kernel",
                    "Assembly for the open SIMT GPU model; launched from the Launch tab.",
                    "k.simt",
                ),
                (Icon::Gpu, "OpenCL C kernel", "Compiled to SPIR-V, then translated to SIMT (needs clang).", "k.cl"),
                (
                    Icon::Gpu,
                    "SPIR-V kernel",
                    "A compiled OpenCL kernel; translated to SIMT, no compiler needed.",
                    "k.spv",
                ),
                (Icon::Gpu, "Launch plan", "Kernels on streams (TOML); the app opens its first launch.", "plan.toml"),
                (
                    Icon::Book,
                    "Bundled GPU examples",
                    "Vector add, SAXPY, reductions, matrix multiply and the OpenCL suite.",
                    "",
                ),
                (Icon::Cpu, "CPU programs", "Switch to CPU mode to import ELF files, assembly and traces.", ""),
            ]
        } else {
            [
                (Icon::Cpu, "Static ELF executable", "RISC-V RV64GC or x86-64 Linux, built with -static.", "prog"),
                (Icon::Cpu, "x86-64 object file", "Output of clang -c; linked in place at _start or main.", "prog.o"),
                (Icon::Code, "RISC-V assembly", "Assembled by the built-in assembler; no toolchain.", "prog.s"),
                (Icon::Wave, "gem5 CSV trace", "Legacy traces: one file or a histtab_tid_* directory.", "trace.csv"),
                (
                    Icon::Cpu,
                    "Checkpoint",
                    "Written by simpipe checkpoint; continues from its saved state.",
                    "prog.ckpt",
                ),
                (Icon::Book, "Bundled examples", "CoreMark, Dhrystone, Embench-IoT and demos, ready to run.", ""),
            ]
        };
        let gap = 10.0;
        let cw = ((ui.available_width() - gap) / 2.0).floor();
        for row in formats.chunks(2) {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for (ic, title, about, ex) in row {
                    if format_card(ui, cw, *ic, title, about, ex).clicked() {
                        *action = if ex.is_empty() { WizardAction::OpenExamples } else { WizardAction::Browse };
                    }
                }
            });
        }
        ui.add_space(8.0);
        if self.gpu {
            return;
        }
        // Build help.
        let hdr = egui::CollapsingHeader::new(
            RichText::new("How do I build a program for simpipe?").family(theme::semibold()).color(theme::TEXT),
        )
        .id_salt("wiz_help")
        .default_open(self.help_open)
        .show(ui, |ui| {
            ui.label(theme::dim(
                "Any static RV64GC or x86-64 Linux toolchain works. The easiest is zig, which installs with pip \
                 and cross-compiles for both targets from any host:",
            ));
            ui.add_space(2.0);
            self.code_block(ui, 1, "pip install ziglang");
            self.code_block(ui, 2, &build_cmd("riscv64-linux-musl"));
            self.code_block(ui, 3, &build_cmd("x86_64-linux-musl"));
            ui.horizontal_wrapped(|ui| {
                ui.label(theme::hint("No compiler at hand?"));
                if ui.link(RichText::new("Browse the bundled examples").size(12.5)).clicked() {
                    *action = WizardAction::OpenExamples;
                }
                ui.label(theme::hint("or switch to Write assembly above."));
            });
        });
        self.help_open = hdr.fully_open();
    }

    fn code_block(&mut self, ui: &mut egui::Ui, id: u64, code: &str) {
        let copied = self.copied.map(|(i, t)| i == id && t.elapsed().as_secs_f32() < 1.6).unwrap_or(false);
        if copied {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
        }
        egui::Frame::new()
            .fill(theme::BG)
            .stroke(Stroke::new(1.0, theme::BORDER))
            .corner_radius(6)
            .inner_margin(Margin { left: 10, right: 4, top: 4, bottom: 4 })
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.add(egui::Label::new(RichText::new(code).monospace().size(12.0).color(theme::TEXT)).wrap());
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let (label, icon) = if copied { ("Copied", Icon::Check) } else { ("Copy", Icon::Copy) };
                        if widgets::button_sized(ui, Some(icon), label, Kind::Ghost, 24.0)
                            .on_hover_text("Copy to the clipboard")
                            .clicked()
                        {
                            ui.ctx().copy_text(code.to_string());
                            self.copied = Some((id, Instant::now()));
                        }
                    });
                });
            });
    }

    // ------------------------------------------------------ step 2: inspect
    fn step_inspect(&mut self, ui: &mut egui::Ui) {
        let Some(ins) = self.inspection.clone() else {
            ui.label(theme::dim("Choose a program first."));
            return;
        };
        summary_card(ui, &ins, if ins.ok() { (Lv::Ok, "Ready to simulate") } else { (Lv::Err, "Needs attention") });
        ui.add_space(8.0);
        ui.label(theme::caption("Findings"));
        for (k, c) in ins.checks.iter().enumerate() {
            self.check_row(ui, 100 + k as u64, c);
        }
        if ins.ok() {
            ui.add_space(6.0);
            self.dry_run_card(ui, &ins);
        }
        if !ins.facts.is_empty() {
            ui.add_space(6.0);
            ui.label(theme::caption("Details"));
            egui::Frame::new()
                .fill(theme::CARD)
                .stroke(Stroke::new(1.0, theme::BORDER))
                .corner_radius(8)
                .inner_margin(Margin::symmetric(14, 10))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    let colw = ((ui.available_width() - 24.0) / 2.0).floor();
                    let rows = ins.facts.len().div_ceil(2);
                    let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), rows as f32 * 24.0), Sense::hover());
                    let p = ui.painter();
                    for (i, (k, v)) in ins.facts.iter().enumerate() {
                        let x = r.left() + (i % 2) as f32 * (colw + 24.0);
                        let y = r.top() + (i / 2) as f32 * 24.0 + 12.0;
                        p.text(pos2(x, y), Align2::LEFT_CENTER, k, FontId::proportional(12.5), theme::TEXT_3);
                        let shown: String = v.chars().take(((colw - 120.0) / 7.5) as usize).collect();
                        p.text(pos2(x + 116.0, y), Align2::LEFT_CENTER, shown, FontId::monospace(12.5), theme::TEXT);
                    }
                });
        }
        if let Some(pv) = &ins.preview {
            if !pv.lines.is_empty() {
                ui.add_space(6.0);
                ui.label(theme::caption(&pv.title));
                preview_block(ui, pv);
            }
        }
    }

    fn check_row(&mut self, ui: &mut egui::Ui, id: u64, c: &Check) {
        let (col, ic) = c.lv.style();
        let (fill, stroke) = match c.lv {
            Lv::Err => (theme::mix(theme::CARD, theme::ERROR, 0.08), theme::mix(theme::CARD, theme::ERROR, 0.45)),
            Lv::Warn => (theme::mix(theme::CARD, theme::WARN, 0.06), theme::mix(theme::CARD, theme::WARN, 0.35)),
            _ => (theme::CARD, theme::BORDER),
        };
        egui::Frame::new()
            .fill(fill)
            .stroke(Stroke::new(1.0, stroke))
            .corner_radius(8)
            .inner_margin(Margin::symmetric(12, 9))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal_top(|ui| {
                    let (r, _) = ui.allocate_exact_size(vec2(22.0, 22.0), Sense::hover());
                    ui.painter().circle_filled(r.center(), 10.0, theme::mix(fill, col, 0.18));
                    widgets::paint_icon(ui.painter(), r.shrink(5.5), ic, col);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 3.0;
                        ui.label(RichText::new(&c.title).family(theme::semibold()).size(13.5).color(theme::TEXT));
                        if !c.detail.is_empty() {
                            ui.add(egui::Label::new(RichText::new(&c.detail).size(12.5).color(theme::TEXT_2)).wrap());
                        }
                        if let Some(fix) = &c.fix {
                            ui.add_space(2.0);
                            self.code_block(ui, id, fix);
                        }
                        if c.title == OPENCL_NEEDED {
                            ui.add_space(4.0);
                            if widgets::button(ui, Some(Icon::Upload), "Set up OpenCL support...", Kind::Primary)
                                .clicked()
                            {
                                self.opencl_setup = true;
                            }
                        }
                    });
                });
            });
    }

    fn dry_run_card(&mut self, ui: &mut egui::Ui, ins: &Inspection) {
        egui::Frame::new()
            .fill(theme::CARD)
            .stroke(Stroke::new(1.0, theme::BORDER))
            .corner_radius(8)
            .inner_margin(Margin::symmetric(14, 12))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    widgets::icon(ui, Icon::Terminal, 16.0, theme::TEXT_2);
                    ui.label(theme::h("Dry run"));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let running = self.dry.as_ref().map(|d| d.snapshot().running).unwrap_or(false);
                        if ins.kind.is_gpu() {
                            ui.add_enabled_ui(false, |ui| widgets::button(ui, Some(Icon::Play), "Dry run", Kind::Secondary))
                                .inner
                                .on_disabled_hover_text("Kernels run from the GPU Launch tab");
                        } else if running {
                            if widgets::button(ui, Some(Icon::Close), "Cancel", Kind::Secondary).clicked() {
                                self.cancel_dry();
                            }
                        } else {
                            let label = if self.dry.is_some() { "Run again" } else { "Dry run" };
                            if widgets::button(ui, Some(Icon::Play), label, Kind::Primary)
                                .on_hover_text("Run the program functionally (no timing model)")
                                .clicked()
                            {
                                self.start_dry();
                            }
                        }
                    });
                });
                ui.add(
                    egui::Label::new(
                        RichText::new(if ins.kind.is_gpu() {
                            "Kernels need launch arguments, so they are checked when launched from the Launch tab."
                                .to_string()
                        } else {
                            format!(
                                "Executes the program functionally, without the timing model, to confirm it runs and to \
                                 measure its length. Stops after {}M instructions or {:.0} seconds; runs in the background.",
                                DRY_MAX_INSTS / 1_000_000,
                                DRY_MAX_SECS
                            )
                        })
                        .size(12.5)
                        .color(theme::TEXT_3),
                    )
                    .wrap(),
                );
                let Some(d) = self.dry.as_ref().map(|d| d.snapshot()) else { return };
                ui.add_space(6.0);
                let mips = if d.secs > 0.0 { d.insts as f64 / d.secs / 1e6 } else { 0.0 };
                let (lv, title, detail) = if d.running {
                    (
                        Lv::Info,
                        format!("Running: {} instructions", widgets::fmt_sep(d.insts)),
                        format!("{:.1} s elapsed", d.secs),
                    )
                } else if let Some(e) = &d.error {
                    (
                        Lv::Err,
                        "The program stopped with an error".to_string(),
                        format!("{e}. The detailed simulation would stop at the same point."),
                    )
                } else if d.ended {
                    (
                        Lv::Ok,
                        format!(
                            "Ran to completion: {} instructions, exit code {}",
                            widgets::fmt_count(d.insts),
                            d.exit.map(|e| e.to_string()).unwrap_or_else(|| "none".into())
                        ),
                        format!("{:.2} s at {:.0} MIPS functional speed.", d.secs, mips),
                    )
                } else if d.capped {
                    (
                        Lv::Warn,
                        format!("Still running after {} instructions", widgets::fmt_count(d.insts)),
                        format!(
                            "A long program ({:.0} MIPS for {:.1} s). Consider a stop-after limit or statistical \
                             sampling in the next step.",
                            mips, d.secs
                        ),
                    )
                } else {
                    (Lv::Info, "Dry run cancelled".to_string(), format!("{} instructions executed.", widgets::fmt_sep(d.insts)))
                };
                ui.horizontal_top(|ui| {
                    if d.running {
                        ui.add(egui::Spinner::new().size(16.0).color(theme::ACCENT));
                    } else {
                        let (c, ic) = lv.style();
                        widgets::icon(ui, ic, 16.0, c);
                    }
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 2.0;
                        ui.label(RichText::new(title).family(theme::semibold()).color(theme::TEXT));
                        ui.add(egui::Label::new(RichText::new(detail).size(12.5).color(theme::TEXT_2)).wrap());
                    });
                });
                if !d.output.trim().is_empty() {
                    ui.add_space(6.0);
                    ui.label(theme::caption("Program output"));
                    egui::Frame::new()
                        .fill(theme::BG)
                        .stroke(Stroke::new(1.0, theme::BORDER))
                        .corner_radius(6)
                        .inner_margin(Margin::symmetric(10, 8))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.label(RichText::new(d.output.trim_end()).monospace().size(11.5).color(theme::TEXT));
                        });
                }
            });
    }

    // ---------------------------------------------------- step 3: configure
    fn step_configure(&mut self, ui: &mut egui::Ui) {
        let gpu_kind = self.kind().is_gpu();
        let kind = self.kind();
        ui.label(theme::caption("Name"));
        let r = ui.add(
            egui::TextEdit::singleline(&mut self.name)
                .desired_width(f32::INFINITY)
                .margin(Margin::symmetric(8, 6))
                .hint_text("The name in the PROGRAM menu"),
        );
        if self.focus_next {
            r.request_focus();
            self.focus_next = false;
        }
        ui.label(theme::caption("Description"));
        ui.add(
            egui::TextEdit::multiline(&mut self.description)
                .desired_width(f32::INFINITY)
                .desired_rows(2)
                .margin(Margin::symmetric(8, 6))
                .hint_text("What does this program do? (optional)"),
        );
        ui.label(theme::hint("Shown when you hover the program in the PROGRAM menu, under Your programs."));
        ui.add_space(10.0);
        let takes_input = !gpu_kind && !matches!(kind, ImportKind::Trace | ImportKind::Checkpoint);
        if takes_input {
            ui.label(theme::caption("Program arguments"));
            ui.add(
                egui::TextEdit::singleline(&mut self.args)
                    .desired_width(f32::INFINITY)
                    .margin(Margin::symmetric(8, 6))
                    .hint_text("Optional, e.g.  -n 100 \"two words\""),
            );
            let name = self.source.as_ref().map(|s| s.name()).unwrap_or_default();
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(6.0, 4.0);
                ui.label(theme::hint("argv"));
                pill(ui, &format!("[0] {name}"), theme::TEXT_3);
                for (i, a) in self.argv().iter().enumerate() {
                    pill(ui, &format!("[{}] {a}", i + 1), theme::ACCENT);
                }
                ui.label(theme::hint("Quotes group words, as in a shell."));
            });
            ui.add_space(10.0);
            self.input_card(ui);
            ui.add_space(10.0);
        }
        ui.label(theme::caption("Machine"));
        let list: Vec<(String, String)> = if gpu_kind {
            gpu::PRESETS
                .iter()
                .map(|n| {
                    let d = gpu::preset(n)
                        .map(|c| {
                            format!(
                                "{} CUs, {}-thread SGs, {} schedulers per CU",
                                c.num_sms, c.warp_size, c.schedulers_per_sm
                            )
                        })
                        .unwrap_or_default();
                    (n.to_string(), d)
                })
                .collect()
        } else {
            config::PRESETS.iter().map(|(n, d)| (n.to_string(), d.to_string())).collect()
        };
        let gap = 10.0;
        let cw = ((ui.available_width() - gap) / 2.0).floor();
        for row in list.chunks(2) {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for (n, d) in row {
                    let sel = if gpu_kind { &self.gpu_preset } else { &self.preset } == n;
                    if preset_card(ui, cw, n, d, sel).clicked() {
                        if gpu_kind {
                            self.gpu_preset = n.clone();
                        } else {
                            self.preset = n.clone();
                        }
                    }
                }
            });
        }
        ui.horizontal(|ui| {
            widgets::icon(ui, Icon::Sliders, 13.0, theme::TEXT_3);
            ui.label(theme::hint("Customize later in the configuration panel: every parameter is editable."));
        });
        ui.add_space(10.0);
        if gpu_kind {
            egui::Frame::new()
                .fill(theme::CARD)
                .stroke(Stroke::new(1.0, theme::BORDER))
                .corner_radius(8)
                .inner_margin(Margin::same(14))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(theme::h("Launch settings"));
                    ui.add(
                        egui::Label::new(theme::dim(
                            "Grid, Work-Group (WG) size and buffer arguments come from the GPU Launch tab, which opens after \
                             import. Run now assembles the kernel and launches it with those settings.",
                        ))
                        .wrap(),
                    );
                });
            return;
        }
        ui.label(theme::caption("Run options"));
        egui::Frame::new()
            .fill(theme::CARD)
            .stroke(Stroke::new(1.0, theme::BORDER))
            .corner_radius(8)
            .inner_margin(Margin::symmetric(14, 12))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                let help_w = ui.available_width() - 170.0;
                let row = |ui: &mut egui::Ui, label: &str, body: &mut dyn FnMut(&mut egui::Ui), help: &str| {
                    ui.horizontal_top(|ui| {
                        let (r, _) = ui.allocate_exact_size(vec2(150.0, 24.0), Sense::hover());
                        ui.painter().text(
                            r.left_center(),
                            Align2::LEFT_CENTER,
                            label,
                            FontId::new(13.0, theme::semibold()),
                            theme::TEXT_2,
                        );
                        ui.vertical(|ui| {
                            ui.set_width(help_w);
                            ui.spacing_mut().item_spacing.y = 4.0;
                            body(ui);
                            ui.add(egui::Label::new(RichText::new(help).size(12.0).color(theme::TEXT_3)).wrap());
                        });
                    });
                    ui.add_space(8.0);
                };
                let watch_label = format!("Watchable ({WATCH_LABEL})");
                row(
                    ui,
                    "Start speed",
                    &mut |ui| {
                        let sel = usize::from(!self.watchable);
                        if let Some(i) = widgets::segmented(ui, "wiz_speed", &[watch_label.as_str(), "Maximum"], sel, 28.0) {
                            self.watchable = i == 0;
                        }
                    },
                    "Watchable lets you follow instructions in the Pipeline view. Change speed any time in the top bar.",
                );
                row(
                    ui,
                    "Stop after",
                    &mut |ui| {
                        ui.add(egui::DragValue::new(&mut self.max_insts).speed(10_000.0).suffix(" instructions"));
                    },
                    "0 runs the whole program.",
                );
                row(
                    ui,
                    "Warm-up",
                    &mut |ui| {
                        ui.add(egui::DragValue::new(&mut self.warmup).speed(10_000.0).suffix(" instructions"));
                    },
                    "Fast-forwarded functionally while warming caches and predictors; excluded from statistics.",
                );
                row(
                    ui,
                    "Region of interest",
                    &mut |ui| {
                        ui.checkbox(&mut self.roi_only, theme::dim("Measure only between ROI markers"));
                    },
                    "Programs that include examples/third_party/simpipe_roi.h mark the start and end of the measured \
                     region; code before it is fast-forwarded.",
                );
                row(
                    ui,
                    "Sampling",
                    &mut |ui| {
                        ui.checkbox(&mut self.sampling, theme::dim("Statistical sampling (SMARTS)"));
                        if self.sampling {
                            ui.horizontal(|ui| {
                                ui.label(theme::hint("measure"));
                                ui.add(egui::DragValue::new(&mut self.unit).speed(100.0).range(100..=10_000_000).suffix(" insts"));
                                ui.label(theme::hint("every"));
                                ui.add(
                                    egui::DragValue::new(&mut self.interval)
                                        .speed(10_000.0)
                                        .range(1_000..=1_000_000_000)
                                        .suffix(" insts"),
                                );
                            });
                        }
                    },
                    "Simulates short windows in detail and fast-forwards the rest; reports IPC with a 95% confidence \
                     interval in a fraction of the time. Best for long programs; the Pipeline view stays empty.",
                );
                row(
                    ui,
                    "Pipeline capture",
                    &mut |ui| {
                        ui.add(egui::DragValue::new(&mut self.pipeview).speed(64.0).range(0..=200_000).suffix(" micro-ops"));
                    },
                    "How many recent micro-ops the Pipeline view keeps.",
                );
            });
    }

    /// Standard input, environment and files (Configure).
    fn input_card(&mut self, ui: &mut egui::Ui) {
        ui.label(theme::caption("Input and environment"));
        egui::Frame::new()
            .fill(theme::CARD)
            .stroke(Stroke::new(1.0, theme::BORDER))
            .corner_radius(8)
            .inner_margin(Margin::symmetric(14, 12))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                let body_w = ui.available_width() - 150.0;
                let label = |ui: &mut egui::Ui, text: &str| {
                    let (r, _) = ui.allocate_exact_size(vec2(150.0, 26.0), Sense::hover());
                    ui.painter().text(
                        r.left_center(),
                        Align2::LEFT_CENTER,
                        text,
                        FontId::new(13.0, theme::semibold()),
                        theme::TEXT_2,
                    );
                };
                ui.horizontal_top(|ui| {
                    label(ui, "Standard input");
                    ui.vertical(|ui| {
                        ui.set_width(body_w);
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut self.stdin)
                                    .desired_width(body_w - 96.0)
                                    .margin(Margin::symmetric(8, 5))
                                    .hint_text("Optional: a file the program reads"),
                            );
                            if widgets::button(ui, None, "Choose...", Kind::Secondary).clicked() {
                                self.browse_stdin = true;
                            }
                        });
                    });
                });
                ui.add_space(6.0);
                ui.horizontal_top(|ui| {
                    label(ui, "Environment");
                    ui.vertical(|ui| {
                        ui.set_width(body_w);
                        ui.add(
                            egui::TextEdit::multiline(&mut self.env)
                                .desired_width(body_w)
                                .desired_rows(2)
                                .margin(Margin::symmetric(8, 5))
                                .hint_text("KEY=VALUE, one per line"),
                        );
                        ui.label(
                            RichText::new("Set alongside PATH, HOME and LANG; an entry with one of those names replaces it.")
                                .size(12.0)
                                .color(theme::TEXT_3),
                        );
                    });
                });
                ui.add_space(6.0);
                ui.horizontal_top(|ui| {
                    label(ui, "Files");
                    ui.vertical(|ui| {
                        ui.set_width(body_w);
                        ui.add(
                            egui::TextEdit::multiline(&mut self.files)
                                .desired_width(body_w)
                                .desired_rows(2)
                                .margin(Margin::symmetric(8, 5))
                                .hint_text("/guest/path=/host/path, one per line"),
                        );
                        ui.label(
                            RichText::new("Files the program can open; a folder maps with everything in it. Read once, never written.")
                                .size(12.0)
                                .color(theme::TEXT_3),
                        );
                    });
                });
                if let Err(e) = self.run_spec() {
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        widgets::icon(ui, Icon::Warn, 14.0, theme::ERROR);
                        ui.label(RichText::new(e).size(12.5).color(theme::ERROR));
                    });
                }
            });
    }

    // ------------------------------------------------------- step 4: review
    fn step_review(&mut self, ui: &mut egui::Ui) {
        let Some(ins) = self.inspection.clone() else { return };
        let gpu_kind = ins.kind.is_gpu();
        summary_card(ui, &ins, (Lv::Ok, "Ready"));
        ui.add_space(8.0);
        let preset = if gpu_kind { self.gpu_preset.clone() } else { self.preset.clone() };
        let preset_desc = if gpu_kind {
            String::new()
        } else {
            config::PRESETS.iter().find(|p| p.0 == preset).map(|p| p.1.to_string()).unwrap_or_default()
        };
        let mut rows: Vec<(Icon, &str, String, String)> = vec![
            (
                Icon::File,
                "Program",
                if self.name.trim().is_empty() { ins.name.clone() } else { self.name.trim().to_string() },
                format!(
                    "{}{}{}",
                    ins.kind.title(),
                    if ins.size > 0 { format!(", {}", fmt_bytes(ins.size)) } else { String::new() },
                    if self.name.trim() != ins.name && !self.name.trim().is_empty() {
                        format!(", from {}", ins.name)
                    } else {
                        String::new()
                    }
                ),
            ),
            (if gpu_kind { Icon::Gpu } else { Icon::Cpu }, "Machine", preset.clone(), preset_desc),
        ];
        if !self.description.trim().is_empty() {
            rows.insert(1, (Icon::Info, "Description", self.description.trim().to_string(), String::new()));
        }
        let takes_input = !gpu_kind && !matches!(ins.kind, ImportKind::Trace | ImportKind::Checkpoint);
        if takes_input {
            if let Ok(spec) = self.run_spec() {
                let mut parts = Vec::new();
                if let Some(p) = &spec.stdin {
                    parts.push(format!("stdin from {}", p.display()));
                }
                if !spec.env.is_empty() {
                    parts.push(spec.env.join(" "));
                }
                for (g, h) in &spec.files {
                    parts.push(format!("{g} from {}", h.display()));
                }
                if !parts.is_empty() {
                    rows.push((Icon::File, "Input", parts.remove(0), parts.join(", ")));
                }
            }
        }
        if !gpu_kind {
            let argv = self.argv();
            rows.push((
                Icon::Terminal,
                "Arguments",
                if argv.is_empty() { "none".into() } else { argv.join(" ") },
                String::new(),
            ));
            let speed =
                if self.watchable { format!("Start at {WATCH_LABEL}") } else { "Start at maximum speed".to_string() };
            let mut opts = Vec::new();
            opts.push(if self.max_insts > 0 {
                format!("stop after {} instructions", widgets::fmt_count(self.max_insts))
            } else {
                "run to completion".into()
            });
            if self.warmup > 0 {
                opts.push(format!("{} warm-up", widgets::fmt_count(self.warmup)));
            }
            if self.roi_only {
                opts.push("region of interest only".into());
            }
            if self.sampling {
                opts.push(format!(
                    "SMARTS sampling, {} every {}",
                    widgets::fmt_count(self.unit),
                    widgets::fmt_count(self.interval)
                ));
            }
            opts.push(format!("{} micro-ops captured", widgets::fmt_sep(self.pipeview as u64)));
            rows.push((Icon::Sliders, "Run", speed, opts.join(", ")));
        } else {
            rows.push((Icon::Sliders, "Launch", "From the Launch tab".into(), "grid, WG size and buffers".into()));
        }
        if !takes_input && !gpu_kind {
            let i = rows.iter().position(|r| r.1 == "Arguments");
            if let Some(i) = i {
                rows.remove(i);
            }
        }
        egui::Frame::new()
            .fill(theme::CARD)
            .stroke(Stroke::new(1.0, theme::BORDER))
            .corner_radius(8)
            .inner_margin(Margin::symmetric(14, 10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                let n = rows.len();
                for (k, (ic, label, v, sub)) in rows.iter().enumerate() {
                    ui.horizontal_top(|ui| {
                        let (r, _) = ui.allocate_exact_size(vec2(18.0, 20.0), Sense::hover());
                        widgets::paint_icon(
                            ui.painter(),
                            Rect::from_center_size(r.center(), vec2(14.0, 14.0)),
                            *ic,
                            theme::TEXT_3,
                        );
                        let (r, _) = ui.allocate_exact_size(vec2(84.0, 20.0), Sense::hover());
                        ui.painter().text(
                            r.left_center(),
                            Align2::LEFT_CENTER,
                            *label,
                            FontId::proportional(13.0),
                            theme::TEXT_3,
                        );
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 2.0;
                            ui.label(RichText::new(v).family(theme::semibold()).color(theme::TEXT));
                            if !sub.is_empty() {
                                ui.add(egui::Label::new(RichText::new(sub).size(12.0).color(theme::TEXT_2)).wrap());
                            }
                        });
                    });
                    if k + 1 < n {
                        ui.add_space(4.0);
                        let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 1.0), Sense::hover());
                        ui.painter().rect_filled(r, 0.0, theme::BORDER);
                        ui.add_space(4.0);
                    }
                }
            });
        if !gpu_kind {
            ui.add_space(8.0);
            let ooo = config::preset(&preset).map(|c| c.model == config::CoreModel::Ooo).unwrap_or(true);
            let est = estimate(
                self.dry_insts(),
                ooo,
                self.max_insts,
                self.sampling.then_some((self.unit, self.interval)),
                self.watchable,
            );
            egui::Frame::new()
                .fill(theme::mix(theme::CARD, theme::ACCENT, 0.07))
                .stroke(Stroke::new(1.0, theme::mix(theme::CARD, theme::ACCENT, 0.35)))
                .corner_radius(10)
                .inner_margin(Margin::same(14))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal_top(|ui| {
                        widgets::icon(ui, Icon::Clock, 18.0, theme::ACCENT);
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 2.0;
                            ui.label(
                                RichText::new("Estimated simulation time").family(theme::semibold()).color(theme::TEXT),
                            );
                            ui.add(egui::Label::new(RichText::new(est).size(12.5).color(theme::TEXT_2)).wrap());
                            ui.label(
                                RichText::new(
                                    "Based on about 5 MIPS out-of-order, 10 MIPS in-order and 100 MIPS functional.",
                                )
                                .size(11.5)
                                .color(theme::TEXT_3),
                            );
                        });
                    });
                });
        }
        ui.add_space(10.0);
        if self.source.is_some() {
            ui.checkbox(
                &mut self.save,
                RichText::new(if self.editing.is_some() {
                    "Update it in Your programs"
                } else {
                    "Save to Your programs"
                })
                .color(theme::TEXT),
            );
            ui.add(
                egui::Label::new(theme::hint(format!(
                    "Keeps the name, description and every setting above in {}, so the PROGRAM menu can run it again.",
                    crate::programs::store_dir().display()
                )))
                .wrap(),
            );
        }
        ui.add_space(8.0);
        ui.add(
            egui::Label::new(theme::hint(if gpu_kind {
                "Run now assembles the kernel and launches it; results appear in the GPU Dashboard."
            } else {
                "Run now loads the program and starts it: small programs open in the Pipeline view, larger ones in \
                 the Dashboard. Load only prepares it so you can step cycle by cycle."
            }))
            .wrap(),
        );
    }
}

// =============================================================== helpers

fn shorten_path(s: &str, max: usize) -> String {
    let n = s.chars().count();
    if n <= max {
        return s.to_string();
    }
    let tail: String = s.chars().skip(n - (max - 3)).collect();
    format!("...{tail}")
}

fn icon_tile(ui: &mut egui::Ui, ic: Icon, size: f32, base: Color32) {
    let (r, _) = ui.allocate_exact_size(vec2(size, size), Sense::hover());
    ui.painter().rect_filled(r, CornerRadius::same((size * 0.24) as u8), theme::mix(base, theme::ACCENT, 0.16));
    widgets::paint_icon(ui.painter(), r.shrink(size * 0.25), ic, theme::ACCENT);
}

fn summary_card(ui: &mut egui::Ui, ins: &Inspection, status: (Lv, &str)) {
    egui::Frame::new()
        .fill(theme::RAISED)
        .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
        .corner_radius(10)
        .inner_margin(Margin::symmetric(14, 12))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                icon_tile(ui, ins.kind.icon(), 44.0, theme::RAISED);
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 4.0;
                    ui.label(RichText::new(&ins.name).family(theme::semibold()).size(16.0).color(theme::TEXT));
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        pill(ui, ins.kind.title(), theme::TEXT_2);
                        if !ins.isa.is_empty() {
                            pill(ui, &ins.isa, theme::ACCENT);
                        }
                        if ins.size > 0 {
                            pill(ui, &fmt_bytes(ins.size), theme::TEXT_2);
                        }
                    });
                });
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| status_pill(ui, status.0, status.1));
            });
        });
}

fn dashed_rect(p: &egui::Painter, r: Rect, c: Color32) {
    let st = Stroke::new(1.5, c);
    let (dash, gap, k) = (7.0, 5.0, 12.0);
    let seg = |a: egui::Pos2, b: egui::Pos2| {
        let len = a.distance(b);
        let dir = (b - a) / len.max(1e-3);
        let mut t = 0.0;
        while t < len {
            let e = (t + dash).min(len);
            p.line_segment([a + dir * t, a + dir * e], st);
            t += dash + gap;
        }
    };
    seg(pos2(r.left() + k, r.top()), pos2(r.right() - k, r.top()));
    seg(pos2(r.left() + k, r.bottom()), pos2(r.right() - k, r.bottom()));
    seg(pos2(r.left(), r.top() + k), pos2(r.left(), r.bottom() - k));
    seg(pos2(r.right(), r.top() + k), pos2(r.right(), r.bottom() - k));
    use std::f32::consts::{FRAC_PI_2, PI};
    for (cx, cy, a0) in [
        (r.left() + k, r.top() + k, PI),
        (r.right() - k, r.top() + k, -FRAC_PI_2),
        (r.right() - k, r.bottom() - k, 0.0),
        (r.left() + k, r.bottom() - k, FRAC_PI_2),
    ] {
        let pts: Vec<egui::Pos2> = (0..=6)
            .map(|i| {
                let a = a0 + i as f32 / 6.0 * FRAC_PI_2;
                pos2(cx + k * a.cos(), cy + k * a.sin())
            })
            .collect();
        p.add(egui::Shape::line(pts, st));
    }
}

fn pill(ui: &mut egui::Ui, text: &str, c: Color32) {
    let font = FontId::new(11.5, theme::semibold());
    let g = ui.painter().layout_no_wrap(text.to_string(), font, c);
    let (r, _) = ui.allocate_exact_size(g.size() + vec2(14.0, 6.0), Sense::hover());
    ui.painter().rect(r, CornerRadius::same(5), theme::mix(theme::RAISED, c, 0.14), Stroke::NONE, StrokeKind::Inside);
    ui.painter().galley(r.min + vec2(7.0, 3.0), g, c);
}

fn status_pill(ui: &mut egui::Ui, lv: Lv, text: &str) {
    let (c, ic) = lv.style();
    let font = FontId::new(12.0, theme::semibold());
    let g = ui.painter().layout_no_wrap(text.to_string(), font, c);
    let (r, _) = ui.allocate_exact_size(vec2(g.size().x + 40.0, 26.0), Sense::hover());
    let p = ui.painter();
    p.rect(
        r,
        CornerRadius::same(13),
        theme::mix(theme::CARD, c, 0.14),
        Stroke::new(1.0, theme::mix(theme::CARD, c, 0.45)),
        StrokeKind::Inside,
    );
    widgets::paint_icon(p, Rect::from_center_size(pos2(r.left() + 15.0, r.center().y), vec2(12.0, 12.0)), ic, c);
    p.galley(pos2(r.left() + 27.0, r.center().y - g.size().y / 2.0), g, c);
}

fn format_card(ui: &mut egui::Ui, w: f32, ic: Icon, title: &str, about: &str, ex: &str) -> egui::Response {
    let (r, resp) = ui.allocate_exact_size(vec2(w, 60.0), Sense::click());
    let hov = resp.hovered();
    let p = ui.painter().clone();
    p.rect(
        r,
        CornerRadius::same(10),
        if hov { theme::RAISED } else { theme::CARD },
        Stroke::new(1.0, if hov { theme::BORDER_STRONG } else { theme::BORDER }),
        StrokeKind::Inside,
    );
    let ir = Rect::from_min_size(r.min + vec2(12.0, 14.0), vec2(32.0, 32.0));
    p.rect_filled(ir, CornerRadius::same(8), theme::mix(theme::CARD, theme::ACCENT, 0.14));
    widgets::paint_icon(&p, ir.shrink(7.5), ic, theme::ACCENT);
    p.text(r.min + vec2(56.0, 10.0), Align2::LEFT_TOP, title, FontId::new(13.5, theme::semibold()), theme::TEXT);
    let mut job = egui::text::LayoutJob::single_section(
        about.to_string(),
        egui::TextFormat::simple(FontId::proportional(12.0), theme::TEXT_2),
    );
    job.wrap.max_width = w - 68.0;
    job.wrap.max_rows = 2;
    let g = ui.fonts_mut(|f| f.layout_job(job));
    p.galley(r.min + vec2(56.0, 29.0), g, theme::TEXT_2);
    if !ex.is_empty() {
        let eg = ui.painter().layout_no_wrap(ex.to_string(), FontId::monospace(11.0), theme::TEXT_3);
        let er = Rect::from_min_size(pos2(r.right() - eg.size().x - 20.0, r.top() + 9.0), eg.size() + vec2(10.0, 4.0));
        p.rect_filled(er, CornerRadius::same(4), theme::BG);
        p.galley(er.min + vec2(5.0, 2.0), eg, theme::TEXT_3);
    } else {
        widgets::paint_icon(
            &p,
            Rect::from_center_size(pos2(r.right() - 22.0, r.top() + 20.0), vec2(12.0, 12.0)),
            Icon::ArrowRight,
            if hov { theme::ACCENT } else { theme::TEXT_3 },
        );
    }
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

fn preset_card(ui: &mut egui::Ui, w: f32, name: &str, desc: &str, sel: bool) -> egui::Response {
    let (r, resp) = ui.allocate_exact_size(vec2(w, 62.0), Sense::click());
    let p = ui.painter().clone();
    let hovered = resp.hovered();
    let a = ui.ctx().animate_bool_with_time(ui.scope_id().with(("preset_sel", name)), sel, theme::motion(0.15));
    let fill = theme::mix(if hovered { theme::RAISED } else { theme::CARD }, theme::ACCENT, 0.10 * a);
    let stroke = if sel {
        Stroke::new(1.5, theme::ACCENT)
    } else if hovered {
        Stroke::new(1.0, theme::BORDER_STRONG)
    } else {
        Stroke::new(1.0, theme::BORDER)
    };
    p.rect(r, CornerRadius::same(10), fill, stroke, StrokeKind::Inside);
    let c = pos2(r.left() + 20.0, r.top() + 20.0);
    if sel {
        p.circle_filled(c, 8.0, theme::ACCENT_FILL);
        p.circle_filled(c, 3.0 * a, theme::ON_FILL);
    } else {
        p.circle_stroke(c, 7.5, Stroke::new(1.5, theme::BORDER_STRONG));
    }
    p.text(
        pos2(r.left() + 36.0, r.top() + 11.0),
        Align2::LEFT_TOP,
        name,
        FontId::new(13.5, theme::semibold()),
        theme::TEXT,
    );
    let mut job = egui::text::LayoutJob::single_section(
        desc.to_string(),
        egui::TextFormat::simple(FontId::proportional(11.5), theme::TEXT_2),
    );
    job.wrap.max_width = w - 48.0;
    job.wrap.max_rows = 2;
    let g = ui.fonts_mut(|f| f.layout_job(job));
    p.galley(pos2(r.left() + 36.0, r.top() + 30.0), g, theme::TEXT_2);
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

fn preview_block(ui: &mut egui::Ui, pv: &Preview) {
    egui::Frame::new()
        .fill(theme::BG)
        .stroke(Stroke::new(1.0, theme::BORDER))
        .corner_radius(8)
        .inner_margin(Margin::symmetric(0, 6))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().item_spacing.y = 0.0;
            let clip = ui.max_rect();
            for (k, line) in pv.lines.iter().enumerate() {
                let no = pv.first + k;
                let hl = pv.highlight == Some(no);
                let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 18.0), Sense::hover());
                let p = ui.painter().with_clip_rect(clip.intersect(r));
                if hl {
                    p.rect_filled(r, CornerRadius::ZERO, theme::mix(theme::BG, theme::ERROR, 0.20));
                    p.rect_filled(Rect::from_min_size(r.min, vec2(3.0, r.height())), CornerRadius::ZERO, theme::ERROR);
                }
                p.text(
                    pos2(r.left() + 40.0, r.center().y),
                    Align2::RIGHT_CENTER,
                    no.to_string(),
                    FontId::monospace(11.5),
                    if hl { theme::ERROR } else { theme::TEXT_3 },
                );
                let shown: String = line.replace('\t', "    ").chars().take(110).collect();
                p.text(
                    pos2(r.left() + 54.0, r.center().y),
                    Align2::LEFT_CENTER,
                    shown,
                    FontId::monospace(12.0),
                    if hl { theme::TEXT } else { theme::TEXT_2 },
                );
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    #[test]
    fn static_riscv_elf_is_ready() {
        let p = root().join("examples/bin/riscv/coremark");
        let ins = inspect_path(&p);
        assert_eq!(ins.kind, ImportKind::Elf);
        assert_eq!(ins.isa, "RISC-V");
        assert!(ins.ok(), "{:?}", ins.checks);
        assert!(ins.checks.iter().any(|c| c.title == "Statically linked"));
        let fact = |k: &str| ins.facts.iter().find(|f| f.0 == k).map(|f| f.1.clone()).unwrap_or_default();
        assert!(fact("Entry point").starts_with("0x"));
        assert!(fact("Code size").contains("KiB"));
        assert!(!fact("Symbols").is_empty());
    }

    fn elf64_header(machine: u16, etype: u16, with_interp: bool) -> Vec<u8> {
        let mut d = vec![0u8; 0x40 + 56 * 2];
        d[0..4].copy_from_slice(b"\x7fELF");
        d[4] = 2;
        d[5] = 1;
        d[6] = 1;
        d[16..18].copy_from_slice(&etype.to_le_bytes());
        d[18..20].copy_from_slice(&machine.to_le_bytes());
        d[0x18..0x20].copy_from_slice(&0x10000u64.to_le_bytes());
        d[0x20..0x28].copy_from_slice(&0x40u64.to_le_bytes());
        d[0x36..0x38].copy_from_slice(&56u16.to_le_bytes());
        d[0x38..0x3a].copy_from_slice(&2u16.to_le_bytes());
        d[0x40..0x44].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
        if with_interp {
            d[0x40 + 56..0x40 + 60].copy_from_slice(&3u32.to_le_bytes()); // PT_INTERP
        }
        d
    }

    #[test]
    fn dynamically_linked_is_rejected_with_fix() {
        let d = elf64_header(EM_RISCV, 3, true);
        let f = elf_facts(&d).unwrap();
        assert!(f.interp && f.class64 && f.little);
        let ins = inspect_elf("dyn", &d);
        let e = ins.first_error().expect("error");
        assert!(e.title.contains("Dynamically linked"));
        assert!(e.fix.as_deref().unwrap().contains("-static"));
        // The same header without PT_INTERP is not flagged as dynamic.
        assert!(!elf_facts(&elf64_header(EM_RISCV, 2, false)).unwrap().interp);
    }

    #[test]
    fn elf32_is_rejected() {
        let mut d = vec![0u8; 0x34];
        d[0..4].copy_from_slice(b"\x7fELF");
        d[4] = 1;
        d[5] = 1;
        d[16..18].copy_from_slice(&2u16.to_le_bytes());
        d[18..20].copy_from_slice(&EM_RISCV.to_le_bytes());
        let ins = inspect_elf("rv32", &d);
        assert!(!ins.ok());
        let e = ins.first_error().unwrap();
        assert!(e.title.contains("32-bit"), "{}", e.title);
        assert!(e.fix.as_deref().unwrap().contains("riscv64"));
    }

    #[test]
    fn other_architectures_are_rejected() {
        let ins = inspect_elf("arm64", &elf64_header(183, 2, false));
        assert!(ins.first_error().unwrap().title.contains("AArch64"));
    }

    #[test]
    fn x86_relocatable_object() {
        // `_start: mov $60, %eax; xor %edi, %edi; syscall`, assembled with clang -c (testdata/exit0_x86_64.s).
        let d = include_bytes!("../testdata/exit0_x86_64.o");
        let f = elf_facts(d).unwrap();
        assert_eq!((f.etype, f.machine), (1, EM_X86_64));
        let ins = inspect_elf("exit0.o", d);
        assert_eq!(ins.kind, ImportKind::X86Object);
        assert!(ins.ok(), "{:?}", ins.checks);
        assert!(ins.checks.iter().any(|c| c.title.contains("Relocatable object")));
        assert!(ins.facts.iter().any(|(k, v)| k == "Entry point" && v.contains("_start")));
    }

    #[test]
    fn assembly_errors_point_at_the_line() {
        let src = "_start:\n  li a0, 1\n  bogus x1, x2\n  ecall\n";
        let ins = inspect_asm("t.s", src);
        assert!(!ins.ok());
        assert_eq!(ins.preview.as_ref().unwrap().highlight, Some(3));
        assert!(ins.first_error().unwrap().title.contains("line 3"));
        let ok = inspect_asm("ok.s", EXAMPLE_ASM);
        assert!(ok.ok(), "{:?}", ok.checks);
        let noexit = inspect_asm("n.s", "_start:\n addi a0, a0, 1\n");
        assert!(noexit.checks.iter().any(|c| c.lv == Lv::Warn));
    }

    #[test]
    fn simt_kernels_are_inspected() {
        let p = root().join("examples/gpu");
        let Some(k) = std::fs::read_dir(&p).ok().and_then(|rd| {
            rd.filter_map(|e| e.ok().map(|e| e.path())).find(|f| f.extension().is_some_and(|x| x == "simt"))
        }) else {
            return;
        };
        let ins = inspect_path(&k);
        assert_eq!(ins.kind, ImportKind::Simt);
        assert!(ins.ok(), "{:?}", ins.checks);
        assert!(ins.preview.is_some());
    }

    #[test]
    fn argument_splitting() {
        assert_eq!(split_args("matmul 2"), vec!["matmul", "2"]);
        assert_eq!(split_args("  a  'b c'  \"d e\" f\\ g "), vec!["a", "b c", "d e", "f g"]);
        assert_eq!(split_args("\"it's\" 'say \"hi\"'"), vec!["it's", "say \"hi\""]);
        assert_eq!(split_args("''"), vec![""]);
        assert!(split_args("   ").is_empty());
    }

    #[test]
    fn dry_run_reports_completion() {
        let d = start_dry_run(
            ImportSource::Pasted(EXAMPLE_ASM.into()),
            ImportKind::Asm,
            vec!["pasted.s".into()],
            Default::default(),
            || {},
        );
        let t0 = Instant::now();
        while d.snapshot().running && t0.elapsed().as_secs() < 10 {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let s = d.snapshot();
        assert!(s.ended, "{s:?}");
        assert_eq!(s.exit, Some(5050));
        assert!(s.insts > 300);
    }

    #[test]
    fn wizard_gates_next_on_errors() {
        let mut w = Wizard::default();
        w.open_fresh();
        assert_eq!(w.blocked(), Some("Choose a file first"));
        w.paste_mode = true;
        w.paste = "_start:\n bogus\n".into();
        w.next();
        assert_eq!(w.step, 1);
        assert!(w.blocked().is_some());
        w.paste = EXAMPLE_ASM.into();
        w.go(0, false);
        w.next();
        assert_eq!(w.step, 1);
        assert!(w.blocked().is_none());
    }

    #[test]
    fn estimates_are_human() {
        assert!(estimate(None, true, 0, None, true).contains("Dry run"));
        assert!(estimate(Some(3_500_000), true, 0, None, false).contains("under a second"));
        assert!(estimate(Some(7_000_000), true, 0, None, false).contains("about 2 s"));
        assert!(estimate(Some(10_000_000_000), true, 0, Some((10_000, 1_000_000)), false).contains("min"));
        assert!(estimate(Some(50_000_000), false, 0, None, true).contains("watchable"));
    }
}
