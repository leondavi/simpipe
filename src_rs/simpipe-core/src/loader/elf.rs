//! Minimal, dependency-free ELF64 loader.
//!
//! Supports statically linked executables (`ET_EXEC`, static-pie `ET_DYN`)
//! for RISC-V and x86-64, and x86-64 relocatable objects (`ET_REL`), which
//! are linked in-place so that `clang -c` output can be simulated without a
//! cross linker.

use crate::mem::GuestMemory;
use crate::types::{Addr, Isa, SimError, SimResult};
use std::collections::BTreeMap;

pub const EM_X86_64: u16 = 62;
pub const EM_RISCV: u16 = 243;

#[derive(Clone, Debug)]
pub struct Symbol {
    pub name: String,
    pub addr: Addr,
    pub size: u64,
    pub is_func: bool,
}

#[derive(Clone, Debug)]
pub struct LoadedImage {
    pub isa: Isa,
    pub entry: Addr,
    /// Address of the program headers in guest memory (for AT_PHDR).
    pub phdr_addr: Addr,
    pub phnum: u16,
    pub phentsize: u16,
    /// End of the highest loaded segment (initial program break).
    pub brk: Addr,
    pub symbols: Vec<Symbol>,
    /// Executable ranges (start, end).
    pub text_ranges: Vec<(Addr, Addr)>,
    /// Address of the `tohost` symbol if present (riscv-tests convention).
    pub tohost: Option<Addr>,
}

impl LoadedImage {
    /// Sorted address -> name map for function symbols.
    pub fn symbol_map(&self) -> BTreeMap<Addr, String> {
        self.symbols
            .iter()
            .filter(|s| s.is_func || s.size == 0)
            .filter(|s| !s.name.is_empty() && !s.name.starts_with('$') && !s.name.starts_with(".L"))
            .map(|s| (s.addr, s.name.clone()))
            .collect()
    }
    pub fn lookup(&self, name: &str) -> Option<Addr> {
        self.symbols.iter().find(|s| s.name == name).map(|s| s.addr)
    }
}

struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn u8(&self, o: usize) -> SimResult<u8> {
        self.0.get(o).copied().ok_or_else(|| SimError::Load("truncated ELF".into()))
    }
    fn u16(&self, o: usize) -> SimResult<u16> {
        let b = self.0.get(o..o + 2).ok_or_else(|| SimError::Load("truncated ELF".into()))?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&self, o: usize) -> SimResult<u32> {
        let b = self.0.get(o..o + 4).ok_or_else(|| SimError::Load("truncated ELF".into()))?;
        Ok(u32::from_le_bytes(b.try_into().unwrap()))
    }
    fn u64(&self, o: usize) -> SimResult<u64> {
        let b = self.0.get(o..o + 8).ok_or_else(|| SimError::Load("truncated ELF".into()))?;
        Ok(u64::from_le_bytes(b.try_into().unwrap()))
    }
    fn bytes(&self, o: usize, n: usize) -> SimResult<&'a [u8]> {
        self.0.get(o..o + n).ok_or_else(|| SimError::Load("ELF segment out of file bounds".into()))
    }
    fn cstr(&self, o: usize) -> String {
        let end = self.0[o.min(self.0.len())..].iter().position(|&b| b == 0).unwrap_or(0);
        String::from_utf8_lossy(&self.0[o.min(self.0.len())..o.min(self.0.len()) + end]).into_owned()
    }
}

#[derive(Clone, Debug)]
struct Section {
    name: String,
    sh_type: u32,
    flags: u64,
    offset: u64,
    size: u64,
    link: u32,
    info: u32,
    align: u64,
    entsize: u64,
}

const SHT_SYMTAB: u32 = 2;
const SHT_RELA: u32 = 4;
const SHT_NOBITS: u32 = 8;
const SHF_ALLOC: u64 = 2;
const SHF_EXECINSTR: u64 = 4;
const PT_LOAD: u32 = 1;
const PT_INTERP: u32 = 3;
const PT_PHDR: u32 = 6;
const PF_X: u32 = 1;

pub fn is_elf(data: &[u8]) -> bool {
    data.len() > 4 && &data[0..4] == b"\x7fELF"
}

/// Detect the ISA of an ELF file without loading it.
pub fn elf_isa(data: &[u8]) -> SimResult<Isa> {
    let r = Reader(data);
    if !is_elf(data) {
        return Err(SimError::Load("not an ELF file".into()));
    }
    match r.u16(18)? {
        EM_RISCV => Ok(Isa::Riscv),
        EM_X86_64 => Ok(Isa::X86),
        m => Err(SimError::Load(format!("unsupported ELF machine {m}"))),
    }
}

fn read_sections(r: &Reader) -> SimResult<Vec<Section>> {
    let shoff = r.u64(0x28)? as usize;
    let shentsize = r.u16(0x3a)? as usize;
    let shnum = r.u16(0x3c)? as usize;
    let shstrndx = r.u16(0x3e)? as usize;
    let mut secs = Vec::with_capacity(shnum);
    if shoff == 0 {
        return Ok(secs);
    }
    for i in 0..shnum {
        let o = shoff + i * shentsize;
        secs.push(Section {
            name: String::new(),
            sh_type: r.u32(o + 4)?,
            flags: r.u64(o + 8)?,
            offset: r.u64(o + 24)?,
            size: r.u64(o + 32)?,
            link: r.u32(o + 40)?,
            info: r.u32(o + 44)?,
            align: r.u64(o + 48)?,
            entsize: r.u64(o + 56)?,
        });
        let _ = r.u32(o)?;
    }
    if shstrndx < secs.len() {
        let stroff = secs[shstrndx].offset as usize;
        for (i, sec) in secs.iter_mut().enumerate() {
            let o = shoff + i * shentsize;
            let name_off = r.u32(o)? as usize;
            sec.name = r.cstr(stroff + name_off);
        }
    }
    Ok(secs)
}

struct RawSym {
    name: String,
    value: u64,
    size: u64,
    info: u8,
    shndx: u16,
}

fn read_symbols(r: &Reader, secs: &[Section]) -> SimResult<Vec<RawSym>> {
    let mut out = Vec::new();
    for s in secs.iter().filter(|s| s.sh_type == SHT_SYMTAB) {
        let strtab = &secs[s.link as usize];
        let n = s.size / s.entsize.max(24);
        for i in 0..n as usize {
            let o = s.offset as usize + i * 24;
            out.push(RawSym {
                name: r.cstr(strtab.offset as usize + r.u32(o)? as usize),
                info: r.u8(o + 4)?,
                shndx: r.u16(o + 6)?,
                value: r.u64(o + 8)?,
                size: r.u64(o + 16)?,
            });
        }
    }
    Ok(out)
}

/// Load an ELF image into `mem`.
pub fn load_elf(data: &[u8], mem: &mut GuestMemory) -> SimResult<LoadedImage> {
    let r = Reader(data);
    if !is_elf(data) {
        return Err(SimError::Load("not an ELF file".into()));
    }
    if r.u8(4)? != 2 {
        return Err(SimError::Load("32-bit ELF is not supported; only 64-bit (RV64, x86-64) executables run".into()));
    }
    if r.u8(5)? != 1 {
        return Err(SimError::Load("only little-endian ELF is supported".into()));
    }
    let isa = elf_isa(data)?;
    let e_type = r.u16(16)?;
    match e_type {
        2 | 3 => load_exec(&r, isa, e_type == 3, mem),
        1 if isa == Isa::X86 => load_rel_x86(&r, mem),
        1 => Err(SimError::Load(
            "relocatable RISC-V objects are not supported; link with a static executable (e.g. `zig cc -target riscv64-linux-musl -static`)".into(),
        )),
        t => Err(SimError::Load(format!("unsupported ELF type {t}"))),
    }
}

fn load_exec(r: &Reader, isa: Isa, pie: bool, mem: &mut GuestMemory) -> SimResult<LoadedImage> {
    let bias: u64 = if pie { 0x1_0000 } else { 0 };
    let entry = r.u64(0x18)? + bias;
    let phoff = r.u64(0x20)? as usize;
    let phentsize = r.u16(0x36)?;
    let phnum = r.u16(0x38)?;
    let mut brk = 0u64;
    let mut phdr_addr = 0u64;
    let mut text_ranges = Vec::new();
    for i in 0..phnum as usize {
        let o = phoff + i * phentsize as usize;
        let p_type = r.u32(o)?;
        let flags = r.u32(o + 4)?;
        let offset = r.u64(o + 8)?;
        let vaddr = r.u64(o + 16)? + bias;
        let filesz = r.u64(o + 32)?;
        let memsz = r.u64(o + 40)?;
        if p_type == PT_PHDR {
            phdr_addr = vaddr;
        }
        if p_type == PT_INTERP {
            return Err(SimError::Load(
                "dynamically linked executable (it needs a program interpreter); link with -static".into(),
            ));
        }
        if p_type != PT_LOAD {
            continue;
        }
        let bytes = r.bytes(offset as usize, filesz as usize)?;
        mem.load_segment(vaddr, bytes, memsz);
        if phdr_addr == 0 && offset <= phoff as u64 && (phoff as u64) < offset + filesz {
            phdr_addr = vaddr + (phoff as u64 - offset);
        }
        if flags & PF_X != 0 {
            text_ranges.push((vaddr, vaddr + memsz));
        }
        brk = brk.max(vaddr + memsz);
    }
    let secs = read_sections(r)?;
    let syms = read_symbols(r, &secs)?;
    let symbols: Vec<Symbol> = syms
        .iter()
        .filter(|s| s.shndx != 0 && !s.name.is_empty())
        .map(|s| Symbol { name: s.name.clone(), addr: s.value + bias, size: s.size, is_func: s.info & 0xf == 2 })
        .collect();
    let tohost = symbols.iter().find(|s| s.name == "tohost").map(|s| s.addr);
    Ok(LoadedImage {
        isa,
        entry,
        phdr_addr,
        phnum,
        phentsize,
        brk: (brk + 0xfff) & !0xfff,
        symbols,
        text_ranges,
        tohost,
    })
}

/// Link an x86-64 relocatable object in place.
fn load_rel_x86(r: &Reader, mem: &mut GuestMemory) -> SimResult<LoadedImage> {
    let secs = read_sections(r)?;
    let syms = read_symbols(r, &secs)?;
    const BASE: u64 = 0x40_0000;
    let mut sec_addr = vec![0u64; secs.len()];
    let mut cursor = BASE;
    let mut text_ranges = Vec::new();
    // Lay out executable sections first, then data.
    for pass in 0..2 {
        for (i, s) in secs.iter().enumerate() {
            if s.flags & SHF_ALLOC == 0 || s.size == 0 {
                continue;
            }
            let exec = s.flags & SHF_EXECINSTR != 0;
            if (pass == 0) != exec {
                continue;
            }
            let align = s.align.max(1);
            cursor = cursor.div_ceil(align) * align;
            sec_addr[i] = cursor;
            if s.sh_type == SHT_NOBITS {
                mem.load_segment(cursor, &[], s.size);
            } else {
                mem.load_segment(cursor, r.bytes(s.offset as usize, s.size as usize)?, s.size);
            }
            if exec {
                text_ranges.push((cursor, cursor + s.size));
            }
            cursor += s.size;
        }
        cursor = cursor.div_ceil(0x1000) * 0x1000;
    }
    let sym_addr = |sym: &RawSym| -> SimResult<u64> {
        match sym.shndx {
            0 => Err(SimError::Load(format!(
                "undefined symbol `{}` in relocatable object (only self-contained objects can be linked)",
                sym.name
            ))),
            0xfff1 => Ok(sym.value),
            0xfff2 => Err(SimError::Load(format!(
                "common symbol `{}` in relocatable object (compile with -fno-common)",
                sym.name
            ))),
            idx => Ok(sec_addr.get(idx as usize).copied().unwrap_or(0) + sym.value),
        }
    };
    // GOT for GOTPCREL relocations (-fPIC / -fPIE code): one slot per symbol,
    // placed after the data and holding the symbol's absolute address.
    let got_base = cursor;
    let mut got: Vec<u64> = Vec::new();
    let mut got_slot: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for s in secs.iter().filter(|s| s.sh_type == SHT_RELA) {
        let target = s.info as usize;
        if secs.get(target).map(|t| t.flags & SHF_ALLOC == 0).unwrap_or(true) {
            continue;
        }
        let n = s.size / s.entsize.max(24);
        for i in 0..n as usize {
            let o = s.offset as usize + i * 24;
            let off = r.u64(o)?;
            let info = r.u64(o + 8)?;
            let addend = r.u64(o + 16)? as i64;
            let sym_idx = (info >> 32) as usize;
            let sym = &syms[sym_idx];
            let rtype = (info & 0xffff_ffff) as u32;
            let p = sec_addr[target] + off;
            let sv = sym_addr(sym)? as i64;
            match rtype {
                0 => {}
                1 => mem.write_u64(p, (sv + addend) as u64),
                2 | 4 => mem.write_u32(p, (sv + addend - p as i64) as u32),
                10 | 11 => mem.write_u32(p, (sv + addend) as u32),
                24 => mem.write_u64(p, (sv + addend - p as i64) as u64),
                // GOTPCREL, GOTPCRELX, REX_GOTPCRELX: G + GOT + A - P.
                9 | 41 | 42 => {
                    let k = *got_slot.entry(sym_idx).or_insert_with(|| {
                        got.push(sv as u64);
                        got.len() - 1
                    });
                    let g = (got_base + 8 * k as u64) as i64;
                    mem.write_u32(p, (g + addend - p as i64) as u32);
                }
                t => return Err(SimError::Load(format!("unsupported x86-64 relocation type {t}"))),
            }
        }
    }
    for (k, &v) in got.iter().enumerate() {
        mem.write_u64(got_base + 8 * k as u64, v);
    }
    let cursor = (got_base + 8 * got.len() as u64).div_ceil(0x1000) * 0x1000;
    let symbols: Vec<Symbol> = syms
        .iter()
        .filter(|s| s.shndx != 0 && s.shndx < 0xff00 && !s.name.is_empty())
        .map(|s| Symbol {
            name: s.name.clone(),
            addr: sec_addr.get(s.shndx as usize).copied().unwrap_or(0) + s.value,
            size: s.size,
            is_func: s.info & 0xf == 2,
        })
        .collect();
    let entry = ["_start", "main"]
        .iter()
        .find_map(|n| symbols.iter().find(|s| s.name == *n).map(|s| s.addr))
        .or(text_ranges.first().map(|t| t.0))
        .ok_or_else(|| SimError::Load("object has no code".into()))?;
    Ok(LoadedImage {
        isa: Isa::X86,
        entry,
        phdr_addr: 0,
        phnum: 0,
        phentsize: 56,
        brk: cursor,
        tohost: None,
        symbols,
        text_ranges,
    })
}
