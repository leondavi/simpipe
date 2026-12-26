//! Architectural checkpoints: save a program's complete state at an
//! instruction count or at its region-of-interest marker, and continue it
//! later under any timing configuration.
//!
//! A checkpoint holds everything the program can observe: the registers and
//! the ISA's control state, guest memory (every allocated page and the mapped
//! regions), the Linux environment (break and mmap allocator, file
//! descriptors, the guest file system, signal state, standard input and the
//! output so far, the random generator, the process clock) and the symbol
//! table. Micro-architectural state (caches, predictors) is not saved: warm
//! it after a restore with `sim.warmup_insts`.
//!
//! # File format (version 1)
//!
//! ```text
//! "SIMPCKPT"            8-byte magic
//! u32 format version    (little-endian, as every integer below)
//! u32 n, n bytes        JSON header (CheckpointMeta)
//! u64 n, n bytes        body: tagged sections "SYMS", "CPU ", "MEM ", "ENV ", "END "
//! 32 bytes              SHA-256 of everything before it
//! ```
//!
//! The body is a sequence of fixed-width little-endian integers and
//! length-prefixed byte strings ([`Enc`], [`Dec`]); each section starts with
//! its 4-byte tag. A reader rejects other magics, newer versions, truncated
//! files and digest mismatches with a clear error.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::isa::Frontend;
use crate::meta::ProgramMeta;
use crate::types::{Addr, Isa, SimError, SimResult};

pub const MAGIC: &[u8; 8] = b"SIMPCKPT";
/// Current format version. Readers accept this version only.
pub const FORMAT_VERSION: u32 = 1;

/// Where a checkpoint was taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CkptAt {
    /// After this many retired instructions.
    Insts(u64),
    /// At the first region-of-interest begin marker (`simpipe_roi(1)`).
    Roi,
}

impl CkptAt {
    /// Parse `N` (an instruction count, `_` separators allowed) or `roi`.
    pub fn parse(s: &str) -> SimResult<CkptAt> {
        let t = s.trim();
        if t.eq_ignore_ascii_case("roi") {
            return Ok(CkptAt::Roi);
        }
        t.replace('_', "")
            .parse()
            .map(CkptAt::Insts)
            .map_err(|_| SimError::Config(format!("checkpoint position `{s}`: expected an instruction count or `roi`")))
    }
}

/// Human-readable description of a checkpoint (the JSON header).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct CheckpointMeta {
    /// simpipe version that wrote the file.
    pub simpipe: String,
    /// ISA of the program (`riscv` or `x86`).
    pub isa: String,
    /// Retired instructions at the checkpoint.
    pub instret: u64,
    /// Why it was taken: `insts` (an instruction count) or `roi`.
    pub reason: String,
    /// The program the state came from.
    pub program: ProgramMeta,
    /// Program arguments it was started with.
    pub args: Vec<String>,
    /// Vector register length (RISC-V VLEN, bits) the state was saved with;
    /// 0 for an ISA without vectors. A restore must use the same VLEN.
    pub vlen: u32,
    /// Cache-block size of the RISC-V Zicbo instructions (the L1D line,
    /// bytes) the program ran with; 0 where there is none. A restore must
    /// use the same `mem.l1d.line_bytes`.
    pub line_bytes: u32,
}

/// A saved program state (see the module documentation).
#[derive(Clone)]
pub struct Checkpoint {
    pub meta: Arc<CheckpointMeta>,
    /// The encoded body (sections), decoded again for every restore.
    body: Arc<[u8]>,
}

impl std::fmt::Debug for Checkpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Checkpoint").field("meta", &self.meta).field("body_bytes", &self.body.len()).finish()
    }
}

/// Section tags.
pub(crate) const TAG_SYMS: &[u8; 4] = b"SYMS";
pub(crate) const TAG_CPU: &[u8; 4] = b"CPU ";
pub(crate) const TAG_MEM: &[u8; 4] = b"MEM ";
pub(crate) const TAG_ENV: &[u8; 4] = b"ENV ";
pub(crate) const TAG_END: &[u8; 4] = b"END ";

/// ISA tags of the CPU section.
pub(crate) const ISA_RISCV: u8 = 1;
pub(crate) const ISA_X86: u8 = 2;

impl Checkpoint {
    /// Save the state of `fe` (after `fe.instret()` instructions).
    /// `symbols` is the program's symbol table, kept for profiles.
    pub fn capture(
        fe: &dyn Frontend,
        symbols: &BTreeMap<Addr, String>,
        program: ProgramMeta,
        args: &[String],
        reason: CkptAt,
    ) -> SimResult<Checkpoint> {
        let mut e = Enc::default();
        e.tag(TAG_SYMS);
        e.u64(symbols.len() as u64);
        for (a, n) in symbols {
            e.u64(*a);
            e.str(n);
        }
        fe.save_checkpoint(&mut e).map_err(SimError::Other)?;
        e.tag(TAG_END);
        let meta = CheckpointMeta {
            simpipe: crate::VERSION.to_string(),
            isa: fe.isa().name().to_string(),
            instret: fe.instret(),
            reason: match reason {
                CkptAt::Insts(_) => "insts".into(),
                CkptAt::Roi => "roi".into(),
            },
            program,
            args: args.to_vec(),
            vlen: fe.vlen_bits(),
            line_bytes: fe.cache_block_bytes(),
        };
        Ok(Checkpoint { meta: Arc::new(meta), body: e.buf.into() })
    }

    /// ISA of the saved program.
    pub fn isa(&self) -> SimResult<Isa> {
        match self.meta.isa.as_str() {
            "riscv" => Ok(Isa::Riscv),
            "x86" => Ok(Isa::X86),
            other => Err(SimError::Load(format!("checkpoint: unknown ISA `{other}`"))),
        }
    }

    /// A frontend continuing the saved program, and its symbol table.
    /// `echo` copies the program's further output to the host's stdout.
    pub fn restore(&self, echo: bool) -> SimResult<(Box<dyn Frontend>, BTreeMap<Addr, String>)> {
        let mut d = Dec::new(&self.body);
        d.tag(TAG_SYMS)?;
        let n = d.len(16)?;
        let mut syms = BTreeMap::new();
        for _ in 0..n {
            let a = d.u64()?;
            syms.insert(a, d.str()?);
        }
        d.tag(TAG_CPU)?;
        let fe: Box<dyn Frontend> = match d.u8()? {
            ISA_RISCV => {
                let mut fe = crate::isa::riscv::RiscvFrontend::restore_checkpoint(&mut d)?;
                fe.set_echo(echo);
                Box::new(fe)
            }
            ISA_X86 => {
                let mut fe = crate::isa::x86::X86Frontend::restore_checkpoint(&mut d)?;
                fe.set_echo(echo);
                Box::new(fe)
            }
            t => return Err(SimError::Load(format!("checkpoint: unknown CPU kind {t}"))),
        };
        d.tag(TAG_END)?;
        if fe.instret() != self.meta.instret {
            return Err(SimError::Load("checkpoint: header and body disagree on the instruction count".into()));
        }
        Ok((fe, syms))
    }

    /// The file contents.
    pub fn to_bytes(&self) -> Vec<u8> {
        let header = serde_json::to_vec_pretty(&*self.meta).unwrap();
        let mut out = Vec::with_capacity(self.body.len() + header.len() + 64);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(header.len() as u32).to_le_bytes());
        out.extend_from_slice(&header);
        out.extend_from_slice(&(self.body.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.body);
        let digest = crate::syscall::sha256(&out);
        out.extend_from_slice(&digest);
        out
    }

    /// Whether `data` starts like a checkpoint file.
    pub fn is_checkpoint(data: &[u8]) -> bool {
        data.starts_with(MAGIC)
    }

    /// Parse a checkpoint file.
    pub fn from_bytes(data: &[u8]) -> SimResult<Checkpoint> {
        if !Self::is_checkpoint(data) {
            return Err(SimError::Load("not a simpipe checkpoint (bad magic)".into()));
        }
        let mut d = Dec::new(data);
        d.pos = MAGIC.len();
        let version = d.u32()?;
        if version != FORMAT_VERSION {
            return Err(SimError::Load(format!(
                "checkpoint format version {version} is not supported (this simpipe reads version {FORMAT_VERSION})"
            )));
        }
        if data.len() < 32 + MAGIC.len() {
            return Err(SimError::Load("checkpoint: truncated file".into()));
        }
        let (content, digest) = data.split_at(data.len() - 32);
        if crate::syscall::sha256(content) != digest {
            return Err(SimError::Load("checkpoint: file is corrupt (SHA-256 mismatch) or truncated".into()));
        }
        let hlen = d.u32()? as usize;
        let header = d.raw(hlen)?;
        let meta: CheckpointMeta =
            serde_json::from_slice(header).map_err(|e| SimError::Load(format!("checkpoint header: {e}")))?;
        let blen = d.u64()?;
        let body = d.raw(usize::try_from(blen).map_err(|_| Dec::truncated())?)?;
        if d.pos != content.len() {
            return Err(SimError::Load("checkpoint: trailing bytes after the body".into()));
        }
        Ok(Checkpoint { meta: Arc::new(meta), body: body.into() })
    }

    /// Write the checkpoint to a file.
    pub fn write(&self, path: &str) -> SimResult<()> {
        std::fs::write(path, self.to_bytes()).map_err(|e| SimError::Other(format!("{path}: {e}")))
    }

    /// Read a checkpoint file.
    pub fn read(path: &str) -> SimResult<Checkpoint> {
        let data = crate::hostpath::read_input(path, crate::hostpath::MAX_PROGRAM_BYTES)
            .map_err(|e| SimError::Load(format!("{path}: {e}")))?;
        Self::from_bytes(&data)
            .map_err(|e| SimError::Load(format!("{path}: {}", e.to_string().trim_start_matches("load error: "))))
    }

    /// SHA-256 of the body (identifies the saved state).
    pub fn digest(&self) -> String {
        crate::meta::sha256_hex(&self.body)
    }
}

/// Give a functional frontend the machine parameters a program can observe
/// and that a restore must keep: the RISC-V vector length `vlen` (bits, the
/// `vector.vlen`) and the cache-block size of the Zicbo instructions
/// `line_bytes` (the `mem.l1d.line_bytes`), before it runs.
pub fn set_machine(fe: &mut dyn Frontend, vlen: u32, line_bytes: u32) -> SimResult<()> {
    if !(128..=1024).contains(&vlen) || !vlen.is_power_of_two() {
        return Err(SimError::Config(format!(
            "the vector length must be a power of two from 128 to 1024 (got {vlen})"
        )));
    }
    if !(4..=4096).contains(&line_bytes) || !line_bytes.is_power_of_two() {
        return Err(SimError::Config(format!(
            "the cache line size must be a power of two from 4 to 4096 bytes (got {line_bytes})"
        )));
    }
    let d = crate::config::VectorConfig::default();
    fe.set_uarch(&crate::isa::UarchParams { vlen, vec_datapath_bits: d.datapath_bits.min(vlen), line_bytes });
    Ok(())
}

/// Run `fe` functionally and capture a checkpoint at each position of `at`
/// (in any order; each is taken once the program gets there). Returns the
/// checkpoints in the order of `at`, or an error naming a position the
/// program never reached.
pub fn take_checkpoints(
    fe: &mut dyn Frontend,
    symbols: &BTreeMap<Addr, String>,
    program: &ProgramMeta,
    args: &[String],
    at: &[CkptAt],
) -> SimResult<Vec<Checkpoint>> {
    if let Some(CkptAt::Insts(k)) = at.iter().find(|a| matches!(a, CkptAt::Insts(k) if *k < fe.instret())) {
        return Err(SimError::Other(format!("instruction {k} is already past ({} retired)", fe.instret())));
    }
    let mut out: Vec<Option<Checkpoint>> = vec![None; at.len()];
    let mut buf = Vec::with_capacity(8);
    let roi_seen = |fe: &dyn Frontend| fe.roi_events().iter().any(|e| e.1);
    let mut roi_pending = at.contains(&CkptAt::Roi);
    loop {
        // Capture every checkpoint due now (never after the program ended).
        let n = fe.instret();
        if fe.exit_code().is_some() {
            break;
        }
        for (i, a) in at.iter().enumerate() {
            let due = match a {
                CkptAt::Insts(k) => *k == n,
                CkptAt::Roi => roi_pending && roi_seen(fe),
            };
            if due && out[i].is_none() {
                out[i] = Some(Checkpoint::capture(fe, symbols, program.clone(), args, *a)?);
            }
        }
        roi_pending &= !roi_seen(fe);
        // Run to the next position (or the region of interest).
        let target = at
            .iter()
            .filter_map(|a| match a {
                CkptAt::Insts(k) if *k > n => Some(*k),
                _ => None,
            })
            .min();
        if target.is_none() && !roi_pending {
            break;
        }
        let target = target.unwrap_or(u64::MAX);
        let mut ended = false;
        while fe.instret() < target {
            if !fe.step_untimed(&mut buf)? {
                ended = true;
                break;
            }
            if roi_pending && roi_seen(fe) {
                break;
            }
        }
        if ended {
            break;
        }
    }
    out.into_iter()
        .zip(at)
        .map(|(c, a)| {
            c.ok_or_else(|| {
                let n = fe.instret();
                SimError::Other(match a {
                    CkptAt::Insts(k) => format!("the program ended after {n} instructions, before instruction {k}"),
                    CkptAt::Roi => format!(
                        "the program ended after {n} instructions without reaching a region-of-interest marker \
                         (simpipe_roi(1))"
                    ),
                })
            })
        })
        .collect()
}

/// Encoder of checkpoint sections.
#[derive(Default)]
pub struct Enc {
    pub(crate) buf: Vec<u8>,
}

impl Enc {
    pub fn tag(&mut self, t: &[u8; 4]) {
        self.buf.extend_from_slice(t);
    }
    pub fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    pub fn bool(&mut self, v: bool) {
        self.buf.push(v as u8);
    }
    pub fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    pub fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    pub fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    pub fn i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    pub fn u128(&mut self, v: u128) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    /// Raw bytes of a known length (the reader must know it too).
    pub fn raw(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }
    /// Length-prefixed bytes.
    pub fn bytes(&mut self, b: &[u8]) {
        self.u64(b.len() as u64);
        self.buf.extend_from_slice(b);
    }
    pub fn str(&mut self, s: &str) {
        self.bytes(s.as_bytes());
    }
    pub fn opt_u64(&mut self, v: Option<u64>) {
        self.bool(v.is_some());
        self.u64(v.unwrap_or(0));
    }
    pub fn opt_i64(&mut self, v: Option<i64>) {
        self.bool(v.is_some());
        self.i64(v.unwrap_or(0));
    }
}

/// Bounds-checked decoder of checkpoint sections.
pub struct Dec<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Dec<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Dec { buf, pos: 0 }
    }
    fn truncated() -> SimError {
        SimError::Load("checkpoint: truncated or malformed data".into())
    }
    /// The next `n` bytes.
    pub fn raw(&mut self, n: usize) -> SimResult<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.buf.len()).ok_or_else(Self::truncated)?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn arr<const N: usize>(&mut self) -> SimResult<[u8; N]> {
        Ok(self.raw(N)?.try_into().unwrap())
    }
    /// Expect section tag `t`.
    pub fn tag(&mut self, t: &[u8; 4]) -> SimResult<()> {
        let got = self.arr::<4>()?;
        if &got != t {
            return Err(SimError::Load(format!(
                "checkpoint: expected section `{}`, found `{}`",
                String::from_utf8_lossy(t).trim(),
                String::from_utf8_lossy(&got).trim()
            )));
        }
        Ok(())
    }
    pub fn u8(&mut self) -> SimResult<u8> {
        Ok(self.arr::<1>()?[0])
    }
    pub fn bool(&mut self) -> SimResult<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(Self::truncated()),
        }
    }
    pub fn u16(&mut self) -> SimResult<u16> {
        Ok(u16::from_le_bytes(self.arr()?))
    }
    pub fn u32(&mut self) -> SimResult<u32> {
        Ok(u32::from_le_bytes(self.arr()?))
    }
    pub fn u64(&mut self) -> SimResult<u64> {
        Ok(u64::from_le_bytes(self.arr()?))
    }
    pub fn i64(&mut self) -> SimResult<i64> {
        Ok(i64::from_le_bytes(self.arr()?))
    }
    pub fn u128(&mut self) -> SimResult<u128> {
        Ok(u128::from_le_bytes(self.arr()?))
    }
    /// A count of items each at least `item_bytes` long, checked against the
    /// remaining data so a corrupt count cannot cause a huge allocation.
    pub fn len(&mut self, item_bytes: usize) -> SimResult<usize> {
        let n = self.u64()?;
        let left = (self.buf.len() - self.pos) as u64;
        if n.saturating_mul(item_bytes.max(1) as u64) > left {
            return Err(Self::truncated());
        }
        Ok(n as usize)
    }
    pub fn bytes(&mut self) -> SimResult<&'a [u8]> {
        let n = self.len(1)?;
        self.raw(n)
    }
    pub fn str(&mut self) -> SimResult<String> {
        String::from_utf8(self.bytes()?.to_vec()).map_err(|_| Self::truncated())
    }
    pub fn opt_u64(&mut self) -> SimResult<Option<u64>> {
        let some = self.bool()?;
        let v = self.u64()?;
        Ok(some.then_some(v))
    }
    pub fn opt_i64(&mut self) -> SimResult<Option<i64>> {
        let some = self.bool()?;
        let v = self.i64()?;
        Ok(some.then_some(v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoding_roundtrips_and_rejects_truncation() {
        let mut e = Enc::default();
        e.tag(TAG_MEM);
        e.u8(7);
        e.bool(true);
        e.u16(0xbeef);
        e.u32(0xdead_beef);
        e.u64(u64::MAX - 1);
        e.i64(-5);
        e.u128(1 << 100);
        e.str("héllo");
        e.opt_u64(None);
        e.opt_i64(Some(-1));
        let mut d = Dec::new(&e.buf);
        d.tag(TAG_MEM).unwrap();
        assert_eq!(d.u8().unwrap(), 7);
        assert!(d.bool().unwrap());
        assert_eq!(d.u16().unwrap(), 0xbeef);
        assert_eq!(d.u32().unwrap(), 0xdead_beef);
        assert_eq!(d.u64().unwrap(), u64::MAX - 1);
        assert_eq!(d.i64().unwrap(), -5);
        assert_eq!(d.u128().unwrap(), 1 << 100);
        assert_eq!(d.str().unwrap(), "héllo");
        assert_eq!(d.opt_u64().unwrap(), None);
        assert_eq!(d.opt_i64().unwrap(), Some(-1));
        assert!(d.u8().is_err());
        // A corrupt length cannot allocate beyond the data.
        let mut e = Enc::default();
        e.u64(u64::MAX);
        assert!(Dec::new(&e.buf).bytes().is_err());
        let mut d = Dec::new(b"MEM ");
        assert!(d.tag(TAG_ENV).unwrap_err().to_string().contains("expected section `ENV`"));
    }

    #[test]
    fn positions_parse() {
        assert_eq!(CkptAt::parse("1_000_000").unwrap(), CkptAt::Insts(1_000_000));
        assert_eq!(CkptAt::parse("ROI").unwrap(), CkptAt::Roi);
        assert!(CkptAt::parse("12k").is_err());
    }
}
