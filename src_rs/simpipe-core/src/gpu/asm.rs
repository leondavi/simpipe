//! Assembler, control-flow analysis and pretty printer for the SIMT ISA.
//!
//! Besides parsing, the assembler builds the control-flow graph of the
//! kernel and computes the *immediate post-dominator* of every conditional
//! branch. That is the point where diverged lanes are guaranteed to meet
//! again, and it is what the hardware SIMT reconvergence stack uses (real
//! GPU compilers insert the equivalent SSY/BSYNC markers automatically).

use super::isa::*;
use crate::types::{SimError, SimResult};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// An assembled kernel.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Kernel {
    pub name: String,
    pub instrs: Vec<Instr>,
    /// Registers per thread (highest register used + 1, or `.reg N`).
    pub regs_used: u32,
    /// Static local memory per WG, in bytes (`.local N`).
    pub shared_bytes: u32,
    /// Number of 32-bit parameters referenced (max `ld.arg` index + 1).
    pub params_used: u32,
    /// Label name -> instruction index.
    pub labels: Vec<(String, u32)>,
    /// Custom-unit names used by `xop` instructions, indexed by
    /// `Opcode::Xop::name` (resolved against `GpuConfig::custom_units` at
    /// launch).
    #[serde(default)]
    pub xop_names: Vec<String>,
    /// The kind of every parameter, when the kernel declares them
    /// (`.params buffer, scalar, ...`; OpenCL and SPIR-V kernels always
    /// do); empty otherwise. See [`Kernel::bind`].
    #[serde(default)]
    pub param_kinds: Vec<ParamKind>,
}

/// What a kernel parameter holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamKind {
    /// A buffer's device address (an OpenCL `__global` pointer).
    Buffer,
    /// A 32-bit value.
    Scalar,
}

/// A launch argument bound to a kernel parameter (see [`Kernel::bind`]):
/// the `i`-th buffer or the `i`-th scalar, in the order they were given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArgRef {
    Buffer(usize),
    Scalar(usize),
}

impl Kernel {
    /// Bind `buffers` buffers and `scalars` scalars, given apart (as
    /// `simpipe gpu --buffer ... --scalar ...` and the app give them), to
    /// the kernel's parameters: when the kernel declares its parameters'
    /// kinds, the buffers go to the buffer parameters and the scalars to
    /// the scalar parameters, each in order, whatever order the parameters
    /// are declared in, and the counts must match; otherwise the buffers
    /// come first and the scalars after them.
    pub fn bind(&self, buffers: usize, scalars: usize) -> SimResult<Vec<ArgRef>> {
        if self.param_kinds.is_empty() {
            return Ok((0..buffers).map(ArgRef::Buffer).chain((0..scalars).map(ArgRef::Scalar)).collect());
        }
        let nb = self.param_kinds.iter().filter(|&&k| k == ParamKind::Buffer).count();
        let ns = self.param_kinds.len() - nb;
        if (nb, ns) != (buffers, scalars) {
            let kinds: Vec<&str> = self
                .param_kinds
                .iter()
                .map(|k| match k {
                    ParamKind::Buffer => "buffer",
                    ParamKind::Scalar => "scalar",
                })
                .collect();
            let n = |c: usize, what: &str| format!("{c} {what}{}", if c == 1 { "" } else { "s" });
            return Err(SimError::Config(format!(
                "kernel `{}` takes {} and {} (parameters: {}), but {} and {} were given",
                self.name,
                n(nb, "buffer"),
                n(ns, "scalar"),
                kinds.join(", "),
                n(buffers, "buffer"),
                n(scalars, "scalar")
            )));
        }
        let (mut b, mut s) = (0, 0);
        Ok(self
            .param_kinds
            .iter()
            .map(|k| match k {
                ParamKind::Buffer => {
                    b += 1;
                    ArgRef::Buffer(b - 1)
                }
                ParamKind::Scalar => {
                    s += 1;
                    ArgRef::Scalar(s - 1)
                }
            })
            .collect())
    }

    /// The parameter words of a launch with these buffer addresses and
    /// scalar values (see [`Kernel::bind`]).
    pub fn bind_args(&self, buffers: &[u32], scalars: &[u32]) -> SimResult<Vec<u32>> {
        Ok(self
            .bind(buffers.len(), scalars.len())?
            .into_iter()
            .map(|a| match a {
                ArgRef::Buffer(i) => buffers[i],
                ArgRef::Scalar(i) => scalars[i],
            })
            .collect())
    }

    /// The kernel uses `grid.sync`, so it needs a cooperative launch (every
    /// WG of the grid resident at once).
    pub fn needs_cooperative(&self) -> bool {
        self.instrs.iter().any(|i| i.op == super::isa::Opcode::GridSync)
    }

    /// The custom unit an `xop` instruction names.
    pub fn xop_name(&self, ins: &Instr) -> Option<&str> {
        match ins.op {
            Opcode::Xop { name, .. } => self.xop_names.get(name as usize).map(String::as_str),
            _ => None,
        }
    }

    pub fn label_at(&self, pc: u32) -> Option<&str> {
        self.labels.iter().find(|(_, p)| *p == pc).map(|(n, _)| n.as_str())
    }

    fn label_or_pc(&self, pc: u32) -> String {
        if pc == NO_PC {
            return "<exit>".into();
        }
        match self.label_at(pc) {
            Some(n) => n.to_string(),
            None => format!("@{pc}"),
        }
    }

    /// Pretty-print the kernel, annotating each conditional branch with its
    /// computed reconvergence point.
    pub fn disasm(&self) -> String {
        let mut out = format!(".kernel {}\n", self.name);
        out.push_str(&format!(
            "// regs/thread: {}  local mem: {} B  params: {}\n",
            self.regs_used, self.shared_bytes, self.params_used
        ));
        for (pc, ins) in self.instrs.iter().enumerate() {
            for (name, _) in self.labels.iter().filter(|(_, p)| *p as usize == pc) {
                out.push_str(&format!("{name}:\n"));
            }
            let text = ins.format(&|t| self.label_or_pc(t));
            out.push_str(&format!("  {pc:4}  {text:<44}"));
            if ins.is_cond_branch() {
                out.push_str(&format!("// reconverge at {}", self.label_or_pc(ins.reconv)));
                if ins.reconv != NO_PC {
                    out.push_str(&format!(" (pc {})", ins.reconv));
                }
            }
            out = out.trim_end().to_string();
            out.push('\n');
        }
        out
    }
}

fn err(line: usize, msg: impl Into<String>) -> SimError {
    SimError::Asm(format!("line {line}: {}", msg.into()))
}

fn parse_int(s: &str) -> Option<i64> {
    let s = s.trim();
    let (neg, body) = match s.strip_prefix('-') {
        Some(b) => (true, b),
        None => (false, s.strip_prefix('+').unwrap_or(s)),
    };
    let v = if let Some(h) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        i64::from_str_radix(&h.replace('_', ""), 16).ok()?
    } else if let Some(b) = body.strip_prefix("0b") {
        i64::from_str_radix(&b.replace('_', ""), 2).ok()?
    } else {
        body.replace('_', "").parse::<i64>().ok()?
    };
    Some(if neg { -v } else { v })
}

/// Parse an immediate for an instruction of type `ty`.
fn parse_imm(s: &str, ty: Ty, line: usize) -> SimResult<u32> {
    let looks_float = !s.starts_with("0x")
        && !s.starts_with("-0x")
        && (s.contains('.') || s.contains('e') || s.contains("inf") || s.contains("nan") || s.ends_with('f'));
    if let Some(fmt) = ty.half() {
        // A hexadecimal immediate is the bit pattern; a number is rounded to
        // the 16-bit format (to nearest even) and, for a packed type, put in
        // both elements.
        if s.starts_with("0x") {
            let v = parse_int(s).ok_or_else(|| err(line, format!("bad immediate `{s}`")))?;
            return u32::try_from(v).map_err(|_| err(line, format!("immediate `{s}` does not fit in 32 bits")));
        }
        let v = parse_imm(s, Ty::F32, line)?;
        let h = super::f16::from_f32_bits(v, fmt, Rnd::Nearest) as u32;
        return Ok(if ty.is_packed() { h | (h << 16) } else { h });
    }
    if ty.is_float() {
        if let Some(h) = s.strip_prefix("0f") {
            return u32::from_str_radix(h, 16).map_err(|_| err(line, format!("bad float bit pattern `{s}`")));
        }
        if !looks_float {
            if let Some(v) = parse_int(s) {
                if s.starts_with("0x") {
                    return Ok(v as u32);
                }
                return Ok((v as f32).to_bits());
            }
        }
        // `inf`, `-inf`, `infinity` and `nan` as they are; else an optional
        // `f` suffix (`1.5f`).
        return s
            .parse::<f32>()
            .or_else(|_| s.strip_suffix('f').unwrap_or(s).parse::<f32>())
            .map(f32::to_bits)
            .map_err(|_| err(line, format!("bad float immediate `{s}`")));
    }
    if looks_float && !s.starts_with("0x") {
        return Err(err(line, format!("float immediate `{s}` used with integer type .{}", ty.name())));
    }
    let v = parse_int(s).ok_or_else(|| err(line, format!("bad immediate `{s}`")))?;
    if v < i32::MIN as i64 || v > u32::MAX as i64 {
        return Err(err(line, format!("immediate `{s}` does not fit in 32 bits")));
    }
    Ok(v as u32)
}

fn parse_reg(s: &str) -> Option<u8> {
    let n = s.strip_prefix('r').or_else(|| s.strip_prefix("%r"))?;
    if n.is_empty() || !n.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    n.parse::<u16>().ok().filter(|&v| v < 256).map(|v| v as u8)
}

fn parse_pred(s: &str) -> Option<(u8, bool)> {
    let (neg, b) = match s.strip_prefix('!') {
        Some(b) => (true, b),
        None => (false, s),
    };
    let n = b.strip_prefix('p').or_else(|| b.strip_prefix("%p"))?;
    let v: u8 = n.parse().ok()?;
    if v < 8 {
        Some((v, neg))
    } else {
        None
    }
}

/// Split operands on commas that are not inside brackets.
fn split_operands(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0;
    let mut cur = String::new();
    for c in s.chars() {
        match c {
            '[' | '{' => {
                depth += 1;
                cur.push(c)
            }
            ']' | '}' => {
                depth -= 1;
                cur.push(c)
            }
            ',' if depth == 0 => {
                out.push(cur.trim().to_string());
                cur.clear();
            }
            _ => cur.push(c),
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

struct Ctx {
    line: usize,
    ty: Ty,
}

impl Ctx {
    fn value(&self, s: &str) -> SimResult<Operand> {
        if let Some(r) = parse_reg(s) {
            return Ok(Operand::Reg(r));
        }
        if s.starts_with('%') {
            if let Some(sr) = Sreg::parse(s) {
                return Ok(Operand::Sreg(sr));
            }
            if let Some(r) = parse_reg(s) {
                return Ok(Operand::Reg(r));
            }
            return Err(err(self.line, format!("unknown special register `{s}`")));
        }
        if s.starts_with('p') || s.starts_with("!p") {
            if let Some((idx, neg)) = parse_pred(s) {
                return Ok(Operand::Pred { idx, neg });
            }
        }
        if s.starts_with('r') {
            return Err(err(self.line, format!("bad register `{s}` (registers are r0..r255)")));
        }
        Ok(Operand::Imm(parse_imm(s, self.ty, self.line)?))
    }

    fn reg(&self, s: &str) -> SimResult<Operand> {
        parse_reg(s)
            .map(Operand::Reg)
            .ok_or_else(|| err(self.line, format!("expected a register r0..r255, found `{s}`")))
    }

    /// A vector of consecutive registers: `{r4, r5, r6, r7}`, `{r4..r7}`,
    /// or a single register (a one-element vector).
    fn vec(&self, s: &str) -> SimResult<Operand> {
        if let Some(r) = parse_reg(s) {
            return Ok(Operand::Vec { base: r, n: 1 });
        }
        let bad =
            || err(self.line, format!("expected consecutive registers `{{r4, r5}}` or `{{r4..r7}}`, found `{s}`"));
        let inner = s.strip_prefix('{').and_then(|x| x.strip_suffix('}')).ok_or_else(bad)?.replace(' ', "");
        let regs: Vec<u8> = if let Some((a, b)) = inner.split_once("..") {
            let (a, b) = (parse_reg(a).ok_or_else(bad)?, parse_reg(b).ok_or_else(bad)?);
            if b < a {
                return Err(bad());
            }
            (a..=b).collect()
        } else {
            inner.split(',').map(|r| parse_reg(r).ok_or_else(bad)).collect::<SimResult<_>>()?
        };
        if regs.is_empty() || regs.windows(2).any(|w| w[1] != w[0].wrapping_add(1)) || regs.len() > 64 {
            return Err(err(self.line, format!("the registers of `{s}` must be consecutive (at most 64)")));
        }
        Ok(Operand::Vec { base: regs[0], n: regs.len() as u8 })
    }

    fn pred(&self, s: &str, allow_neg: bool) -> SimResult<Operand> {
        match parse_pred(s) {
            Some((idx, neg)) if allow_neg || !neg => Ok(Operand::Pred { idx, neg }),
            _ => Err(err(self.line, format!("expected a predicate p0..p7, found `{s}`"))),
        }
    }

    fn mem(&self, s: &str) -> SimResult<Operand> {
        let inner = s
            .strip_prefix('[')
            .and_then(|x| x.strip_suffix(']'))
            .ok_or_else(|| err(self.line, format!("expected memory operand `[rN+imm]`, found `{s}`")))?
            .replace(' ', "");
        if let Some(r) = parse_reg(&inner) {
            return Ok(Operand::Mem { base: Some(r), off: 0 });
        }
        // Offsets wrap around the 32-bit address space, so any value that
        // fits in 32 bits (signed or unsigned) is accepted.
        let fit = |v: i64| -> SimResult<i32> {
            if v < i32::MIN as i64 || v > u32::MAX as i64 {
                Err(err(self.line, format!("offset in `{s}` does not fit in 32 bits")))
            } else {
                Ok(v as i32)
            }
        };
        let split = inner.char_indices().skip(1).find(|&(_, c)| c == '+' || c == '-').map(|(i, _)| i);
        if let Some(i) = split {
            let (b, o) = inner.split_at(i);
            if let Some(r) = parse_reg(b) {
                let off = parse_int(o).ok_or_else(|| err(self.line, format!("bad offset in `{s}`")))?;
                return Ok(Operand::Mem { base: Some(r), off: fit(off)? });
            }
        }
        let off = parse_int(&inner).ok_or_else(|| err(self.line, format!("bad memory operand `{s}`")))?;
        Ok(Operand::Mem { base: None, off: fit(off)? })
    }
}

/// Modifiers accepted on any instruction and ignored on purpose: they only
/// matter on real hardware. `.rn` is already the IEEE rounding of every f32
/// operation (it does select a rounding mode on `cvt`), `.approx` results
/// are computed exactly, and the cache operators `.nc .ca .cg` have no
/// functional effect (`.cg` makes a global load bypass the L1).
pub const IGNORED_MODIFIERS: [&str; 5] = ["rn", "approx", "nc", "ca", "cg"];

/// Older spellings of instructions, accepted as aliases: (legacy, primary).
/// A kernel written with them assembles to exactly the same program, whose
/// listing shows the primary spelling.
pub const MNEMONIC_ALIASES: [(&str, &str); 14] = [
    ("setp", "cmp"),
    ("selp", "sel"),
    ("mad.lo", "mad"),
    ("ld.param", "ld.arg"),
    ("bar.sync", "barrier.wait"),
    ("bar.arrive", "barrier.arrive"),
    ("membar", "fence"),
    ("red", "atom.noret"),
    ("vote", "sgvote"),
    ("shfl", "sgshuffle"),
    ("ex2", "exp2"),
    ("lg2", "log2"),
    ("popc", "popcount"),
    ("brev", "bitrev"),
];

/// Older spellings of modifiers, accepted as aliases: (legacy, primary).
/// `.bfly` is also accepted for the `.xor` mode of `sgshuffle`.
pub const MODIFIER_ALIASES: [(&str, &str); 4] = [("shared", "local"), ("param", "arg"), ("cta", "wg"), ("gl", "dev")];

/// Modifiers of the older spellings that have no effect, left out of the
/// primary spelling: `.lo` (the low half of a product is the default),
/// `.sync` (except in `grid.sync`), `.pred` and `.uni`.
pub const LEGACY_NOOP_MODIFIERS: [&str; 4] = ["lo", "sync", "pred", "uni"];

/// The primary spelling of an instruction's base name and modifiers (in
/// lower case): older spellings are replaced and the no-op legacy modifiers
/// dropped. The result is what the assembler parses and what listings show.
fn primary_spelling(base: &str, mods: &[String]) -> (String, Vec<String>) {
    let mut mods: Vec<String> = mods.to_vec();
    let has = |mods: &[String], m: &str| mods.iter().any(|x| x == m);
    let base = match base {
        "bar" | "barrier" => {
            if !has(&mods, "arrive") && !has(&mods, "wait") {
                match mods.iter().position(|m| m == "sync") {
                    Some(i) => mods[i] = "wait".into(),
                    None => mods.insert(0, "wait".into()),
                }
            }
            "barrier"
        }
        "red" => {
            if !has(&mods, "noret") {
                mods.insert(0, "noret".into());
            }
            "atom"
        }
        "shfl" | "sgshuffle" => {
            for m in mods.iter_mut().filter(|m| m.as_str() == "bfly") {
                *m = "xor".into();
            }
            "sgshuffle"
        }
        // `mad.lo` and `ld.param` are covered by the modifier rules.
        b => MNEMONIC_ALIASES.iter().find(|(l, p)| *l == b && !p.contains('.')).map_or(b, |(_, p)| *p),
    };
    let grid = base == "grid";
    let mods = mods
        .into_iter()
        .filter(|m| !(LEGACY_NOOP_MODIFIERS.contains(&m.as_str()) && !(grid && m == "sync")))
        .map(|m| MODIFIER_ALIASES.iter().find(|(l, _)| *l == m).map_or(m, |(_, p)| p.to_string()))
        .collect();
    (base.to_string(), mods)
}

/// Type names that exist in other GPU assembly languages but not in this
/// 32-bit ISA.
const UNSUPPORTED_TYPES: [&str; 8] = ["u64", "s64", "b64", "f64", "b16", "b8", "b128", "tf32"];

/// Vector widths of `ld` and `st`.
const VECTORS: &[&str] = &["v2", "v4"];

/// Instructions that take the packed 16-bit float types `.f16x2 .bf16x2`.
fn packed_ok(op: Opcode) -> bool {
    use Opcode as O;
    matches!(op, O::Mov | O::Add | O::Sub | O::Mul | O::Fma | O::Min | O::Max | O::Neg | O::Abs | O::Selp | O::Cvt)
        || matches!(op, O::Ld(Space::Global | Space::Shared) | O::St(_))
}

const SPACES: &[&str] = &["global", "local", "arg"];

/// Memory scopes of orderings, fences and atomics (`.cta` and `.gl` are
/// accepted as the older names of `.wg` and `.dev`).
const SCOPES: &[&str] = &["sg", "wg", "dev", "sys"];

/// Scopes of the memory fence a barrier can include.
const FENCE_SCOPES: &[&str] = &["wg", "dev", "sys"];

/// Memory orderings of atomics.
const ORDERS: &[&str] = &["relaxed", "acquire", "release", "acq_rel", "sc"];

const CMPS: &[&str] = &["eq", "ne", "lt", "le", "gt", "ge", "equ", "neu", "ltu", "leu", "gtu", "geu", "num", "nan"];

/// Instruction-specific modifiers, in groups of which at most one may appear.
fn modifier_groups(op: Opcode) -> &'static [&'static [&'static str]] {
    use Opcode as O;
    match op {
        O::Ld(_) => &[SPACES, VECTORS, &["acquire"], SCOPES],
        O::St(_) => &[SPACES, VECTORS, &["release"], SCOPES],
        O::Atom(..) => &[SPACES, &["add", "min", "max", "exch", "cas", "and", "or", "xor"], ORDERS, SCOPES],
        O::Red(..) => {
            &[&["noret"], SPACES, &["add", "min", "max", "and", "or", "xor"], &["relaxed", "release"], SCOPES]
        }
        O::Tmac(_) => &[&["m8n8k8", "m16n16k16"]],
        O::Bar => &[&["wait"], FENCE_SCOPES],
        O::BarArrive => &[&["arrive"], FENCE_SCOPES],
        O::SgReduce(_) | O::WgReduce(_) => &[&["add", "min", "max"]],
        O::SgScan(..) | O::WgScan(..) => &[&["add", "min", "max"], &["incl", "excl"]],
        O::Setp(_) => &[CMPS],
        O::Mul | O::MulHi => &[&["hi"]],
        O::Cvt => &[&["rni", "rzi", "rmi", "rpi", "rn", "rz", "rm", "rp"]],
        O::Vote(_) => &[&["any", "all", "ballot"]],
        O::Shfl(_) => &[&["idx", "up", "down", "bfly", "xor"]],
        O::Membar => &[&["acquire", "release", "acq_rel", "sc"], SCOPES],
        O::GridSync => &[&["sync"]],
        _ => &[],
    }
}

/// Reject types and modifiers the model does not implement, instead of
/// silently executing them as 32-bit scalar code.
fn check_modifiers(op: Opcode, base: &str, mn: &str, mods: &[String], line: usize) -> SimResult<()> {
    use Opcode as O;
    let groups = modifier_groups(op);
    let mut seen = vec![None::<&str>; groups.len()];
    let mut ntypes = 0;
    let narrow_ok = matches!(op, O::Ld(Space::Global | Space::Shared) | O::St(_) | O::Cvt | O::Dot4 | O::Tmac(_));
    let typeless = matches!(op, O::Bra | O::Bar | O::BarArrive | O::Membar | O::Exit | O::Nop | O::GridSync);
    for m in mods {
        let m = m.as_str();
        if let Some(t) = Ty::parse(m) {
            if typeless {
                return Err(err(line, format!("`{base}` does not take a type, found `.{m}` in `{mn}`")));
            }
            if t.bytes() < 4 && !narrow_ok {
                return Err(err(
                    line,
                    format!("type `.{m}` in `{mn}` is only supported by global/local ld/st and cvt (and as the input type of dot4 and tmac); registers are 32-bit (use .u32 .s32 .f32 .b32)"),
                ));
            }
            if t.is_packed() && !packed_ok(op) {
                return Err(err(
                    line,
                    format!("`{base}` does not support `.{m}`; the packed 16-bit float types work with mov add sub mul fma min max neg abs sel cvt and global/local ld/st"),
                ));
            }
            ntypes += 1;
            continue;
        }
        if UNSUPPORTED_TYPES.contains(&m) {
            return Err(err(
                line,
                format!(
                    "unsupported type `.{m}` in `{mn}`: registers are 32-bit; supported types are .u32 .s32 .f32 .b32 and .f16x2 .bf16x2 (and .u8 .s8 .u16 .s16 .f16 .bf16 for ld/st/cvt)"
                ),
            ));
        }
        if m == "v8" || (matches!(m, "v2" | "v4") && !matches!(op, O::Ld(Space::Global | Space::Shared) | O::St(_))) {
            return Err(err(
                line,
                format!(
                    "vector access `.{m}` in `{mn}` is not supported; global and local-memory ld/st take .v2 and .v4"
                ),
            ));
        }
        if let Some(g) = groups.iter().position(|g| g.contains(&m)) {
            if let Some(prev) = seen[g] {
                return Err(err(line, format!("conflicting modifiers `.{prev}` and `.{m}` in `{mn}`")));
            }
            seen[g] = Some(m);
            continue;
        }
        if IGNORED_MODIFIERS.contains(&m) {
            continue;
        }
        let own: Vec<String> = groups.iter().flat_map(|g| g.iter()).map(|x| format!(".{x}")).collect();
        let own = if own.is_empty() { "no modifiers besides its type".to_string() } else { own.join(" ") };
        let ign: Vec<String> = IGNORED_MODIFIERS.iter().map(|x| format!(".{x}")).collect();
        return Err(err(
            line,
            format!(
                "unsupported modifier `.{m}` in `{mn}`: `{base}` accepts {own} (ignored on purpose: {})",
                ign.join(" ")
            ),
        ));
    }
    let max_types = if matches!(op, O::Cvt | O::Dot4 | O::Tmac(_)) { 2 } else { 1 };
    if ntypes > max_types {
        return Err(err(line, format!("`{mn}` has more than {max_types} type(s)")));
    }
    Ok(())
}

fn expect_n(ops: &[String], n: usize, line: usize, mn: &str) -> SimResult<()> {
    if ops.len() != n {
        return Err(err(line, format!("`{mn}` expects {n} operand(s), found {}", ops.len())));
    }
    Ok(())
}

/// Assemble every kernel in `src`.
pub fn assemble_all(src: &str) -> SimResult<Vec<Kernel>> {
    let mut kernels = Vec::new();
    let mut cur: Option<(String, usize)> = None; // name, start line
    let mut body: Vec<(usize, String)> = Vec::new();
    for (i, raw) in src.lines().enumerate() {
        let line = i + 1;
        let no_comment = raw.split("//").next().unwrap().split('#').next().unwrap().trim();
        if let Some(rest) = no_comment.strip_prefix(".kernel") {
            if let Some((name, start)) = cur.take() {
                kernels.push(assemble_one(&name, start, &body)?);
                body.clear();
            }
            let name = rest.trim();
            if name.is_empty() {
                return Err(err(line, "`.kernel` needs a name"));
            }
            cur = Some((name.to_string(), line));
        } else if !no_comment.is_empty() {
            if cur.is_none() {
                cur = Some(("kernel".to_string(), line));
            }
            body.push((line, no_comment.to_string()));
        }
    }
    if let Some((name, start)) = cur {
        kernels.push(assemble_one(&name, start, &body)?);
    }
    if kernels.is_empty() {
        return Err(SimError::Asm("no instructions found".into()));
    }
    Ok(kernels)
}

/// Assemble a single kernel (the first one if the source defines several).
pub fn assemble(src: &str) -> SimResult<Kernel> {
    Ok(assemble_all(src)?.remove(0))
}

fn assemble_one(name: &str, start_line: usize, body: &[(usize, String)]) -> SimResult<Kernel> {
    let mut instrs: Vec<Instr> = Vec::new();
    let mut labels: Vec<(String, u32)> = Vec::new();
    let mut label_map: HashMap<String, u32> = HashMap::new();
    let mut pending: Vec<(usize, String, usize)> = Vec::new(); // (instr idx, label, line)
    let mut shared_bytes = 0u32;
    let mut reg_override: Option<(u32, usize)> = None;
    let mut xop_names: Vec<String> = Vec::new();
    let mut param_kinds: Option<(Vec<ParamKind>, usize)> = None;
    // `.params N` was given (it may not be given with the kinds, nor twice).
    let mut param_count = false;

    for (line, text) in body {
        let line = *line;
        let mut rest = text.as_str();
        // Labels (possibly several) at the start of the line.
        loop {
            let t = rest.trim_start();
            match t.find(':') {
                Some(i)
                    if t[..i].chars().all(|c| c.is_alphanumeric() || c == '_' || c == '.' || c == '$')
                        && !t[..i].is_empty()
                        && !t.starts_with('@') =>
                {
                    let l = t[..i].to_string();
                    if label_map.insert(l.clone(), instrs.len() as u32).is_some() {
                        return Err(err(line, format!("duplicate label `{l}`")));
                    }
                    labels.push((l, instrs.len() as u32));
                    rest = &t[i + 1..];
                }
                _ => {
                    rest = t;
                    break;
                }
            }
        }
        let rest = rest.trim();
        if rest.is_empty() {
            continue;
        }
        if let Some(d) = rest.strip_prefix('.') {
            let mut it = d.split_whitespace();
            let dname = it.next().unwrap_or("");
            let arg = it.next();
            let num = || -> SimResult<u32> {
                arg.and_then(parse_int)
                    .filter(|&v| v >= 0 && v <= u32::MAX as i64)
                    .map(|v| v as u32)
                    .ok_or_else(|| err(line, format!("`.{dname}` needs a non-negative number")))
            };
            match dname {
                "local" | "shared" => shared_bytes = num()?,
                "reg" | "regs" => reg_override = Some((num()?, line)),
                // `.params N`, or the parameters' kinds: `.params buffer,
                // buffer, scalar`.
                "param" | "params" if arg.and_then(parse_int).is_none() => {
                    let list = d[dname.len()..].trim();
                    let kinds = list
                        .split(|c: char| c == ',' || c.is_whitespace())
                        .filter(|w| !w.is_empty())
                        .map(|w| match w {
                            "buffer" => Ok(ParamKind::Buffer),
                            "scalar" => Ok(ParamKind::Scalar),
                            _ => Err(err(
                                line,
                                format!(
                                    "`.{dname}` takes a count or the parameters' kinds (buffer, scalar), found `{w}`"
                                ),
                            )),
                        })
                        .collect::<SimResult<Vec<_>>>()?;
                    if kinds.is_empty() || param_kinds.is_some() || param_count {
                        return Err(err(line, format!("`.{dname}` needs a count or the parameters' kinds, once")));
                    }
                    param_kinds = Some((kinds, line));
                }
                "param" | "params" => {
                    num()?;
                    if param_kinds.is_some() || param_count {
                        return Err(err(line, format!("`.{dname}` needs a count or the parameters' kinds, once")));
                    }
                    param_count = true;
                }
                _ => return Err(err(line, format!("unknown directive `.{dname}`"))),
            }
            continue;
        }
        instrs.push(parse_instr(rest, line, instrs.len(), &mut pending, &mut xop_names)?);
    }

    // Implicit exit so control never falls off the end.
    let needs_exit = match instrs.last() {
        None => true,
        Some(l) => !((l.op == Opcode::Exit || l.op == Opcode::Bra) && l.guard.is_none()),
    };
    // A label pointing past the last instruction also needs a landing pad.
    let label_at_end = labels.iter().any(|(_, p)| *p as usize == instrs.len());
    if needs_exit || label_at_end {
        let line = body.last().map(|b| b.0).unwrap_or(start_line) as u32;
        instrs.push(Instr::new(Opcode::Exit, "exit", line));
    }

    for (idx, l, line) in pending {
        let t = *label_map.get(&l).ok_or_else(|| err(line, format!("undefined label `{l}`")))?;
        instrs[idx].target = t;
    }

    compute_reconvergence(&mut instrs);

    let mut max_reg: i32 = -1;
    let mut max_param: i32 = -1;
    for ins in &instrs {
        for r in ins.src_regs().chain(ins.dst_regs()) {
            max_reg = max_reg.max(r as i32);
        }
        if ins.op == Opcode::Ld(Space::Param) {
            if let Operand::Mem { off, .. } = ins.srcs[0] {
                max_param = max_param.max(off);
            }
        }
    }
    let used = (max_reg + 1) as u32;
    let regs_used = match reg_override {
        Some((r, line)) if r < used => {
            return Err(err(line, format!("kernel `{name}`: `.reg {r}` is smaller than the {used} registers used")))
        }
        Some((r, _)) => r,
        None => used.max(1),
    };
    let params_used = (max_param + 1) as u32;
    let param_kinds = match param_kinds {
        Some((k, line)) if (k.len() as u32) < params_used => {
            return Err(err(
                line,
                format!("kernel `{name}` reads parameter [{}] but `.params` declares {}", params_used - 1, k.len()),
            ))
        }
        Some((k, _)) => k,
        None => Vec::new(),
    };
    Ok(Kernel { name: name.to_string(), instrs, regs_used, shared_bytes, params_used, labels, xop_names, param_kinds })
}

/// A custom-unit name: `[a-z][a-z0-9_]{0,15}` (as `custom_units[i].name`).
pub fn valid_unit_name(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && b.len() <= 16
        && b[0].is_ascii_lowercase()
        && b.iter().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'_')
}

/// `xop.<name>[.<func>] D, A[, B[, C]]`: an SG-wide operation on the custom
/// unit `name`. Operands are register vectors (`{r16..r23}`) or single
/// registers; `func` (default 0) selects the unit's operation.
fn parse_xop(
    mn: &str,
    mods: &[String],
    ops: &[String],
    guard: Option<(u8, bool)>,
    line: usize,
    xops: &mut Vec<String>,
) -> SimResult<Instr> {
    const FORM: &str = "xop.<unit>[.<func>] D, A[, B[, C]]";
    let name = match mods.first() {
        Some(n) => n.as_str(),
        None => return Err(err(line, format!("xop needs a custom unit name: {FORM}"))),
    };
    if !valid_unit_name(name) {
        return Err(err(
            line,
            format!("`{mn}`: bad custom unit name `{name}` (lowercase letters, digits and `_`, starting with a letter, at most 16)"),
        ));
    }
    let func = match mods.get(1) {
        None => 0,
        Some(f) => match parse_int(f) {
            Some(v) if (0..=255).contains(&v) => v as u8,
            _ => return Err(err(line, format!("`{mn}`: the xop function must be a number 0..=255, found `.{f}`"))),
        },
    };
    if mods.len() > 2 {
        return Err(err(line, format!("`{mn}`: too many modifiers; the form is {FORM}")));
    }
    if !(2..=4).contains(&ops.len()) {
        return Err(err(line, format!("`{mn}` takes a destination and one to three sources: {FORM}")));
    }
    let idx = match xops.iter().position(|n| n == name) {
        Some(i) => i,
        None if xops.len() < 256 => {
            xops.push(name.to_string());
            xops.len() - 1
        }
        None => return Err(err(line, "a kernel may name at most 256 custom units")),
    };
    let ctx = Ctx { line, ty: Ty::U32 };
    let mut ins = Instr::new(Opcode::Xop { name: idx as u8, func }, mn, line as u32);
    ins.guard = guard;
    ins.dst = ctx.vec(&ops[0])?;
    for (k, o) in ops[1..].iter().enumerate() {
        ins.srcs[k] = ctx.vec(o)?;
    }
    Ok(ins)
}

fn parse_instr(
    text: &str,
    line: usize,
    idx: usize,
    pending: &mut Vec<(usize, String, usize)>,
    xops: &mut Vec<String>,
) -> SimResult<Instr> {
    let mut rest = text;
    let mut guard = None;
    if let Some(g) = rest.strip_prefix('@') {
        let (p, r) =
            g.split_once(char::is_whitespace).ok_or_else(|| err(line, "guard predicate without instruction"))?;
        guard = Some(parse_pred(p).ok_or_else(|| err(line, format!("bad guard predicate `@{p}`")))?);
        rest = r.trim_start();
    }
    let (mn, ops_s) = match rest.split_once(char::is_whitespace) {
        Some((m, o)) => (m, o.trim()),
        None => (rest, ""),
    };
    let ops = split_operands(ops_s);
    let mut parts = mn.split('.');
    let base = parts.next().unwrap().to_ascii_lowercase();
    let mods: Vec<String> = parts.map(|s| s.to_ascii_lowercase()).collect();
    if base == "xop" {
        // Unit names may look like types or modifiers (`u8`, `add`).
        return parse_xop(mn, &mods, &ops, guard, line, xops);
    }
    let (base, mods) = primary_spelling(&base, &mods);
    let primary = std::iter::once(base.as_str()).chain(mods.iter().map(String::as_str)).collect::<Vec<_>>().join(".");

    let types: Vec<Ty> = mods.iter().filter_map(|m| Ty::parse(m)).collect();
    let has = |m: &str| mods.iter().any(|x| x == m);
    let space = if has("global") {
        Some(Space::Global)
    } else if has("local") {
        Some(Space::Shared)
    } else if has("arg") {
        Some(Space::Param)
    } else {
        None
    };
    let cmp = mods.iter().find_map(|m| Cmp::parse(m));
    let tile = mods.iter().find_map(|m| Tile::parse(m));
    let atom_op = mods.iter().find_map(|m| {
        Some(match m.as_str() {
            "add" => AtomOp::Add,
            "min" => AtomOp::Min,
            "max" => AtomOp::Max,
            "exch" => AtomOp::Exch,
            "cas" => AtomOp::Cas,
            "and" => AtomOp::And,
            "or" => AtomOp::Or,
            "xor" => AtomOp::Xor,
            _ => return None,
        })
    });

    use Opcode as O;
    let op = match base.as_str() {
        "mov" => O::Mov,
        "add" => O::Add,
        "sub" => O::Sub,
        "mul" if has("hi") => O::MulHi,
        "mul" => O::Mul,
        "mad" => O::Mad,
        "fma" => O::Fma,
        "div" => O::Div,
        "rem" => O::Rem,
        "neg" => O::Neg,
        "abs" => O::Abs,
        "min" => O::Min,
        "max" => O::Max,
        "and" => O::And,
        "or" => O::Or,
        "xor" => O::Xor,
        "not" => O::Not,
        "shl" => O::Shl,
        "shr" => O::Shr,
        "cmp" => O::Setp(cmp.ok_or_else(|| {
            err(line, "cmp needs a comparison: .eq .ne .lt .le .gt .ge (and for .f32 .equ .neu .ltu .leu .gtu .geu .num .nan)")
        })?),
        "sel" => O::Selp,
        "rcp" => O::Rcp,
        "sqrt" => O::Sqrt,
        "rsqrt" => O::Rsqrt,
        "sin" => O::Sin,
        "cos" => O::Cos,
        "exp2" => O::Ex2,
        "log2" => O::Lg2,
        "cvt" => O::Cvt,
        "ld" => O::Ld(space.ok_or_else(|| err(line, "ld needs a state space: .global .local .arg"))?),
        "st" => match space {
            Some(Space::Param) => return Err(err(line, "cannot store to .arg space")),
            Some(s) => O::St(s),
            None => return Err(err(line, "st needs a state space: .global .local")),
        },
        "atom" if has("noret") => {
            let s = match space {
                Some(Space::Param) | None => return Err(err(line, "atom.noret needs .global or .local")),
                Some(s) => s,
            };
            match atom_op {
                Some(a @ (AtomOp::Add | AtomOp::Min | AtomOp::Max | AtomOp::And | AtomOp::Or | AtomOp::Xor)) => {
                    O::Red(s, a)
                }
                _ => return Err(err(line, "atom.noret needs an operation: .add .min .max .and .or .xor")),
            }
        }
        "atom" => {
            let s = match space {
                Some(Space::Param) | None => return Err(err(line, "atom needs .global or .local")),
                Some(s) => s,
            };
            O::Atom(
                s,
                atom_op.ok_or_else(|| err(line, "atom needs an operation: .add .min .max .exch .cas .and .or .xor"))?,
            )
        }
        "sgreduce" | "sgscan" | "wgreduce" | "wgscan" => {
            let a = match atom_op {
                Some(a @ (AtomOp::Add | AtomOp::Min | AtomOp::Max)) => a,
                _ => return Err(err(line, format!("{base} needs an operation: .add .min .max"))),
            };
            match base.as_str() {
                "sgreduce" => O::SgReduce(a),
                "sgscan" => O::SgScan(a, has("excl")),
                "wgreduce" => O::WgReduce(a),
                _ => O::WgScan(a, has("excl")),
            }
        }
        "wgbcast" => O::WgBcast,
        "grid" if has("sync") => O::GridSync,
        "grid" => return Err(err(line, "the grid barrier is written `grid.sync`")),
        "popcount" => O::Popc,
        "clz" => O::Clz,
        "bitrev" => O::Brev,
        "bfe" => O::Bfe,
        "bfi" => O::Bfi,
        "perm" => O::Perm,
        "dot4" => O::Dot4,
        "tmac" => O::Tmac(tile.ok_or_else(|| err(line, "tmac needs a tile shape: .m8n8k8 or .m16n16k16"))?),
        "bra" => O::Bra,
        "barrier" if has("arrive") => O::BarArrive,
        "barrier" => O::Bar,
        "fence" => O::Membar,
        "exit" | "ret" => O::Exit,
        "nop" => O::Nop,
        "sgvote" => O::Vote(if has("any") {
            VoteMode::Any
        } else if has("all") {
            VoteMode::All
        } else if has("ballot") {
            VoteMode::Ballot
        } else {
            return Err(err(line, "sgvote needs a mode: .any .all .ballot"));
        }),
        "sgshuffle" => O::Shfl(if has("idx") {
            ShflMode::Idx
        } else if has("up") {
            ShflMode::Up
        } else if has("down") {
            ShflMode::Down
        } else if has("xor") {
            ShflMode::Xor
        } else {
            return Err(err(line, "sgshuffle needs a mode: .idx .up .down .xor"));
        }),
        _ => return Err(err(line, format!("unknown instruction `{base}`"))),
    };

    check_modifiers(op, &base, mn, &mods, line)?;
    if guard.is_some() && matches!(op, O::Bar | O::BarArrive | O::GridSync) {
        return Err(err(
            line,
            format!(
                "`{mn}` cannot be guarded: every SG that reaches a barrier takes part in it whatever its predicate; \
                 branch around the barrier instead"
            ),
        ));
    }
    let mut ins = Instr::new(op, &primary, line as u32);
    ins.guard = guard;
    let default_ty = match op {
        O::Rcp | O::Sqrt | O::Rsqrt | O::Sin | O::Cos | O::Ex2 | O::Lg2 | O::Fma => Ty::F32,
        _ => Ty::U32,
    };
    ins.ty = types.first().copied().unwrap_or(default_ty);
    if has("acquire") {
        ins.flags |= MEM_ACQUIRE;
    }
    if has("release") {
        ins.flags |= MEM_RELEASE;
    }
    if has("acq_rel") {
        ins.flags |= MEM_ACQUIRE | MEM_RELEASE;
    }
    if has("sc") || (op == O::Membar && ins.flags == 0) {
        // A fence without an ordering is sequentially consistent.
        ins.flags |= MEM_ACQUIRE | MEM_RELEASE | MEM_SC;
    }
    if has("cg") && op == O::Ld(Space::Global) {
        ins.flags |= MEM_L2_ONLY;
    }
    if ins.flags & (MEM_ACQUIRE | MEM_RELEASE) != 0
        && matches!(op, O::Ld(_) | O::St(_))
        && !matches!(op, O::Ld(Space::Global) | O::St(Space::Global))
    {
        return Err(err(line, format!("`{mn}`: .acquire is for ld.global and .release for st.global")));
    }
    let scope = mods.iter().find_map(|m| MemScope::parse(m));
    if let Some(sc) = scope {
        if matches!(op, O::Ld(_) | O::St(_)) && ins.flags & (MEM_ACQUIRE | MEM_RELEASE) == 0 {
            return Err(err(
                line,
                format!(
                    "`{mn}`: a scope applies to an ordering: write ld.global.acquire.{0} or st.global.release.{0}",
                    sc.name()
                ),
            ));
        }
        ins.flags |= sc.flags();
        if matches!(op, O::Bar | O::BarArrive) {
            ins.flags |= MEM_FENCE;
        }
    }
    let vec_n: u8 = if has("v4") {
        4
    } else if has("v2") {
        2
    } else {
        1
    };
    if vec_n > 1 && ins.ty.bytes() != 4 {
        return Err(err(line, format!("`{mn}`: vector ld/st need a 32-bit type (.u32 .s32 .f32 .b32 .f16x2 .bf16x2)")));
    }
    if matches!(op, O::Dot4 | O::Tmac(_)) {
        if types.len() != 2 {
            return Err(err(line, format!("`{base}` needs an accumulator and an input type, e.g. {base}.s32.s8")));
        }
        ins.src_ty = types[1];
        let ok = match op {
            O::Dot4 => matches!((ins.ty, ins.src_ty), (Ty::S32, Ty::S8) | (Ty::U32, Ty::U8)),
            _ => super::matrix::valid_types(ins.ty, ins.src_ty),
        };
        if !ok {
            let want = if op == O::Dot4 { ".s32.s8 or .u32.u8" } else { ".f32.f16, .f32.bf16, .s32.s8 or .s32.u8" };
            return Err(err(line, format!("`{mn}`: types must be {want}")));
        }
    }
    if op == O::Cvt {
        if types.len() != 2 {
            return Err(err(line, "cvt needs a destination and a source type, e.g. cvt.f32.s32"));
        }
        ins.src_ty = types[1];
        let mut int_rnd = false;
        for m in &mods {
            ins.rnd = match m.as_str() {
                "rni" | "rn" => Rnd::Nearest,
                "rzi" | "rz" => Rnd::Zero,
                "rmi" | "rm" => Rnd::Down,
                "rpi" | "rp" => Rnd::Up,
                _ => continue,
            };
            int_rnd = m.ends_with('i');
        }
        let (dh, sh) = (ins.ty.half().is_some(), ins.src_ty.half().is_some());
        if dh || sh {
            // 16-bit floats convert to and from f32 only: widening is exact,
            // narrowing rounds (to nearest even unless .rz .rm .rp).
            match (ins.ty, ins.src_ty) {
                (Ty::F32, Ty::F16 | Ty::Bf16) => ins.rnd = Rnd::None,
                (Ty::F16 | Ty::Bf16 | Ty::F16x2 | Ty::Bf16x2, Ty::F32) if !int_rnd => {
                    if ins.rnd == Rnd::None {
                        ins.rnd = Rnd::Nearest;
                    }
                }
                _ => {
                    return Err(err(
                        line,
                        format!("`{mn}`: 16-bit floats convert to and from .f32 only (cvt.f32.f16, cvt.rn.f16.f32, cvt.rn.f16x2.f32)"),
                    ))
                }
            }
        }
        match (ins.ty.is_float(), ins.src_ty.is_float()) {
            _ if dh || sh => {}
            // Same-size float rounding (.rn .rz .rm .rp) loses no precision:
            // only the integer roundings (.rni ...) change the value.
            (true, true) if !int_rnd => ins.rnd = Rnd::None,
            (true, false) if !matches!(ins.rnd, Rnd::None | Rnd::Nearest) => {
                return Err(err(line, format!("`{mn}`: integer-to-float cvt only supports .rn (round to nearest)")))
            }
            (false, false) if ins.rnd != Rnd::None => {
                return Err(err(line, format!("`{mn}`: integer-to-integer cvt takes no rounding modifier")))
            }
            _ => {}
        }
    }
    if matches!(op, O::Rcp | O::Sqrt | O::Rsqrt | O::Sin | O::Cos | O::Ex2 | O::Lg2) && ins.ty != Ty::F32 {
        return Err(err(line, format!("`{base}` only supports .f32")));
    }
    if op == O::Fma && !matches!(ins.ty, Ty::F32 | Ty::F16x2 | Ty::Bf16x2) {
        return Err(err(line, "`fma` supports .f32, .f16x2 and .bf16x2"));
    }
    if ins.ty.half().is_some() && !ins.ty.is_packed() && !matches!(op, O::Ld(_) | O::St(_) | O::Cvt | O::Tmac(_)) {
        return Err(err(
            line,
            format!("`{mn}`: the scalar .f16 and .bf16 types are for ld/st and cvt; compute with .f16x2 / .bf16x2"),
        ));
    }
    if matches!(op, O::Popc | O::Clz | O::Brev | O::Bfi | O::Perm) && !matches!(ins.ty, Ty::U32 | Ty::S32 | Ty::B32) {
        return Err(err(line, format!("`{base}` operates on .b32 (or .u32 .s32)")));
    }
    if matches!(op, O::SgReduce(_) | O::SgScan(..) | O::WgReduce(_) | O::WgScan(..))
        && !matches!(ins.ty, Ty::U32 | Ty::S32 | Ty::F32)
    {
        return Err(err(line, format!("`{base}` operates on .u32, .s32 or .f32")));
    }
    if op == O::Bfe && !matches!(ins.ty, Ty::U32 | Ty::S32) {
        return Err(err(line, "`bfe` needs .u32 (zero-extend) or .s32 (sign-extend)"));
    }
    if let O::Setp(c) = op {
        if c.float_only() && !ins.ty.is_float() {
            return Err(err(line, format!("`{mn}`: unordered comparisons and .num/.nan need .f32")));
        }
    }
    if matches!(op, O::And | O::Or | O::Xor | O::Not | O::Shl | O::Shr | O::Rem | O::MulHi) && ins.ty.is_float() {
        return Err(err(line, format!("`{base}` does not support .f32")));
    }
    if matches!(op, O::Ld(_) | O::St(_)) && !matches!(op, O::Ld(Space::Param)) && types.is_empty() {
        ins.ty = Ty::U32;
    }
    if let O::Atom(_, a) | O::Red(_, a) = op {
        if !matches!(ins.ty, Ty::U32 | Ty::S32 | Ty::F32 | Ty::B32) {
            return Err(err(line, "atomics operate on 32-bit types"));
        }
        if ins.ty.is_float() && a != AtomOp::Add && a != AtomOp::Exch {
            return Err(err(line, "only atom.add, atom.exch and atom.noret.add support .f32"));
        }
    }

    let ctx = Ctx { line, ty: if op == O::Cvt { ins.src_ty } else { ins.ty } };
    let n = ops.len();
    match op {
        O::Mov
        | O::Neg
        | O::Abs
        | O::Not
        | O::Rcp
        | O::Sqrt
        | O::Rsqrt
        | O::Sin
        | O::Cos
        | O::Ex2
        | O::Lg2
        | O::Popc
        | O::Clz
        | O::Brev
        | O::SgReduce(_)
        | O::SgScan(..)
        | O::WgReduce(_)
        | O::WgScan(..) => {
            expect_n(&ops, 2, line, mn)?;
            ins.dst = ctx.reg(&ops[0])?;
            ins.srcs[0] = ctx.value(&ops[1])?;
        }
        O::Cvt if ins.ty.is_packed() => {
            // Pack two f32 values: element 0 from the first source.
            expect_n(&ops, 3, line, mn)?;
            ins.dst = ctx.reg(&ops[0])?;
            ins.srcs[0] = ctx.value(&ops[1])?;
            ins.srcs[1] = ctx.value(&ops[2])?;
        }
        O::Cvt => {
            expect_n(&ops, 2, line, mn)?;
            ins.dst = ctx.reg(&ops[0])?;
            ins.srcs[0] = ctx.value(&ops[1])?;
        }
        O::Bfe | O::Perm | O::Dot4 => {
            expect_n(&ops, 4, line, mn)?;
            ins.dst = ctx.reg(&ops[0])?;
            for k in 0..3 {
                ins.srcs[k] = val(Ty::U32, &ops[k + 1], line)?;
            }
        }
        O::Bfi => {
            expect_n(&ops, 5, line, mn)?;
            ins.dst = ctx.reg(&ops[0])?;
            for k in 0..4 {
                ins.srcs[k] = val(Ty::U32, &ops[k + 1], line)?;
            }
        }
        O::Tmac(_) => {
            expect_n(&ops, 4, line, mn)?;
            ins.dst = ctx.vec(&ops[0])?;
            for k in 0..3 {
                ins.srcs[k] = ctx.vec(&ops[k + 1])?;
            }
        }
        O::Add
        | O::Sub
        | O::Mul
        | O::MulHi
        | O::Div
        | O::Rem
        | O::Min
        | O::Max
        | O::And
        | O::Or
        | O::Xor
        | O::Shl
        | O::Shr => {
            expect_n(&ops, 3, line, mn)?;
            ins.dst = ctx.reg(&ops[0])?;
            ins.srcs[0] = ctx.value(&ops[1])?;
            ins.srcs[1] =
                if matches!(op, O::Shl | O::Shr) { val(Ty::U32, &ops[2], line)? } else { ctx.value(&ops[2])? };
        }
        O::Mad | O::Fma => {
            expect_n(&ops, 4, line, mn)?;
            ins.dst = ctx.reg(&ops[0])?;
            for k in 0..3 {
                ins.srcs[k] = val(ins.ty, &ops[k + 1], line)?;
            }
        }
        O::Setp(_) => {
            expect_n(&ops, 3, line, mn)?;
            ins.dst = ctx.pred(&ops[0], false)?;
            ins.srcs[0] = val(ins.ty, &ops[1], line)?;
            ins.srcs[1] = val(ins.ty, &ops[2], line)?;
        }
        O::Selp => {
            expect_n(&ops, 4, line, mn)?;
            ins.dst = ctx.reg(&ops[0])?;
            ins.srcs[0] = val(ins.ty, &ops[1], line)?;
            ins.srcs[1] = val(ins.ty, &ops[2], line)?;
            ins.srcs[2] = ctx.pred(&ops[3], true)?;
        }
        O::Ld(Space::Param) => {
            expect_n(&ops, 2, line, mn)?;
            ins.dst = ctx.reg(&ops[0])?;
            let m = ctx.mem(&ops[1])?;
            match m {
                Operand::Mem { base: None, off } if off >= 0 => ins.srcs[0] = m,
                _ => return Err(err(line, "ld.arg takes a constant parameter index, e.g. `ld.arg r1, [0]`")),
            }
        }
        O::Ld(_) => {
            expect_n(&ops, 2, line, mn)?;
            ins.dst = if vec_n > 1 { vector(&ctx, &ops[0], vec_n, mn)? } else { ctx.reg(&ops[0])? };
            ins.srcs[0] = ctx.mem(&ops[1])?;
        }
        O::St(_) => {
            expect_n(&ops, 2, line, mn)?;
            ins.srcs[0] = ctx.mem(&ops[0])?;
            ins.srcs[1] = if vec_n > 1 { vector(&ctx, &ops[1], vec_n, mn)? } else { ctx.value(&ops[1])? };
        }
        O::Red(..) => {
            expect_n(&ops, 2, line, mn)?;
            ins.srcs[0] = ctx.mem(&ops[0])?;
            ins.srcs[1] = ctx.value(&ops[1])?;
        }
        O::Atom(_, a) => {
            let want = if a == AtomOp::Cas { 4 } else { 3 };
            expect_n(&ops, want, line, mn)?;
            ins.dst = ctx.reg(&ops[0])?;
            ins.srcs[0] = ctx.mem(&ops[1])?;
            ins.srcs[1] = ctx.value(&ops[2])?;
            if a == AtomOp::Cas {
                ins.srcs[2] = ctx.value(&ops[3])?;
            }
        }
        O::Bra => {
            expect_n(&ops, 1, line, mn)?;
            let l = ops[0].trim();
            if l.is_empty() || l.contains(char::is_whitespace) {
                return Err(err(line, format!("bad branch target `{l}`")));
            }
            pending.push((idx, l.to_string(), line));
        }
        O::Bar | O::BarArrive => {
            // [barrier id [, thread count]]: ids 0..15 (default 0); without a
            // count, every live SG of the WG takes part.
            let num = |k: usize| parse_int(&ops[k]);
            if n > 2 || ops.iter().enumerate().any(|(k, _)| num(k).is_none()) {
                return Err(err(
                    line,
                    format!("`{mn}` takes a constant barrier id (0..15) and an optional thread count"),
                ));
            }
            if n >= 1 {
                let id = num(0).unwrap();
                if !(0..16).contains(&id) {
                    return Err(err(line, format!("barrier id {id} out of range 0..15")));
                }
                ins.srcs[0] = Operand::Imm(id as u32);
            }
            if n == 2 {
                let c = num(1).unwrap();
                if !(1..=4096).contains(&c) {
                    return Err(err(line, format!("barrier thread count {c} out of range 1..4096")));
                }
                ins.srcs[1] = Operand::Imm(c as u32);
            }
        }
        O::Membar | O::Exit | O::Nop | O::GridSync => expect_n(&ops, 0, line, mn)?,
        O::Xop { .. } => unreachable!("xop is parsed by parse_xop"),
        O::WgBcast => {
            expect_n(&ops, 3, line, mn)?;
            ins.dst = ctx.reg(&ops[0])?;
            ins.srcs[0] = ctx.value(&ops[1])?;
            ins.srcs[1] = val(Ty::U32, &ops[2], line)?;
        }
        O::Vote(VoteMode::Ballot) => {
            expect_n(&ops, 2, line, mn)?;
            ins.dst = ctx.reg(&ops[0])?;
            ins.srcs[0] = ctx.pred(&ops[1], true)?;
        }
        O::Vote(_) => {
            expect_n(&ops, 2, line, mn)?;
            ins.dst = ctx.pred(&ops[0], false)?;
            ins.srcs[0] = ctx.pred(&ops[1], true)?;
        }
        O::Shfl(_) => {
            // An optional fourth operand splits the SG into segments of that
            // many lanes (a power of two); lanes exchange within a segment.
            if n != 4 {
                expect_n(&ops, 3, line, mn)?;
            }
            ins.dst = ctx.reg(&ops[0])?;
            ins.srcs[0] = ctx.reg(&ops[1])?;
            ins.srcs[1] = val(Ty::U32, &ops[2], line)?;
            if n == 4 {
                ins.srcs[2] = val(Ty::U32, &ops[3], line)?;
                if let Operand::Imm(w) = ins.srcs[2] {
                    if !w.is_power_of_two() || w > 64 {
                        return Err(err(line, format!("sgshuffle segment width {w} must be a power of two up to 64")));
                    }
                }
            }
        }
    }
    if ins.dst == Operand::None && matches!(op, O::Setp(_)) {
        return Err(err(line, "missing destination"));
    }
    Ok(ins)
}

fn val(ty: Ty, s: &str, line: usize) -> SimResult<Operand> {
    Ctx { line, ty }.value(s)
}

/// The vector operand of an `ld.vN` / `st.vN`, of exactly `n` registers.
fn vector(ctx: &Ctx, s: &str, n: u8, mn: &str) -> SimResult<Operand> {
    let v = ctx.vec(s)?;
    match v {
        Operand::Vec { n: m, .. } if m == n => Ok(v),
        _ => Err(err(ctx.line, format!("`{mn}` needs {n} consecutive registers, found `{s}`"))),
    }
}

/// Compute the immediate post-dominator of every conditional branch.
pub fn compute_reconvergence(instrs: &mut [Instr]) {
    let n = instrs.len();
    if n == 0 {
        return;
    }
    let exit = n; // virtual exit node
    let words = (n + 1).div_ceil(64);
    let succs: Vec<Vec<usize>> = instrs
        .iter()
        .enumerate()
        .map(|(i, ins)| {
            let next = if i + 1 < n { i + 1 } else { exit };
            // A conditional branch to an unguarded `exit` (an OpenCL early
            // `return`) is a guarded exit: the lanes that take it leave.
            let to_exit = |t: u32| instrs.get(t as usize).is_some_and(|x| x.op == Opcode::Exit && x.guard.is_none());
            match ins.op {
                Opcode::Bra if ins.guard.is_some() && to_exit(ins.target) => vec![next],
                Opcode::Bra if ins.guard.is_some() => vec![ins.target as usize, next],
                Opcode::Bra => vec![ins.target as usize],
                // Lanes that exit leave every SIMT stack entry (and ITS
                // convergence barrier), so the exit edge of a guarded `exit`
                // does not constrain where the other lanes reconverge.
                Opcode::Exit if ins.guard.is_some() => vec![next],
                Opcode::Exit => vec![exit],
                _ => vec![next],
            }
        })
        .collect();
    // pdom[i] = set of nodes post-dominating i (bitset). Init: all nodes.
    let full = {
        let mut v = vec![u64::MAX; words];
        let extra = words * 64 - (n + 1);
        if extra > 0 {
            v[words - 1] >>= extra;
        }
        v
    };
    let mut pdom: Vec<Vec<u64>> = vec![full.clone(); n + 1];
    pdom[exit] = vec![0; words];
    pdom[exit][exit / 64] |= 1 << (exit % 64);
    let mut changed = true;
    let mut acc = full.clone();
    while changed {
        changed = false;
        for i in (0..n).rev() {
            acc.copy_from_slice(&full);
            for &s in &succs[i] {
                for w in 0..words {
                    acc[w] &= pdom[s][w];
                }
            }
            acc[i / 64] |= 1 << (i % 64);
            if acc != pdom[i] {
                pdom[i].copy_from_slice(&acc);
                changed = true;
            }
        }
    }
    let sizes: Vec<u32> = pdom.iter().map(|v| v.iter().map(|w| w.count_ones()).sum::<u32>()).collect();
    for i in 0..n {
        if !instrs[i].is_cond_branch() {
            continue;
        }
        // Closest strict post-dominator == the one with the largest pdom set.
        let mut best: Option<(usize, u32)> = None;
        for (wi, &word) in pdom[i].iter().enumerate() {
            let mut m = word;
            while m != 0 {
                let d = wi * 64 + m.trailing_zeros() as usize;
                m &= m - 1;
                if d == i {
                    continue;
                }
                let c = sizes[d];
                if best.map(|(_, bc)| c > bc).unwrap_or(true) {
                    best = Some((d, c));
                }
            }
        }
        instrs[i].reconv = match best {
            Some((d, _)) if d != exit => d as u32,
            _ => NO_PC,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `.params` declares the parameters' kinds, and buffers and scalars
    /// given apart bind to them by kind; without it, buffers come first.
    #[test]
    fn params_bind_buffers_and_scalars_by_kind() {
        use ArgRef::{Buffer as B, Scalar as S};
        let k = assemble(".kernel s\n.params scalar, scalar, buffer buffer\nld.arg r0, [3]\n").unwrap();
        use ParamKind::{Buffer, Scalar};
        assert_eq!(k.param_kinds, [Scalar, Scalar, Buffer, Buffer]);
        assert_eq!(k.bind(2, 2).unwrap(), [S(0), S(1), B(0), B(1)]);
        assert_eq!(k.bind_args(&[0x100, 0x200], &[7, 9]).unwrap(), [7, 9, 0x100, 0x200]);
        let e = k.bind(2, 1).unwrap_err().to_string();
        assert!(
            e.contains("takes 2 buffers and 2 scalars (parameters: scalar, scalar, buffer, buffer), but 2 buffers and 1 scalar"),
            "{e}"
        );
        // No kinds: buffers first, then scalars, any counts.
        let plain = assemble(".kernel p\n.params 4\nld.arg r0, [3]\n").unwrap();
        assert!(plain.param_kinds.is_empty());
        assert_eq!(plain.bind(1, 3).unwrap(), [B(0), S(0), S(1), S(2)]);
        // Errors: an unknown kind, fewer kinds than parameters read.
        let e = assemble(".kernel e\n.params buffer, pointer\n").unwrap_err().to_string();
        assert!(e.contains("line 2") && e.contains("found `pointer`"), "{e}");
        let e = assemble(".kernel e\n.params buffer\nld.arg r0, [1]\n").unwrap_err().to_string();
        assert!(e.contains("reads parameter [1] but `.params` declares 1"), "{e}");
        // A count and the kinds, in either order, or either twice.
        for (a, b) in [("2", "buffer, scalar"), ("buffer, scalar", "2"), ("2", "2"), ("buffer", "buffer")] {
            let e = assemble(&format!(".kernel e\n.params {a}\n.params {b}\n")).unwrap_err().to_string();
            assert!(
                e.contains("line 3") && e.contains("needs a count or the parameters' kinds, once"),
                "{a} / {b}: {e}"
            );
        }
    }

    #[test]
    fn errors_have_line_numbers() {
        let e = assemble("mov r1, 2\nfoo r1, r2\n").unwrap_err().to_string();
        assert!(e.contains("line 2") && e.contains("unknown instruction"), "{e}");
        let e = assemble("add.u32 r1, r2\n").unwrap_err().to_string();
        assert!(e.contains("line 1") && e.contains("expects 3"), "{e}");
        let e = assemble("bra nowhere\n").unwrap_err().to_string();
        assert!(e.contains("undefined label `nowhere`"), "{e}");
        let e = assemble("mov r300, 1\n").unwrap_err().to_string();
        assert!(e.contains("expected a register"), "{e}");
        let e = assemble("add.u32 r1, r2, 1.5\n").unwrap_err().to_string();
        assert!(e.contains("float immediate"), "{e}");
        let e = assemble("x:\nx:\nexit").unwrap_err().to_string();
        assert!(e.contains("duplicate label"), "{e}");
        let e = assemble("ld.arg r1, [r2]\n").unwrap_err().to_string();
        assert!(e.contains("constant parameter index"), "{e}");
    }

    #[test]
    fn malformed_memory_operands_are_errors() {
        // These used to panic (slicing an empty or non-ASCII operand), which
        // crashed the GUI's live assembler.
        for src in
            ["ld.global.u32 r1, []", "ld.global.u32 r1, [ ]", "st.global.u32 [\u{e9}+4], r1", "ld.local.u32 r1, [+]"]
        {
            let e = assemble(src).unwrap_err().to_string();
            assert!(e.contains("line 1") && e.contains("memory operand"), "{src}: {e}");
        }
        assert_eq!(
            assemble("ld.global.u32 r1, [r2-8]").unwrap().instrs[0].srcs[0],
            Operand::Mem { base: Some(2), off: -8 }
        );
    }

    #[test]
    fn rejects_unsupported_types_and_modifiers() {
        let bad = |src: &str, want: &[&str]| {
            let e = assemble(&format!("mov r0, 1\n{src}\n")).unwrap_err().to_string();
            assert!(e.contains("line 2"), "{src}: {e}");
            for w in want {
                assert!(e.contains(w), "{src}: missing `{w}` in: {e}");
            }
        };
        bad("add.u64 r1, r2, r3", &["`.u64`", "add.u64", ".u32 .s32 .f32 .b32"]);
        bad("add.f16 r1, r2, r3", &["`.f16`", "32-bit"]);
        bad("ld.global.v8.f32 r1, [r2]", &["`.v8`", ".v2 and .v4"]);
        bad("ld.global.v4.f32 r1, [r2]", &["4 consecutive registers"]);
        bad("st.global.u64 [r1], r2", &["`.u64`"]);
        bad("add.foo.u32 r1, r2, r3", &["`.foo`", "ignored on purpose: .rn .approx .nc .ca .cg"]);
        bad("atom.noret.global.cas.u32 [r1], r2", &["atom.noret needs an operation"]);
        bad("ld.local.arg.u32 r1, [0]", &["conflicting"]);
        bad("mad.hi.u32 r1, r2, r3, r4", &["`.hi`"]);
        bad("mul.wide.u32 r1, r2, r3", &["`.wide`", ".hi"]);
        bad("add.u8 r1, r2, r3", &["`.u8`"]);
        bad("ld.arg.u16 r1, [0]", &["`.u16`"]);
        bad("bra.u32 L\nL: exit", &["does not take a type"]);
        bad("ld.global.local.u32 r1, [r2]", &["conflicting", ".global", ".local"]);
        // Errors name the primary spelling, also for a kernel written with
        // the older one.
        bad("ld.global.shared.u32 r1, [r2]", &["conflicting", ".global", ".local"]);
        bad("cmp.lt.gt.u32 p0, r1, r2", &["conflicting"]);
        bad("atom.global.add.min.u32 r1, [r2], 1", &["conflicting"]);
        bad("add.u32.s32 r1, r2, r3", &["more than 1 type"]);
        bad("cmp.u32 p0, r1, r2", &["cmp needs a comparison"]);
        bad("setp.lo.u32 p0, r1, r2", &["cmp needs a comparison"]);
        bad("cmp.eq.hi.u32 p0, r1, r2", &["`.hi`", ".eq .ne .lt .le .gt .ge"]);
        bad("cvt.rz.f32.s32 r1, r2", &["only supports .rn"]);
        bad("cvt.rni.u32.s32 r1, r2", &["no rounding"]);
        bad("ld.global.volatile.u32 r1, [r2]", &["`.volatile`"]);
        bad("shr.f32 r1, r2, 1", &["does not support .f32"]);
        bad("cmp.ltu.s32 p0, r1, r2", &["need .f32"]);
        bad("cmp.nan.u32 p0, r1, r2", &["need .f32"]);
        bad("ld.global.u32 r1, [r2+0x100000000]", &["does not fit in 32 bits"]);
        bad("st.local.u32 [-0x80000001], r1", &["does not fit in 32 bits"]);
        bad("barrier.wait r1", &["constant barrier id"]);
        bad(".reg 2\nadd r5, r1, r2", &["line 2", ".reg 2", "6 registers"]);
        // Accepted: everything the examples, tests and docs use, plus the
        // modifiers that are ignored on purpose.
        for ok in [
            "mad.s32 r1, r2, r3, r4",
            "mul.u32 r1, r2, 4",
            "mul.hi.s32 r1, r2, r3",
            "fma.rn.f32 r1, r2, r3, r4",
            "add.rn.f32 r1, r2, r3",
            "sqrt.approx.f32 r1, r2",
            "ld.global.nc.f32 r1, [r2]",
            "ld.global.ca.u32 r1, [r2]",
            "ld.global.cg.u8 r1, [r2]",
            "st.local.s16 [r1], r2",
            "sgshuffle.down.b32 r1, r2, 1",
            "sgshuffle.xor.b32 r1, r2, 1",
            "sgvote.any p0, p1",
            "sgvote.ballot.b32 r1, p0",
            "barrier.wait 0",
            "fence.dev",
            "grid.sync",
            // Older spellings stay accepted.
            "shfl.sync.down.b32 r1, r2, 1",
            "vote.sync.any.pred p0, p1",
            "bar.sync 0",
            "membar.gl",
            "mad.lo.s32 r1, r2, r3, r4",
            "cvt.rni.s32.f32 r1, r2",
            "cvt.rn.f32.s32 r1, r2",
            "cvt.u8.u32 r1, r2",
            "atom.local.cas.b32 r1, [r2], r3, r4",
            "cmp.geu.f32 p0, r1, r2",
            "cmp.num.f32 p0, r1, 0.5",
            "ld.global.u32 r1, [r2+0xffffffff]",
        ] {
            assemble(ok).unwrap_or_else(|e| panic!("{ok}: {e}"));
        }
        // Same-size float rounding is a no-op; integer rounding is not.
        assert_eq!(assemble("cvt.rn.f32.f32 r1, r2").unwrap().instrs[0].rnd, Rnd::None);
        assert_eq!(assemble("cvt.rni.f32.f32 r1, r2").unwrap().instrs[0].rnd, Rnd::Nearest);
    }

    #[test]
    fn reconvergence_if_else() {
        let k = assemble(
            "mov r0, %lane\n\
             and r1, r0, 1\n\
             cmp.eq.u32 p0, r1, 0\n\
             @p0 bra EVEN\n\
             add r2, r0, 100\n\
             bra JOIN\n\
             EVEN:\n\
             add r2, r0, 200\n\
             JOIN:\n\
             mov r3, r2\n\
             exit\n",
        )
        .unwrap();
        let br = &k.instrs[3];
        assert!(br.is_cond_branch());
        assert_eq!(br.target, 6);
        assert_eq!(br.reconv, 7, "{}", k.disasm());
        assert!(k.disasm().contains("reconverge at JOIN"));
        assert_eq!(k.regs_used, 4);
    }

    /// The reconvergence point of every branch: the closest strict
    /// post-dominator, computed directly from the definition (the nodes on
    /// every path from the branch to the exit), with no shortcut.
    fn reference_reconvergence(instrs: &[Instr]) -> Vec<u32> {
        let n = instrs.len();
        let succs = |i: usize| -> Vec<usize> {
            let next = i + 1;
            let t = instrs[i].target as usize;
            let to_exit = t < n && instrs[t].op == Opcode::Exit && instrs[t].guard.is_none();
            match instrs[i].op {
                Opcode::Bra if instrs[i].guard.is_some() && to_exit => vec![next],
                Opcode::Bra if instrs[i].guard.is_some() => vec![instrs[i].target as usize, next],
                Opcode::Bra => vec![instrs[i].target as usize],
                // The lanes that take a guarded exit leave the SG.
                Opcode::Exit if instrs[i].guard.is_some() => vec![next],
                Opcode::Exit => vec![n],
                _ => vec![next],
            }
        };
        // d post-dominates i: every path from i reaches the exit through d
        // (i cannot reach the exit with d removed).
        let reaches_exit_avoiding = |i: usize, d: usize| -> bool {
            let mut seen = vec![false; n + 1];
            let mut stack = vec![i];
            while let Some(x) = stack.pop() {
                if x == n {
                    return true;
                }
                if x == d || seen[x] {
                    continue;
                }
                seen[x] = true;
                stack.extend(succs(x).into_iter().map(|y| y.min(n)));
            }
            false
        };
        (0..n)
            .map(|i| {
                if !instrs[i].is_cond_branch() || !reaches_exit_avoiding(i, usize::MAX) {
                    return instrs[i].reconv;
                }
                let pdoms: Vec<usize> = (0..n).filter(|&d| d != i && !reaches_exit_avoiding(i, d)).collect();
                // The closest one is post-dominated by all the others.
                pdoms
                    .iter()
                    .copied()
                    .find(|&d| pdoms.iter().all(|&e| e == d || !reaches_exit_avoiding(d, e)))
                    .map_or(NO_PC, |d| d as u32)
            })
            .collect()
    }

    /// Random branchy kernels (forward and backward branches, early exits):
    /// the reconvergence points match the definition; and a large kernel
    /// assembles quickly (the analysis is not cubic in its length).
    #[test]
    fn reconvergence_matches_definition_on_random_kernels() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = |m: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % m
        };
        for round in 0..200 {
            let len = 4 + rnd(60) as usize;
            let mut src = String::from("mov r0, %lane\ncmp.lt.u32 p0, r0, 5\n");
            for i in 0..len {
                src.push_str(&format!("L{i}:\n"));
                match rnd(10) {
                    0..=2 => src.push_str(&format!("@p0 bra L{}\n", rnd(len as u64))),
                    3 => src.push_str(&format!("@!p0 bra L{}\n", rnd(len as u64))),
                    4 => src.push_str("@p0 exit\n"),
                    5 if rnd(4) == 0 => src.push_str(&format!("bra L{}\n", rnd(len as u64))),
                    _ => src.push_str("add r1, r1, 1\n"),
                }
            }
            let k = assemble(&src).unwrap();
            let want = reference_reconvergence(&k.instrs);
            let got: Vec<u32> = k.instrs.iter().map(|i| i.reconv).collect();
            assert_eq!(got, want, "round {round}:\n{}", k.disasm());
        }
        let mut big = String::from("mov r0, %lane\ncmp.lt.u32 p0, r0, 5\n");
        for i in 0..16000 {
            big.push_str(&format!("L{i}:\n"));
            big.push_str(if i % 4 == 0 { "@p0 bra L0\n" } else { "add r1, r1, 1\n" });
        }
        let t0 = std::time::Instant::now();
        let k = assemble(&big).unwrap();
        assert_eq!(k.instrs.len(), 16003);
        // About 0.03 s; the cubic search took seconds. Not checked in
        // coverage-instrumented builds (LLVM_PROFILE_FILE set), which run
        // much slower.
        if std::env::var_os("LLVM_PROFILE_FILE").is_none() {
            assert!(t0.elapsed().as_secs_f64() < 1.5, "assembling took {:?}", t0.elapsed());
        }
    }

    /// Float immediates: infinities and NaN as the docs allow, and an `f`
    /// suffix.
    #[test]
    fn float_immediates_accept_infinities() {
        for (txt, want) in [
            ("inf", f32::INFINITY.to_bits()),
            ("-inf", f32::NEG_INFINITY.to_bits()),
            ("infinity", f32::INFINITY.to_bits()),
            ("1.5f", 1.5f32.to_bits()),
            ("-2.25", (-2.25f32).to_bits()),
            ("0f3f800000", 1.0f32.to_bits()),
        ] {
            assert_eq!(parse_imm(txt, Ty::F32, 1).unwrap(), want, "{txt}");
        }
        assert!(f32::from_bits(parse_imm("nan", Ty::F32, 1).unwrap()).is_nan());
        assert!(parse_imm("infx", Ty::F32, 1).is_err());
        let k = assemble("mov.f32 r0, -inf\nmin.f32 r1, r0, inf\n").unwrap();
        assert_eq!(k.instrs.len(), 3);
    }

    #[test]
    fn reconvergence_loop_and_exit() {
        let k = assemble(
            "mov r0, 0\nLOOP:\nadd r0, r0, 1\ncmp.lt.u32 p0, r0, %lane\n@p0 bra LOOP\nmov r1, r0\n\
             cmp.eq.u32 p1, r1, 3\n@p1 exit\nmov r2, 1\n",
        )
        .unwrap();
        assert_eq!(k.instrs[3].reconv, 4);
        // the final implicit exit is appended
        assert_eq!(k.instrs.last().unwrap().op, Opcode::Exit);
    }

    #[test]
    fn parses_everything() {
        let src = "
            .kernel all
            .local 1024
            ld.arg r0, [0]
            mov.u32 r1, %lid.x
            mov.f32 r2, 1.5
            mad.s32 r3, r1, 4, r0
            ld.global.f32 r4, [r3+8]
            st.local.u32 [r1-4], r4
            atom.global.add.u32 r5, [r3], 1
            atom.global.cas.b32 r5, [r3], r6, r7
            fma.rn.f32 r6, r2, r4, r2
            sqrt.approx.f32 r7, r6
            cvt.rni.s32.f32 r8, r7
            cmp.ge.f32 p1, r7, 0.25
            sel.u32 r9, 1, 0, !p1
            sgvote.ballot.b32 r10, p1
            sgvote.any p2, !p1
            sgshuffle.down.b32 r11, r10, 16
            barrier.wait 0
            @!p2 exit
            ret
        ";
        let k = assemble(src).unwrap();
        assert_eq!(k.name, "all");
        assert_eq!(k.shared_bytes, 1024);
        assert_eq!(k.params_used, 1);
        let d = k.disasm();
        assert!(d.contains("ld.global.f32 r4, [r3+8]"), "{d}");
        assert!(d.contains("st.local.u32 [r1-4], r4"), "{d}");
        assert!(d.contains("@!p2 exit"), "{d}");
        // round trip: the pretty-printed program assembles to the same code
        let body: String = d
            .lines()
            .skip(2)
            .map(|l| {
                let l = l.trim();
                let l = l.split("//").next().unwrap();
                let mut it = l.splitn(2, char::is_whitespace);
                let first = it.next().unwrap_or("");
                if first.chars().all(|c| c.is_ascii_digit()) && !first.is_empty() {
                    it.next().unwrap_or("").trim().to_string()
                } else {
                    l.to_string()
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        let k2 = assemble(&format!(".kernel all\n.local 1024\n{body}")).unwrap();
        assert_eq!(k.instrs.len(), k2.instrs.len());
        for (a, b) in k.instrs.iter().zip(&k2.instrs) {
            assert_eq!((a.op, a.dst, a.srcs, a.ty, a.guard), (b.op, b.dst, b.srcs, b.ty, b.guard));
        }
    }

    #[test]
    fn xop_forms_and_name_table() {
        let k = assemble(
            "
            .kernel x
            xop.pymma {r16..r23}, {r0..r3}, {r4..r7}, {r8..r15}
            xop.pymma.3 r30, r1
            @p1 xop.u8.255 {r40, r41}, r2, {r4..r5}
            xop.add r31, r1, r2, r3
            ",
        )
        .unwrap();
        assert_eq!(k.xop_names, ["pymma", "u8", "add"]);
        assert_eq!(k.instrs[0].op, Opcode::Xop { name: 0, func: 0 });
        assert_eq!(k.instrs[0].dst, Operand::Vec { base: 16, n: 8 });
        assert_eq!(k.instrs[0].srcs[2], Operand::Vec { base: 8, n: 8 });
        assert_eq!(k.instrs[0].unit(), Unit::Custom);
        assert_eq!(k.instrs[1].op, Opcode::Xop { name: 0, func: 3 });
        assert_eq!(k.instrs[1].dst, Operand::Vec { base: 30, n: 1 });
        assert_eq!(k.instrs[1].srcs[1], Operand::None);
        assert_eq!(k.instrs[2].op, Opcode::Xop { name: 1, func: 255 });
        assert_eq!(k.instrs[2].guard, Some((1, false)));
        assert_eq!(k.xop_name(&k.instrs[3]), Some("add"));
        assert_eq!(k.regs_used, 42);
        // The pretty-printed program assembles to the same code.
        let body: String = k
            .disasm()
            .lines()
            .skip(2)
            .map(|l| l.trim().split_once(char::is_whitespace).map_or("", |(_, r)| r).trim().to_string())
            .collect::<Vec<_>>()
            .join("\n");
        let k2 = assemble(&format!(".kernel x\n{body}")).unwrap();
        assert_eq!(k2.xop_names, k.xop_names);
        for (a, b) in k.instrs.iter().zip(&k2.instrs) {
            assert_eq!((a.op, a.dst, a.srcs, a.guard), (b.op, b.dst, b.srcs, b.guard));
        }
    }

    #[test]
    fn xop_errors() {
        for (src, want) in [
            ("xop r1, r2", "needs a custom unit name"),
            ("xop.Bad-name r1, r2", "bad custom unit name"),
            ("xop.9lives r1, r2", "bad custom unit name"),
            ("xop.abcdefghijklmnopq r1, r2", "bad custom unit name"),
            ("xop.mma.256 r1, r2", "0..=255"),
            ("xop.mma.f r1, r2", "0..=255"),
            ("xop.mma.1.2 r1, r2", "too many modifiers"),
            ("xop.mma r1", "a destination and one to three sources"),
            ("xop.mma r1, r2, r3, r4, r5", "a destination and one to three sources"),
            ("xop.mma {r1, r3}, r2", "consecutive"),
            ("xop.mma 5, r2", "consecutive registers"),
        ] {
            let e = assemble(src).unwrap_err().to_string();
            assert!(e.contains(want) && e.contains("line 1"), "{src}: {e}");
        }
    }

    /// Every older spelling assembles to exactly the same program as its
    /// primary spelling, and the listing shows the primary one.
    #[test]
    fn legacy_spellings_assemble_to_the_same_program() {
        const PAIRS: &[(&str, &str)] = &[
            ("mov r1, %tid.x", "mov r1, %lid.x"),
            ("mov r1, %tid.z", "mov r1, %lid.z"),
            ("mov r1, %ntid.y", "mov r1, %wgsize.y"),
            ("mov r1, %ctaid.z", "mov r1, %wgid.z"),
            ("mov r1, %nctaid.x", "mov r1, %nwg.x"),
            ("mov r1, %laneid", "mov r1, %lane"),
            ("mov r1, %warpid", "mov r1, %sgid"),
            ("mov r1, %warpsize", "mov r1, %sgsize"),
            ("mov r1, %smid", "mov r1, %cuid"),
            ("add r1, %tid.y, %ctaid.x", "add r1, %lid.y, %wgid.x"),
            ("setp.lt.s32 p0, r1, r2", "cmp.lt.s32 p0, r1, r2"),
            ("setp.geu.f32 p3, r1, 0.5", "cmp.geu.f32 p3, r1, 0.5"),
            ("selp.f32 r1, r2, 1.5, !p0", "sel.f32 r1, r2, 1.5, !p0"),
            ("mad.lo.u32 r1, r2, r3, r4", "mad.u32 r1, r2, r3, r4"),
            ("mul.lo.s32 r1, r2, r3", "mul.s32 r1, r2, r3"),
            ("ld.param r1, [2]", "ld.arg r1, [2]"),
            ("ld.shared.v4.f32 {r4..r7}, [r1+16]", "ld.local.v4.f32 {r4..r7}, [r1+16]"),
            ("st.shared.u8 [r1], r2", "st.local.u8 [r1], r2"),
            ("atom.shared.cas.b32 r1, [r2], r3, r4", "atom.local.cas.b32 r1, [r2], r3, r4"),
            ("atom.global.add.acq_rel.cta.u32 r1, [r2], 1", "atom.global.add.acq_rel.wg.u32 r1, [r2], 1"),
            ("red.global.add.f32 [r1], r2", "atom.noret.global.add.f32 [r1], r2"),
            ("red.shared.max.release.cta.s32 [r1], r2", "atom.noret.local.max.release.wg.s32 [r1], r2"),
            ("bar.sync", "barrier.wait"),
            ("bar 3", "barrier.wait 3"),
            ("barrier 3", "barrier.wait 3"),
            ("bar.sync 1, 64", "barrier.wait 1, 64"),
            ("bar.sync.gl 2", "barrier.wait.dev 2"),
            ("bar.arrive.cta 1, 32", "barrier.arrive.wg 1, 32"),
            ("membar.gl", "fence.dev"),
            ("membar.acquire.cta", "fence.acquire.wg"),
            ("vote.sync.any.pred p1, !p2", "sgvote.any p1, !p2"),
            ("vote.all.pred p1, p2", "sgvote.all p1, p2"),
            ("vote.ballot.b32 r1, p2", "sgvote.ballot.b32 r1, p2"),
            ("shfl.sync.bfly.b32 r1, r2, 4", "sgshuffle.xor.b32 r1, r2, 4"),
            ("shfl.up.b32 r1, r2, 1, 8", "sgshuffle.up.b32 r1, r2, 1, 8"),
            ("ex2.approx.f32 r1, r2", "exp2.approx.f32 r1, r2"),
            ("lg2.f32 r1, r2", "log2.f32 r1, r2"),
            ("popc.b32 r1, r2", "popcount.b32 r1, r2"),
            ("brev.b32 r1, r2", "bitrev.b32 r1, r2"),
            ("ld.global.acquire.gl.u32 r1, [r2]", "ld.global.acquire.dev.u32 r1, [r2]"),
            ("bra.uni L\nL: exit", "bra L\nL: exit"),
            (".shared 256\nld.shared.u32 r1, [0]", ".local 256\nld.local.u32 r1, [0]"),
        ];
        for (legacy, primary) in PAIRS {
            let a = assemble(&format!(".kernel k\n{legacy}\n")).unwrap_or_else(|e| panic!("{legacy}: {e}"));
            let b = assemble(&format!(".kernel k\n{primary}\n")).unwrap_or_else(|e| panic!("{primary}: {e}"));
            assert_eq!(a, b, "`{legacy}` and `{primary}` differ");
            let mn = primary.lines().last().unwrap().split_whitespace().next().unwrap();
            assert!(a.disasm().contains(mn), "the listing of `{legacy}` shows `{mn}`:\n{}", a.disasm());
        }
        // The pairs cover every alias of the tables.
        for (l, p) in MNEMONIC_ALIASES {
            assert!(PAIRS.iter().any(|(a, b)| a.starts_with(l) && b.starts_with(p)), "no pair for `{l}`");
        }
        for (l, p) in Sreg::LEGACY_NAMES {
            let (l, p) = (format!("%{l}"), format!("%{p}"));
            assert!(PAIRS.iter().any(|(a, b)| a.contains(&l) && b.contains(&p)), "no pair for `{l}`");
        }
        for (l, p) in MODIFIER_ALIASES {
            let (l, p) = (format!(".{l}"), format!(".{p}"));
            assert!(PAIRS.iter().any(|(a, b)| a.contains(&l) && b.contains(&p)), "no pair for `{l}`");
        }
        // Every primary special-register name is accepted.
        for n in Sreg::NAMES {
            let s = if matches!(n, "lid" | "wgsize" | "wgid" | "nwg" | "gid") {
                format!("%{n}.y")
            } else {
                format!("%{n}")
            };
            assert_eq!(Sreg::parse(&s).unwrap().to_string(), s);
        }
    }
}
