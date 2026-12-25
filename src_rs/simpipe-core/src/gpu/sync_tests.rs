//! Work-group and grid synchronization: barrier validation and deadlock
//! diagnostics, the divergent-barrier semantics of each execution model,
//! memory scopes of fences and atomics, the WG collectives and the grid
//! barrier of cooperative launches (see `sm::sync`).

use super::isa::{MemScope, Ty};
use super::*;

const MODELS: [ExecModel; 3] = [ExecModel::Simt, ExecModel::Its, ExecModel::Mimd];

fn cfg(model: ExecModel, ws: u32) -> GpuConfig {
    let mut c = config::preset("edu-small").unwrap();
    c.exec_model = model;
    c.warp_size = ws;
    c
}

fn asm(src: &str) -> Kernel {
    Gpu::assemble(src).unwrap_or_else(|e| panic!("{e}\n{src}"))
}

fn launch_err(c: GpuConfig, src: &str, block: u32) -> String {
    let mut g = Gpu::new(c).unwrap();
    let k = asm(src);
    g.launch(&k, [1, 1, 1], [block, 1, 1], &[]).unwrap_err().to_string()
}

fn xorshift(n: usize, seed: u32) -> Vec<u32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Barrier validation and diagnostics
// ---------------------------------------------------------------------------

#[test]
fn mismatched_barrier_thread_counts_are_an_error() {
    let src =
        "mov r1, %tid.x\nsetp.lt.u32 p0, r1, 32\n@p0 bra A\nbar.sync 1, 64\nbra J\nA:\nbar.sync 1, 128\nJ:\nexit\n";
    let e = launch_err(cfg(ExecModel::Simt, 32), src, 128);
    assert!(e.contains("barrier 1 is waiting for 128 threads") && e.contains("gives 64 threads"), "{e}");
    assert!(e.contains("WG (0,0,0) SG 1") && e.contains("line 4"), "{e}");
    // A thread count and none on one barrier are mismatched too.
    let src = "mov r1, %tid.x\nsetp.lt.u32 p0, r1, 32\n@p0 bra A\nbar.sync 2\nbra J\nA:\nbar.sync 2, 64\nJ:\nexit\n";
    let e = launch_err(cfg(ExecModel::Simt, 32), src, 64);
    assert!(e.contains("every live SG of the WG (no thread count)"), "{e}");
}

#[test]
fn guarded_barriers_are_rejected() {
    for src in ["@p0 bar.sync 0", "@!p1 bar.arrive 1, 64", "@p2 grid.sync"] {
        let e = Gpu::assemble(src).unwrap_err().to_string();
        assert!(e.contains("cannot be guarded") && e.contains("branch around"), "{src}: {e}");
    }
}

/// SG 0 runs `bar.arrive 1, 64` on both sides of a divergent branch before
/// SG 1 (which first spins) arrives with `bar.sync 1, 64`.
const DOUBLE_ARRIVE: &str = "
    mov r1, %tid.x
    setp.ge.u32 p0, r1, 32
    @p0 bra CONSUMER
    and r2, r1, 1
    setp.eq.u32 p1, r2, 0
    @p1 bra EVEN
    bar.arrive 1, 64
    bra DONE
EVEN:
    bar.arrive 1, 64
DONE:
    exit
CONSUMER:
    mov r3, 0
SPIN:
    add r3, r3, 1
    setp.lt.u32 p2, r3, 100
    @p2 bra SPIN
    bar.sync 1, 64
    exit
";

#[test]
fn a_second_arrival_in_one_barrier_phase_is_an_error_under_simt() {
    let e = launch_err(cfg(ExecModel::Simt, 32), DOUBLE_ARRIVE, 64);
    assert!(e.contains("arrives a second time at barrier 1") && e.contains("SG 0"), "{e}");
}

#[test]
fn its_counts_a_diverged_sg_once_at_bar_arrive() {
    // Under ITS the SG arrives once all of its lanes have executed a
    // bar.arrive (on either side), as MIMD counts each thread once: the
    // consumer passes its one barrier.
    for model in [ExecModel::Its, ExecModel::Mimd] {
        let mut g = Gpu::new(cfg(model, 32)).unwrap();
        let s = g.launch(&asm(DOUBLE_ARRIVE), [1, 1, 1], [64, 1, 1], &[]).unwrap();
        assert_eq!(s.barriers, 1, "{model:?}");
    }
    // A consumer that waits for a second phase deadlocks: nobody arrives.
    let two = DOUBLE_ARRIVE.replace("bar.sync 1, 64\n    exit", "bar.sync 1, 64\n    bar.sync 1, 64\n    exit");
    for model in [ExecModel::Its, ExecModel::Mimd] {
        let e = launch_err(cfg(model, 32), &two, 64);
        assert!(e.contains("deadlocked") && e.contains("barrier 1 (line 21)"), "{model:?}: {e}");
    }
}

#[test]
fn its_lanes_at_different_barriers_are_an_error() {
    let src = "mov r1, %tid.x\nand r2, r1, 1\nsetp.eq.u32 p1, r2, 0\n@p1 bra EVEN\nbar.sync 1\nbra DONE\nEVEN:\nbar.sync 2\nDONE:\nexit\n";
    let e = launch_err(cfg(ExecModel::Its, 32), src, 32);
    assert!(
        e.contains("wait at barrier 1 (line 5) while others reach barrier 2 (line 8)") && e.contains("SG 0"),
        "{e}"
    );
}

#[test]
fn deadlocks_name_the_wg_the_barriers_and_the_sgs() {
    // SG 0 waits at barrier 1, SGs 1-3 at barrier 0: neither completes.
    let src = "mov r1, %tid.x\nsetp.lt.u32 p0, r1, 32\n@p0 bra A\nbar.sync 0\nexit\nA:\nbar.sync 1\nexit\n";
    let e = launch_err(cfg(ExecModel::Simt, 32), src, 128);
    assert!(e.contains("kernel `kernel` deadlocked at cycle"), "{e}");
    assert!(e.contains("WG (0,0,0) on CU 0"), "{e}");
    assert!(e.contains("barrier 1 (line 7) waits for 4 SGs, 1 arrived (waiting: SGs 0)"), "{e}");
    assert!(e.contains("barrier 0 (line 4) waits for 4 SGs, 3 arrived (waiting: SGs 1-3)"), "{e}");
    // MIMD names threads.
    let e = launch_err(cfg(ExecModel::Mimd, 32), src, 64);
    assert!(e.contains("waits for 64 threads, 32 arrived (waiting: threads 32-63)"), "{e}");
    // A barrier with a thread count no SG can reach, and an SG that passed
    // with bar.arrive.
    let src = "mov r1, %tid.x\nsetp.ge.u32 p1, r1, 64\n@p1 exit\nsetp.lt.u32 p0, r1, 32\n@p0 bra A\nbar.sync 3, 128\n\
               exit\nA:\nbar.arrive 3, 128\nexit\n";
    let e = launch_err(cfg(ExecModel::Simt, 32), src, 128);
    assert!(e.contains("barrier 3 (line 6) waits for 4 SGs, 2 arrived (waiting: SGs 1)"), "{e}");
    assert!(e.contains("passed with bar.arrive: SGs 0"), "{e}");
}

#[test]
fn max_cycles_errors_list_the_waiting_sgs() {
    // SG 1 spins forever while SG 0 waits at the barrier: not a deadlock.
    let src = "mov r1, %tid.x\nsetp.lt.u32 p0, r1, 32\n@p0 bra A\nS:\nbra S\nA:\nbar.sync 0\nexit\n";
    let mut c = cfg(ExecModel::Simt, 32);
    c.max_cycles = 2000;
    let e = launch_err(c, src, 64);
    assert!(e.contains("exceeded max_cycles = 2000; SGs waiting:"), "{e}");
    assert!(
        e.contains("barrier 0 (line 7) waits for 2 SGs, 1 arrived") && e.contains("not at a barrier: SGs 1"),
        "{e}"
    );
}

/// if/else with a `bar.sync` on each side, for 64 threads (lanes alternate
/// between the sides).
const SPLIT_BARRIER: &str = "
    ld.param r0, [0]
    mov r1, %tid.x
    and r2, r1, 1
    shl r3, r1, 2
    st.shared.u32 [r3], r1
    setp.eq.u32 p0, r2, 0
    @p0 bra EVEN
    bar.sync 0
    bra JOIN
EVEN:
    bar.sync 0
JOIN:
    xor r4, r1, 63
    shl r4, r4, 2
    ld.shared.u32 r5, [r4]
    add r6, r0, r3
    st.global.u32 [r6], r5
";

#[test]
fn divergent_barrier_semantics_of_each_execution_model() {
    // SIMT: the SG arrives when its first path reaches a bar.sync, and again
    // on the second path: two barrier phases. ITS: the SG arrives once all
    // of its live lanes wait at barrier 0, at either instruction: one phase.
    // MIMD: every thread arrives once: one phase. Under ITS and MIMD every
    // thread then reads what the others wrote before the barrier.
    let src = format!(".shared 256\n{SPLIT_BARRIER}");
    for (model, phases) in [(ExecModel::Simt, 2), (ExecModel::Its, 1), (ExecModel::Mimd, 1)] {
        let mut g = Gpu::new(cfg(model, 32)).unwrap();
        let out = g.alloc(256);
        let s = g.launch(&asm(&src), [1, 1, 1], [64, 1, 1], &[out as u32]).unwrap();
        assert_eq!(s.barriers, phases, "{model:?}");
        if model != ExecModel::Simt {
            let got = g.read_u32s(out, 64);
            assert!((0..64).all(|i| got[i] == (i as u32 ^ 63)), "{model:?} {got:?}");
        }
    }
}

// ---------------------------------------------------------------------------
// Memory scopes and orderings
// ---------------------------------------------------------------------------

#[test]
fn scopes_and_orderings_assemble() {
    let k = asm("membar\nmembar.cta\nmembar.gl\nmembar.sys\nmembar.acquire.wg\nmembar.release.dev\nmembar.sg\n\
         atom.global.add.acq_rel.dev.u32 r1, [r2], 1\nred.global.add.release.sys.u32 [r2], 1\n\
         ld.global.acquire.wg.u32 r1, [r2]\nst.global.release.sg.u32 [r2], r1\nbar.sync.gl 0\nbar.arrive.wg 1, 32\n\
         atom.shared.cas.sc.u32 r1, [r2], 1, 2");
    let f = |i: usize| (k.instrs[i].scope(), k.instrs[i].acquires(), k.instrs[i].releases());
    assert_eq!(f(0), (MemScope::Dev, true, true));
    assert_eq!(f(1), (MemScope::Wg, true, true));
    assert_eq!(f(2), (MemScope::Dev, true, true));
    assert_eq!(f(3), (MemScope::Sys, true, true));
    assert_eq!(f(4), (MemScope::Wg, true, false));
    assert_eq!(f(5), (MemScope::Dev, false, true));
    assert_eq!(f(6), (MemScope::Sg, true, true));
    assert_eq!(f(7), (MemScope::Dev, true, true));
    assert_eq!(f(8), (MemScope::Sys, false, true));
    assert_eq!(f(9), (MemScope::Wg, true, false));
    assert_eq!(f(10), (MemScope::Sg, false, true));
    assert!(k.instrs[11].flags & isa::MEM_FENCE != 0 && k.instrs[11].scope() == MemScope::Dev);
    assert!(k.instrs[12].flags & isa::MEM_FENCE != 0 && k.instrs[12].scope() == MemScope::Wg);
    assert!(k.instrs[13].flags & isa::MEM_SC != 0);
    // Plain forms keep their v0.1.4 meaning: a relaxed atomic, a barrier
    // without a fence.
    let k = asm("atom.global.add.u32 r1, [r2], 1\nbar.sync 0");
    assert!(!k.instrs[0].acquires() && !k.instrs[0].releases());
    assert_eq!(k.instrs[1].flags & isa::MEM_FENCE, 0);
    for (src, want) in [
        ("ld.global.wg.u32 r1, [r2]", "a scope applies to an ordering"),
        ("st.global.dev.u32 [r2], r1", "a scope applies to an ordering"),
        ("bar.sync.sg 0", "unsupported modifier `.sg`"),
        ("membar.relaxed", "unsupported modifier `.relaxed`"),
        ("red.global.add.acquire.u32 [r2], 1", "unsupported modifier `.acquire`"),
        ("membar.wg.dev", "conflicting modifiers"),
        ("ld.shared.acquire.u32 r1, [r2]", ".acquire is for ld.global"),
        ("grid", "grid.sync"),
    ] {
        let e = Gpu::assemble(src).unwrap_err().to_string();
        assert!(e.contains(want), "{src}: {e}");
    }
}

/// `message_passing.simt` with the consumer's acquire step replaced by
/// `acquire` and its flag poll by `poll`.
fn message_passing(poll: &str, acquire: &str) -> String {
    format!(
        ".kernel mp
    ld.param r0, [0]
    ld.param r1, [1]
    ld.param r2, [2]
    mov r4, %tid.x
    setp.ne.u32 p0, r4, 0
    @p0 exit
    mov r5, %ctaid.x
    setp.ne.u32 p0, r5, 0
    @p0 bra CONSUMER
    mov r6, 0
WAIT:
    add r6, r6, 1
    setp.lt.u32 p1, r6, 200
    @p1 bra WAIT
    st.global.u32 [r0], 42
    membar.gl
    st.global.u32 [r1], 1
    exit
CONSUMER:
    ld.global.u32 r7, [r0]
    st.global.u32 [r2+4], r7
SPIN:
    {poll}
    setp.eq.u32 p2, r8, 0
    @p2 bra SPIN
    {acquire}
    ld.global.u32 r9, [r0]
    st.global.u32 [r2], r9
    exit
"
    )
}

fn run_message_passing(mm: MemoryModel, poll: &str, acquire: &str) -> SimResult<u32> {
    let mut c = cfg(ExecModel::Simt, 32);
    c.memory_model = mm;
    c.max_cycles = 50_000;
    let mut g = Gpu::new(c).unwrap();
    let (m, f, o) = (g.alloc(4), g.alloc(4), g.alloc(8));
    let k = asm(&message_passing(poll, acquire));
    g.launch(&k, [2, 1, 1], [32, 1, 1], &[m as u32, f as u32, o as u32])?;
    Ok(g.read_u32s(o, 1)[0])
}

#[test]
fn fence_scopes_decide_what_the_consumer_sees_under_the_relaxed_model() {
    const POLL: &str = "ld.global.cg.u32 r8, [r1]";
    // An acquire beyond the CU invalidates the consumer's L1 (the message
    // is read again at the L2); a WG- or SG-scope fence, a release-only
    // fence, a relaxed atomic or a barrier without a device fence does not,
    // and the stale copy is read.
    let cases: [(&str, u32); 17] = [
        ("membar", 42),
        ("membar.gl", 42),
        ("membar.dev", 42),
        ("membar.sys", 42),
        ("membar.acquire.dev", 42),
        ("membar.acq_rel.dev", 42),
        ("membar.sc.sys", 42),
        ("atom.global.add.acquire.dev.u32 r20, [r1], 0", 42),
        ("bar.sync.dev 0", 42),
        ("membar.cta", 0),
        ("membar.wg", 0),
        ("membar.sg", 0),
        ("membar.release.dev", 0),
        ("atom.global.add.u32 r20, [r1], 0", 0),
        ("atom.global.add.acquire.wg.u32 r20, [r1], 0", 0),
        ("bar.sync 0", 0),
        ("bar.sync.wg 0", 0),
    ];
    for (acq, want) in cases {
        assert_eq!(run_message_passing(MemoryModel::Relaxed, POLL, acq).unwrap(), want, "relaxed: {acq}");
        // Under the coherent model fences are functional no-ops.
        assert_eq!(run_message_passing(MemoryModel::Coherent, POLL, acq).unwrap(), 42, "coherent: {acq}");
    }
    // An acquire load at the device scope reads the flag at the L2 and
    // invalidates the L1: no separate fence is needed.
    assert_eq!(run_message_passing(MemoryModel::Relaxed, "ld.global.acquire.dev.u32 r8, [r1]", "nop").unwrap(), 42);
    // At WG scope the poll reads through the consumer's L1, whose copy of
    // the flag never changes: the consumer spins until max_cycles.
    let e = run_message_passing(MemoryModel::Relaxed, "ld.global.acquire.wg.u32 r8, [r1]", "nop").unwrap_err();
    assert!(e.to_string().contains("exceeded max_cycles"), "{e}");
    assert_eq!(run_message_passing(MemoryModel::Coherent, "ld.global.acquire.wg.u32 r8, [r1]", "nop").unwrap(), 42);
}

/// Cycles from the issue of the instruction before `fence` to the one
/// after it, when a global load that misses all caches is outstanding.
fn fence_wait(fence: &str, mm: MemoryModel) -> u32 {
    let src = format!(
        ".shared 4\nld.param r0, [0]\nld.global.u32 r1, [r0]\nmov r5, %clock\n{fence}\nmov r6, %clock\n\
         sub r7, r6, r5\nst.global.u32 [r0+4], r7\n"
    );
    let mut c = cfg(ExecModel::Simt, 32);
    c.memory_model = mm;
    let mut g = Gpu::new(c).unwrap();
    let d = g.alloc(8);
    g.launch(&asm(&src), [1, 1, 1], [1, 1, 1], &[d as u32]).unwrap();
    g.read_u32s(d + 4, 1)[0]
}

#[test]
fn fences_wait_for_outstanding_accesses_except_at_sg_scope() {
    for mm in [MemoryModel::Coherent, MemoryModel::Relaxed] {
        // An SG-scope fence and a plain barrier cost an issue slot; a fence
        // at WG scope or wider, and a barrier with a fence, wait for the
        // load (a DRAM access: hundreds of cycles). A fenced `bar.arrive`
        // never waits: the barrier it completes waits for the drain (the
        // fence drain of `barrier`), which only waiting SGs observe.
        for f in ["membar.sg", "bar.sync 0", "nop", "bar.arrive.wg 1"] {
            assert_eq!(fence_wait(f, mm), 2, "{mm:?} {f}");
        }
        for f in ["membar.wg", "membar", "membar.release.dev", "bar.sync.wg 0", "bar.sync.dev 0"] {
            assert!(fence_wait(f, mm) > 200, "{mm:?} {f}: {}", fence_wait(f, mm));
        }
        // The same wait for each of them: the load's completion.
        assert_eq!(fence_wait("membar.wg", mm), fence_wait("bar.sync.dev 0", mm), "{mm:?}");
    }
    // Releases on stores and atomics: beyond the CU under the relaxed model
    // only (within the CU every store is visible at once; under the
    // coherent model at issue).
    let rel = |f: &str, mm| fence_wait(&format!("{f}\nmov r9, 0"), mm);
    for (f, waits) in [
        ("st.global.release.dev.u32 [r0+4], 1", true),
        ("st.global.release.wg.u32 [r0+4], 1", false),
        ("atom.global.add.release.sys.u32 r10, [r0+4], 1", true),
        ("atom.global.add.acquire.dev.u32 r10, [r0+4], 1", false),
        ("red.global.add.release.wg.u32 [r0+4], 1", false),
    ] {
        assert_eq!(rel(f, MemoryModel::Relaxed) > 200, waits, "relaxed {f}");
        assert!(rel(f, MemoryModel::Coherent) < 10, "coherent {f}");
    }
}

// ---------------------------------------------------------------------------
// WG collectives
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Coll {
    Reduce(isa::AtomOp),
    Scan(isa::AtomOp, bool),
    Bcast,
}

impl Coll {
    fn mnemonic(self, ty: Ty) -> String {
        let op = |a: isa::AtomOp| match a {
            isa::AtomOp::Add => "add",
            isa::AtomOp::Min => "min",
            _ => "max",
        };
        match self {
            Coll::Reduce(a) => format!("wgreduce.{}.{}", op(a), ty.name()),
            Coll::Scan(a, e) => format!("wgscan.{}.{}.{}", op(a), if e { "excl" } else { "incl" }, ty.name()),
            Coll::Bcast => "wgbcast.b32".into(),
        }
    }
}

fn combine(a: isa::AtomOp, ty: Ty, x: u32, y: u32) -> u32 {
    use isa::AtomOp::*;
    match (a, ty) {
        (Add, Ty::F32) => (f32::from_bits(x) + f32::from_bits(y)).to_bits(),
        (Add, _) => x.wrapping_add(y),
        (Min, Ty::F32) => f32::from_bits(x).min(f32::from_bits(y)).to_bits(),
        (Max, Ty::F32) => f32::from_bits(x).max(f32::from_bits(y)).to_bits(),
        (Min, Ty::S32) => (x as i32).min(y as i32) as u32,
        (Max, Ty::S32) => (x as i32).max(y as i32) as u32,
        (Min, _) => x.min(y),
        _ => x.max(y),
    }
}

fn identity(a: isa::AtomOp, ty: Ty) -> u32 {
    use isa::AtomOp::*;
    match (a, ty) {
        (Add, _) => 0,
        (Min, Ty::F32) => f32::INFINITY.to_bits(),
        (Max, Ty::F32) => f32::NEG_INFINITY.to_bits(),
        (Min, Ty::S32) => i32::MAX as u32,
        (Max, Ty::S32) => i32::MIN as u32,
        (Min, _) => u32::MAX,
        _ => 0,
    }
}

/// Reference results of collective `op` over the work-items of one WG
/// whose `part[i]` is true (`None` for the others), in the documented two
/// levels: SGs of `lws` work-items in lane order, then SG partials in SG
/// order.
fn reference(op: Coll, ty: Ty, vals: &[u32], part: &[bool], lws: usize, src: usize) -> Vec<Option<u32>> {
    let n = vals.len();
    let mut out = vec![None; n];
    let (a, scan, excl) = match op {
        Coll::Bcast => {
            for i in (0..n).filter(|&i| part[i]) {
                out[i] = Some(vals[src]);
            }
            return out;
        }
        Coll::Reduce(a) => (a, false, false),
        Coll::Scan(a, e) => (a, true, e),
    };
    let c = |x: Option<u32>, y: u32| x.map_or(y, |x| combine(a, ty, x, y));
    let mut total: Option<u32> = None;
    for g in (0..n).step_by(lws) {
        let mut acc: Option<u32> = None;
        for i in (g..(g + lws).min(n)).filter(|&i| part[i]) {
            let before = match (total, acc) {
                (None, None) => None,
                (t, Some(p)) => Some(c(t, p)),
                (t, None) => t,
            };
            acc = Some(c(acc, vals[i]));
            if scan {
                out[i] = Some(if excl { before.unwrap_or_else(|| identity(a, ty)) } else { c(total, acc.unwrap()) });
            }
        }
        if let Some(x) = acc {
            total = Some(c(total, x));
        }
    }
    if !scan {
        for i in (0..n).filter(|&i| part[i]) {
            out[i] = Some(total.unwrap_or(0));
        }
    }
    out
}

/// A kernel applying `op` to `in[global id]` and writing `out[global id]`
/// (0xdeadbeef where the work-item takes no part). Work-items whose linear
/// id is at least `active` exit first; with `guarded` only even work-items
/// execute the collective. The broadcast source is parameter 2.
fn coll_kernel(op: Coll, ty: Ty, active: u32, guarded: bool) -> Kernel {
    let mn = op.mnemonic(ty);
    let instr = match op {
        Coll::Bcast => format!("{mn} r7, r6, r12"),
        _ => format!("{mn} r7, r6"),
    };
    let guard = if guarded { "@p1 " } else { "" };
    asm(&format!(
        ".kernel coll
    ld.param r0, [0]
    ld.param r1, [1]
    ld.param r12, [2]
    mad.lo.u32 r3, %ntid.y, %tid.z, %tid.y
    mad.lo.u32 r3, %ntid.x, r3, %tid.x
    mul.lo.u32 r9, %ntid.x, %ntid.y
    mul.lo.u32 r9, r9, %ntid.z
    mad.lo.u32 r9, r9, %ctaid.x, r3
    shl r4, r9, 2
    add r5, r0, r4
    add r8, r1, r4
    mov r7, 0xdeadbeef
    st.global.u32 [r8], r7
    setp.ge.u32 p0, r3, {active}
    @p0 exit
    ld.global.u32 r6, [r5]
    and r10, r3, 1
    setp.eq.u32 p1, r10, 0
    {guard}{instr}
    st.global.u32 [r8], r7
"
    ))
}

#[allow(clippy::too_many_arguments)]
fn check_collective(
    model: ExecModel,
    ws: u32,
    block: [u32; 3],
    op: Coll,
    ty: Ty,
    active: u32,
    guarded: bool,
    seed: u32,
) {
    let tpb = (block[0] * block[1] * block[2]) as usize;
    let wgs = 3usize;
    let n = tpb * wgs;
    let vals: Vec<u32> = xorshift(n, seed)
        .into_iter()
        .map(|x| match ty {
            Ty::F32 => ((x % 201) as f32 - 100.0).to_bits(),
            Ty::S32 => ((x % 2001) as i32 - 1000) as u32,
            _ => x % 1_000_000,
        })
        .collect();
    let src = (seed as usize * 7) % (active as usize).min(tpb);
    let src = if guarded { src & !1 } else { src };
    let k = coll_kernel(op, ty, active, guarded);
    let mut g = Gpu::new(cfg(model, ws)).unwrap();
    let (pi, po) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64));
    g.write_u32s(pi, &vals);
    let st = g
        .launch(&k, [wgs as u32, 1, 1], block, &[pi as u32, po as u32, src as u32])
        .unwrap_or_else(|e| panic!("{model:?} ws {ws} {block:?} {op:?} {ty:?}: {e}"));
    let got = g.read_u32s(po, n);
    let part: Vec<bool> = (0..tpb).map(|i| i < active as usize && (!guarded || i % 2 == 0)).collect();
    for w in 0..wgs {
        let r = reference(op, ty, &vals[w * tpb..(w + 1) * tpb], &part, ws as usize, src);
        for i in 0..tpb {
            let want = match (i < active as usize, r[i]) {
                (_, Some(v)) => v,
                (true, None) => 0xdead_beef,
                (false, None) => 0xdead_beef,
            };
            assert_eq!(
                got[w * tpb + i],
                want,
                "{model:?} ws {ws} WG {block:?} {op:?} {ty:?} active {active} guarded {guarded}: WG {w} item {i}"
            );
        }
    }
    let wg_with_items = if active > 0 { wgs as u64 } else { 0 };
    assert_eq!(st.wg_collectives, wg_with_items, "{model:?} {block:?} {op:?}");
}

#[test]
fn wg_collectives_match_the_reference_for_every_size_type_and_model() {
    use isa::AtomOp::*;
    let mut ops = vec![Coll::Bcast];
    for a in [Add, Min, Max] {
        ops.extend([Coll::Reduce(a), Coll::Scan(a, false), Coll::Scan(a, true)]);
    }
    let blocks: [[u32; 3]; 8] =
        [[1, 1, 1], [7, 1, 1], [32, 1, 1], [33, 1, 1], [100, 1, 1], [256, 1, 1], [5, 3, 2], [8, 8, 1]];
    let mut seed = 1;
    for model in MODELS {
        for ws in [32, 8] {
            for block in blocks {
                for &op in &ops {
                    for ty in [Ty::U32, Ty::S32, Ty::F32] {
                        if op == Coll::Bcast && ty != Ty::U32 {
                            continue;
                        }
                        seed += 1;
                        let tpb = block[0] * block[1] * block[2];
                        check_collective(model, ws, block, op, ty, tpb, false, seed);
                    }
                }
            }
        }
    }
}

#[test]
fn wg_collectives_with_exited_and_guarded_off_work_items() {
    use isa::AtomOp::*;
    let mut seed = 100;
    for model in MODELS {
        for (block, active) in [([64u32, 1, 1], 40u32), ([100, 1, 1], 31), ([96, 1, 1], 1), ([48, 1, 1], 48)] {
            for op in [Coll::Reduce(Add), Coll::Scan(Max, false), Coll::Scan(Add, true), Coll::Bcast] {
                for guarded in [false, true] {
                    seed += 1;
                    check_collective(model, 32, block, op, Ty::S32, active, guarded, seed);
                }
            }
        }
    }
}

#[test]
fn wg_float_sums_follow_the_two_level_order() {
    // Values whose sum depends on the order: a large value in SG 0 and
    // small ones elsewhere. The result is the SG partials (lane order)
    // summed in SG order, under every model.
    let tpb = 96usize;
    let vals: Vec<u32> = (0..tpb)
        .map(|i| match i {
            0 => 1.0e8f32,
            40 => -1.0e8,
            _ => 1.5 + i as f32 * 0.25,
        })
        .map(f32::to_bits)
        .collect();
    let part = vec![true; tpb];
    let r = reference(Coll::Reduce(isa::AtomOp::Add), Ty::F32, &vals, &part, 32, 0);
    let seq = vals.iter().fold(0f32, |a, &v| a + f32::from_bits(v));
    assert_ne!(r[0].unwrap(), seq.to_bits(), "the test values must be order-sensitive");
    let k = coll_kernel(Coll::Reduce(isa::AtomOp::Add), Ty::F32, tpb as u32, false);
    for model in MODELS {
        let mut g = Gpu::new(cfg(model, 32)).unwrap();
        let (pi, po) = (g.alloc(4 * 3 * tpb as u64), g.alloc(4 * 3 * tpb as u64));
        g.write_u32s(pi, &vals);
        g.launch(&k, [1, 1, 1], [tpb as u32, 1, 1], &[pi as u32, po as u32, 0]).unwrap();
        assert!(g.read_u32s(po, tpb).iter().all(|&v| v == r[0].unwrap()), "{model:?}");
    }
}

#[test]
fn wg_collective_errors() {
    // SGs reaching different collectives.
    let src = "mov r1, %tid.x\nsetp.lt.u32 p0, r1, 32\n@p0 bra A\nwgreduce.add.u32 r2, r1\nbra J\nA:\nwgreduce.add.u32 r3, r1\nJ:\nexit\n";
    let e = launch_err(cfg(ExecModel::Simt, 32), src, 64);
    assert!(e.contains("every SG of the WG must reach the same collective"), "{e}");
    // A broadcast source outside the WG, and one that did not take part.
    let e = launch_err(cfg(ExecModel::Simt, 32), "mov r1, %tid.x\nwgbcast.b32 r2, r1, 64\n", 64);
    assert!(e.contains("wgbcast source work-item 64 is outside the WG (64 work-items)"), "{e}");
    let src = "mov r1, %tid.x\nsetp.ge.u32 p0, r1, 10\n@p0 exit\nwgbcast.b32 r2, r1, 20\n";
    let e = launch_err(cfg(ExecModel::Simt, 32), src, 64);
    assert!(e.contains("wgbcast reads work-item 20, which did not execute it"), "{e}");
    // A collective that waits for an SG stuck at a barrier: a deadlock.
    let src =
        "mov r1, %tid.x\nsetp.lt.u32 p0, r1, 32\n@p0 bra A\nbar.sync 0\nexit\nA:\nwgreduce.add.u32 r2, r1\nexit\n";
    let e = launch_err(cfg(ExecModel::Simt, 32), src, 64);
    assert!(e.contains("the WG collective at line 7 waits for 2 SGs, 1 arrived (waiting: SGs 0)"), "{e}");
    // ITS: lanes of one SG at a collective and at a barrier.
    let src = "mov r1, %tid.x\nand r2, r1, 1\nsetp.eq.u32 p1, r2, 0\n@p1 bra EVEN\nwgreduce.add.u32 r3, r1\nbra DONE\nEVEN:\nbar.sync 0\nDONE:\nexit\n";
    let e = launch_err(cfg(ExecModel::Its, 32), src, 32);
    assert!(e.contains("must reach the same barrier, collective or grid.sync"), "{e}");
}

#[test]
fn wg_collective_latency_is_closed_form() {
    // One SG: the collective is released as it issues (the cycle after the
    // clock read) and its result is ready 2 * shared_latency + shfl_latency
    // * (log2 32 + 1) cycles later, when the dependent add reads the clock.
    let src = "mov r0, 1\nnop\nnop\nnop\nmov r5, %clock\nwgreduce.add.u32 r1, r0\nadd r6, r1, %clock\n\
               sub r6, r6, r1\nsub r7, r6, r5\nld.param r8, [0]\nst.global.u32 [r8], r7\nst.global.u32 [r8+4], r1\n";
    let c = cfg(ExecModel::Simt, 32);
    let lat = 2 * c.shared_latency + c.shfl_latency * (5 + 1);
    let mut g = Gpu::new(c).unwrap();
    let d = g.alloc(8);
    g.launch(&asm(src), [1, 1, 1], [32, 1, 1], &[d as u32]).unwrap();
    assert_eq!(g.read_u32s(d, 2), [lat + 1, 32]);
}

#[test]
fn fast_paths_do_not_change_collectives_or_grid_barriers() {
    let k = coll_kernel(Coll::Scan(isa::AtomOp::Add, false), Ty::U32, 70, true);
    let grid = asm(GRID_REDUCE);
    for model in MODELS {
        for memory_model in [MemoryModel::Coherent, MemoryModel::Relaxed] {
            for (kern, coop, gridd, block) in [(&k, false, [6, 1, 1], [96, 1, 1]), (&grid, true, [8, 1, 1], [64, 1, 1])]
            {
                let mut reference: Option<LaunchStats> = None;
                for (no_skip, threads) in [(true, 1), (false, 1), (false, 4)] {
                    let mut c = cfg(model, 32);
                    c.memory_model = memory_model;
                    c.timeline_interval = 64;
                    c.host_threads = threads;
                    let mut g = Gpu::new(c.clone()).unwrap();
                    let n = 6 * 96 * 4;
                    let (a, b, o) = (g.alloc(4 * n), g.alloc(4 * n), g.alloc(16));
                    g.write_u32s(a, &xorshift(n as usize, 3));
                    let params = [a as u32, b as u32, o as u32, 300, 1];
                    let eff = c.effective();
                    let mut e = sm::Engine::new(&eff, kern, &params, gridd, block, &mut g.mem, &g.allocations).unwrap();
                    e.set_logical_warp(c.warp_size);
                    if coop {
                        e.set_cooperative().unwrap();
                    }
                    e.no_skip = no_skip;
                    let s = e.run().unwrap();
                    match &reference {
                        None => reference = Some(s),
                        Some(r) => assert!(
                            r == &s,
                            "{model:?} {memory_model:?} coop {coop} no_skip {no_skip} threads {threads}"
                        ),
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Grid barrier
// ---------------------------------------------------------------------------

/// `examples/gpu/grid_reduce.simt`.
const GRID_REDUCE: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/gpu/grid_reduce.simt"));

fn grid_reduce(c: GpuConfig, grid: u32, block: u32, n: u32, warm: bool) -> (u32, LaunchStats) {
    let mut g = Gpu::new(c).unwrap();
    let k = asm(GRID_REDUCE);
    let vals: Vec<u32> = (0..n).map(|i| i % 1000 + 1).collect();
    let (pi, pp, po) = (g.alloc(4 * n as u64), g.alloc(4 * grid as u64), g.alloc(4));
    g.write_u32s(pi, &vals);
    let st = g
        .launch_cooperative(&k, [grid, 1, 1], [block, 1, 1], &[pi as u32, pp as u32, po as u32, n, warm as u32])
        .unwrap();
    let want: u32 = vals.iter().sum();
    let got = g.read_u32s(po, 1)[0];
    assert_eq!(got, want, "grid {grid} block {block} n {n}");
    (got, st)
}

#[test]
fn grid_reduce_is_correct_under_every_model_and_memory_model() {
    for model in MODELS {
        for mm in [MemoryModel::Coherent, MemoryModel::Relaxed] {
            for (grid, block, n) in [(1, 64, 50), (3, 64, 1000), (8, 128, 5000), (16, 32, 777)] {
                let mut c = cfg(model, 32);
                c.memory_model = mm;
                // `warm`: WG 0 reads the partials before the grid barrier, so
                // under the relaxed model its L1 holds stale copies that only
                // the barrier's acquire removes.
                let (_, st) = grid_reduce(c, grid, block, n, true);
                assert_eq!(st.grid_syncs, 1, "{model:?} {mm:?} grid {grid}");
                assert_eq!(st.stale_loads, 0, "{model:?} {mm:?} grid {grid}");
            }
        }
    }
}

#[test]
fn grid_barrier_timing_is_closed_form() {
    // N WGs of one SG, one per CU, dispatched in the same cycle: each
    // arrives one cycle after reading the clock; the counter serves them
    // `atomic_serialize_cycles` apart after a round trip L, and they
    // continue a round trip after the last: 2L + N * serialize + 2 cycles
    // between the clock reads around grid.sync.
    let src = "ld.param r0, [0]\nmov r1, %clock\ngrid.sync\nmov r2, %clock\nsub r3, r2, r1\nmov r4, %ctaid.x\n\
               shl r4, r4, 2\nadd r4, r4, r0\nst.global.u32 [r4], r3\n";
    let c = cfg(ExecModel::Simt, 32);
    let lat = c.l1.hit_latency + 2 * c.xbar.latency + c.l2.hit_latency;
    for n in 1..=4u32 {
        let mut g = Gpu::new(c.clone()).unwrap();
        let d = g.alloc(16);
        let st = g.launch_cooperative(&asm(src), [n, 1, 1], [32, 1, 1], &[d as u32]).unwrap();
        let want = 2 * lat + n * c.atomic_serialize_cycles + 2;
        assert_eq!(g.read_u32s(d, n as usize), vec![want; n as usize], "{n} WGs");
        assert_eq!(st.grid_syncs, 1);
    }
}

#[test]
fn grid_barriers_repeat_and_exited_wgs_do_not_count() {
    // Three grid barriers in a loop; WG 1 exits before the first.
    let src = "ld.param r0, [0]\nmov r1, %ctaid.x\nsetp.eq.u32 p0, r1, 1\n@p0 exit\nmov r2, 0\nL:\ngrid.sync\n\
               add r2, r2, 1\nsetp.lt.u32 p1, r2, 3\n@p1 bra L\nshl r3, r1, 2\nadd r3, r3, r0\nst.global.u32 [r3], r2\n";
    for model in MODELS {
        let mut g = Gpu::new(cfg(model, 32)).unwrap();
        let d = g.alloc(16);
        let st = g.launch_cooperative(&asm(src), [4, 1, 1], [64, 1, 1], &[d as u32]).unwrap();
        assert_eq!(st.grid_syncs, 3, "{model:?}");
        assert_eq!(g.read_u32s(d, 4), [3, 0, 3, 3], "{model:?}");
    }
}

#[test]
fn cooperative_launch_errors() {
    let k = asm(GRID_REDUCE);
    let mut g = Gpu::new(cfg(ExecModel::Simt, 32)).unwrap();
    let d = g.alloc(4096);
    let p = [d as u32, d as u32, d as u32, 16, 0];
    // Not cooperative.
    let e = g.launch(&k, [2, 1, 1], [64, 1, 1], &p).unwrap_err().to_string();
    assert!(e.contains("uses grid.sync") && e.contains("launch it cooperatively"), "{e}");
    // More WGs than fit at once: 4 CUs x 8 WGs of 64 threads.
    let (n, lim, _) = g.occupancy(&k, [64, 1, 1]).unwrap();
    let cap = n * g.cfg.num_sms;
    assert!(g.launch_cooperative(&k, [cap, 1, 1], [64, 1, 1], &p).is_ok());
    let e = g.launch_cooperative(&k, [cap + 1, 1, 1], [64, 1, 1], &p).unwrap_err().to_string();
    assert!(e.contains(&format!("the grid has {} WGs and at most {cap} fit", cap + 1)) && e.contains(&lim), "{e}");
    // A grid barrier that one SG of a WG never reaches.
    let src = "mov r1, %tid.x\nsetp.lt.u32 p0, r1, 32\n@p0 bra A\nbar.sync 0\nexit\nA:\ngrid.sync\nexit\n";
    let e = g.launch_cooperative(&asm(src), [2, 1, 1], [64, 1, 1], &[]).unwrap_err().to_string();
    assert!(e.contains("grid.sync at line 7 waits for 2 SGs, 1 arrived"), "{e}");
    assert!(e.contains("grid barrier: 0 of 2 WGs arrived"), "{e}");
}

// ---------------------------------------------------------------------------
// OpenCL
// ---------------------------------------------------------------------------

fn have_compiler() -> bool {
    if opencl::compiler_available() {
        true
    } else {
        eprintln!("skipping OpenCL test: no SPIR-V capable clang (pip install ziglang or set SIMPIPE_CLANG)");
        false
    }
}

fn cl(src: &str) -> Kernel {
    Kernel::from_opencl(src, None).unwrap_or_else(|e| panic!("{e}"))
}

#[test]
fn opencl_fences_and_barriers_map_to_scoped_instructions() {
    if !have_compiler() {
        return;
    }
    let k = cl("__kernel void k(__global int *p) {
        __local int l[64];
        int x = get_local_id(0);
        l[x] = x;
        barrier(CLK_LOCAL_MEM_FENCE);
        p[x] = l[x ^ 1];
        barrier(CLK_GLOBAL_MEM_FENCE);
        barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);
        work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_device);
        work_group_barrier(CLK_LOCAL_MEM_FENCE);
        mem_fence(CLK_GLOBAL_MEM_FENCE);
        read_mem_fence(CLK_LOCAL_MEM_FENCE);
        write_mem_fence(CLK_GLOBAL_MEM_FENCE);
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);
        atomic_work_item_fence(CLK_LOCAL_MEM_FENCE, memory_order_acquire, memory_scope_work_group);
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_seq_cst, memory_scope_all_svm_devices);
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acq_rel, memory_scope_sub_group);
        p[64 + x] = atomic_add(p + 128, 1);
    }");
    let d = k.disasm();
    // Listing lines are "  pc  mnemonic operands".
    let mn: Vec<&str> = d
        .lines()
        .filter_map(|l| l.split_whitespace().nth(1))
        .filter(|m| m.starts_with("bar.") || m.starts_with("membar") || m.starts_with("atom"))
        .collect();
    assert_eq!(
        mn,
        [
            "bar.sync",
            "bar.sync.wg",
            "bar.sync.wg",
            "bar.sync.dev",
            "bar.sync",
            "membar.acq_rel.wg",
            "membar.acquire.wg",
            "membar.release.wg",
            "membar.release.dev",
            "membar.acquire.wg",
            "membar.sc.sys",
            "membar.acq_rel.sg",
            "atom.global.add.u32",
        ],
        "{d}"
    );
}

#[test]
fn opencl_spirv_atomic_orderings_and_scopes() {
    if !have_compiler() {
        return;
    }
    // OpenCL C 2.0 atomics as SPIR-V writes them (clang turns these
    // `__spirv_*` declarations into the instructions): scope 1 is the
    // device, 2 the work-group; semantics 0x2 acquire, 0x4 release,
    // 0x8 acq_rel, 0x200 global memory.
    let k = cl("int __attribute__((overloadable)) __spirv_AtomicLoad(volatile __global int *, int, int);
        void __attribute__((overloadable)) __spirv_AtomicStore(volatile __global int *, int, int, int);
        int __attribute__((overloadable)) __spirv_AtomicIAdd(volatile __global int *, int, int, int);
        __kernel void k(__global int *p) {
            int a = __spirv_AtomicLoad(p, 1, 0x202);
            int b = __spirv_AtomicLoad(p + 1, 1, 0);
            int c = __spirv_AtomicLoad(p + 2, 2, 0x202) + __spirv_AtomicLoad(p + 9, 2, 0x2);
            __spirv_AtomicStore(p + 3, 1, 0x204, a + b + c);
            __spirv_AtomicStore(p + 4, 2, 0, a);
            p[5] = __spirv_AtomicIAdd(p + 6, 1, 0x208, 1);
            p[7] = __spirv_AtomicIAdd(p + 8, 2, 0, 1);
        }");
    let d = k.disasm();
    for want in [
        "ld.global.acquire.dev.u32",
        "ld.global.cg.u32",
        "ld.global.acquire.wg.u32",
        "st.global.release.dev.u32",
        "atom.global.add.acq_rel.dev.u32",
        "atom.global.add.u32",
    ] {
        assert!(d.contains(want), "{want}:\n{d}");
    }
    assert_eq!(d.matches("st.global.u32").count(), 3, "{d}");
    // An acquire without a storage class is taken at device scope (clang 22
    // swaps the operands of atomic_load_explicit).
    assert_eq!(d.matches("ld.global.acquire.dev.u32").count(), 2, "{d}");
    assert_eq!(d.matches("ld.global.acquire.wg.u32").count(), 1, "{d}");
}

#[test]
fn opencl_release_acquire_message_passing_under_the_relaxed_model() {
    if !have_compiler() {
        return;
    }
    // WG 0 publishes a message with a release fence and an atomic flag;
    // WG 1 (which read the message early) waits for the flag and reads the
    // message after an acquire fence at device scope.
    let src = "__kernel void k(__global volatile int *msg, __global volatile int *flag, __global int *out, int fence) {
        if (get_local_id(0) != 0) return;
        if (get_group_id(0) == 0) {
            for (int i = 0; i < 200; i++) out[2] += i;
            msg[0] = 42;
            atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);
            atomic_xchg(flag, 1);
        } else {
            out[1] = msg[0];
            while (atomic_add(flag, 0) == 0) {}
            if (fence) atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);
            out[0] = msg[0];
        }
    }";
    let k = cl(src);
    for (mm, fence, want) in
        [(MemoryModel::Relaxed, 1, 42), (MemoryModel::Relaxed, 0, 0), (MemoryModel::Coherent, 0, 42)]
    {
        let mut c = cfg(ExecModel::Simt, 32);
        c.memory_model = mm;
        let mut g = Gpu::new(c).unwrap();
        let (m, f, o) = (g.alloc(4), g.alloc(4), g.alloc(12));
        g.launch(&k, [2, 1, 1], [32, 1, 1], &[m as u32, f as u32, o as u32, fence]).unwrap();
        assert_eq!(g.read_u32s(o, 1)[0], want, "{mm:?} fence {fence}");
    }
}

#[test]
fn opencl_work_group_functions() {
    if !have_compiler() {
        return;
    }
    let k =
        cl("__kernel void k(__global const int *in, __global const float *fin, __global int *o, __global float *fo) {
        uint l = get_local_id(0) + get_local_size(0) * (get_local_id(1) + get_local_size(1) * get_local_id(2));
        uint n = get_local_size(0) * get_local_size(1) * get_local_size(2);
        uint g = get_group_id(0) * n + l;
        int x = in[g];
        uint u = (uint)x & 0xffffu;
        float f = fin[g];
        __global int *out = o + 16 * g;
        out[0] = work_group_reduce_add(x);
        out[1] = work_group_reduce_min(x);
        out[2] = work_group_reduce_max(x);
        out[3] = work_group_scan_inclusive_add(x);
        out[4] = work_group_scan_exclusive_max(x);
        out[5] = (int)work_group_reduce_max(u);
        out[6] = (int)work_group_scan_exclusive_add(u);
        out[7] = work_group_broadcast(x, (size_t)(n - 1));
        out[8] = work_group_any(x > 900);
        out[9] = work_group_all(x > -1000);
        out[10] = work_group_broadcast(x, (size_t)1, (size_t)0, (size_t)0);
        out[11] = work_group_scan_inclusive_min(x);
        fo[4 * g] = work_group_reduce_add(f);
        fo[4 * g + 1] = work_group_scan_exclusive_min(f);
        fo[4 * g + 2] = work_group_reduce_max(f);
    }");
    let d = k.disasm();
    assert_eq!(d.matches("wgreduce").count() + d.matches("wgscan").count() + d.matches("wgbcast").count(), 15, "{d}");
    for model in MODELS {
        for block in [[64u32, 1, 1], [20, 1, 1], [100, 1, 1], [8, 4, 1], [3, 5, 2]] {
            let tpb = (block[0] * block[1] * block[2]) as usize;
            let wgs = 2usize;
            let n = tpb * wgs;
            let ints: Vec<i32> = xorshift(n, tpb as u32).iter().map(|&v| (v % 1999) as i32 - 999).collect();
            let floats: Vec<f32> = ints.iter().map(|&v| v as f32 * 0.5).collect();
            let mut g = Gpu::new(cfg(model, 32)).unwrap();
            let (pi, pf, po, pfo) =
                (g.alloc(4 * n as u64), g.alloc(4 * n as u64), g.alloc(64 * n as u64), g.alloc(16 * n as u64));
            g.write_i32s(pi, &ints);
            g.write_f32s(pf, &floats);
            g.launch(&k, [wgs as u32, 1, 1], block, &[pi as u32, pf as u32, po as u32, pfo as u32])
                .unwrap_or_else(|e| panic!("{model:?} {block:?}: {e}"));
            let out = g.read_i32s(po, 16 * n);
            let fo = g.read_f32s(pfo, 4 * n);
            for w in 0..wgs {
                let xs = &ints[w * tpb..(w + 1) * tpb];
                let fs = &floats[w * tpb..(w + 1) * tpb];
                let us: Vec<u32> = xs.iter().map(|&x| x as u32 & 0xffff).collect();
                let sum: i32 = xs.iter().sum();
                for i in 0..tpb {
                    let r = &out[16 * (w * tpb + i)..16 * (w * tpb + i) + 12];
                    let ctx = format!("{model:?} {block:?} WG {w} item {i}");
                    assert_eq!(r[0], sum, "{ctx} reduce_add");
                    assert_eq!(r[1], *xs.iter().min().unwrap(), "{ctx} reduce_min");
                    assert_eq!(r[2], *xs.iter().max().unwrap(), "{ctx} reduce_max");
                    assert_eq!(r[3], xs[..=i].iter().sum::<i32>(), "{ctx} scan_inclusive_add");
                    assert_eq!(r[4], xs[..i].iter().copied().max().unwrap_or(i32::MIN), "{ctx} scan_exclusive_max");
                    assert_eq!(r[5] as u32, *us.iter().max().unwrap(), "{ctx} reduce_max uint");
                    assert_eq!(r[6] as u32, us[..i].iter().sum::<u32>(), "{ctx} scan_exclusive_add uint");
                    assert_eq!(r[7], xs[tpb - 1], "{ctx} broadcast");
                    assert_eq!(r[8], xs.iter().any(|&x| x > 900) as i32, "{ctx} any");
                    assert_eq!(r[9], xs.iter().all(|&x| x > -1000) as i32, "{ctx} all");
                    assert_eq!(r[10], xs[1.min(tpb - 1)], "{ctx} broadcast 3D");
                    assert_eq!(r[11], *xs[..=i].iter().min().unwrap(), "{ctx} scan_inclusive_min");
                    // Halves of integers: sums are exact in any order.
                    assert_eq!(fo[4 * (w * tpb + i)], fs.iter().sum::<f32>(), "{ctx} float reduce_add");
                    let emin = fs[..i].iter().copied().fold(f32::INFINITY, f32::min);
                    assert_eq!(fo[4 * (w * tpb + i) + 1], emin, "{ctx} float scan_exclusive_min");
                    assert_eq!(
                        fo[4 * (w * tpb + i) + 2],
                        fs.iter().copied().fold(f32::NEG_INFINITY, f32::max),
                        "{ctx}"
                    );
                }
            }
        }
    }
}
