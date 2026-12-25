//! Independent thread scheduling (`exec_model = "its"`).
//!
//! Every lane of a warp has its own PC. Lanes that share a PC form a *group*
//! and issue together, so lanes reconverge whenever they happen to meet at
//! the same instruction. Reconvergence is also enforced with
//! **convergence barriers**: a divergent branch registers a barrier at its
//! reconvergence point (the immediate post-dominator computed by the
//! assembler, the place where a compiler puts `BSYNC`) for the lanes of the
//! group. A lane that reaches the barrier waits until every live
//! participant has arrived; then they continue as one group.
//!
//! Waiting must not starve the other lanes forever, or an intra-warp spin
//! lock (the lock holder waits at the barrier while the other lanes spin for
//! the lock) would never finish. The running lanes can only depend on the
//! waiting ones through memory, so only the back edges of loops that read
//! memory (`ld.global`, `ld.shared`, atomics; see [`spin_loops`]) count
//! towards a *yield*, which releases the waiting lanes to run on their own;
//! a loop that computes in registers ends on its own and always reconverges
//! at its exit, as under SIMT. A back edge counts only if no lane arrived at
//! a convergence barrier since the previous one (a lane leaving the loop is
//! progress). The waiting lanes are released when the running lanes have
//! taken `its.yield_backedges` such back edges with their registers and
//! predicates unchanged from one iteration to the next (a spin: the lock is
//! still held, the flag still clear), or `YIELD_DRIFT` times as many while
//! their registers change (a spin that also counts, say, its attempts). So a
//! lock holder waits for a few iterations of the spinning lanes, while a
//! loop that reads memory and whose lanes leave at different iterations
//! (divergent trip counts) still reconverges at its exit. The scheduler
//! picks, among the groups whose next instruction can issue, the one with
//! the lane that issued least recently, so no runnable group starves.
//!
//! SG collectives (`shfl`, `vote`, `sgreduce`, `sgscan`) wait for the SG
//! as under MIMD: lanes at one issue only once every other live lane waits
//! (at a collective, a convergence barrier or `bar.sync`) or has exited, so
//! a yield never splits the lanes a collective combines.
//!
//! The scoreboard stays per warp (as on real hardware): interleaved groups
//! see each other's in-flight registers.

use super::models::ModelState;
use super::*;

const MAX_LANES: usize = 64;

/// Back edges without an arrival, with changing registers, that release the
/// waiting lanes, as a multiple of `its.yield_backedges`.
pub(crate) const YIELD_DRIFT: u32 = 32;

/// Loop iterations remembered for the no-progress test: (branch PC, lanes
/// that took it, fingerprint of their registers and predicates).
const FPS: usize = 8;

#[derive(Clone)]
pub(super) struct Lanes {
    /// PC of every lane.
    pc: [u32; MAX_LANES],
    /// Lanes that have not exited.
    live: u64,
    /// Lanes waiting at `bar.sync`. The warp arrives at the block barrier
    /// once all of its live lanes wait there.
    pub(super) at_bar: u64,
    /// Lanes that executed `bar.arrive` in the current phase of a named
    /// barrier. The warp arrives once all of its live lanes have.
    pub(super) arr: u64,
    /// Cycle at which each lane last issued (scheduling age).
    last: [u64; MAX_LANES],
    /// Convergence barriers: (reconvergence PC, participating lanes).
    cbar: Vec<(u32, u64)>,
    /// Backward branches of loops that read memory, taken while some lanes
    /// wait at a convergence barrier since the last time a lane arrived at
    /// one, with the registers of the lanes that took them unchanged since
    /// their previous iteration (`spins`) or changed (`drift`).
    spins: u32,
    drift: u32,
    /// The state of the lanes at their latest back edges (see `FPS`).
    fps: Vec<(u32, u64, u64)>,
    /// The lanes that waited at a convergence barrier at the last backward
    /// branch (a lane not among them has arrived since).
    seen: u64,
}

/// A group of lanes at the same PC: (pc, lanes, oldest last-issue cycle).
type Group = (u32, u64, u64);

impl Lanes {
    pub(super) fn new(mask: u64) -> Self {
        Lanes {
            pc: [0; MAX_LANES],
            live: mask,
            at_bar: 0,
            arr: 0,
            last: [0; MAX_LANES],
            cbar: Vec::new(),
            spins: 0,
            drift: 0,
            fps: Vec::new(),
            seen: 0,
        }
    }

    pub(super) fn reset(&mut self, mask: u64) {
        self.pc = [0; MAX_LANES];
        self.live = mask;
        self.at_bar = 0;
        self.arr = 0;
        self.last = [0; MAX_LANES];
        self.cbar.clear();
        self.progress();
    }

    /// Start the no-progress count anew.
    fn progress(&mut self) {
        self.spins = 0;
        self.drift = 0;
        self.fps.clear();
        self.seen = 0;
    }

    /// Live lanes that have reached the PC of barrier `b`.
    fn arrived(&self, b: (u32, u64)) -> u64 {
        let mut m = b.1 & self.live;
        let mut out = 0;
        while m != 0 {
            let l = m.trailing_zeros() as usize;
            m &= m - 1;
            if self.pc[l] == b.0 {
                out |= 1 << l;
            }
        }
        out
    }

    /// The lanes of `mask` at `pc`.
    fn at(&self, mask: u64, pc: u32) -> u64 {
        let mut m = mask & self.live;
        let mut out = 0;
        while m != 0 {
            let l = m.trailing_zeros() as usize;
            m &= m - 1;
            if self.pc[l] == pc {
                out |= 1 << l;
            }
        }
        out
    }

    /// Lanes blocked at a convergence barrier.
    fn waiting(&self) -> u64 {
        self.cbar.iter().fold(0, |acc, &b| acc | self.arrived(b))
    }

    /// Release the convergence barriers whose live participants have all
    /// arrived; drop those without live participants.
    fn release(&mut self, mx: &mut ModelState) {
        let mut i = 0;
        while i < self.cbar.len() {
            let b = self.cbar[i];
            let live = b.1 & self.live;
            if live == 0 {
                self.cbar.swap_remove(i);
            } else if self.arrived(b) == live {
                self.cbar.swap_remove(i);
                mx.reconvergences += 1;
                self.progress();
            } else {
                i += 1;
            }
        }
    }

    /// Give up every convergence barrier that has waiting lanes.
    fn yield_waiting(&mut self, mx: &mut ModelState) {
        let before = self.cbar.len();
        let lanes = &*self;
        let keep: Vec<(u32, u64)> = lanes.cbar.iter().copied().filter(|&b| lanes.arrived(b) == 0).collect();
        self.cbar = keep;
        if self.cbar.len() < before {
            mx.yields += 1;
        }
        self.progress();
    }

    /// Runnable lane groups, oldest first (ties: lower PC).
    fn groups(&self, out: &mut Vec<Group>) {
        out.clear();
        let mut m = self.live & !self.at_bar & !self.waiting();
        while m != 0 {
            let l = m.trailing_zeros() as usize;
            m &= m - 1;
            match out.iter_mut().find(|g| g.0 == self.pc[l]) {
                Some(g) => {
                    g.1 |= 1 << l;
                    g.2 = g.2.min(self.last[l]);
                }
                None => out.push((self.pc[l], 1 << l, self.last[l])),
            }
        }
        out.sort_unstable_by_key(|g| (g.2, g.0));
    }

    /// Register (or widen) the convergence barrier at `pc`.
    fn add_barrier(&mut self, pc: u32, lanes: u64) {
        match self.cbar.iter_mut().find(|b| b.0 == pc) {
            Some(b) => b.1 |= lanes,
            None => self.cbar.push((pc, lanes)),
        }
    }
}

/// Read-only view of an SG's lanes, for snapshots.
pub(super) struct LanesView<'a> {
    pub(super) pc: &'a [u32; MAX_LANES],
    pub(super) last: &'a [u64; MAX_LANES],
    pub(super) live: u64,
    pub(super) at_bar: u64,
    /// Lanes blocked at a convergence barrier.
    pub(super) waiting: u64,
    pub(super) cbar: &'a [(u32, u64)],
}

impl Lanes {
    pub(super) fn view(&self) -> LanesView<'_> {
        LanesView {
            pc: &self.pc,
            last: &self.last,
            live: self.live,
            at_bar: self.at_bar,
            waiting: self.waiting(),
            cbar: &self.cbar,
        }
    }
}

/// Pick the group of warp `wi` to issue next and check it. The chosen group
/// is left in the warp's stack as a single entry, which is what `Sm::exec`
/// executes.
pub(super) fn select(sm: &mut Sm, c: &Ctx, wi: usize, s: usize, t: u64) -> Check {
    let (warps, mx, units, held) = (&mut sm.warps, &mut sm.mx, &sm.units, &sm.ldst_held);
    let w = &mut warps[wi];
    if w.at_barrier {
        return Check::Stall(Reason::Barrier, w.bt.until);
    }
    let mut lanes = w.x.its.take().expect("ITS warp has lane state");
    lanes.release(mx);
    let mut groups = Vec::with_capacity(4);
    lanes.groups(&mut groups);
    if groups.is_empty() {
        // Every runnable lane waits at a convergence barrier that cannot
        // complete (e.g. a participant waits at `bar.sync`): give them up.
        lanes.yield_waiting(mx);
        lanes.groups(&mut groups);
    }
    // SG collectives wait for the SG, as under MIMD: a group at one issues
    // only once no other lane can still run (every other live lane waits at
    // a collective, a convergence barrier or `bar.sync`, or has exited),
    // the group at the lowest collective PC first. Lanes that a yield
    // released therefore meet the others at the collective again.
    let coll = |g: &Group| super::mimd::is_collective(&c.k.instrs[g.0 as usize]);
    if groups.iter().any(coll) {
        if groups.iter().any(|g| !coll(g)) {
            groups.retain(|g| !coll(g));
        } else {
            let lowest = groups.iter().map(|g| g.0).min().expect("a group");
            groups.retain(|g| g.0 == lowest);
        }
    }
    let mut best: Option<(Reason, u64, Group)> = None;
    let mut ready = None;
    for &g in &groups {
        w.stack.clear();
        w.stack.push(Entry { pc: g.0, rpc: NO_PC, mask: g.1 });
        match Engine::check(c.cfg, c.deps, w, units, held, s, t) {
            Check::Ready(u) => {
                ready = Some(u);
                break;
            }
            Check::Stall(r, e) => {
                if best.is_none_or(|b| e < b.1) {
                    best = Some((r, e, g));
                }
            }
        }
    }
    w.x.its = Some(lanes);
    if let Some(u) = ready {
        return Check::Ready(u);
    }
    match best {
        Some((r, e, g)) => {
            w.stack.clear();
            w.stack.push(Entry { pc: g.0, rpc: NO_PC, mask: g.1 });
            Check::Stall(r, e)
        }
        // Only lanes waiting at `bar.sync` are left; the warp arrives there
        // when its last running lane does, so this cannot last.
        None => Check::Stall(Reason::Barrier, u64::MAX),
    }
}

/// Read the lanes' new PCs back from the stack `Sm::exec` left behind.
pub(super) fn after_exec(sm: &mut Sm, c: &Ctx, wi: usize, (pc0, mask0): (u32, u64), ex: &mut Exec, t: u64) {
    let ins = &c.k.instrs[pc0 as usize];
    let (warps, mx) = (&mut sm.warps, &mut sm.mx);
    let w = &mut warps[wi];
    let mut lanes = w.x.its.take().expect("ITS warp has lane state");
    // Each lane continues at the topmost stack entry that holds it; lanes in
    // no entry have exited.
    let mut exited = 0u64;
    let mut first: Option<u32> = None;
    let mut diverged = false;
    let mut m = mask0;
    while m != 0 {
        let l = m.trailing_zeros() as usize;
        m &= m - 1;
        match w.stack.iter().rev().find(|e| (e.mask >> l) & 1 == 1) {
            Some(e) => {
                lanes.pc[l] = e.pc;
                lanes.last[l] = t;
                diverged |= first.is_some_and(|p| p != e.pc);
                first.get_or_insert(e.pc);
            }
            None => exited |= 1 << l,
        }
    }
    w.stack.clear();
    lanes.live &= !exited;
    if ex.barrier {
        lanes.at_bar |= mask0 & lanes.live;
    }
    if ins.op == Opcode::Bra {
        if diverged && ins.reconv != NO_PC {
            lanes.add_barrier(ins.reconv, mask0 & lanes.live);
        }
        let took = if ins.target <= pc0 { lanes.at(mask0, ins.target) } else { 0 };
        // Loops that do not read memory end on their own: they never yield.
        let waiting = if took != 0 && c.deps[pc0 as usize].spin { lanes.waiting() } else { 0 };
        if waiting != 0 {
            // Only back edges without progress count: a lane that arrived at
            // a convergence barrier since the previous one (or with this
            // branch) starts the count anew.
            if waiting & !lanes.seen != 0 {
                lanes.progress();
            }
            lanes.seen = waiting;
            let fp = fingerprint(w, c, took);
            match lanes.fps.iter_mut().find(|e| e.0 == pc0 && e.1 == took) {
                Some(e) if e.2 == fp => lanes.spins += 1,
                Some(e) => {
                    e.2 = fp;
                    lanes.drift += 1;
                }
                None => {
                    if lanes.fps.len() == FPS {
                        lanes.fps.remove(0);
                    }
                    lanes.fps.push((pc0, took, fp));
                    lanes.drift += 1;
                }
            }
            let yb = c.cfg.its.yield_backedges;
            if lanes.spins >= yb || lanes.spins + lanes.drift >= yb.saturating_mul(YIELD_DRIFT) {
                lanes.yield_waiting(mx);
            }
        }
    }
    ex.done = lanes.live == 0;
    // The warp arrives at the block barrier when its last running lane does.
    ex.barrier = !ex.done && lanes.live & !lanes.at_bar == 0 && (ex.barrier || exited != 0);
    // `bar.arrive`: the warp arrives (once) when all of its live lanes have.
    if ex.arrive {
        lanes.arr |= mask0 & lanes.live;
    }
    ex.arrive = !ex.done && lanes.arr != 0 && lanes.live & !lanes.arr == 0 && (ex.arrive || exited != 0);
    if ex.arrive {
        lanes.arr = 0;
    }
    w.x.its = Some(lanes);
}

/// A hash of the registers and predicates of `lanes` (the no-progress test
/// of a spinning loop: an iteration that changes nothing has the hash of the
/// previous one).
fn fingerprint(w: &Warp, c: &Ctx, lanes: u64) -> u64 {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
    let mix = |h: u64, v: u64| (h ^ v).wrapping_mul(K).rotate_left(29);
    let mut h = lanes;
    for p in &w.preds {
        h = mix(h, p & lanes);
    }
    for col in w.regs.chunks_exact(c.ws) {
        let mut m = lanes;
        while m != 0 {
            let l = m.trailing_zeros() as usize;
            m &= m - 1;
            h = mix(h, col[l] as u64);
        }
    }
    h
}

/// For every instruction, whether it is a backward branch whose loop reads
/// memory (`ld.global`, `ld.shared` or an atomic): only the lanes of such a
/// loop can wait for a value other lanes write. The loop of a backward
/// branch at `i` to `t` is `t` and every instruction from which `i` can be
/// reached without passing `t` (the natural loop when `t` is its header).
pub(super) fn spin_loops(instrs: &[Instr]) -> Vec<bool> {
    let n = instrs.len();
    let mut out = vec![false; n];
    let reads = |ins: &Instr| matches!(ins.op, Opcode::Ld(Space::Global | Space::Shared) | Opcode::Atom(..));
    if !instrs.iter().any(reads) {
        return out;
    }
    let mut preds: Vec<Vec<u32>> = vec![Vec::new(); n];
    for (i, ins) in instrs.iter().enumerate() {
        let fall = i + 1 < n && !(ins.guard.is_none() && matches!(ins.op, Opcode::Bra | Opcode::Exit));
        if fall {
            preds[i + 1].push(i as u32);
        }
        if ins.op == Opcode::Bra && (ins.target as usize) < n {
            preds[ins.target as usize].push(i as u32);
        }
    }
    // Bound the analysis of huge kernels with many loops: past this many
    // steps, the remaining loops count as reading memory (they may yield).
    let mut budget: u64 = 1 << 26;
    let mut mark = vec![u32::MAX; n];
    let mut stack = Vec::new();
    for (i, ins) in instrs.iter().enumerate() {
        if ins.op != Opcode::Bra || ins.target as usize > i {
            continue;
        }
        if budget == 0 {
            out[i] = true;
            continue;
        }
        let t = ins.target;
        let mut found = reads(&instrs[t as usize]);
        mark[t as usize] = i as u32;
        stack.clear();
        if mark[i] != i as u32 {
            mark[i] = i as u32;
            stack.push(i as u32);
        }
        while let Some(x) = stack.pop() {
            budget = budget.saturating_sub(1);
            if reads(&instrs[x as usize]) {
                found = true;
                break;
            }
            for &p in &preds[x as usize] {
                if mark[p as usize] != i as u32 {
                    mark[p as usize] = i as u32;
                    stack.push(p);
                }
            }
        }
        out[i] = found;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::spin_loops;

    /// The backward branches whose loops read memory, by label of the branch
    /// target.
    fn spinning(src: &str) -> Vec<String> {
        let k = crate::gpu::assemble(src).unwrap();
        let s = spin_loops(&k.instrs);
        (0..k.instrs.len())
            .filter(|&i| s[i])
            .map(|i| k.label_at(k.instrs[i].target).unwrap_or("?").to_string())
            .collect()
    }

    #[test]
    fn loops_that_read_memory_are_found() {
        // A loop in registers; a loop with a load; an outer loop whose inner
        // loop reads memory (the outer one reads it too, through the inner).
        let src = "
            .kernel k
            ld.param r0, [0]
            mov r1, 0
        A:
            add r1, r1, 1
            setp.lt.u32 p0, r1, 9
            @p0 bra A
        B:
            ld.global.u32 r2, [r0]
            setp.eq.u32 p0, r2, 0
            @p0 bra B
        OUT:
            mov r3, 0
        IN:
            atom.global.add.u32 r4, [r0], 1
            add r3, r3, 1
            setp.lt.u32 p0, r3, 4
            @p0 bra IN
            add r1, r1, 1
            setp.lt.u32 p1, r1, 20
            @p1 bra OUT
        ";
        assert_eq!(spinning(src), ["B", "IN", "OUT"]);
    }

    #[test]
    fn a_load_reached_through_a_forward_branch_counts() {
        // The load sits after the backward branch in program order but on
        // the loop's path (the body jumps forward to it and back); the jump
        // back to BACK is a backward branch of the same cycle.
        let src = "
            .kernel k
            ld.param r0, [0]
        L:
            setp.eq.u32 p0, r1, 0
            @p0 bra FAR
        BACK:
            setp.ne.u32 p1, r2, 0
            @p1 bra L
            exit
        FAR:
            ld.shared.u32 r2, [r0]
            bra BACK
        ";
        assert_eq!(spinning(src), ["L", "BACK"]);
        // Without the load nothing spins, and a kernel without memory reads
        // needs no analysis.
        assert!(spinning(&src.replace("ld.shared.u32 r2, [r0]", "add r2, r2, 1")).is_empty());
        // `ld.param` reads constants.
        assert!(spinning(".kernel k\nL:\n ld.param r1, [0]\n setp.eq.u32 p0, r1, 0\n @p0 bra L\n").is_empty());
    }
}
