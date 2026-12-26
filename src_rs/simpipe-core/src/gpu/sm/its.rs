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
//! waiting ones through memory, so only the back edges of loops whose
//! branches or exits depend on a value the loop reads from memory
//! (`ld.global`, `ld.shared`, atomics; see [`spin_loops`]) count towards a
//! *yield*, which releases the waiting lanes to run on their own. A loop
//! whose exits do not depend on memory has its trip count set by registers
//! when it starts (whether or not its body reads memory): it ends, or not,
//! whatever the other lanes do, so it never yields and always reconverges
//! at its exit exactly as under SIMT, however far apart its lanes leave. A
//! back edge counts only if no lane arrived at a convergence barrier since
//! the previous one (a lane leaving the loop is progress). The waiting lanes
//! are released when the running lanes have taken `its.yield_backedges`
//! such back edges with the loop's *watched* state unchanged from one
//! iteration to the next (a spin: the lock is still held, the flag still
//! clear), or `its.drift_backedges` while it changes (a poll whose exit
//! also tests a timeout counter; a walk over a list). The watched state
//! ([`Watch`]) is what can end the loop: the predicates of its conditional
//! branches and exits, the registers they are computed from within the loop
//! (transitively, address registers included), and the results of its
//! memory reads and atomics. A register the exit does not depend on, such
//! as a count of attempts, is not watched, so a spin that counts its
//! attempts is still a spin. So a lock holder waits for a few iterations of
//! the spinning lanes, while a loop whose exits depend on memory and whose
//! lanes leave at different iterations reconverges at its exit unless its
//! running lanes take `its.drift_backedges` back edges after the last lane
//! left. The scheduler picks, among the groups whose next instruction can
//! issue, the one with the lane that issued least recently, so no runnable
//! group starves.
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

/// Loop iterations remembered for the no-progress test: (branch PC, lanes
/// that took it, fingerprint of their watched registers and predicates).
const FPS: usize = 8;

/// The state the no-progress test of a spinning back edge compares from
/// one iteration to the next (see [`spin_loops`]): registers (bit `r % 64`
/// of word `r / 64`) and predicates (bit `p`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Watch {
    regs: [u64; 4],
    preds: u64,
}

impl Watch {
    /// Every register and predicate (a loop too large to analyse).
    const ALL: Watch = Watch { regs: [u64::MAX; 4], preds: u64::MAX };

    fn has_reg(&self, r: u8) -> bool {
        self.regs[r as usize / 64] >> (r % 64) & 1 == 1
    }

    fn has_pred(&self, p: u8) -> bool {
        p < 64 && self.preds >> p & 1 == 1
    }

    /// Add register `r`; whether it was new.
    fn add_reg(&mut self, r: u8) -> bool {
        let new = !self.has_reg(r);
        self.regs[r as usize / 64] |= 1 << (r % 64);
        new
    }

    /// Add predicate `p`; whether it was new.
    fn add_pred(&mut self, p: u8) -> bool {
        let new = p < 64 && !self.has_pred(p);
        if p < 64 {
            self.preds |= 1 << p;
        }
        new
    }
}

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
    /// Scratch space for `select` (no allocation per issue check).
    gbuf: Vec<Group>,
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
            gbuf: Vec::new(),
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
        let all = self.live & !self.at_bar & !self.waiting();
        if all == 0 {
            return;
        }
        // Converged fast path: every runnable lane at one PC.
        let pc0 = self.pc[all.trailing_zeros() as usize];
        let mut m = all;
        let mut oldest = u64::MAX;
        while m != 0 {
            let l = m.trailing_zeros() as usize;
            if self.pc[l] != pc0 {
                break;
            }
            oldest = oldest.min(self.last[l]);
            m &= m - 1;
        }
        if m == 0 {
            out.push((pc0, all, oldest));
            return;
        }
        let mut m = all;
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
    let mut groups = std::mem::take(&mut lanes.gbuf);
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
    lanes.gbuf = groups;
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
    if let [e] = w.stack[..] {
        if e.mask == mask0 {
            // Neither diverged nor exited: every lane continues at `e.pc`.
            while m != 0 {
                let l = m.trailing_zeros() as usize;
                m &= m - 1;
                lanes.pc[l] = e.pc;
                lanes.last[l] = t;
            }
            first = Some(e.pc);
        }
    }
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
        // Loops whose exits do not depend on memory end on their own: they
        // never yield.
        let waiting = if took != 0 && c.deps[pc0 as usize].spin { lanes.waiting() } else { 0 };
        if waiting != 0 {
            // Only back edges without progress count: a lane that arrived at
            // a convergence barrier since the previous one (or with this
            // branch) starts the count anew.
            if waiting & !lanes.seen != 0 {
                lanes.progress();
            }
            lanes.seen = waiting;
            let fp = fingerprint(w, c, c.watch[pc0 as usize].as_ref().unwrap_or(&Watch::ALL), took);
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
            let its = &c.cfg.its;
            if lanes.spins >= its.yield_backedges || lanes.spins + lanes.drift >= its.drift_backedges {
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

/// A hash of the watched registers and predicates of `lanes` (the
/// no-progress test of a spinning loop: an iteration that changes none of
/// them has the hash of the previous one).
fn fingerprint(w: &Warp, c: &Ctx, watch: &Watch, lanes: u64) -> u64 {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
    let mix = |h: u64, v: u64| (h ^ v).wrapping_mul(K).rotate_left(29);
    let mut h = lanes;
    for (i, p) in w.preds.iter().enumerate() {
        if watch.has_pred(i as u8) {
            h = mix(h, p & lanes);
        }
    }
    for (r, col) in w.regs.chunks_exact(c.ws).enumerate() {
        if r > u8::MAX as usize || !watch.has_reg(r as u8) {
            continue;
        }
        let mut m = lanes;
        while m != 0 {
            let l = m.trailing_zeros() as usize;
            m &= m - 1;
            h = mix(h, col[l] as u64);
        }
    }
    h
}

/// For every instruction that is a backward branch whose loop may wait for
/// other lanes (a branch or exit of the loop depends on a value it reads
/// with `ld.global`, `ld.shared` or an atomic), the state its no-progress
/// test watches; `None` for every other instruction. Only the lanes of such
/// a loop can wait for a value other lanes write. The loop of a backward
/// branch at `i` to `t` is `t` and every instruction from which `i` can be
/// reached without passing `t` (the natural loop when `t` is its header).
///
/// The watched state is what decides whether the loop goes on: the guard
/// predicates of its branches and exits, then, transitively within the
/// loop, the sources (registers, address registers and predicates, guards
/// included) of every instruction that writes a watched register or
/// predicate. The results of the loop's memory reads and atomics are
/// watched too. A register the loop only accumulates or counts in is not.
pub(super) fn spin_loops(instrs: &[Instr]) -> Vec<Option<Watch>> {
    let n = instrs.len();
    let mut out = vec![None; n];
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
    let mut body = Vec::new();
    for (i, ins) in instrs.iter().enumerate() {
        if ins.op != Opcode::Bra || ins.target as usize > i {
            continue;
        }
        if budget == 0 {
            out[i] = Some(Watch::ALL);
            continue;
        }
        let t = ins.target;
        mark[t as usize] = i as u32;
        body.clear();
        body.push(t);
        stack.clear();
        if mark[i] != i as u32 {
            mark[i] = i as u32;
            stack.push(i as u32);
        }
        while let Some(x) = stack.pop() {
            budget = budget.saturating_sub(1);
            body.push(x);
            for &p in &preds[x as usize] {
                if mark[p as usize] != i as u32 {
                    mark[p as usize] = i as u32;
                    stack.push(p);
                }
            }
        }
        if !body.iter().any(|&x| reads(&instrs[x as usize])) {
            continue;
        }
        if budget == 0 {
            out[i] = Some(Watch::ALL);
            continue;
        }
        out[i] = watched(instrs, &body, &mut budget);
    }
    out
}

/// The watched state of the loop made of the instructions `body` (see
/// [`spin_loops`]), or `None` if none of its branches and exits depends on
/// a value it reads from memory: its trip count is then set by registers
/// when it starts, so it ends (or not) whatever other lanes do, and never
/// yields.
fn watched(instrs: &[Instr], body: &[u32], budget: &mut u64) -> Option<Watch> {
    let reads = |ins: &Instr| matches!(ins.op, Opcode::Ld(Space::Global | Space::Shared) | Opcode::Atom(..));
    let mut w = Watch::default();
    for &x in body {
        let ins = &instrs[x as usize];
        if matches!(ins.op, Opcode::Bra | Opcode::Exit) {
            if let Some((p, _)) = ins.guard {
                w.add_pred(p);
            }
        }
    }
    // What the branches and exits depend on.
    close(instrs, body, &mut w, budget);
    let mut from_memory = false;
    for &x in body {
        let ins = &instrs[x as usize];
        if reads(ins) {
            from_memory |= ins.dst_regs().any(|r| w.has_reg(r));
        }
    }
    if !from_memory {
        return None;
    }
    for &x in body {
        let ins = &instrs[x as usize];
        if reads(ins) {
            for r in ins.dst_regs() {
                w.add_reg(r);
            }
        }
    }
    close(instrs, body, &mut w, budget);
    Some(w)
}

/// Close `w` over the sources of what writes a watched value within the
/// loop `body` (registers and predicates only grow, so this ends). With
/// the analysis budget spent, `w` watches everything ([`Watch::ALL`]).
fn close(instrs: &[Instr], body: &[u32], w: &mut Watch, budget: &mut u64) {
    loop {
        let mut grew = false;
        for &x in body {
            *budget = budget.saturating_sub(1);
            let ins = &instrs[x as usize];
            let writes = ins.dst_regs().any(|r| w.has_reg(r)) || ins.dst_pred().is_some_and(|p| w.has_pred(p));
            if !writes {
                continue;
            }
            for r in ins.src_regs() {
                grew |= w.add_reg(r);
            }
            for p in ins.src_preds() {
                grew |= w.add_pred(p);
            }
        }
        if !grew {
            return;
        }
        if *budget == 0 {
            *w = Watch::ALL;
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::spin_loops;

    /// The backward branches whose loops may wait for other lanes (a branch
    /// or exit depends on a value they read from memory), by label of the
    /// branch target.
    fn spinning(src: &str) -> Vec<String> {
        let k = crate::gpu::assemble(src).unwrap();
        let s = spin_loops(&k.instrs);
        (0..k.instrs.len())
            .filter(|&i| s[i].is_some())
            .map(|i| k.label_at(k.instrs[i].target).unwrap_or("?").to_string())
            .collect()
    }

    #[test]
    fn loops_whose_exits_depend_on_memory_are_found() {
        // A loop in registers; a loop whose exit tests a load; an inner loop
        // with an atomic whose exit counts, and its outer loop: their trip
        // counts do not depend on memory, so neither may wait for others.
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
        assert_eq!(spinning(src), ["B"]);
        // When the inner loop's exit tests the atomic's result, it may wait,
        // and so may the outer loop, through it.
        let src = src.replace("setp.lt.u32 p0, r3, 4", "setp.lt.u32 p0, r4, 4");
        assert_eq!(spinning(&src), ["B", "IN", "OUT"]);
    }

    /// The watched registers and predicates of the first spinning loop.
    fn watch(src: &str) -> (Vec<u8>, Vec<u8>) {
        let k = crate::gpu::assemble(src).unwrap();
        let w = spin_loops(&k.instrs).into_iter().flatten().next().expect("a spinning loop");
        ((0..=255u8).filter(|&r| w.has_reg(r)).collect(), (0..64u8).filter(|&p| w.has_pred(p)).collect())
    }

    #[test]
    fn the_watch_holds_what_can_end_the_loop() {
        // A spin lock that counts its attempts: the exit depends on the
        // atomic's result (and its address), not on the count in r7.
        let spin = "
            .kernel k
            ld.param r0, [0]
            mov r7, 0
        LOCK:
            add r7, r7, 1
            atom.global.cas.b32 r3, [r0], 0, 1
            setp.ne.u32 p0, r3, 0
            @p0 bra LOCK
            st.global.u32 [r0+4], r7
        ";
        assert_eq!(watch(spin), (vec![0, 3], vec![0]));
        // A loop over a changing counter that reads memory: the counter and
        // its bound decide the exit, not the load, so the trip count is set
        // when the loop starts and the loop never waits for other lanes.
        let count = "
            .kernel k
            ld.param r0, [0]
            mov r3, %laneid
            mov r4, 0
        L:
            setp.ge.u32 p0, r4, r3
            @p0 bra D
            ld.global.u32 r7, [r0]
            add r5, r5, r7
            add r4, r4, 1
            bra L
        D:
            st.global.u32 [r0], r5
        ";
        assert!(spinning(count).is_empty());
        // When the exit also tests a value read from memory (a bounded
        // poll), the counter, its bound, the load's result and its address
        // are watched; the sum in r5 is not.
        let poll = count.replace("add r4, r4, 1", "add r4, r4, 1\n setp.eq.u32 p1, r7, 0\n @p1 bra D");
        assert_eq!(watch(&poll), (vec![0, 3, 4, 7], vec![0, 1]));
        // A value that feeds the exit through a chain of instructions and a
        // guarded write is watched, with the guard.
        let chain = "
            .kernel k
            ld.param r0, [0]
        L:
            ld.global.u32 r1, [r0]
            setp.eq.u32 p1, r9, 0
            @p1 add r2, r1, r8
            setp.ne.u32 p0, r2, 0
            @p0 bra L
        ";
        assert_eq!(watch(chain), (vec![0, 1, 2, 8, 9], vec![0, 1]));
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
