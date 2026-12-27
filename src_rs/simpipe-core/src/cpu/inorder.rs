//! Multithreaded in-order pipeline — the original simpipe model, rebuilt.
//!
//! * Fine-grained multithreading with selectable thread policies
//!   (RR / EVENT / COARSE / ICOUNT).
//! * Per-thread fetch queues fed by a shared fetch port with configurable
//!   fetch width, extra fetch delay and L1I accesses (through a fetch line
//!   buffer: a fetch group in the line fetched last does not read the L1I).
//! * In-order issue (optionally superscalar) with a per-register scoreboard,
//!   optional bypass network and functional-unit structural hazards.
//! * Configurable execute depth; branches resolve at a configurable stage;
//!   optional branch prediction (otherwise every taken branch flushes).

use std::collections::VecDeque;

use crate::bpred::{BranchUnit, Outcome};
use crate::config::{InOrderConfig, ThreadPolicy};
use crate::cpu::{covers, overlaps, CoreMemPorts, FuTable, HwThreadRun, HwThreadState, ThreadCtx};
use crate::mem::MemSystem;
use crate::pipeview::PipeView;
use crate::stats::{CoreActivity, CoreStats, PcProfile, ThreadStats};
use crate::types::*;

mod inspect;

#[derive(Clone)]
struct FEntry {
    uop: MicroOp,
    fetch_cycle: Cycle,
    ready: Cycle,
    mispredicted: bool,
}

struct HwThread {
    ctx: ThreadCtx,
    fq: VecDeque<FEntry>,
    /// Cycle at which each architectural register's value is available.
    sb: Vec<Cycle>,
    /// Register written by a load still in flight (for top-down attribution).
    sb_load: Vec<bool>,
    /// Top-down memory level (see `cpu::mem_level`) of the load that
    /// writes each register.
    sb_lvl: Vec<u8>,
    fetch_busy_until: Cycle,
    fetch_stall_until: Cycle,
    /// End of the refill after a mispredicted branch: fetch restarts at
    /// `fetch_stall_until` and its first instructions can issue one fetch
    /// latency later. Until then lost slots are bad speculation, as in the
    /// out-of-order core.
    badspec_until: Cycle,
    waiting_branch: bool,
    /// PC of the last mispredicted branch (charged its recovery cycles in
    /// the per-PC profile).
    badspec_pc: Addr,
    last_commit: Cycle,
    /// Commit cycles of this thread's in-flight ops (monotonic per thread).
    commits: VecDeque<Cycle>,
    insts: u64,
    uops: u64,
    done: bool,
}

pub struct InOrderCore {
    pub cfg: InOrderConfig,
    pub core_id: u32,
    threads: Vec<HwThread>,
    pub ports: CoreMemPorts,
    pub bpred: BranchUnit,
    fus: FuTable,
    /// Scratch: the cache lines of a custom-unit operation.
    cx_lines: Vec<u64>,
    /// Stores still being written to the cache (the store buffer, shared by
    /// the hardware threads): completion cycle, address and size.
    store_buf: VecDeque<(Cycle, MemInfo)>,
    fetch_rr: usize,
    /// The fetch line buffer: the 64-byte line (in its thread's address
    /// space) the core fetched last. A fetch group in that line reads the
    /// buffer instead of the L1I, as in the out-of-order core. The buffer
    /// is shared by the hardware threads; lines carry their thread's address
    /// space, so a line of another process never matches.
    fetch_line: u64,
    /// The cycle `fetch_line` arrives in the buffer. Under `--multithreaded`
    /// another hardware thread may fetch the same line while the miss that
    /// fills it is still outstanding: it waits for the fill.
    fetch_line_ready: Cycle,
    cur: usize,
    /// COARSE: cycle at which `cur` became the issuing thread.
    cur_since: Cycle,
    /// COARSE: no thread issues before this cycle (thread-switch penalty).
    switch_until: Cycle,
    next_id: u64,
    pub pipeview: PipeView,
    pub stats: CoreStats,
    op_mix: [u64; OpClass::COUNT],
    profile: Option<crate::mem::guest::FastMap<Addr, crate::cpu::PcAcc>>,
    load_lat_acc: u64,
    /// Structure activity counters (lane histograms, occupancies).
    act: CoreActivity,
    /// Fetch-queue entries of all threads at the end of the last ticked
    /// cycle (repeated for skipped idle cycles).
    last_fq: u64,
    pub last_commit: Cycle,
    pub done: bool,
    /// The earliest commit cycle at the front of any thread's `commits`
    /// (`Cycle::MAX` if none): before it, no thread has one to retire.
    commit_min: Cycle,
}

/// Address-space offset of hardware thread `t`: bits 56..63, above guest
/// addresses (< 2^48) and the per-core offsets (bits 48..55).
fn thread_space(t: usize) -> u64 {
    (t as u64) << 56
}

#[inline]
fn in_space(m: MemInfo, space: u64) -> MemInfo {
    MemInfo { addr: m.addr.wrapping_add(space), ..m }
}

#[inline]
fn is_event(u: &MicroOp) -> bool {
    matches!(u.class, OpClass::Load | OpClass::Branch | OpClass::Jump | OpClass::IntMul | OpClass::IntDiv)
}

impl InOrderCore {
    pub fn new(
        core_id: u32,
        cfg: InOrderConfig,
        threads: Vec<ThreadCtx>,
        ports: CoreMemPorts,
        bpred: BranchUnit,
        pipeview_cap: usize,
        profile: bool,
    ) -> Self {
        let hw = threads
            .into_iter()
            .enumerate()
            .map(|(t, mut ctx)| {
                ctx.addr_space = thread_space(t);
                ctx
            })
            .map(|ctx| HwThread {
                ctx,
                fq: VecDeque::with_capacity(cfg.fetch_queue as usize + 8),
                sb: vec![0; MAX_ARCH_REGS],
                sb_load: vec![false; MAX_ARCH_REGS],
                sb_lvl: vec![0; MAX_ARCH_REGS],
                fetch_busy_until: 0,
                fetch_stall_until: 0,
                badspec_until: 0,
                waiting_branch: false,
                badspec_pc: 0,
                last_commit: 0,
                commits: VecDeque::new(),
                insts: 0,
                uops: 0,
                done: false,
            })
            .collect();
        InOrderCore {
            fus: FuTable::new(&cfg.fus),
            cx_lines: Vec::new(),
            store_buf: VecDeque::with_capacity(cfg.store_buffer as usize),
            threads: hw,
            fetch_rr: 0,
            fetch_line: u64::MAX,
            fetch_line_ready: 0,
            cur: 0,
            cur_since: 0,
            switch_until: 0,
            next_id: 0,
            pipeview: PipeView::new(pipeview_cap),
            stats: CoreStats { core: core_id, model: "inorder".into(), ..Default::default() },
            op_mix: [0; OpClass::COUNT],
            profile: if profile { Some(Default::default()) } else { None },
            load_lat_acc: 0,
            act: CoreActivity {
                fetch_hist: CoreActivity::hist(cfg.fetch_width),
                issue_hist: CoreActivity::hist(cfg.issue_width),
                ..Default::default()
            },
            last_fq: 0,
            last_commit: 0,
            done: false,
            commit_min: Cycle::MAX,
            core_id,
            cfg,
            ports,
            bpred,
        }
    }

    pub fn thread_ctx(&mut self, tid: usize) -> &mut ThreadCtx {
        &mut self.threads[tid].ctx
    }
    pub fn num_threads(&self) -> usize {
        self.threads.len()
    }

    /// Can the head of thread `t` issue at `now`?
    fn head_ready(&self, t: usize, now: Cycle) -> bool {
        let th = &self.threads[t];
        let Some(f) = th.fq.front() else { return false };
        if f.ready > now {
            return false;
        }
        if f.uop.src_iter().any(|r| th.sb[r as usize] > now) {
            return false;
        }
        if self.waw_until(t, &f.uop, now) > now {
            return false;
        }
        if f.uop.serialize && !th.commits.is_empty() {
            return false;
        }
        if self.mem_blocked(&f.uop, th.ctx.addr_space, now) {
            return false;
        }
        self.fus.next_free(f.uop.class) <= now
    }

    /// Earliest cycle at which `u` may issue without its result being
    /// overwritten by an older, still pending write of the same register
    /// (a write-after-write hazard: a slow load followed by a fast writer
    /// of its destination). The writer waits until its earliest possible
    /// result time is no earlier than the pending one.
    #[inline(always)]
    fn waw_until(&self, t: usize, u: &MicroOp, now: Cycle) -> Cycle {
        let th = &self.threads[t];
        // Every destination written by now: nothing pending (the common case).
        if u.dst_iter().all(|d| th.sb[d as usize] <= now) {
            return 0;
        }
        self.waw_pending(t, u, now)
    }

    #[inline(never)]
    fn waw_pending(&self, t: usize, u: &MicroOp, now: Cycle) -> Cycle {
        let th = &self.threads[t];
        let mut until = 0;
        let mut min_lat = None;
        for d in u.dst_iter() {
            let pending = th.sb[d as usize];
            // Written by now: nothing pending (the common case).
            if pending <= now {
                continue;
            }
            let lat = *min_lat.get_or_insert_with(|| {
                let mut l = self.fus.latency(u.class) as u64;
                if u.is_load() {
                    l += self.ports.l1d_latency as u64;
                }
                if !self.cfg.forwarding {
                    l = l.max(self.cfg.execute_stages.max(1) as u64);
                }
                l
            });
            until = until.max(pending.saturating_sub(lat));
        }
        until
    }

    /// A store cannot issue while every store-buffer entry still waits for
    /// its cache write (for example behind write-allocate misses).
    fn store_buffer_full(&self, now: Cycle) -> bool {
        self.store_buf.len() >= self.cfg.store_buffer.max(1) as usize && self.store_buf.iter().all(|&(t, _)| t > now)
    }

    /// Youngest store still in the store buffer that overlaps `m`:
    /// `Some(true)` if it covers the access (its data can be forwarded),
    /// `Some(false)` if it overlaps only partially, `None` if there is none.
    fn store_buffer_lookup(&self, m: MemInfo, now: Cycle) -> Option<bool> {
        self.store_buf
            .iter()
            .rev()
            .find(|&&(t, s)| t > now && overlaps(s.addr, s.size, m.addr, m.size))
            .map(|&(_, s)| covers(s.addr, s.size, m.addr, m.size))
    }

    /// Store-buffer conditions that hold `u` at issue: a store needs a free
    /// entry; fences and atomics wait until every buffered store has written
    /// the cache (as in the out-of-order core); a load partially overlapping
    /// a buffered store waits until that store has written the cache.
    fn mem_blocked(&self, u: &MicroOp, space: u64, now: Cycle) -> bool {
        match u.class {
            OpClass::Store => self.store_buffer_full(now),
            OpClass::Fence | OpClass::Atomic => self.store_buf.iter().any(|&(t, _)| t > now),
            OpClass::Load => u.mem.is_some_and(|m| self.store_buffer_lookup(in_space(m, space), now) == Some(false)),
            _ => false,
        }
    }

    /// The thread that issues this cycle under the thread policy. Readiness
    /// is checked only as far as the choice needs it (round robin, event and
    /// coarse look at the current thread and the next ready one after it),
    /// so the cost does not grow with threads that cannot issue.
    fn select_thread(&mut self, now: Cycle) -> Option<usize> {
        let n = self.threads.len();
        let cur = self.cur;
        let rr_from = |me: &Self| (1..=n).map(|k| (cur + k) % n).find(|&t| me.head_ready(t, now));
        let pick = match self.cfg.thread_policy {
            ThreadPolicy::Rr => rr_from(self),
            ThreadPolicy::Event => {
                let keep = self.threads[cur].fq.front().is_some_and(|f| is_event(&f.uop)) && self.head_ready(cur, now);
                if keep {
                    Some(cur)
                } else {
                    rr_from(self)
                }
            }
            ThreadPolicy::Coarse => {
                // Switch when the current thread stalls, or when its quantum
                // has expired and another thread is ready.
                let q = self.cfg.switch_quantum as u64;
                let expired = q > 0 && now >= self.cur_since + q;
                let ready_cur = self.head_ready(cur, now);
                match rr_from(self) {
                    Some(o) if !ready_cur || (expired && o != cur) => Some(o),
                    _ if ready_cur => Some(cur),
                    other => other,
                }
            }
            // Fewest instructions in flight. Ties favour the thread that
            // issued last, then the threads after it in order: with equal
            // counts ICOUNT keeps issuing from one thread, like COARSE.
            ThreadPolicy::Icount => (0..n)
                .filter(|&t| self.head_ready(t, now))
                .min_by_key(|&t| (self.threads[t].commits.len() + self.threads[t].fq.len(), (t + n - cur) % n)),
        };
        if let Some(p) = pick {
            if p != self.cur && self.cfg.thread_policy == ThreadPolicy::Coarse {
                // A thread switch drains the pipeline: the new thread issues
                // `switch_penalty` cycles later.
                self.cur = p;
                self.cur_since = now + self.cfg.switch_penalty as u64;
                if self.cfg.switch_penalty > 0 {
                    self.switch_until = self.cur_since;
                    return None;
                }
            }
            self.cur = p;
        }
        pick
    }

    fn issue(&mut self, now: Cycle, mem: &mut MemSystem) -> usize {
        if now < self.switch_until {
            return 0;
        }
        let Some(t) = self.select_thread(now) else { return 0 };
        let mut issued = 0;
        let stages = self.cfg.execute_stages.max(1) as u64;
        while issued < self.cfg.issue_width as usize {
            if !self.head_ready(t, now) {
                break;
            }
            let f = self.threads[t].fq.front().unwrap().clone();
            let u = f.uop;
            let Some((lat, unit)) = self.fus.try_issue(u.class, now) else { break };
            let mut complete = now + lat as u64;
            let mut mem_lat = 0;
            let mut lvl = 0u8;
            if let Some(m) = u.mem {
                // Addresses in this thread's private address space.
                let m = in_space(m, self.threads[t].ctx.addr_space);
                if u.class == OpClass::Prefetch {
                    // A software prefetch starts the line fill; nothing waits for it.
                    self.ports.load(mem, m.addr, u.pc, now + lat as u64);
                } else if u.class == OpClass::Load && self.store_buffer_lookup(m, now) == Some(true) {
                    // Forwarded from a buffered store, as fast as an L1 hit.
                    complete = now + lat as u64 + self.ports.l1d_latency as u64;
                    mem_lat = (complete - now) as u32;
                    self.load_lat_acc += complete - now;
                    self.stats.loads += 1;
                    self.stats.store_forwards += 1;
                    if let Some(p) = self.profile.as_mut() {
                        let e = p.entry(u.pc).or_default();
                        e.loads += 1;
                        e.load_lat += mem_lat as u64;
                    }
                } else if u.is_load() {
                    let (c, depth, levels) = if u.class == OpClass::Atomic {
                        self.ports.load_exclusive_depth(mem, m.addr, u.pc, now + lat as u64)
                    } else {
                        self.ports.load_depth(mem, m.addr, u.pc, now + lat as u64)
                    };
                    complete = c;
                    lvl = crate::cpu::mem_level(depth, levels) as u8;
                    if let Some(p) = self.profile.as_mut() {
                        let e = p.entry(u.pc).or_default();
                        e.loads += 1;
                        e.load_lat += complete - now;
                        e.miss(depth);
                    }
                    if u.class == OpClass::Atomic {
                        // The read-modify-write also writes the line.
                        self.ports.store(mem, m.addr, m.size as u32, u.pc, complete);
                    }
                    mem_lat = (complete - now) as u32;
                    self.load_lat_acc += complete - now;
                    self.stats.loads += 1;
                } else {
                    let done = match self.profile.as_mut() {
                        Some(p) => {
                            let (done, depth) =
                                self.ports.store_depth(mem, m.addr, m.size as u32, u.pc, now + lat as u64);
                            p.entry(u.pc).or_default().miss(depth);
                            done
                        }
                        None => self.ports.store(mem, m.addr, m.size as u32, u.pc, now + lat as u64),
                    };
                    self.store_buf.retain(|&(t, _)| t > now);
                    self.store_buf.push_back((done, m));
                    self.act.store_buffer_occ += done.saturating_sub(now);
                    self.stats.stores += 1;
                }
            } else {
                match u.class {
                    OpClass::Load | OpClass::Atomic => {
                        // Trace input without addresses: assume an L1 hit.
                        complete = now + lat as u64 + self.ports.l1d_latency as u64;
                        mem_lat = (complete - now) as u32;
                        self.load_lat_acc += complete - now;
                        self.stats.loads += 1;
                    }
                    OpClass::Store => self.stats.stores += 1,
                    OpClass::Custom0 | OpClass::Custom1 | OpClass::Custom2 | OpClass::Custom3 => {
                        complete = self.custom_issue(t, &u, unit, now, lat, mem);
                    }
                    _ => {}
                }
            }
            let avail = if self.cfg.forwarding { complete } else { complete.max(now + stages) };
            let th = &mut self.threads[t];
            th.fq.pop_front();
            for d in u.dst_iter() {
                th.sb[d as usize] = avail;
                th.sb_load[d as usize] = u.is_load();
                th.sb_lvl[d as usize] = lvl;
            }
            if self.cfg.branch_prediction && u.branch.is_some() && u.class.is_ctrl() {
                // With `update_at = commit` the predictor learns the outcome
                // when the branch resolves (in-order issue is program order).
                self.bpred.commit(t, u.pc);
            }
            if f.mispredicted {
                let resolve = now + self.cfg.branch_resolve_stage as u64;
                th.fetch_stall_until = resolve + self.cfg.mispredict_penalty as u64;
                th.badspec_until = th.fetch_stall_until + self.ports.l1i_latency as u64 + self.cfg.fetch_delay as u64;
                th.waiting_branch = false;
            }
            let commit = th.last_commit.max(complete).max(now + stages);
            th.last_commit = commit;
            th.commits.push_back(commit);
            // (A thread's commit cycles never decrease, so only a new front
            // can lower the minimum.)
            self.commit_min = self.commit_min.min(commit);
            th.uops += 1;
            if u.last_uop {
                th.insts += 1;
                // Live count: instruction limits and sampling read it.
                self.stats.insts += 1;
            }
            self.last_commit = self.last_commit.max(now);
            self.op_mix[u.class.idx()] += 1;
            if let Some(p) = self.profile.as_mut() {
                let e = p.entry(u.pc).or_default();
                if u.first_uop() {
                    e.count += 1;
                }
                if f.mispredicted {
                    e.mispredicts += 1;
                }
            }
            if self.pipeview.enabled() {
                let id = self.next_id;
                let resolve = now + self.cfg.branch_resolve_stage as u64;
                self.pipeview.push(
                    id,
                    self.threads[t].ctx.tid,
                    u.seq,
                    u.pc,
                    u.uop_idx,
                    u.class,
                    [f.fetch_cycle, f.ready, 0, now, complete, commit],
                    false,
                    f.mispredicted.then_some(resolve),
                    mem_lat,
                );
            }
            self.next_id += 1;
            issued += 1;
            // A serializing op or a taken control transfer ends the issue group.
            if u.serialize || u.branch.map(|b| b.taken).unwrap_or(false) {
                break;
            }
        }
        issued
    }

    fn fetch(&mut self, now: Cycle, mem: &mut MemSystem) -> usize {
        let n = self.threads.len();
        let fw = self.cfg.fetch_width.max(1) as usize;
        // Shared fetch port: pick the next thread (round robin) able to fetch.
        let mut chosen = None;
        for k in 1..=n {
            let t = (self.fetch_rr + k) % n;
            let th = &mut self.threads[t];
            if th.done || th.waiting_branch || now < th.fetch_stall_until || now < th.fetch_busy_until {
                continue;
            }
            if th.fq.len() + fw > self.cfg.fetch_queue as usize {
                continue;
            }
            if th.ctx.peek().is_none() {
                continue;
            }
            chosen = Some(t);
            break;
        }
        let Some(t) = chosen else { return 0 };
        self.fetch_rr = t;
        let block_bytes = (fw * 4) as u64;
        let first_pc = self.threads[t].ctx.peek().unwrap().pc;
        let line = first_pc >> 6;
        let addr = first_pc.wrapping_add(self.threads[t].ctx.addr_space);
        let t_line = if addr >> 6 == self.fetch_line {
            // In the line buffer, or on its way there: another hardware
            // thread's fetch may still be waiting for the miss that fills it.
            (now + self.ports.l1i_latency as u64).max(self.fetch_line_ready)
        } else {
            self.fetch_line = addr >> 6;
            self.fetch_line_ready = self.ports.fetch(mem, addr, now);
            self.fetch_line_ready
        };
        let ready = t_line.max(now + self.ports.l1i_latency as u64) + self.cfg.fetch_delay as u64;
        let block = first_pc / block_bytes;
        let th = &mut self.threads[t];
        let miss = t_line > now + self.ports.l1i_latency as u64;
        // The fetch pipeline accepts one request per cycle; an I-cache miss
        // (or the legacy blocking mode) holds the port until the data returns.
        th.fetch_busy_until = if miss || self.cfg.fetch_blocking { ready } else { now + 1 };
        if miss {
            self.stats.stalls.icache_stall += t_line - now - self.ports.l1i_latency as u64;
        }
        let mut macros = 0;
        let mut uops = 0;
        let mut prev_end = first_pc;
        while macros < fw {
            let Some(u) = th.ctx.peek() else { break };
            // One fetch block per cycle, within the cache line accessed above.
            if u.first_uop() && (u.pc / block_bytes != block || u.pc >> 6 != line || (macros > 0 && u.pc != prev_end)) {
                break;
            }
            let mut stop = false;
            loop {
                let u = th.ctx.pop().unwrap();
                let mut mispredicted = false;
                if let Some(b) = u.branch {
                    if u.class.is_ctrl() {
                        let (o, bubble) = if self.cfg.branch_prediction {
                            let p = self.bpred.predict(t, u.pc, u.pc + u.inst_bytes as u64, &b);
                            (p.outcome, p.bubble)
                        } else {
                            // No prediction: fetch goes on sequentially and
                            // every taken branch flushes (a misprediction).
                            // Conditional branches, returns and indirect
                            // jumps count in their categories; the rest are
                            // direct jumps and calls, always taken.
                            let st = &mut self.bpred.stats;
                            st.branches += 1;
                            let taken = b.taken as u64;
                            match b.kind {
                                BranchKind::Cond => {
                                    st.cond_branches += 1;
                                    st.cond_mispredicts += taken;
                                }
                                BranchKind::Return | BranchKind::ReturnCall => {
                                    st.returns += 1;
                                    st.return_mispredicts += taken;
                                }
                                BranchKind::Indirect | BranchKind::IndirectCall => {
                                    st.indirect += 1;
                                    st.indirect_mispredicts += taken;
                                }
                                BranchKind::Direct | BranchKind::Call => {}
                            }
                            if b.taken {
                                st.mispredicts += 1;
                                (Outcome::Mispredict, 0)
                            } else {
                                (Outcome::Correct, 0)
                            }
                        };
                        match o {
                            Outcome::Mispredict => {
                                mispredicted = true;
                                th.waiting_branch = true;
                                th.badspec_pc = u.pc;
                                stop = true;
                            }
                            Outcome::DecodeRedirect => {
                                // Redirected at decode: a frontend bubble,
                                // not a misprediction.
                                th.fetch_busy_until = th.fetch_busy_until.max(ready + 1);
                                stop = true;
                            }
                            Outcome::Correct => {
                                if b.taken {
                                    stop = true;
                                    // Target from the main BTB: the next
                                    // fetch starts `bubble` cycles late.
                                    th.fetch_busy_until = th.fetch_busy_until.max(now + 1 + bubble as u64);
                                }
                            }
                        }
                    }
                }
                prev_end = u.pc + u.inst_bytes as u64;
                let last = u.last_uop;
                th.fq.push_back(FEntry { uop: u, fetch_cycle: now, ready, mispredicted });
                uops += 1;
                if last {
                    break;
                }
                match th.ctx.peek() {
                    Some(n) if !n.first_uop() => continue,
                    _ => break,
                }
            }
            macros += 1;
            if stop {
                break;
            }
        }
        uops
    }

    /// Re-activate a core that drained because its streams hit a limit.
    pub fn resume(&mut self) {
        self.done = false;
        self.fetch_line = u64::MAX;
        for th in self.threads.iter_mut() {
            th.done = false;
        }
    }

    pub fn tick(&mut self, now: Cycle, mem: &mut MemSystem) -> bool {
        if self.done {
            return false;
        }
        if now >= self.commit_min {
            let mut first = Cycle::MAX;
            for th in self.threads.iter_mut() {
                while th.commits.front().is_some_and(|&c| c <= now) {
                    th.commits.pop_front();
                }
                if let Some(&c) = th.commits.front() {
                    first = first.min(c);
                }
            }
            self.commit_min = first;
        }
        let issued = self.issue(now, mem);
        let fetched = self.fetch(now, mem);
        self.account(now, issued, 1);
        // Issue popped `issued` entries, fetch pushed `fetched`.
        self.last_fq = self.last_fq + fetched as u64 - issued as u64;
        let a = &mut self.act;
        a.fetched += fetched as u64;
        a.issued += issued as u64;
        a.fetch_queue_occ += self.last_fq;
        CoreActivity::bump(&mut a.fetch_hist, fetched, 1);
        CoreActivity::bump(&mut a.issue_hist, issued, 1);
        let mut all_done = true;
        for th in self.threads.iter_mut() {
            if !th.done && th.fq.is_empty() && !th.waiting_branch && th.ctx.finished() {
                th.done = true;
            }
            all_done &= th.done;
        }
        if all_done && self.threads.iter().all(|t| t.commits.is_empty()) {
            self.done = true;
            let end = self.threads.iter().map(|t| t.last_commit).max().unwrap_or(now);
            self.stats.cycles = end.max(now) + 1;
        }
        issued + fetched > 0
    }

    fn account(&mut self, now: Cycle, issued: usize, k: u64) {
        if self.profile.is_some() {
            self.profile_stalls(now, issued, k);
        }
        let w = self.cfg.issue_width as u64;
        let td = &mut self.stats.topdown;
        td.slots += w * k;
        td.retiring += issued as u64 * k;
        let lost = (w - issued as u64) * k;
        if lost == 0 {
            return;
        }
        // Attribute lost slots to the most "advanced" reason among threads.
        let mut have_inst = false;
        let mut mem_wait = false;
        // Deepest memory level a waiting load comes from (4 = none).
        let mut lvl = 4u8;
        let mut sb_full = false;
        let mut serialize = false;
        let mut badspec = false;
        for (t, th) in self.threads.iter().enumerate() {
            if th.waiting_branch || Self::refilling(th, now) {
                badspec = true;
            }
            if let Some(f) = th.fq.front() {
                if f.ready <= now {
                    have_inst = true;
                    if let Some(l) = self.load_wait(t, &f.uop, now) {
                        mem_wait = true;
                        lvl = if lvl == 4 { l } else { lvl.max(l) };
                    }
                    // Waiting for the store buffer (a free entry, or a drain
                    // before a fence, atomic or partially overlapping load).
                    if self.mem_blocked(&f.uop, th.ctx.addr_space, now) {
                        mem_wait = true;
                        sb_full |= f.uop.class == OpClass::Store;
                    }
                    serialize |= f.uop.serialize && !th.commits.is_empty();
                }
            }
        }
        let td = &mut self.stats.topdown;
        if have_inst {
            if mem_wait {
                td.backend_memory += lost;
                match lvl {
                    0 => td.memory_l1 += lost,
                    1 => td.memory_l2 += lost,
                    2 => td.memory_l3 += lost,
                    3 => td.memory_dram += lost,
                    // Waiting for the store buffer.
                    _ => td.memory_store += lost,
                }
            } else {
                td.backend_core += lost;
            }
            if sb_full {
                self.stats.stalls.store_buffer_full += k;
            }
            if serialize {
                self.stats.stalls.serialize += k;
            }
        } else if badspec {
            td.bad_speculation += lost;
            self.stats.stalls.mispredict_recovery += k;
        } else {
            td.frontend_bound += lost;
            if issued == 0 {
                td.frontend_latency += lost;
            } else {
                td.frontend_bandwidth += lost;
            }
            self.stats.stalls.fetch_empty += k;
        }
    }

    /// Thread `th` is refilling after a mispredicted branch resolved: fetch
    /// has not restarted yet, or what it fetched since cannot issue before
    /// the fetch latency has passed (an I-cache miss beyond that is front
    /// end).
    #[inline]
    fn refilling(th: &HwThread, now: Cycle) -> bool {
        now < th.badspec_until && th.fq.front().is_none_or(|f| f.ready > now)
    }

    /// Deepest top-down memory level among the in-flight loads `u` waits
    /// for at `now`: those producing its sources, and those whose pending
    /// write of one of its destinations holds it (see `waw_until`).
    fn load_wait(&self, t: usize, u: &MicroOp, now: Cycle) -> Option<u8> {
        let th = &self.threads[t];
        let pending_load = u.dst_iter().any(|r| th.sb[r as usize] > now && th.sb_load[r as usize]);
        let waw = pending_load && self.waw_until(t, u, now) > now;
        let dsts = u.dst_iter().filter(|_| waw);
        let mut lvl = None;
        for r in u.src_iter().chain(dsts) {
            let r = r as usize;
            if th.sb[r] > now && th.sb_load[r] {
                lvl = Some(lvl.map_or(th.sb_lvl[r], |l: u8| l.max(th.sb_lvl[r])));
            }
        }
        lvl
    }

    /// Per-PC profile: charge `k` cycles to the head of every thread that
    /// is fetched but cannot issue (by cause: a load at the L1, L2, L3 or
    /// memory, the store buffer, or the core: operands, functional units,
    /// serialization), and the cycles a thread sits drained after a
    /// mispredicted branch resolved, until its refill ends, to that branch. A head that is ready but loses
    /// the issue slot to another thread is not stalled, and neither is the
    /// thread that issued this cycle.
    fn profile_stalls(&mut self, now: Cycle, issued: usize, k: u64) {
        let mut charges: Vec<(Addr, usize, bool)> = Vec::new();
        for (t, th) in self.threads.iter().enumerate() {
            // Drained behind a resolved misprediction, until the refill ends.
            if Self::refilling(th, now) {
                charges.push((th.badspec_pc, 0, true));
                continue;
            }
            let Some(f) = th.fq.front() else { continue };
            if f.ready > now || (issued > 0 && t == self.cur) || self.head_ready(t, now) {
                continue;
            }
            let cause = if let Some(l) = self.load_wait(t, &f.uop, now) {
                l as usize
            } else if self.mem_blocked(&f.uop, th.ctx.addr_space, now) {
                4
            } else {
                5
            };
            charges.push((f.uop.pc, cause, false));
        }
        let Some(p) = self.profile.as_mut() else { return };
        for &(pc, cause, badspec) in &charges {
            let a = p.entry(pc).or_default();
            if badspec {
                a.bad_spec += k;
            } else {
                a.stall += k;
                a.stall_by[cause] += k;
            }
        }
    }

    pub fn next_event(&self, now: Cycle) -> Cycle {
        let mut t = Cycle::MAX;
        if self.switch_until > now {
            t = self.switch_until;
        }
        for (i, th) in self.threads.iter().enumerate() {
            for c in [th.fetch_busy_until, th.fetch_stall_until, th.badspec_until] {
                if c > now {
                    t = t.min(c);
                }
            }
            if let Some(f) = th.fq.front() {
                if f.ready > now {
                    t = t.min(f.ready);
                }
                for r in f.uop.src_iter() {
                    let c = th.sb[r as usize];
                    if c > now {
                        t = t.min(c);
                    }
                }
                let w = self.waw_until(i, &f.uop, now);
                if w > now {
                    t = t.min(w);
                }
                let fu = self.fus.next_free(f.uop.class);
                if fu > now {
                    t = t.min(fu);
                }
            }
        }
        for th in &self.threads {
            if let Some(&c) = th.commits.front() {
                if c > now {
                    t = t.min(c);
                }
            }
        }
        if let Some(c) = self.store_buf.iter().map(|&(c, _)| c).filter(|&c| c > now).min() {
            t = t.min(c);
        }
        if t == Cycle::MAX && self.threads.iter().all(|th| th.done || th.ctx.waiting()) {
            // Idle until the scheduler gives a context a thread.
            return t;
        }
        if t == Cycle::MAX {
            now + 1
        } else {
            t
        }
    }

    pub fn skip_idle(&mut self, now: Cycle, k: u64) {
        if k > 0 && !self.done {
            self.account(now, 0, k);
            let a = &mut self.act;
            a.fetch_queue_occ += self.last_fq * k;
            CoreActivity::bump(&mut a.fetch_hist, 0, k);
            CoreActivity::bump(&mut a.issue_hist, 0, k);
        }
    }

    pub fn finalize(&mut self, cycles: Cycle) -> CoreStats {
        let mut s = self.stats.clone();
        if s.cycles == 0 {
            s.cycles = cycles;
        }
        s.bpred = self.bpred.stats.clone();
        s.insts = self.threads.iter().map(|t| t.insts).sum();
        s.uops = self.threads.iter().map(|t| t.uops).sum();
        s.threads = self
            .threads
            .iter()
            .map(|t| ThreadStats { tid: t.ctx.tid, insts: t.insts, uops: t.uops, exit_code: t.ctx.fe.exit_code() })
            .collect();
        s.op_mix = OpClass::ALL
            .iter()
            .filter(|c| self.op_mix[c.idx()] > 0)
            .map(|c| (c.name().to_string(), self.op_mix[c.idx()]))
            .collect();
        s.avg_load_latency = self.load_lat_acc as f64 / s.loads.max(1) as f64;
        s.fu_busy = self.fus.pools.iter().map(|p| (p.name.clone(), p.busy)).collect();
        let at = s.cycles;
        s.activity = CoreActivity {
            fu_unit_busy: self.fus.unit_busy(),
            fu_unit_ahead: self.fus.unit_ahead(at),
            store_buffer_ahead: self.store_buf.iter().map(|&(done, _)| done.saturating_sub(at)).sum(),
            ..self.act.clone()
        };
        s.finalize();
        s
    }

    pub fn profile(&self) -> Vec<PcProfile> {
        match &self.profile {
            Some(p) => p.iter().map(|(&pc, &a)| a.to_profile(pc)).collect(),
            None => vec![],
        }
    }

    /// Completion of custom-unit op `u` of thread `t` issued at `now` on
    /// functional unit `unit`: its dynamic timing from the frontend, or the
    /// static latency `lat`.
    #[cold]
    #[inline(never)]
    fn custom_issue(&mut self, t: usize, u: &MicroOp, unit: usize, now: Cycle, lat: u32, mem: &mut MemSystem) -> Cycle {
        let mut lines = std::mem::take(&mut self.cx_lines);
        let slot = u.class as u8 - OpClass::Custom0 as u8;
        let th = &self.threads[t];
        let complete = match th.ctx.fe.custom_timing(u.seq, slot, &mut lines) {
            Some(ti) => crate::cpu::custom_complete(
                &self.ports,
                &mut self.fus,
                mem,
                u.class,
                unit,
                &lines,
                ti,
                u.pc,
                th.ctx.addr_space,
                now,
            ),
            None => now + lat as u64,
        };
        self.cx_lines = lines;
        complete
    }

    pub fn threads_mut(&mut self) -> impl Iterator<Item = &mut ThreadCtx> {
        self.threads.iter_mut().map(|t| &mut t.ctx)
    }

    /// What each hardware thread is doing now (see [`HwThreadState`]).
    pub fn hw_threads(&self) -> Vec<HwThreadState> {
        self.threads
            .iter()
            .enumerate()
            .map(|(t, h)| HwThreadState {
                core: self.core_id,
                thread: t as u32,
                tid: h.ctx.tid,
                pc: h.ctx.fe.pc(),
                state: if h.done {
                    HwThreadRun::Done
                } else if h.ctx.waiting() && h.fq.is_empty() && h.commits.is_empty() {
                    HwThreadRun::Waiting
                } else if h.waiting_branch {
                    HwThreadRun::Recovering
                } else {
                    HwThreadRun::Active
                },
                insts: h.insts,
                fetch_queue: h.fq.len() as u32,
                ..Default::default()
            })
            .collect()
    }

    /// Disjoint borrows used by functional warm-up.
    pub fn warm_parts(&mut self) -> (&mut BranchUnit, Vec<&mut ThreadCtx>, CoreMemPorts) {
        (&mut self.bpred, self.threads.iter_mut().map(|t| &mut t.ctx).collect(), self.ports)
    }
}
