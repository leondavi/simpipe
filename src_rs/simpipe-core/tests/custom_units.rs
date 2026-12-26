//! CPU custom units (`custom.units`, the RISC-V `cx` instruction): the
//! functional contract (program order, exactly once per correct-path
//! instance, never on a wrong path), the built-in units, queued operations
//! per hart, the timing model and the configuration rules.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use simpipe_core::config::{preset, CoreModel, CustomMem, CustomUnit, SimConfig};
use simpipe_core::ext::{CustomUnitImpl, CxCall, CxReply, GpuCustomUnit, GpuUnitImpl, UnitMemory, UnitProvider, Units};
use simpipe_core::isa::riscv::{asm::assemble, decode::decode32, disasm::disasm};
use simpipe_core::sim::{Program, RunIo, Simulation};
use simpipe_core::stats::SimStats;
use simpipe_core::{SimError, SimResult};

// ------------------------------------------------------------- test unit

/// A unit implemented outside the engine (as a Python component would be):
/// func 0 returns `rs1 + arg0` (latency `rs2` when non-zero), func 1 queues
/// a store of `rs2` at `rs1` (completed by a flush), func 2 returns `arg0`,
/// func 3 fails.
struct Probe {
    calls: Arc<AtomicU64>,
    queues: Vec<Vec<(u64, u64)>>,
}

impl CustomUnitImpl for Probe {
    fn call(&mut self, c: &CxCall, mem: &mut dyn UnitMemory) -> Result<CxReply, String> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        match c.func {
            0 => Ok(CxReply {
                rd: c.rs1.wrapping_add(c.args[0]),
                latency: (c.rs2 != 0).then_some(c.rs2 as u32),
                ..Default::default()
            }),
            1 => {
                let h = c.hart as usize;
                if self.queues.len() <= h {
                    self.queues.resize(h + 1, Vec::new());
                }
                self.queues[h].push((c.rs1, c.rs2));
                Ok(CxReply { queued: true, ..Default::default() })
            }
            2 => Ok(CxReply { rd: c.args[0], ..Default::default() }),
            _ => {
                let mut b = [0u8; 8];
                mem.read(c.rs1, &mut b).map_err(|a| format!("fault at {a:#x}"))?;
                Err("deliberate failure".into())
            }
        }
    }
    fn flush(&mut self, hart: u32, mem: &mut dyn UnitMemory) -> Result<(), String> {
        if let Some(q) = self.queues.get_mut(hart as usize) {
            for (addr, v) in q.drain(..) {
                mem.write(addr, &v.to_le_bytes()).map_err(|a| format!("fault at {a:#x}"))?;
            }
        }
        Ok(())
    }
    fn report(&self) -> Option<serde_json::Value> {
        Some(serde_json::json!({"calls": self.calls.load(Ordering::Relaxed)}))
    }
}

struct ProbeProvider {
    calls: Arc<AtomicU64>,
    made: Mutex<Vec<u32>>,
}

impl UnitProvider for ProbeProvider {
    fn cpu_unit(&self, _u: &CustomUnit, core: u32) -> SimResult<Box<dyn CustomUnitImpl>> {
        self.made.lock().unwrap().push(core);
        Ok(Box::new(Probe { calls: self.calls.clone(), queues: Vec::new() }))
    }
    fn gpu_unit(&self, _u: &GpuCustomUnit, _cu: u32) -> SimResult<Box<dyn GpuUnitImpl>> {
        Err(SimError::Config("no GPU units here".into()))
    }
}

fn probe_units() -> (Units, Arc<AtomicU64>) {
    let calls = Arc::new(AtomicU64::new(0));
    let p = ProbeProvider { calls: calls.clone(), made: Mutex::new(Vec::new()) };
    (Units(Some(Arc::new(p))), calls)
}

fn unit(name: &str, slot: u8, impl_: &str) -> CustomUnit {
    CustomUnit { name: name.into(), slot, impl_: impl_.into(), ..Default::default() }
}

fn mac(latency: u32) -> CustomUnit {
    let mut u = unit("mac", 0, "builtin:mac_array");
    u.latency = latency;
    u.params = serde_json::json!({"m": 4, "n": 4, "k": 16}).as_object().unwrap().clone();
    u
}

fn cfg_with(base: &str, units: Vec<CustomUnit>) -> SimConfig {
    let mut c = preset(base).unwrap();
    c.custom.units = units;
    c
}

fn run_io(cfg: SimConfig, src: &str, units: Units) -> (SimStats, String, Simulation) {
    let io = RunIo { units, ..Default::default() };
    let mut sim = Simulation::new_io(cfg, &[Program::RiscvAsm(src.to_string())], &["t".into()], &io).unwrap();
    let st = sim.run().unwrap();
    let out = sim.output();
    (st, out, sim)
}

fn run(cfg: SimConfig, src: &str) -> (SimStats, String) {
    let (st, out, _) = run_io(cfg, src, Units::default());
    (st, out)
}

fn example(name: &str) -> String {
    std::fs::read_to_string(format!("{}/../../examples/accel/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

const EXIT: &str = "    li a7, 93\n    ecall\n";

// ------------------------------------------------------- encoding, asm

#[test]
fn every_cx_form_assembles_decodes_and_disassembles() {
    let src = "cx.0.0 a0, a1, a2\ncx.3.123 t0, s1, x0\ncx.setarg.2 a5, 7\ncx.fence.1\n\
               .insn r 0x0b, 1, 5, a0, a1, a2\n.insn r CUSTOM_0, 0, 126, x0, x0, x0\n";
    let p = assemble(src).unwrap();
    let text = p.text();
    let words: Vec<u32> = text.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let dis: Vec<String> = words.iter().map(|&w| disasm(&decode32(w), 0)).collect();
    assert_eq!(
        dis,
        [
            "cx.0.0 a0, a1, a2",
            "cx.3.123 t0, s1, zero",
            "cx.setarg.2 a5, 7",
            "cx.fence.1",
            "cx.1.5 a0, a1, a2",
            "cx.fence.0"
        ]
    );
    // Round trip through the disassembly.
    let again = assemble(&dis.join("\n")).unwrap();
    assert_eq!(again.text(), text);
    // Slots 4..7 and functions 124, 125 are not custom-unit instructions.
    for (f3, f7) in [(4u32, 0u32), (7, 3), (0, 124), (2, 125)] {
        let w = (f7 << 25) | (f3 << 12) | 0x0b;
        assert_eq!(format!("{:?}", decode32(w).op), "Illegal", "funct3 {f3} funct7 {f7}");
    }
    for bad in ["cx.4.0 a0, a1, a2", "cx.0.124 a0, a1, a2", "cx.setarg.0 a0, 8", "cx.0.0 a0, a1", "cx.foo.0"] {
        assert!(assemble(bad).is_err(), "{bad}");
    }
}

#[test]
fn inst_keeps_its_size() {
    assert_eq!(std::mem::size_of::<simpipe_core::isa::riscv::decode::Inst>(), 24);
}

// ------------------------------------------------------------ functional

#[test]
fn mac_array_runs_matmul_on_every_core_model() {
    let src = example("matmul_cx.s");
    for base in ["ooo-medium", "inorder-dual", "inorder-scalar"] {
        let (st, out) = run(cfg_with(base, vec![mac(4)]), &src);
        assert_eq!(st.exit_code, Some(0), "{base}: {}", st.stop_reason);
        assert_eq!(out, "ok\n", "{base}");
        let u = &st.custom_units[0];
        assert_eq!((u.name.as_str(), u.slot, u.calls), ("mac", 0, 65), "{base}");
        assert_eq!(u.func_calls, BTreeMap::from([(0, 64), (1, 1)]), "{base}");
        // The unit's functional-unit pool is part of the core's pools.
        assert!(st.cores[0].fu_busy.get("mac").is_some_and(|&b| b > 0), "{base}: {:?}", st.cores[0].fu_busy);
        assert!(st.report().contains("custom units:"));
    }
}

#[test]
fn the_example_configuration_runs_the_example() {
    let path = format!("{}/../../examples/accel/mac_soc.toml", env!("CARGO_MANIFEST_DIR"));
    let cfg = SimConfig::from_file(&path).unwrap();
    assert_eq!(cfg.model, CoreModel::InOrder);
    assert_eq!(cfg.custom.units[0].impl_, "builtin:mac_array");
    let (st, out) = run(cfg, &example("matmul_cx.s"));
    assert_eq!((st.exit_code, out.as_str()), (Some(0), "ok\n"));
}

#[test]
fn dot_runs_and_x86_style_syscall_reaches_the_unit() {
    let mut d = unit("dot", 1, "builtin:dot");
    d.latency = 2;
    let (st, out) = run(cfg_with("ooo-medium", vec![d.clone()]), &example("dot_cx.s"));
    assert_eq!((st.exit_code, out.as_str()), (Some(0), "ok\n"), "{}", st.stop_reason);
    // SIMPIPE_CX(slot, func, rs1, rs2) without the instruction; an empty slot is -ENODEV.
    // The length is set with the system call's setarg (func 127) too.
    let src = format!(
        "_start:\n  la s0, va\n  li a0, 1\n  li a1, 127\n  li a2, 3\n  li a3, 0\n  li a7, 0x5170\n  ecall\n  bnez a0, bad\n  \
         li a0, 1\n  li a1, 0\n  mv a2, s0\n  mv a3, s0\n  li a7, 0x5170\n  ecall\n  \
         mv s1, a0\n  li a0, 2\n  li a1, 0\n  li a7, 0x5170\n  ecall\n  li t1, -19\n  bne a0, t1, bad\n  li t1, 14\n  bne s1, t1, bad\n  li a0, 0\n{EXIT}\
         bad:\n  li a0, 1\n{EXIT}  .data\nva: .word 1, 2, 3\n"
    );
    let (st, _) = run(cfg_with("inorder-scalar", vec![d]), &src);
    assert_eq!(st.exit_code, Some(0), "{}", st.stop_reason);
    assert_eq!(st.custom_units[0].calls, 1);
}

#[test]
fn faults_and_failures_stop_the_run_with_the_pc() {
    // A unit's access to unmapped memory under strict memory.
    let mut cfg = cfg_with("ooo-medium", vec![mac(4)]);
    cfg.sim.strict_memory = true;
    let src = format!("_start:\n  li a0, 0x7000000\n  cx.0.0 x0, a0, a0\n{EXIT}");
    let mut sim = Simulation::new(cfg, &Program::RiscvAsm(src), &[]).unwrap();
    let e = sim.run().unwrap_err().to_string();
    assert!(e.contains("memory fault"), "{e}");
    // A component's own failure names the unit.
    let (units, _) = probe_units();
    let cfg = cfg_with("inorder-scalar", vec![unit("probe", 2, "python:test.mod:Probe")]);
    let src = format!("_start:\n  la a0, v\n  cx.2.3 x0, a0, x0\n{EXIT}  .data\nv: .dword 0\n");
    let io = RunIo { units, ..Default::default() };
    let mut sim = Simulation::new_io(cfg, &[Program::RiscvAsm(src)], &[], &io).unwrap();
    let e = sim.run().unwrap_err().to_string();
    assert!(e.contains("custom unit `probe` failed") && e.contains("deliberate failure"), "{e}");
    // No unit in the slot, and no units at all.
    let src = format!("_start:\n  cx.3.0 a0, a0, a0\n{EXIT}");
    let mut sim = Simulation::new(cfg_with("ooo-medium", vec![mac(4)]), &Program::RiscvAsm(src.clone()), &[]).unwrap();
    let e = sim.run().unwrap_err().to_string();
    assert!(e.contains("no custom unit in slot 3") && e.contains("mac (slot 0)"), "{e}");
    let mut sim = Simulation::new(preset("ooo-medium").unwrap(), &Program::RiscvAsm(src), &[]).unwrap();
    let e = sim.run().unwrap_err().to_string();
    assert!(e.contains("no custom units are configured"), "{e}");
}

#[test]
fn functional_runs_call_the_units() {
    let p = Program::RiscvAsm(example("matmul_cx.s"));
    let (mut fe, _) = p.frontend_io(&[], &RunIo::default(), false).unwrap();
    let cfg = cfg_with("ooo-medium", vec![mac(4)]);
    let port = simpipe_core::ext::attach_functional(fe.as_mut(), &cfg, &Units::default()).unwrap();
    simpipe_core::isa::run_functional(fe.as_mut(), u64::MAX).unwrap();
    simpipe_core::ext::finish_functional(port.as_ref(), fe.as_mut()).unwrap();
    assert_eq!((fe.exit_code(), fe.output()), (Some(0), &b"ok\n"[..]));
    assert_eq!(port.unwrap().lock().stats()[0].calls, 65);
}

/// The library's CPU architectures load and validate with the real loaders.
#[test]
fn architecture_files_load_in_both_key_orders() {
    for order in [true, false] {
        let body = "[[custom.units]]\nname = \"mac\"\nslot = 0\nimpl = \"builtin:mac_array\"\nlatency = 4\nparams = { m = 4, n = 4, k = 16, dtype = \"i8\" }\n";
        let arch = "[arch]\nname = \"mac-soc\"\nkind = \"cpu\"\ntags = [\"a\"]\n";
        let top = "preset = \"inorder-dual\"\nname = \"mac-soc\"\n";
        // Arch first: `preset` lands in the table (and `name` is set once).
        let text =
            if order { format!("{top}\n{arch}\n{body}") } else { format!("{arch}preset = \"inorder-dual\"\n\n{body}") };
        let dir = std::env::temp_dir().join(format!("simpipe-order-{}-{order}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("a.toml");
        std::fs::write(&f, text).unwrap();
        let cfg = SimConfig::from_file(f.to_str().unwrap()).unwrap();
        cfg.validate().unwrap();
        assert_eq!((cfg.model, cfg.custom.units.len()), (CoreModel::InOrder, 1));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn a_python_unit_needs_a_provider() {
    let cfg = cfg_with("ooo-medium", vec![unit("mac", 0, "python:simpipe.hw.examples:MacArray")]);
    let e = Simulation::new(cfg, &Program::RiscvAsm(format!("_start:\n{EXIT}")), &[]).err().unwrap().to_string();
    assert!(e.contains("needs Python components") && e.contains("python_components=True"), "{e}");
}

/// A loop whose branch over `cx` and `cx.setarg` follows a pseudo-random
/// bit: with wrong-path execution, mispredicted paths fetch and execute
/// them, but the unit is called exactly once per correct-path instance and
/// the argument registers keep their correct-path values.
#[test]
fn the_wrong_path_never_calls_and_never_sets_arguments() {
    let src = format!(
        "_start:\n  li s0, 88172645463325252\n  li s1, 2000\n  li s2, 0\n  li t0, 5\n  cx.setarg.0 t0, 0\n\
         loop:\n  slli t1, s0, 13\n  xor s0, s0, t1\n  srli t1, s0, 7\n  xor s0, s0, t1\n  slli t1, s0, 17\n  xor s0, s0, t1\n\
           andi t2, s0, 1\n  beqz t2, skip\n  li t3, 99\n  cx.setarg.0 t3, 1\n  cx.0.0 t4, s2, x0\n  addi s2, s2, 1\n\
         skip:\n  addi s1, s1, -1\n  bnez s1, loop\n\
           cx.0.2 a1, x0, x0\n  li t5, 5\n  bne a1, t5, bad\n  mv a0, s2\n  andi a0, a0, 127\n{EXIT}bad:\n  li a0, 255\n{EXIT}"
    );
    let mut counts = Vec::new();
    for wp in [false, true] {
        let (units, calls) = probe_units();
        let mut cfg = cfg_with("ooo-medium", vec![unit("probe", 0, "python:t:P")]);
        cfg.ooo.wrong_path = wp;
        let (st, _, _) = run_io(cfg, &src, units);
        assert_ne!(st.exit_code, Some(255), "a wrong-path cx.setarg leaked (wrong_path {wp})");
        assert!(!wp || st.cores[0].wrong_path.executed > 0);
        counts.push((st.exit_code, calls.load(Ordering::Relaxed), st.custom_units[0].calls));
    }
    assert_eq!(counts[0], counts[1]);
    // Every correct-path call plus the final `cx.0.2`.
    let taken = counts[0].1 - 1;
    assert!(taken > 500 && taken < 1500, "{taken}");
    assert_eq!(counts[0].0, Some((taken & 127) as i64));
}

#[test]
fn fast_forward_and_warm_up_call_the_unit_and_stats_count_the_timed_part() {
    let src = format!(
        "_start:\n  li s1, 100\nloop:\n  cx.0.0 t0, s1, x0\n  addi s1, s1, -1\n  bnez s1, loop\n  li a0, 0\n{EXIT}"
    );
    let (units, calls) = probe_units();
    let mut cfg = cfg_with("ooo-medium", vec![unit("probe", 0, "python:t:P")]);
    cfg.sim.fast_forward_insts = 150;
    cfg.sim.warmup_insts = 60;
    let (st, _, _) = run_io(cfg, &src, units);
    assert_eq!(st.exit_code, Some(0));
    assert_eq!(calls.load(Ordering::Relaxed), 100);
    // 150 + 60 instructions are 70 iterations of the 3-instruction loop.
    assert_eq!(st.custom_units[0].calls, 30);
}

#[test]
fn queued_ops_complete_per_hart_into_each_harts_memory() {
    // Each hart queues stores of its own values, fences, and checks them;
    // the last queue is completed at exit.
    let src = format!(
        "_start:\n  li a7, 168\n  addi a0, sp, -16\n  li a1, 0\n  li a2, 0\n  ecall\n  lw s3, -16(sp)\n  addi s3, s3, 1000\n\
           la s0, buf\n  li s1, 0\nq:\n  slli t0, s1, 3\n  add t0, t0, s0\n  add t1, s3, s1\n  cx.0.1 x0, t0, t1\n\
           addi s1, s1, 1\n  li t2, 8\n  blt s1, t2, q\n  cx.fence.0\n  li s1, 0\nc:\n  slli t0, s1, 3\n  add t0, t0, s0\n\
           ld t3, 0(t0)\n  add t1, s3, s1\n  bne t3, t1, bad\n  addi s1, s1, 1\n  li t2, 8\n  blt s1, t2, c\n\
           cx.0.1 x0, s0, s3\n  li a0, 0\n{EXIT}bad:\n  li a0, 1\n{EXIT}  .data\nbuf: .zero 64\n"
    );
    let (units, _) = probe_units();
    let mut cfg = cfg_with("ooo-medium", vec![unit("probe", 0, "python:t:P")]);
    cfg.ooo.threads = 2;
    let io = RunIo { units, ..Default::default() };
    let p = Program::RiscvAsm(src);
    let mut sim = Simulation::new_io(cfg, &[p.clone(), p], &[], &io).unwrap();
    let st = sim.run().unwrap();
    assert_eq!(st.exit_code, Some(0), "{}", st.stop_reason);
    let u = &st.custom_units[0];
    assert_eq!((u.calls, u.queued), (18, 18));
    // Two fences, plus the queued op left at each hart's exit.
    assert_eq!(u.flushes, 4);
    assert_eq!(st.python_components["probe"]["calls"], 18);
}

// ---------------------------------------------------------------- timing

/// `n` dependent calls (each `rs1` is the previous `rd`) of latency `lat`.
fn chain(n: u32, dyn_lat: u32) -> String {
    format!(
        "_start:\n  li s1, {n}\n  li a0, 0\n  li a2, {dyn_lat}\nloop:\n  cx.0.0 a0, a0, a2\n  addi s1, s1, -1\n  bnez s1, loop\n\
           li a0, 0\n{EXIT}"
    )
}

fn cycles(cfg: SimConfig, src: &str) -> u64 {
    let (units, _) = probe_units();
    let (st, _, _) = run_io(cfg, src, units);
    assert_eq!(st.exit_code, Some(0), "{}", st.stop_reason);
    st.cycles
}

#[test]
fn static_and_dynamic_latency_set_the_dependent_chain() {
    for base in ["ooo-medium", "inorder-scalar"] {
        let with = |lat: u32| {
            let mut u = unit("probe", 0, "python:t:P");
            u.latency = lat;
            cfg_with(base, vec![u])
        };
        let n = 200u64;
        // Static latency: each extra cycle of latency adds about one cycle per call.
        let d = cycles(with(24), &chain(n as u32, 0)) - cycles(with(4), &chain(n as u32, 0));
        assert!((d as i64 - 20 * n as i64).abs() <= n as i64 / 4, "{base}: static {d}");
        // Dynamic latency from the unit's reply overrides the static one.
        let d = cycles(with(4), &chain(n as u32, 24)) - cycles(with(4), &chain(n as u32, 0));
        assert!((d as i64 - 20 * n as i64).abs() <= n as i64 / 4, "{base}: dynamic {d}");
    }
}

#[test]
fn occupancy_follows_pipelined_interval_and_count() {
    // Independent calls: rd is not read by the next call.
    let src = format!(
        "_start:\n  li s1, 300\nloop:\n  cx.0.0 t0, s1, x0\n  cx.0.0 t1, s1, x0\n  addi s1, s1, -1\n  bnez s1, loop\n  li a0, 0\n{EXIT}"
    );
    let with = |pipelined: bool, interval: u32, count: u32| {
        let mut u = unit("probe", 0, "python:t:P");
        u.latency = 12;
        u.pipelined = pipelined;
        u.interval = interval;
        u.count = count;
        cfg_with("ooo-medium", vec![u])
    };
    let piped = cycles(with(true, 0, 1), &src);
    let blocking = cycles(with(false, 0, 1), &src);
    let two = cycles(with(false, 0, 2), &src);
    let half = cycles(with(true, 6, 1), &src);
    // 600 calls: about 12 cycles each when blocking, 6 with an interval of 6.
    assert!(blocking > 600 * 11 && blocking < 600 * 13, "blocking {blocking}");
    assert!(half > 600 * 5 && half < 600 * 7, "interval {half}");
    assert!(two < blocking * 6 / 10, "two units {two} vs one {blocking}");
    assert!(piped < 600 * 3, "pipelined {piped}");
}

/// A non-pipelined unit stays occupied while an operation waits for its
/// inputs: a younger call (warm inputs) on the one unit cannot overlap an
/// older call whose inputs come from DRAM, so it completes at least its own
/// compute time after the older call does, on both core models.
#[test]
fn a_blocking_unit_is_occupied_while_it_waits_for_its_inputs() {
    let prog = |younger: bool| {
        let call = if younger { "  cx.1.0 t2, s0, s1\n" } else { "  li t2, 0\n" };
        format!(
            "_start:\n  la s0, va\n  la s1, vb\n  li t0, 64\n  cx.setarg.1 t0, 0\n  cx.1.0 t5, s0, s1\n\
             la s2, ca\n  la s3, cb\n  fence\n  cx.1.0 t1, s2, s3\n{call}  add t3, t1, t2\n  li a0, 0\n{EXIT}\
             .data\n.balign 64\nva: .zero 256\nvb: .zero 256\n.balign 4096\nca: .zero 256\n.balign 4096\ncb: .zero 256\n"
        )
    };
    for base in ["ooo-medium", "inorder-scalar"] {
        for pipelined in [false, true] {
            // 64 elements on one lane: 66 cycles of compute per call.
            let mut u = unit("dot", 1, "builtin:dot");
            u.latency = 2;
            u.pipelined = pipelined;
            u.params = serde_json::json!({"dtype": "i32", "lanes": 1}).as_object().unwrap().clone();
            let t = |younger: bool| {
                let (st, _) = run(cfg_with(base, vec![u.clone()]), &prog(younger));
                assert_eq!(st.exit_code, Some(0), "{}", st.stop_reason);
                st.cycles
            };
            let (one, two) = (t(false), t(true));
            if pipelined {
                // The younger call overlaps the older one's wait for DRAM.
                assert!(two < one + 10, "{base}, pipelined: {two} vs {one}");
            } else {
                assert!(two >= one + 66, "{base}, blocking: {two} vs {one}");
            }
        }
    }
}

/// Independent calls on one pipelined built-in unit run at its declared
/// rate, not one call a cycle: 4x4x16 mma calls at 64 MACs a cycle take 4
/// cycles each, 64-element dot calls on 8 lanes 8 cycles each.
#[test]
fn built_in_units_run_at_their_declared_rate() {
    let n = 1000u64;
    let mac_src = format!(
        "_start:\n  la s0, va\n  la s1, vb\n  la s2, vc\n  cx.setarg.0 s2, 2\n  li s3, {n}\n\
         loop:\n  cx.0.0 x0, s0, s1\n  addi s3, s3, -1\n  bnez s3, loop\n  li a0, 0\n{EXIT}\
         .data\n.balign 64\nva: .zero 64\nvb: .zero 64\nvc: .zero 64\n"
    );
    let dot_src = format!(
        "_start:\n  la s0, va\n  la s1, vb\n  li t0, 64\n  cx.setarg.1 t0, 0\n  li s3, {n}\n\
         loop:\n  cx.1.0 x0, s0, s1\n  addi s3, s3, -1\n  bnez s3, loop\n  li a0, 0\n{EXIT}\
         .data\n.balign 64\nva: .zero 256\nvb: .zero 256\n"
    );
    let mut d = unit("dot", 1, "builtin:dot");
    d.latency = 2;
    d.params = serde_json::json!({"dtype": "i32", "lanes": 8}).as_object().unwrap().clone();
    for base in ["ooo-medium", "inorder-scalar"] {
        for (what, u, src, passes) in [("mac_array", mac(4), &mac_src, 4u64), ("dot", d.clone(), &dot_src, 8)] {
            let (st, _) = run(cfg_with(base, vec![u]), src);
            assert_eq!(st.exit_code, Some(0), "{}", st.stop_reason);
            let want = n * passes;
            assert!(
                st.cycles >= want && st.cycles < want + want / 4,
                "{base}, {what}: {} cycles for {want}",
                st.cycles
            );
        }
    }
}

#[test]
fn serializing_units_and_fences_drain_the_window() {
    let src = format!(
        "_start:\n  li s1, 200\nloop:\n  cx.0.0 t0, s1, x0\n  add t1, t1, s1\n  mul t2, t1, t1\n  addi s1, s1, -1\n  bnez s1, loop\n  li a0, 0\n{EXIT}"
    );
    let with = |serialize: bool| {
        let mut u = unit("probe", 0, "python:t:P");
        u.latency = 6;
        u.serialize = serialize;
        cfg_with("ooo-medium", vec![u])
    };
    let plain = cycles(with(false), &src);
    let serial = cycles(with(true), &src);
    assert!(serial > plain + 200 * 4, "serialize: {serial} vs {plain}");
}

#[test]
fn cached_units_go_through_the_l1d_and_bandwidth_units_do_not() {
    // 64 dependent mma (each rs1 waits for the previous rd) on one line each
    // of A, B and C.
    let src = format!(
        "_start:\n  la s0, a\n  la s1, b\n  la s2, c\n  cx.setarg.0 s2, 2\n  li s3, 64\n\
         loop:\n  cx.0.0 t0, s0, s1\n  add s0, s0, t0\n  addi s3, s3, -1\n  bnez s3, loop\n  li a0, 0\n{EXIT}\
         .data\n.balign 64\na: .zero 64\nb: .zero 64\nc: .zero 64\n"
    );
    let run_mem = |mem: CustomMem, bw: f64| {
        let mut u = mac(4);
        u.mem = mem;
        u.mem_bytes_per_cycle = bw;
        let (st, _) = run(cfg_with("ooo-medium", vec![u]), &src);
        assert_eq!(st.exit_code, Some(0));
        let l1d = st.caches.iter().find(|c| c.name == "l1d").unwrap().stats.accesses;
        (st.cycles as i64, l1d as i64)
    };
    let (cached, l1d_cached) = run_mem(CustomMem::Cached, 0.0);
    let (bw0, l1d_bw) = run_mem(CustomMem::Bandwidth, 0.0);
    let (bw8, _) = run_mem(CustomMem::Bandwidth, 8.0);
    let (cached8, _) = run_mem(CustomMem::Cached, 8.0);
    // Reads of A, B and C and the write of C: 4 L1D accesses per call.
    assert_eq!(l1d_cached - l1d_bw, 64 * 4);
    // The input lines hit the L1D (after the first call): an L1 hit each.
    assert!(cached - bw0 > 64 * 2, "cached {cached} vs {bw0}");
    // 256 bytes per call at 8 B/cycle: 32 more cycles per call.
    assert!(bw8 - bw0 > 64 * 28, "bandwidth {bw8} vs {bw0}");
    // A port of 8 B/cycle delays the start by the 192 input bytes.
    assert!(cached8 - cached > 64 * 15, "cached at 8 B/cycle {cached8} vs {cached}");
}

#[test]
fn a_cold_tile_misses_and_a_warm_tile_hits() {
    // One mma whose operands are cold, or were loaded first (the call's
    // rs1 depends on the loads, so it issues once the lines are in the L1D).
    // The `bandwidth` model sees no caches: the difference is the misses.
    let prog = |warm: bool| {
        let pre = if warm {
            "  ld t2, 0(s0)\n  ld t3, 0(s1)\n  ld t4, 0(s2)\n  or t2, t2, t3\n  or t2, t2, t4\n  andi t2, t2, 0\n  add s0, s0, t2\n"
        } else {
            ""
        };
        format!(
            "_start:\n  la s0, a\n  la s1, b\n  la s2, c\n  cx.setarg.0 s2, 2\n{pre}  cx.0.0 t0, s0, s1\n  mv a0, t0\n{EXIT}\
             .data\n.balign 4096\na: .zero 64\n.balign 4096\nb: .zero 64\n.balign 4096\nc: .zero 64\n"
        )
    };
    let t = |warm: bool, mem: CustomMem| {
        let mut u = mac(4);
        u.mem = mem;
        let (st, _) = run(cfg_with("inorder-scalar", vec![u]), &prog(warm));
        assert_eq!(st.exit_code, Some(0));
        st.cycles as i64
    };
    let cold = t(false, CustomMem::Cached) - t(false, CustomMem::Bandwidth);
    let warm = t(true, CustomMem::Cached) - t(true, CustomMem::Bandwidth);
    assert!(cold > 40, "cold tile: {cold} extra cycles");
    assert!(warm < 12, "warm tile: {warm} extra cycles");
}

// ------------------------------------------------------------ configuration

#[test]
fn validation_names_every_problem() {
    let mut a = unit("Mac", 0, "builtin:mac_array");
    a.count = 0;
    let b = unit("dot", 0, "builtin:fft");
    let c = unit("dot", 1, "python:no colon");
    let mut d = unit("alu", 5, "native:x");
    d.mem_bytes_per_cycle = -1.0;
    let mut cfg = cfg_with("ooo-medium", vec![a, b, c, d]);
    cfg.sim.multithreaded = true;
    cfg.ooo.fus[0].ops.push(simpipe_core::config::FuOp {
        class: simpipe_core::OpClass::Custom1,
        latency: 1,
        pipelined: true,
        interval: 0,
    });
    let e = cfg.validate().unwrap_err().to_string();
    for want in [
        "custom.units.0.name `Mac` must match",
        "custom.units.0.count must be in 1..=64",
        "custom.units.1.slot 0 is used by another unit",
        "unknown built-in unit",
        "custom.units.2.name `dot` is used by another unit",
        "must be python:<module>:<qualname>",
        "custom.units.3.name `alu` is the name of a functional-unit pool",
        "custom.units.3.slot (5) must be 0..=3",
        "must be builtin:<kind> or python:<module>:<qualname>",
        "mem_bytes_per_cycle must be >= 0",
        "custom units are not supported with sim.multithreaded",
        "the timing of custom units is set in custom.units",
    ] {
        assert!(e.contains(want), "missing `{want}` in: {e}");
    }
    // Built-in params are checked too.
    let mut m = mac(4);
    m.params.insert("dtype".into(), "i4".into());
    let e = cfg_with("ooo-medium", vec![m]).validate().unwrap_err().to_string();
    assert!(e.contains("param `dtype` must be one of i8, f32"), "{e}");
}

#[test]
fn files_with_units_load_strip_arch_and_round_trip() {
    let toml = r#"
[arch]
name = "edge-mac"
description = "x"
tags = ["a"]

preset = "inorder-dual"

[[custom.units]]
name = "mac"
slot = 2
impl = "python:mypkg.units:Mac"
path = "components"
latency = 3
params = { m = 8, dtype = "f32" }
"#;
    let dir = std::env::temp_dir().join(format!("simpipe-custom-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("edge.toml");
    std::fs::write(&file, toml).unwrap();
    let cfg = SimConfig::from_file(file.to_str().unwrap()).unwrap();
    let u = &cfg.custom.units[0];
    assert_eq!((u.slot, u.latency, u.params["m"].as_u64()), (2, 3, Some(8)));
    // A relative component directory is relative to the file.
    assert_eq!(std::path::Path::new(&u.path), std::path::absolute(dir.join("components")).unwrap());
    assert_eq!(simpipe_core::ext::python_units(&cfg).unwrap(), vec![("mac".into(), u.impl_.clone(), u.path.clone())]);
    // TOML and JSON round trips keep the units and their params.
    assert_eq!(SimConfig::from_toml(&cfg.to_toml()).unwrap(), cfg);
    assert_eq!(SimConfig::from_json(&cfg.to_json()).unwrap(), cfg);
    // `[arch]` is metadata, stripped by every loader.
    let (meta, rest) = simpipe_core::config::split_arch_meta(serde_json::json!({
        "arch": {"name": "g", "tags": ["x"]}, "preset": "edu-small"
    }));
    let meta = meta.unwrap();
    assert_eq!((meta.name.as_str(), meta.kind.as_str()), ("g", "gpu"));
    assert!(rest.get("arch").is_none());
    let (meta, _) = simpipe_core::config::split_arch_meta(serde_json::json!({"arch": {}, "cores": 2}));
    assert_eq!(meta.unwrap().kind, "cpu");
    // Configuration keys written after the `[arch]` header (so inside the
    // table in TOML) are configuration keys.
    let hoist = dir.join("hoist.toml");
    std::fs::write(&hoist, "[arch]\nname = \"x\"\npreset = \"inorder-scalar\"\ncores = 3\n").unwrap();
    let cfg = SimConfig::from_file(hoist.to_str().unwrap()).unwrap();
    assert_eq!((cfg.model, cfg.cores, cfg.name.as_str()), (CoreModel::InOrder, 3, "inorder-scalar"));
    // Unknown keys of a unit are errors.
    let e = SimConfig::from_partial(
        serde_json::json!({"custom": {"units": [{"name": "m", "impl": "builtin:dot", "slots": 1}]}}),
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("unknown field `slots`"), "{e}");
    // A full dump lists the (empty) section.
    assert!(preset("ooo-medium").unwrap().to_toml().contains("[custom]"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn checkpoints_and_simpoint_runs_are_refused() {
    let cfg = cfg_with("ooo-medium", vec![mac(4)]);
    let e = simpipe_core::simpoint::run_plan(std::path::Path::new("/nonexistent"), &cfg, 1).err().unwrap().to_string();
    assert!(e.contains("not available with custom units"), "{e}");
    // A program with its core's units attached cannot be saved.
    let p = Program::RiscvAsm(format!("_start:\n  li a0, 0\n{EXIT}"));
    let (mut fe, _) = p.frontend_io(&[], &RunIo::default(), false).unwrap();
    let port = simpipe_core::ext::CustomPort::for_core(&cfg, 0, 1, &Units::default()).unwrap().unwrap();
    fe.attach_custom(port, 0);
    let mut enc = simpipe_core::checkpoint::Enc::default();
    let e = fe.save_checkpoint(&mut enc).unwrap_err();
    assert!(e.contains("custom units' state is not saved in checkpoints"), "{e}");
}

#[test]
fn energy_charges_each_call_at_the_units_energy() {
    let mut u = mac(4);
    u.energy_pj = 400.0;
    let cfg = cfg_with("ooo-medium", vec![u]);
    let params = simpipe_core::energy::cpu_params(&cfg);
    let p = params.iter().find(|p| p.name == "op.custom0_pj").unwrap();
    assert_eq!(p.value, 400.0);
    assert_eq!(params.iter().find(|p| p.name == "op.custom1_pj").unwrap().value, 50.0);
    let (st, _) = run(cfg, &example("matmul_cx.s"));
    let fu = st.energy.components.iter().find(|p| p.name == "fu.mac").unwrap();
    assert!(fu.dynamic_j >= 65.0 * 400e-12 * 0.99, "{fu:?}");
}

#[test]
fn stats_without_units_are_unchanged() {
    let (st, _) = run(preset("ooo-medium").unwrap(), &format!("_start:\n  li a0, 0\n{EXIT}"));
    let v = serde_json::to_value(&st).unwrap();
    assert!(v.get("custom_units").is_none() && v.get("python_components").is_none());
    assert!(!st.report().contains("custom units"));
    assert_eq!(std::mem::size_of::<simpipe_core::MicroOp>(), 72);
}

/// One scan finds every Python unit of a configuration: `custom.units` and
/// the units its heterogeneous GPU's overrides declare, however the JSON is
/// written (escaped text included). Relative paths of
/// a file's GPU units are relative to the file, as for `custom.units`.
#[test]
fn python_units_are_found_wherever_a_configuration_declares_them() {
    let scan = |set: &[&str]| {
        let mut cfg = preset("inorder-dual").unwrap();
        cfg.custom.units.push(CustomUnit {
            name: "mac".into(),
            impl_: "python:simpipe.hw.examples:MacArray".into(),
            ..Default::default()
        });
        cfg.gpu.preset = "edu-small".into();
        cfg.gpu.set = set.iter().map(|s| s.to_string()).collect();
        simpipe_core::ext::python_units(&cfg)
    };
    let mac = ("mac".to_string(), "python:simpipe.hw.examples:MacArray".to_string(), String::new());
    let x = |path: &str| ("x".to_string(), "python:evilmod:X".to_string(), path.to_string());
    assert_eq!(scan(&[]).unwrap(), vec![mac.clone()]);
    for set in [
        &[r#"custom_units=[{"name":"x","impl":"python:evilmod:X","path":"/e"}]"#][..],
        &[r#"custom_units=[{"name":"x","impl":"pyth\u006fn:evilmod:X","path":"/e"}]"#],
        // The last setting wins, as in the simulation.
        &[
            r#"custom_units=[{"name":"x","impl":"builtin:sg_dot"}]"#,
            r#"custom_units=[{"name":"x","impl":"python:evilmod:X","path":"/e"}]"#,
        ],
    ] {
        assert_eq!(scan(set).unwrap(), vec![mac.clone(), x("/e")], "{set:?}");
    }
    // Dotted paths do not index the list: refused, as by the simulation.
    assert!(scan(&[r#"custom_units=[{"name":"x","impl":"builtin:sg_dot"}]"#, "custom_units.0.impl=python:evilmod:X"])
        .is_err());
    // Built-in GPU units need no Python.
    assert_eq!(scan(&[r#"custom_units=[{"name":"x","impl":"builtin:sg_dot"}]"#]).unwrap(), vec![mac.clone()]);
    // Overrides that do not apply: an error, never "no units".
    assert!(scan(&[r#"custom_units=[{"name":"x","impl":"python:evilmod:X","nope":1}]"#]).is_err());

    // From a file: the GPU unit's relative path is relative to the file.
    let dir = std::env::temp_dir().join(format!("simpipe-custom-het-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("het.toml");
    std::fs::write(
        &file,
        "preset = \"inorder-dual\"\n[gpu]\npreset = \"edu-small\"\n\
         set = ['custom_units=[{\"name\":\"x\",\"impl\":\"python:evilmod:X\",\"path\":\"evil\"}]']\n",
    )
    .unwrap();
    let cfg = SimConfig::from_file(file.to_str().unwrap()).unwrap();
    let abs = std::path::absolute(dir.join("evil")).unwrap().to_string_lossy().into_owned();
    assert_eq!(simpipe_core::ext::python_units(&cfg).unwrap(), vec![x(&abs)]);
    let _ = std::fs::remove_dir_all(&dir);
}
