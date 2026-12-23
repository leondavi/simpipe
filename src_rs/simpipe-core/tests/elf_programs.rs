//! Runs externally compiled programs when available.
//! Set SIMPIPE_TEST_BIN_DIR to a directory containing `<name>.rv64` ELF files.
use simpipe_core::isa::riscv::RiscvFrontend;
use simpipe_core::isa::{run_functional, Frontend};
use simpipe_core::loader::load_elf;
use simpipe_core::mem::GuestMemory;

fn run(name: &str) -> Option<(i64, String, u64)> {
    let dir = std::env::var("SIMPIPE_TEST_BIN_DIR").ok()?;
    let data = std::fs::read(format!("{dir}/{name}.rv64")).ok()?;
    let mut mem = GuestMemory::new();
    let img = load_elf(&data, &mut mem).unwrap();
    let mut fe = RiscvFrontend::new(mem, &img, &[name.to_string()], &[]).unwrap();
    let n = run_functional(&mut fe, 2_000_000_000).unwrap_or_else(|e| panic!("{name}: {e} at pc {:x}", fe.pc));
    Some((fe.exit_code().expect("program did not exit"), String::from_utf8_lossy(fe.output()).into_owned(), n))
}

#[test]
fn hello() {
    if let Some((code, out, _)) = run("hello") {
        assert_eq!(code, 0);
        assert_eq!(out, "Hello from simpipe! argc=1 argv[0]=hello\n");
    }
}

#[test]
fn bench_mix() {
    if let Some((code, out, n)) = run("bench_mix") {
        eprintln!("bench_mix: {n} instructions");
        assert_eq!(out, "isum=134377602887 dsum=4759.670020 chase=22176209 hash=93aeaac2\n");
        assert_eq!(code, 66);
    }
}

/// Every bundled benchmark (both ISAs) must pass its own self-check: exit
/// code 0, and for CoreMark the reference CRCs of a 2K performance run. Its
/// "Errors detected" line refers only to CoreMark's 10-second minimum-runtime
/// rule for official scores, so it is not treated as a failure here.
#[test]
fn bundled_benchmarks_pass_their_self_checks() {
    use simpipe_core::sim::Program;
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/bin");
    let mut ran = 0;
    for isa in ["riscv", "x86"] {
        let mut names: Vec<_> = std::fs::read_dir(format!("{root}/{isa}"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.is_file())
            .collect();
        names.sort();
        for path in names {
            let p = path.to_str().unwrap();
            let prog = Program::from_file(p).unwrap();
            let (mut fe, _) = prog.frontend(&["bench".to_string()], &[], false).unwrap();
            run_functional(fe.as_mut(), 2_000_000_000).unwrap_or_else(|e| panic!("{p}: {e}"));
            assert_eq!(fe.exit_code(), Some(0), "{p} failed its self-check");
            if p.ends_with("coremark") {
                let out = String::from_utf8_lossy(fe.output()).into_owned();
                for crc in ["seedcrc          : 0xe9f5", "[0]crclist       : 0xe714", "[0]crcmatrix     : 0x1fd7"] {
                    assert!(out.contains(crc), "{p}: missing `{crc}` in\n{out}");
                }
                assert!(out.contains("[0]crcstate      : 0x8e3a"), "{p}: wrong crcstate in\n{out}");
            }
            ran += 1;
        }
    }
    assert!(ran >= 38, "only {ran} bundled programs found");
}
