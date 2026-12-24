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
/// rule for official scores, so it is not treated as a failure here. They run
/// with strict memory and a 512 MiB limit, which none of them hits.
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
            // Strict memory: no benchmark touches a page it never mapped.
            fe.set_memory_protection(true, 512);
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

/// Runs a program bundled under `tests/data` to completion, with strict
/// memory: (exit code, output).
fn run_data(name: &str) -> (i64, String) {
    use simpipe_core::sim::Program;
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/").to_string() + name;
    let prog = Program::from_file(&path).unwrap();
    let (mut fe, _) = prog.frontend(&[name.to_string()], &[], false).unwrap();
    fe.set_memory_protection(true, 512);
    run_functional(fe.as_mut(), 200_000_000).unwrap_or_else(|e| panic!("{name}: {e}"));
    (fe.exit_code().expect("program did not exit"), String::from_utf8_lossy(fe.output()).into_owned())
}

/// musl's printf, strtod and strtold run on the x87 FPU, and fenv drives both
/// the x87 and the SSE state. The expected text was checked against exact
/// rational arithmetic (decimal conversions, long double rounding in each
/// mode) and against the RISC-V build of the same program.
#[test]
fn x86_libc_floating_point_on_the_x87() {
    let (code, out) = run_data("x87_libc.x86_64");
    let want = [
        "0.100000 1.000000e-01 0.1 0.10000000000000001 0x1.999999999999ap-4 0.1000000000000000055511151",
        "0.333333 3.333333e-01 0.333333 0.33333333333333331 0x1.5555555555555p-2 0.3333333333333333148296163",
        "3.141593 3.141593e+00 3.14159 3.1415926535897931 0x1.921fb54442d18p+1 3.1415926535897931159979635",
        "0.000000 1.000000e-300 1e-300 1e-300 0x1.56e1fc2f8f359p-997 0.0000000000000000000000000",
        "0.000000 4.940656e-324 4.94066e-324 4.9406564584124654e-324 0x1p-1074 0.0000000000000000000000000",
        "179769313486231570814527423731704356798070567525844996598917476803157260780028538760589558632766878171540458953514382464234321326889464182768467546703537516986049910576551282076245490090389328944075868508455133942304583236903222948165808559332123348274797826204144723168738177180919299881250404026184124858368.000000 1.797693e+308 1.79769e+308 1.7976931348623157e+308 0x1.fffffffffffffp+1023 179769313486231570814527423731704356798070567525844996598917476803157260780028538760589558632766878171540458953514382464234321326889464182768467546703537516986049910576551282076245490090389328944075868508455133942304583236903222948165808559332123348274797826204144723168738177180919299881250404026184124858368.0000000000000000000000000",
        "123456789.125000 1.234568e+08 1.23457e+08 123456789.125 0x1.d6f34548p+26 123456789.1250000000000000000000000",
        "99999999999999991611392.000000 1.000000e+23 1e+23 9.9999999999999992e+22 0x1.52d02c7e14af6p+76 99999999999999991611392.0000000000000000000000000",
        "2.500000 2.500000e+00 2.5 2.5 0x1.4p+1 2.5000000000000000000000000",
        "-0.000000 -0.000000e+00 -0 -0 -0x0p+0 -0.0000000000000000000000000",
        "strtod 0.1 0x1.999999999999ap-4",
        "strtod 2.2250738585072011e-308 0x1.ffffffffffffep-1023",
        "strtod 2.4703282292062328e-324 0x1p-1074",
        "strtod 1e23 0x1.52d02c7e14af6p+76",
        "strtod 9007199254740993 0x1p+53",
        "ld 0x1.5555555555555556p-2 0.3333333333333333333423684",
        "sqrtl 0x1.6a09e667f3bcc908p+0",
        "strtold 0x1.999999999999999ap-4 0x1.7e43c8800759ba5ap+996",
        "fmodl 0x1.8p+2 rintl 0x1p+1 lrintl -4",
        "cvt 0x1.5555555555555p-2 -1000000000000000000 0x1.fffffffffffffffep+63",
        "d inexact: inx",
        "ld divzero: dz",
        "ld overflow: ovf inx",
        "ld underflow: unf inx",
        "ld invalid: inv",
        "ld exact:",
        "mode 0: 0x1.5555555555555556p-2 -0x1.5555555555555556p-2 0x1.5555555555555p-2",
        "mode 1: 0x1.5555555555555554p-2 -0x1.5555555555555556p-2 0x1.5555555555555p-2",
        "mode 2: 0x1.5555555555555556p-2 -0x1.5555555555555554p-2 0x1.5555555555557p-2",
        "mode 3: 0x1.5555555555555554p-2 -0x1.5555555555555554p-2 0x1.5555555555555p-2",
    ];
    assert_eq!(code, 0);
    let got: Vec<&str> = out.lines().collect();
    assert_eq!(got.len(), want.len(), "{out}");
    for (g, w) in got.iter().zip(want) {
        assert_eq!(*g, w);
    }
}

/// Signal actions and mask, sleeping, descriptors, auxv, and abort()
/// terminating the program with SIGABRT (exit code 128 + 6), on both ISAs.
#[test]
fn linux_process_environment() {
    for isa in ["x86_64", "riscv64"] {
        let (code, out) = run_data(&format!("linux_env.{isa}"));
        let want = format!(
            "handler kept: 1\nsigaction(SIGKILL): -1\nblocked: 1 0\nslept: 3\ncpus: 1\ndontneed: 0\n\
             dup: 3 fcntl: 10 close: 0 -1\nauxv: 1 100 linux_env.{isa}\n"
        );
        assert_eq!(out, want, "{isa}");
        assert_eq!(code, 134, "{isa}: abort() ends with SIGABRT");
    }
}

/// Read-only files given with `RunIo::files` (`--file`/`--mount`): stdio,
/// stat, directory listing, relative paths, pread, file mmap and /dev nodes.
#[test]
fn read_only_guest_files() {
    use simpipe_core::sim::{Program, RunIo};
    for isa in ["x86_64", "riscv64"] {
        let path = format!("{}/tests/data/vfs.{isa}", env!("CARGO_MANIFEST_DIR"));
        let prog = Program::from_file(&path).unwrap();
        let io = RunIo {
            files: vec![
                ("/data/in.txt".into(), b"hello world\nsecond line\n".to_vec()),
                ("/data/sub/deep.bin".into(), vec![0xde, 0xad, 0xbe, 0xef]),
            ],
            ..Default::default()
        };
        let (mut fe, _) = prog.frontend_io(&["vfs".into()], &io, false).unwrap();
        run_functional(fe.as_mut(), 10_000_000).unwrap();
        assert_eq!(fe.exit_code(), Some(0), "{isa}");
        let out = String::from_utf8_lossy(fe.output()).into_owned();
        let want = "line: hello world\nline: second line\nsize via ftell: 24\nfirst char: h\n\
                    stat: 0 size=24 reg=1\nstat dir: 0 dir=1\nstat missing: -1 errno=2\n\
                    open write: -1 errno=30\ncreat: -1 errno=30\naccess R: 0 W: -1 errno=30\n\
                    entry: . type=4\nentry: .. type=4\nentry: in.txt type=8\nentry: sub type=4\n\
                    chdir: 0\nrelative open: 1 pread: 5 'world'\nmmap: hello\nbinary: 4 deadbeef\n\
                    devnull write: 3\ndevzero read: 8 0\nurandom: 743676ad\ncwd: /data/sub\n";
        assert_eq!(out, want, "{isa}");
    }
}
