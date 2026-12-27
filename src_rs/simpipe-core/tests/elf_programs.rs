//! Runs the examples' C programs (`examples/riscv/hello.c`, `bench_mix.c`)
//! built as static musl ELF files, committed under `tests/data` (rebuild them
//! with `tests/data/build_elf.sh`). `SIMPIPE_TEST_BIN_DIR` may name another
//! directory holding `<name>.rv64` builds to run instead.
use simpipe_core::isa::riscv::RiscvFrontend;
use simpipe_core::isa::{run_functional, Frontend};
use simpipe_core::loader::load_elf;
use simpipe_core::mem::GuestMemory;

fn run(name: &str) -> (i64, String, u64) {
    let path = match std::env::var("SIMPIPE_TEST_BIN_DIR") {
        Ok(dir) => format!("{dir}/{name}.rv64"),
        Err(_) => format!("{}/tests/data/{name}.riscv64", env!("CARGO_MANIFEST_DIR")),
    };
    let data = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut mem = GuestMemory::new();
    let img = load_elf(&data, &mut mem).unwrap();
    let mut fe = RiscvFrontend::new(mem, &img, &[name.to_string()], &[]).unwrap();
    let n = run_functional(&mut fe, 2_000_000_000).unwrap_or_else(|e| panic!("{name}: {e} at pc {:x}", fe.pc));
    (fe.exit_code().expect("program did not exit"), String::from_utf8_lossy(fe.output()).into_owned(), n)
}

#[test]
fn hello() {
    let (code, out, _) = run("hello");
    assert_eq!(code, 0);
    assert_eq!(out, "Hello from simpipe! argc=1 argv[0]=hello\n");
}

#[test]
fn bench_mix() {
    let (code, out, n) = run("bench_mix");
    eprintln!("bench_mix: {n} instructions");
    assert_eq!(out, "isum=134377602887 dsum=4759.670020 chase=22176209 hash=93aeaac2\n");
    assert_eq!(code, 66);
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
            let file = path.file_name().unwrap().to_str().unwrap();
            if file.starts_with("mt-") || file.starts_with("par-") || file.starts_with("omp-") {
                // Multithreaded examples, the parallel suite and the OpenMP
                // kernels: their threads take turns on one context.
                let (_, proc) = simpipe_core::threads::run_functional(fe, 2_000_000_000, 10_000)
                    .unwrap_or_else(|e| panic!("{p}: {e}"));
                let proc = simpipe_core::threads::locked(&proc);
                let out = String::from_utf8_lossy(proc.output()).into_owned();
                assert_eq!(proc.exit_code(), Some(0), "{p} failed its self-check: {out}");
                assert!(out.ends_with(" ok\n"), "{p}: {out}");
                ran += 1;
                continue;
            }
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
    assert!(ran >= 50, "only {ran} bundled programs found");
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

/// Files given with `RunIo::files` (`--file`/`--mount`): stdio, stat,
/// directory listing, relative paths, pread, file mmap and /dev nodes. The
/// output is that of the same binary on Linux (x86-64 and RISC-V), except
/// that directories list in name order and descriptors start at 3.
#[test]
fn guest_input_files() {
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
                    open write: 3 errno=2\ncreat: 4 errno=2\naccess R: 0 W: 0 errno=2\n\
                    entry: . type=4\nentry: .. type=4\nentry: in.txt type=8\nentry: new.txt type=8\n\
                    entry: sub type=4\n\
                    chdir: 0\nrelative open: 1 pread: 5 'world'\nmmap: hello\nbinary: 4 deadbeef\n\
                    devnull write: 3\ndevzero read: 8 0\nurandom: 743676ad\ncwd: /data/sub\n";
        assert_eq!(out, want, "{isa}");
    }
}

/// A program that creates, writes, appends to, truncates, renames and
/// deletes files and directories, and changes an input file. Its output is
/// that of the same binary on Linux (x86-64 and RISC-V; directories list in
/// name order here). The files it leaves are its written files; the input's
/// record is unchanged.
#[test]
fn guest_programs_write_files() {
    use simpipe_core::sim::{Program, RunIo};
    let want = "fopen missing dir: 0 errno=2\nmkdir: 0 -1 errno=17\nread: line 1\nread: line 2\nread: line 3\n\
                read: appended\nsize: 30 mode: 644\nexcl again: -1 errno=17\npread: 6 0000XY\nftruncate: 5 mmap: X\n\
                dup shares offset: 1\nfsync: 0 flags: 2\nrename: 0\nunlink open: 0\nwrite after unlink: 1 size: 10\n\
                unlink: 0 stat: -1 errno=2\nmkdir sub: 0 rmdir nonempty: -1 errno=39\nmkdir gone: 0 rmdir: 0\n\
                open input rw: 1\ninput now: CHANGEDl input\naccess W: 0\nentry: . type=4\nentry: .. type=4\n\
                entry: report.txt type=8\nentry: sub type=4\n";
    let written = vec![
        ("/in/data.txt".to_string(), b"CHANGEDl input\n".to_vec()),
        ("/out/report.txt".to_string(), b"line 1\nline 2\nline 3\nappended\n".to_vec()),
        ("/out/sub/deep.txt".to_string(), b"deep\n".to_vec()),
    ];
    for isa in ["x86_64", "riscv64"] {
        let path = format!("{}/tests/data/files_rw.{isa}", env!("CARGO_MANIFEST_DIR"));
        let prog = Program::from_file(&path).unwrap();
        let io = RunIo { files: vec![("/in/data.txt".into(), b"original input\n".to_vec())], ..Default::default() };
        let (mut fe, _) = prog.frontend_io(&["files_rw".into()], &io, false).unwrap();
        fe.set_memory_protection(true, 512);
        run_functional(fe.as_mut(), 10_000_000).unwrap();
        assert_eq!(fe.exit_code(), Some(0), "{isa}");
        assert_eq!(String::from_utf8_lossy(fe.output()), want, "{isa}");
        assert!(fe.unknown_syscalls().is_empty(), "{isa}: {:?}", fe.unknown_syscalls());
        assert_eq!(fe.written_files(), written, "{isa}");
        // The same under a timing model.
        let cfg = simpipe_core::config::preset("inorder-scalar").unwrap();
        let mut sim =
            simpipe_core::sim::Simulation::new_io(cfg, std::slice::from_ref(&prog), &["files_rw".into()], &io).unwrap();
        sim.run().unwrap();
        assert_eq!(sim.written_files(), written, "{isa} timed");
        assert_eq!(sim.written_files_of(0, 1), vec![], "no such thread");
        // Written out under a directory, at their guest paths.
        let dir = std::env::temp_dir().join(format!("simpipe-files-rw-{isa}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(simpipe_core::guestfs::write_tree(&dir, &written).unwrap(), 3);
        for (guest, data) in &written {
            assert_eq!(&std::fs::read(dir.join(&guest[1..])).unwrap(), data, "{isa}: {guest}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
