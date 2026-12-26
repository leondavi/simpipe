//! OpenCL C front end: compiles OpenCL C kernels to SPIR-V with an open
//! source clang, then [`super::spirv`] translates the SPIR-V into the SIMT
//! ISA so the result runs on the simulated GPU.
//!
//! Compiler discovery, first match wins:
//! 1. `SIMPIPE_CLANG`: a clang executable, or a command such as
//!    `python3 -m ziglang clang`;
//! 2. `clang` on `PATH`, if it can target `spirv64` (Apple's clang cannot);
//! 3. `zig clang` (zig on `PATH`);
//! 4. `python3 -m ziglang clang` (`pip install ziglang`).

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use crate::types::{SimError, SimResult};

/// Types and constants of `opencl-c-base.h` (builtins are declared by clang).
pub const PRELUDE: &str = include_str!("opencl_prelude.h");

/// Flags passed to clang after the compiler command.
pub const CLANG_FLAGS: &[&str] = &[
    "-cl-std=CL1.2",
    "-cl-no-stdinc",
    "-cl-single-precision-constant",
    "-Xclang",
    "-fdeclare-opencl-builtins",
    "-target",
    "spirv64",
    "-O2",
];

fn err(msg: impl Into<String>) -> SimError {
    SimError::Asm(format!("OpenCL: {}", msg.into()))
}

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn scratch_dir() -> SimResult<PathBuf> {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("simpipe-ocl-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&d).map_err(|e| err(format!("cannot create {}: {e}", d.display())))?;
    Ok(d)
}

/// Run one compile with `cmd` (program + leading args). Returns the SPIR-V
/// bytes, or the compiler's diagnostics.
fn run(cmd: &[String], src: &str, file_name: &str) -> Result<Vec<u8>, String> {
    let dir = scratch_dir().map_err(|e| e.to_string())?;
    let input = dir.join(file_name);
    let prelude = dir.join("simpipe_prelude.h");
    let output = dir.join("kernel.spv");
    let result = (|| {
        std::fs::write(&input, src).map_err(|e| e.to_string())?;
        std::fs::write(&prelude, PRELUDE).map_err(|e| e.to_string())?;
        let mut c = Command::new(&cmd[0]);
        c.args(&cmd[1..]).args(CLANG_FLAGS);
        // The prelude's integer saturating conversions (see there), only
        // for kernels that may use them.
        if src.contains("_sat") {
            c.arg("-D__SIMPIPE_INT_SAT");
        }
        c.arg("-include").arg(&prelude).arg("-c").arg(&input).arg("-o").arg(&output);
        // The compiler reads nothing: never the caller's standard input (a
        // terminal, a notebook kernel's, a protocol pipe).
        c.current_dir(&dir).stdin(std::process::Stdio::null());
        let out = c.output().map_err(|e| format!("cannot run `{}`: {e}", cmd.join(" ")))?;
        if !out.status.success() {
            let msg = String::from_utf8_lossy(&out.stderr).replace(&*dir.to_string_lossy(), "");
            return Err(msg.trim().trim_start_matches('/').to_string());
        }
        std::fs::read(&output).map_err(|e| e.to_string())
    })();
    let _ = std::fs::remove_dir_all(&dir);
    result
}

/// The Python interpreter running simpipe, when it runs inside one (set by
/// the Python bindings): its `-m ziglang` comes before the `python3` found
/// on PATH, so a virtual environment with ziglang works without being
/// activated.
static PYTHON_HINT: OnceLock<String> = OnceLock::new();

/// Record the running Python interpreter (`sys.executable`); see
/// [`find_compiler`]. Only the first call counts, and only before the
/// first search.
pub fn set_python_interpreter(path: &str) {
    if !path.is_empty() {
        let _ = PYTHON_HINT.set(path.to_string());
    }
}

/// The compilers to try, in order: `clang`, `zig clang`, then ziglang's
/// clang through the running Python interpreter (if any) and through
/// `python3` and `python` from PATH.
fn candidates() -> Vec<Vec<String>> {
    let mut c: Vec<Vec<String>> = vec![vec!["clang".into()], vec!["zig".into(), "clang".into()]];
    let ziglang = |py: &str| vec![py.to_string(), "-m".into(), "ziglang".into(), "clang".into()];
    if let Some(py) = PYTHON_HINT.get() {
        c.push(ziglang(py));
    }
    for py in ["python3", "python"] {
        c.push(ziglang(py));
    }
    c
}

/// Find a clang able to emit SPIR-V. The result is cached for the process.
pub fn find_compiler() -> SimResult<Vec<String>> {
    static FOUND: OnceLock<Result<Vec<String>, String>> = OnceLock::new();
    FOUND
        .get_or_init(|| {
            let probe = "__kernel void k(__global int *p) { p[get_global_id(0)] = 1; }";
            if let Ok(c) = std::env::var("SIMPIPE_CLANG") {
                let parts: Vec<String> = c.split_whitespace().map(str::to_string).collect();
                if !parts.is_empty() {
                    // An explicit choice is used as is (errors are reported).
                    return match run(&parts, probe, "probe.cl") {
                        Ok(_) => Ok(parts),
                        Err(e) => Err(format!("SIMPIPE_CLANG=`{c}` cannot compile OpenCL C to SPIR-V: {e}")),
                    };
                }
            }
            for c in candidates() {
                if run(&c, probe, "probe.cl").is_ok() {
                    return Ok(c);
                }
            }
            Err("no compiler for OpenCL C to SPIR-V was found. Install one with `pip install ziglang` \
                 (provides an open-source clang with the SPIR-V backend), or set SIMPIPE_CLANG to a \
                 clang that supports `-target spirv64`. Precompiled .spv files need no compiler."
                .to_string())
        })
        .clone()
        .map_err(err)
}

/// Compile OpenCL C source to SPIR-V bytes.
pub fn compile_to_spirv(src: &str) -> SimResult<Vec<u8>> {
    let cmd = find_compiler()?;
    run(&cmd, src, "kernel.cl").map_err(|e| err(format!("compilation failed:\n{e}")))
}

/// Compile OpenCL C and translate kernel `name` (or the first kernel) to SIMT text.
pub fn to_simt(src: &str, name: Option<&str>) -> SimResult<String> {
    let spv = compile_to_spirv(src)?;
    super::spirv::to_simt(&spv, name)
}

/// Whether a working OpenCL compiler is available (used by tests and tools).
pub fn compiler_available() -> bool {
    find_compiler().is_ok()
}

/// The gate of every test that compiles OpenCL C: `true` when a compiler is
/// available, otherwise see [`test_skip`].
#[doc(hidden)]
pub fn test_compiler_gate() -> bool {
    match find_compiler() {
        Ok(_) => true,
        Err(e) => test_skip(&e.to_string()),
    }
}

/// Skips (returns `false`) a test that needs clang, which is missing for the
/// reason `why`. The note goes straight to the terminal, past the test
/// harness's output capture, so local runs show what did not run. With
/// `SIMPIPE_REQUIRE_CLANG=1` (set in CI) the test fails instead, so a broken
/// compiler install cannot turn these tests green unnoticed.
#[doc(hidden)]
pub fn test_skip(why: &str) -> bool {
    use std::io::Write;
    use std::sync::atomic::{AtomicBool, Ordering};
    let test = std::thread::current().name().unwrap_or("a test").to_string();
    if std::env::var("SIMPIPE_REQUIRE_CLANG").is_ok_and(|v| !v.is_empty() && v != "0") {
        panic!("SIMPIPE_REQUIRE_CLANG is set but {test} has no clang: {why}");
    }
    static EXPLAINED: AtomicBool = AtomicBool::new(false);
    let mut err = std::io::stderr().lock();
    if !EXPLAINED.swap(true, Ordering::Relaxed) {
        let _ = writeln!(
            err,
            "note: tests that need clang are skipped: {why}\n      (set SIMPIPE_REQUIRE_CLANG=1 to make this an error)"
        );
    }
    let _ = writeln!(err, "skipped {test}: no clang");
    false
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_running_python_comes_before_the_one_on_path() {
        super::set_python_interpreter("/venv/bin/python");
        let c = super::candidates();
        let first_py = c.iter().position(|c| c.get(1).is_some_and(|a| a == "-m")).unwrap();
        assert_eq!(c[first_py], ["/venv/bin/python", "-m", "ziglang", "clang"]);
        assert_eq!(c[first_py + 1][0], "python3");
        assert_eq!(c[0], ["clang"]);
    }
}
