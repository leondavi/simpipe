//! Catalog of runnable examples: built-in demos (always available), the
//! bundled open-source benchmarks in `examples/bin/`, assembly programs,
//! GPU kernels and legacy traces found in the repository.

use std::path::{Path, PathBuf};

use crate::demos::{DemoKind, DEMOS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    Demo,
    Benchmark,
    Assembly,
    Gpu,
    Trace,
}

impl Group {
    pub fn title(self) -> &'static str {
        match self {
            Group::Demo => "Built-in demos",
            Group::Benchmark => "Open-source benchmarks",
            Group::Assembly => "RISC-V assembly examples",
            Group::Gpu => "GPU kernels",
            Group::Trace => "Legacy gem5 traces",
        }
    }
}

#[derive(Clone, Debug)]
pub enum EntrySource {
    Demo(usize),
    File(PathBuf),
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub title: String,
    pub about: String,
    pub tags: Vec<&'static str>,
    pub group: Group,
    pub isa: &'static str,
    pub source: EntrySource,
    /// Simulated cycles per second when started from the catalog (0 = max).
    pub speed: u64,
}

impl Entry {
    pub fn is_gpu(&self) -> bool {
        self.group == Group::Gpu
    }
}

/// Description of a bundled benchmark binary by file name.
fn benchmark_info(name: &str) -> Option<(&'static str, &'static str, Vec<&'static str>)> {
    let n = name.strip_prefix("embench-").unwrap_or(name);
    Some(match n {
        "coremark" => (
            "CoreMark",
            "EEMBC CPU benchmark: linked-list processing, matrix multiply, a state machine and CRC.",
            vec!["Integer", "Mixed"],
        ),
        "dhrystone" => (
            "Dhrystone 2.1",
            "The classic synthetic integer benchmark: string copies, records and procedure calls.",
            vec!["Integer", "Calls"],
        ),
        "aha-mont64" => ("aha-mont64", "Embench: 64-bit Montgomery modular multiplication.", vec!["Multiply"]),
        "crc32" => ("crc32", "Embench: table-driven CRC-32 over a data buffer.", vec!["Integer", "Memory"]),
        "edn" => {
            ("edn", "Embench: DSP kernels (FIR, vector products, Jacobi) on 16-bit data.", vec!["DSP", "Multiply"])
        }
        "huffbench" => ("huffbench", "Embench: Huffman encoding and decoding.", vec!["Branchy", "Memory"]),
        "matmult-int" => ("matmult-int", "Embench: integer matrix multiplication.", vec!["Multiply", "Memory"]),
        "md5sum" => ("md5sum", "Embench: MD5 message digest.", vec!["Integer", "Bitwise"]),
        "nettle-aes" => {
            ("nettle-aes", "Embench: AES encryption and decryption from the Nettle library.", vec!["Crypto", "Tables"])
        }
        "nettle-sha256" => {
            ("nettle-sha256", "Embench: SHA-256 hashing from the Nettle library.", vec!["Crypto", "Bitwise"])
        }
        "nsichneu" => (
            "nsichneu",
            "Embench: a large Petri-net state machine with thousands of branches.",
            vec!["Branchy", "I-cache"],
        ),
        "picojpeg" => ("picojpeg", "Embench: baseline JPEG decoder.", vec!["Mixed", "Branchy"]),
        "qrduino" => ("qrduino", "Embench: QR-code generation.", vec!["Integer", "Branchy"]),
        "sglib-combined" => (
            "sglib-combined",
            "Embench: generic data structures (lists, trees, hash tables, sorting).",
            vec!["Pointers", "Memory"],
        ),
        "slre" => ("slre", "Embench: a small regular-expression engine.", vec!["Branchy", "Strings"]),
        "statemate" => ("statemate", "Embench: generated automotive state-machine code.", vec!["Branchy"]),
        "tarfind" => ("tarfind", "Embench: searching a tar archive for files.", vec!["Strings", "Memory"]),
        "ud" => ("ud", "Embench: LU decomposition of an integer matrix.", vec!["Integer", "Divide"]),
        "wikisort" => ("wikisort", "Embench: WikiSort, a stable in-place merge sort.", vec!["Memory", "Branchy"]),
        "mem-stream" => (
            "mem-stream",
            "Streaming copy, scale, add and triad over double arrays: bandwidth.",
            vec!["Memory", "Bandwidth"],
        ),
        "mem-chase" => (
            "mem-chase",
            "Dependent pointer chase through randomly linked cache lines: latency.",
            vec!["Memory", "Latency"],
        ),
        "mem-spmv" => (
            "mem-spmv",
            "Sparse matrix-vector multiply in CSR form: streaming plus scattered gathers.",
            vec!["Memory", "Irregular"],
        ),
        "mem-bfs" => (
            "mem-bfs",
            "Breadth-first search on a random graph: data-dependent loads and branches.",
            vec!["Memory", "Branchy"],
        ),
        "loop-matmul" => {
            ("loop-matmul", "Dense matrix multiply as a plain affine loop nest.", vec!["Loops", "Floating point"])
        }
        "loop-stencil2d" => {
            ("loop-stencil2d", "Five-point 2D Jacobi stencil over two grids.", vec!["Loops", "Floating point"])
        }
        "loop-lu" => ("loop-lu", "LU decomposition without pivoting.", vec!["Loops", "Divide"]),
        "loop-trisolv" => ("loop-trisolv", "Lower-triangular solve by forward substitution.", vec!["Loops", "Divide"]),
        _ => return None,
    })
}

fn asm_info(stem: &str) -> (&'static str, &'static str, Vec<&'static str>) {
    match stem {
        "dep_chain" => (
            "ILP: dependency chains",
            "A dependent add chain, then independent adds: compare in-order and out-of-order cores.",
            vec!["ILP"],
        ),
        "branchy" => (
            "Branch prediction",
            "A random branch and a periodic branch: compare bimodal, gshare, TAGE and perfect.",
            vec!["Branch prediction"],
        ),
        "mlp" => (
            "Memory-level parallelism",
            "Independent cache misses: IPC grows with the reorder buffer.",
            vec!["Memory", "ROB"],
        ),
        "pointer_chase" => {
            ("Pointer chase", "Dependent loads through a 32 MiB list: pure memory latency.", vec!["Memory", "Latency"])
        }
        "store_forward" => (
            "Memory disambiguation",
            "A load speculates past a slow store: store-set learning and squashes.",
            vec!["Memory", "Speculation"],
        ),
        "hello" => ("Hello, world", "The smallest Linux program for the built-in assembler.", vec!["Basics"]),
        _ => ("", "RISC-V assembly program.", vec!["Assembly"]),
    }
}

fn gpu_info(stem: &str) -> &'static str {
    match stem {
        "vector_add" => "c[i] = a[i] + b[i]: indexing, bounds checks and perfectly coalesced loads.",
        "saxpy" => "y = a*x + y: a memory-bound kernel with fused multiply-add.",
        "reduce_shared" => "Tree reduction in local memory with barriers.",
        "barrier_imbalance" => "Barrier cost and load imbalance between the SGs of a work-group.",
        "matmul_naive" => "Naive matrix multiply: broadcast and strided global loads.",
        "matmul_tiled" => "Tiled matrix multiply in local memory: far fewer global transactions.",
        "histogram_atomic" => "Global atomics and contention.",
        "divergence_demo" => "Branch divergence and automatic reconvergence.",
        "sg_shuffle_reduce" => "Sub-Group (SG) shuffles: a reduction without local memory.",
        _ => "SIMT kernel.",
    }
}

/// The directory that contains the examples (a checkout, the app bundle's
/// `Contents/Resources` or `<prefix>/share/simpipe`); see
/// [`simpipe_core::examples::root`].
pub fn repo_root() -> Option<PathBuf> {
    simpipe_core::examples::root()
}

fn sorted_files(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_file()).collect())
        .unwrap_or_default();
    v.sort();
    v
}

fn is_elf(p: &Path) -> bool {
    use std::io::Read;
    let mut b = [0u8; 4];
    std::fs::File::open(p).and_then(|mut f| f.read_exact(&mut b)).map(|_| &b == b"\x7fELF").unwrap_or(false)
}

/// Build the full catalog.
pub fn build() -> Vec<Entry> {
    let mut out = Vec::new();
    for (i, d) in DEMOS.iter().enumerate() {
        out.push(Entry {
            title: d.name.to_string(),
            about: d.about.to_string(),
            tags: d.tags.to_vec(),
            group: if d.kind == DemoKind::Simt { Group::Gpu } else { Group::Demo },
            isa: if d.kind == DemoKind::Simt { "SIMT" } else { "RISC-V" },
            source: EntrySource::Demo(i),
            speed: 20_000,
        });
    }
    let Some(root) = repo_root() else { return out };
    let ex = root.join("examples");
    // Bundled benchmarks: RISC-V first (primary ISA), then x86-64.
    for (isa_dir, isa) in [("riscv", "RISC-V"), ("x86", "x86-64")] {
        let mut files = sorted_files(&ex.join("bin").join(isa_dir));
        // CoreMark and Dhrystone lead.
        files.sort_by_key(|p| {
            let n = p.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
            (
                if n == "coremark" {
                    0
                } else if n == "dhrystone" {
                    1
                } else {
                    2
                },
                n,
            )
        });
        for p in files {
            let name = p.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
            if let Some((t, a, tags)) = benchmark_info(&name) {
                out.push(Entry {
                    title: t.to_string(),
                    about: a.to_string(),
                    tags,
                    group: Group::Benchmark,
                    isa,
                    source: EntrySource::File(p),
                    speed: 0,
                });
            }
        }
    }
    for p in sorted_files(&ex.join("riscv")) {
        if p.extension().map(|e| e == "s").unwrap_or(false) {
            let stem = p.file_stem().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
            let (t, a, tags) = asm_info(&stem);
            out.push(Entry {
                title: if t.is_empty() { format!("{stem}.s") } else { t.to_string() },
                about: a.to_string(),
                tags,
                group: Group::Assembly,
                isa: "RISC-V",
                source: EntrySource::File(p),
                speed: 50_000,
            });
        }
    }
    for p in
        sorted_files(&ex.join("riscv").join("build")).into_iter().chain(sorted_files(&ex.join("x86").join("build")))
    {
        if is_elf(&p) {
            let name = p.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
            let isa = if p.components().any(|c| c.as_os_str() == "x86") { "x86-64" } else { "RISC-V" };
            out.push(Entry {
                title: format!("{name} (compiled example)"),
                about: "Locally built C example (examples/*/build).".into(),
                tags: vec!["C"],
                group: Group::Assembly,
                isa,
                source: EntrySource::File(p),
                speed: 0,
            });
        }
    }
    for p in sorted_files(&ex.join("gpu")) {
        if p.extension().map(|e| e == "simt").unwrap_or(false) {
            let stem = p.file_stem().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
            out.push(Entry {
                title: stem.clone(),
                about: gpu_info(&stem).into(),
                tags: vec!["GPU"],
                group: Group::Gpu,
                isa: "SIMT",
                source: EntrySource::File(p),
                speed: 0,
            });
        }
    }
    for p in sorted_files(&root.join("examples").join("legacy").join("traces")) {
        if p.extension().map(|e| e == "csv").unwrap_or(false) {
            out.push(Entry {
                title: p.file_name().unwrap().to_string_lossy().into_owned(),
                about: "Original simpipe v1 gem5 trace, replayed on the multithreaded in-order model.".into(),
                tags: vec!["Trace"],
                group: Group::Trace,
                isa: "trace",
                source: EntrySource::File(p),
                speed: 2_000,
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn catalog_has_demos_and_known_benchmarks() {
        let c = build();
        assert!(c.iter().filter(|e| matches!(e.source, EntrySource::Demo(_))).count() >= 4);
        assert!(benchmark_info("coremark").is_some());
        assert!(benchmark_info("embench-wikisort").is_some());
        assert!(benchmark_info("mem-chase").is_some() && benchmark_info("loop-lu").is_some());
        assert!(benchmark_info("nope").is_none());
        // The v1 sample traces, from examples/legacy/traces.
        assert!(c.iter().any(|e| matches!(e.group, Group::Trace) && e.title == "histtab_tid_0_ctr_0.csv"));
    }
}
