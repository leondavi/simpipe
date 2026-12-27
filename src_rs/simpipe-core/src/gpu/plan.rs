//! Launch plans: a TOML description of buffers, kernels and the commands
//! of a [`Plan`], for `simpipe gpu --plan FILE` and `Device.run_plan_file`
//! in Python.
//!
//! ```toml
//! preset = "edu-small"            # optional; the command line can override it
//! set = ["l2_slices=4"]           # optional configuration overrides
//!
//! [buffers]
//! a = { type = "f32", count = 1024, init = "iota" }   # host data
//! b = { type = "f32", count = 1024, init = "ones" }
//! c = { type = "f32", count = 1024 }                  # zero
//!
//! [kernels]
//! vadd = { file = "vector_add.simt" }  # relative to the plan, or a bundled example
//!
//! [[command]]
//! upload = "a"                    # stream 0 unless `stream` is given
//! [[command]]
//! upload = "b"
//! [[command]]
//! launch = "vadd"
//! grid = 4
//! block = 256
//! args = ["a", "b", "c", 1024]    # buffer names, integers, floats (f32)
//! [[command]]
//! download = "c"
//! ```
//!
//! A buffer's `init` is its host data: `zero` (default), `iota`, `ones`,
//! `rand` (deterministic, `seed` selects the sequence), a number, or a list
//! of numbers (`data = [...]` is the same). Device buffers start zeroed;
//! `upload` copies the host data over the host link. Commands run in file
//! order on their streams: `upload`, `download`, `launch`, `record = "ev"`
//! and `wait = "ev"`.

use super::stream::{Plan, PlanResult};
use super::Gpu;
use crate::types::{SimError, SimResult};
use std::path::{Path, PathBuf};

/// Element type of a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elem {
    F32,
    U32,
    I32,
}

impl Elem {
    fn parse(s: &str) -> SimResult<Elem> {
        match s {
            "f32" => Ok(Elem::F32),
            "u32" => Ok(Elem::U32),
            "i32" => Ok(Elem::I32),
            _ => Err(err(format!("buffer type `{s}` (use f32, u32 or i32)"))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Elem::F32 => "f32",
            Elem::U32 => "u32",
            Elem::I32 => "i32",
        }
    }

    /// Format a raw 32-bit element.
    pub fn show(self, v: u32) -> String {
        match self {
            Elem::F32 => format!("{}", f32::from_bits(v)),
            Elem::U32 => v.to_string(),
            Elem::I32 => (v as i32).to_string(),
        }
    }
}

fn err(m: impl Into<String>) -> SimError {
    SimError::Config(format!("plan: {}", m.into()))
}

/// A buffer of a plan file, allocated on the device.
#[derive(Clone, Debug)]
pub struct PlanBuffer {
    pub name: String,
    pub elem: Elem,
    pub count: usize,
    pub addr: u64,
    /// Host data.
    pub host: Vec<u32>,
    /// How the host data was given.
    pub init: BufInit,
}

/// How a plan buffer's host data is given (`init` or `data`).
#[derive(Clone, Debug, PartialEq)]
pub enum BufInit {
    Zero,
    Iota,
    Ones,
    /// Deterministic pseudo-random values (`seed` selects the sequence).
    Rand,
    /// Every element the same number (raw 32-bit word).
    Value(u32),
    /// An explicit list of values.
    List,
}

impl BufInit {
    /// A short description: "zeros", "0, 1, 2, ...", "512 values", ...
    pub fn describe(&self, elem: Elem, count: usize) -> String {
        match self {
            BufInit::Zero => "zeros".into(),
            BufInit::Iota => "0, 1, 2, ...".into(),
            BufInit::Ones => "ones".into(),
            BufInit::Rand => "random".into(),
            BufInit::Value(v) => format!("all {}", elem.show(*v)),
            BufInit::List => format!("{count} values"),
        }
    }
}

/// An argument of a plan launch.
#[derive(Clone, Debug, PartialEq)]
pub enum PlanArg {
    /// A buffer, by name.
    Buffer(String),
    Int(i64),
    Float(f64),
}

/// A launch command of a plan file, as written.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanLaunch {
    /// The command's position among the plan's commands.
    pub command: usize,
    pub stream: u32,
    /// The kernel's key in `[kernels]`.
    pub kernel: String,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub args: Vec<PlanArg>,
}

/// A kernel of a plan file, as written.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanKernel {
    /// Its key in `[kernels]`.
    pub key: String,
    /// The kernel file, resolved (None for inline `source`, or when not found).
    pub file: Option<PathBuf>,
    /// The kernel picked in a file that defines several.
    pub name: Option<String>,
    /// Inline SIMT source (`source`).
    pub source: Option<String>,
}

/// A parsed plan file, ready to be built on a device.
#[derive(Clone, Debug)]
pub struct PlanFile {
    /// Preset named by the file.
    pub preset: Option<String>,
    /// `KEY=VALUE` configuration overrides named by the file.
    pub set: Vec<String>,
    doc: toml::Table,
    dir: Option<PathBuf>,
}

impl PlanFile {
    /// Parse plan text; `dir` is where relative kernel files are looked up.
    pub fn parse(text: &str, dir: Option<&Path>) -> SimResult<PlanFile> {
        let doc: toml::Table = text.parse().map_err(|e| err(format!("{e}")))?;
        for k in doc.keys() {
            if !["preset", "set", "buffers", "kernels", "command"].contains(&k.as_str()) {
                return Err(err(format!("unknown key `{k}` (preset, set, buffers, kernels, command)")));
            }
        }
        let preset = match doc.get("preset") {
            None => None,
            Some(v) => Some(v.as_str().ok_or_else(|| err("`preset` must be a string"))?.to_string()),
        };
        let set = match doc.get("set") {
            None => vec![],
            Some(v) => v
                .as_array()
                .ok_or_else(|| err("`set` must be a list of \"KEY=VALUE\" strings"))?
                .iter()
                .map(|x| x.as_str().map(String::from).ok_or_else(|| err("`set` entries must be strings")))
                .collect::<SimResult<_>>()?,
        };
        Ok(PlanFile { preset, set, doc, dir: dir.map(Path::to_path_buf) })
    }

    /// Read and parse a plan file.
    pub fn load(path: &str) -> SimResult<PlanFile> {
        // A bundled plan by name (`gpu/plans/overlap.toml`, `tp-md.toml`)
        // when no such file exists here.
        let found = crate::examples::resolve_gpu(path);
        let path = found.as_deref().and_then(|p| p.to_str()).unwrap_or(path);
        let text = crate::hostpath::read_input_string(path, crate::hostpath::MAX_TEXT_BYTES)
            .map_err(|e| SimError::Load(format!("{path}: {e}")))?;
        PlanFile::parse(&text, Path::new(path).parent())
    }

    /// Allocate the buffers on `gpu`, load the kernels and build the plan.
    pub fn build(&self, gpu: &mut Gpu) -> SimResult<(Plan, Vec<PlanBuffer>)> {
        let mut bufs = Vec::new();
        if let Some(b) = self.doc.get("buffers") {
            let t = b.as_table().ok_or_else(|| err("`buffers` must be a table"))?;
            for (name, spec) in t {
                bufs.push(buffer(gpu, name, spec)?);
            }
        }
        let mut kernels = Vec::new();
        if let Some(k) = self.doc.get("kernels") {
            let t = k.as_table().ok_or_else(|| err("`kernels` must be a table"))?;
            for (name, spec) in t {
                kernels.push((name.clone(), self.kernel(name, spec)?));
            }
        }
        let find_buf = |n: &str| -> SimResult<&PlanBuffer> {
            bufs.iter().find(|b| b.name == n).ok_or_else(|| err(format!("unknown buffer `{n}`")))
        };
        let mut plan = Plan::new();
        let cmds = match self.doc.get("command") {
            None => vec![],
            Some(v) => v.as_array().ok_or_else(|| err("`command` must be an array of tables ([[command]])"))?.clone(),
        };
        for (i, c) in cmds.iter().enumerate() {
            let at = |m: String| err(format!("command {}: {m}", i + 1));
            let t = c.as_table().ok_or_else(|| at("must be a table".into()))?;
            let stream = match t.get("stream") {
                None => 0,
                Some(v) => v
                    .as_integer()
                    .filter(|&s| (0..64).contains(&s))
                    .ok_or_else(|| at("`stream` must be 0..63".into()))? as u32,
            };
            let ops: Vec<&str> =
                ["upload", "download", "launch", "record", "wait"].into_iter().filter(|k| t.contains_key(*k)).collect();
            if ops.len() != 1 {
                return Err(at("needs exactly one of upload, download, launch, record, wait".into()));
            }
            let allowed: &[&str] =
                if ops[0] == "launch" { &["stream", "launch", "grid", "block", "args"] } else { &["stream", ops[0]] };
            if let Some(k) = t.keys().find(|k| !allowed.contains(&k.as_str())) {
                return Err(at(format!("unknown key `{k}` for a {} command", ops[0])));
            }
            let s = |k: &str| t[k].as_str().map(String::from).ok_or_else(|| at(format!("`{k}` must be a string")));
            match ops[0] {
                "upload" => {
                    let b = find_buf(&s("upload")?)?;
                    let data: Vec<u8> = b.host.iter().flat_map(|v| v.to_le_bytes()).collect();
                    plan.upload(stream, b.addr, &data);
                }
                "download" => {
                    let b = find_buf(&s("download")?)?;
                    plan.download(stream, b.addr, 4 * b.count as u64);
                }
                "record" => {
                    plan.record(stream, &s("record")?);
                }
                "wait" => {
                    plan.wait(stream, &s("wait")?);
                }
                _ => {
                    let kn = s("launch")?;
                    let k =
                        &kernels.iter().find(|(n, _)| *n == kn).ok_or_else(|| at(format!("unknown kernel `{kn}`")))?.1;
                    let grid = dims(t.get("grid")).map_err(at)?;
                    let block = dims(t.get("block")).map_err(at)?;
                    let mut params = Vec::new();
                    if let Some(a) = t.get("args") {
                        let a = a.as_array().ok_or_else(|| at("`args` must be a list".into()))?;
                        check_kinds(k, a).map_err(at)?;
                        for v in a {
                            params.push(match v {
                                toml::Value::String(n) => find_buf(n)?.addr as u32,
                                toml::Value::Integer(x) if (i32::MIN as i64..=u32::MAX as i64).contains(x) => *x as u32,
                                toml::Value::Float(f) => (*f as f32).to_bits(),
                                _ => return Err(at(format!("bad argument `{v}`"))),
                            });
                        }
                    }
                    plan.launch(stream, k, grid, block, &params);
                }
            }
        }
        Ok((plan, bufs))
    }

    /// The buffers with their host data, without a device (`addr` is 0).
    pub fn buffers(&self) -> SimResult<Vec<PlanBuffer>> {
        let Some(b) = self.doc.get("buffers") else { return Ok(vec![]) };
        let t = b.as_table().ok_or_else(|| err("`buffers` must be a table"))?;
        t.iter().map(|(name, spec)| host_buffer(name, spec)).collect()
    }

    /// The kernels of `[kernels]`, as written (files resolved).
    pub fn kernels(&self) -> Vec<PlanKernel> {
        let Some(t) = self.doc.get("kernels").and_then(|k| k.as_table()) else { return vec![] };
        t.iter()
            .map(|(key, spec)| PlanKernel {
                key: key.clone(),
                file: spec
                    .get("file")
                    .and_then(|f| f.as_str())
                    .and_then(|f| resolve_kernel(f, self.dir.as_deref()))
                    .map(PathBuf::from),
                name: spec.get("name").and_then(|n| n.as_str()).map(String::from),
                source: spec.get("source").and_then(|n| n.as_str()).map(String::from),
            })
            .collect()
    }

    /// Every command as written: (stream, kind, what it names): `upload`,
    /// `download`, `launch`, `record` or `wait`, and the buffer, kernel or
    /// event. Commands that do not read are left out.
    pub fn steps(&self) -> Vec<(u32, &'static str, String)> {
        let Some(cmds) = self.doc.get("command").and_then(|c| c.as_array()) else { return vec![] };
        cmds.iter()
            .filter_map(|c| {
                let stream = c.get("stream").and_then(|s| s.as_integer()).unwrap_or(0).clamp(0, 63) as u32;
                ["upload", "download", "launch", "record", "wait"]
                    .into_iter()
                    .find_map(|k| c.get(k).and_then(|v| v.as_str()).map(|v| (stream, k, v.to_string())))
            })
            .collect()
    }

    /// The streams the commands use.
    pub fn streams(&self) -> usize {
        let Some(cmds) = self.doc.get("command").and_then(|c| c.as_array()) else { return 0 };
        cmds.iter()
            .map(|c| c.get("stream").and_then(|s| s.as_integer()).unwrap_or(0).clamp(0, 63) as usize + 1)
            .max()
            .unwrap_or(0)
    }

    /// The commands in the file.
    pub fn commands(&self) -> usize {
        self.doc.get("command").and_then(|c| c.as_array()).map_or(0, |a| a.len())
    }

    /// The launch commands, as written (those that do not read are left
    /// out: [`PlanFile::build`] reports them).
    pub fn launches(&self) -> Vec<PlanLaunch> {
        let Some(cmds) = self.doc.get("command").and_then(|c| c.as_array()) else { return vec![] };
        let mut out = Vec::new();
        for (i, c) in cmds.iter().enumerate() {
            let Some(kernel) = c.get("launch").and_then(|k| k.as_str()) else { continue };
            let (Ok(grid), Ok(block)) = (dims(c.get("grid")), dims(c.get("block"))) else { continue };
            let args = c
                .get("args")
                .and_then(|a| a.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|v| match v {
                            toml::Value::String(n) => Some(PlanArg::Buffer(n.clone())),
                            toml::Value::Integer(x) => Some(PlanArg::Int(*x)),
                            toml::Value::Float(f) => Some(PlanArg::Float(*f)),
                            _ => None,
                        })
                        .collect()
                })
                .unwrap_or_default();
            let stream = c.get("stream").and_then(|s| s.as_integer()).unwrap_or(0).clamp(0, 63) as u32;
            out.push(PlanLaunch { command: i, stream, kernel: kernel.to_string(), grid, block, args });
        }
        out
    }

    /// Use SIMT `source` for kernel `key` instead of what the file names
    /// (an edited kernel). An unknown key is an error.
    pub fn set_kernel_source(&mut self, key: &str, source: &str) -> SimResult<()> {
        let k = self
            .doc
            .get_mut("kernels")
            .and_then(|k| k.as_table_mut())
            .and_then(|t| t.get_mut(key))
            .and_then(|k| k.as_table_mut())
            .ok_or_else(|| err(format!("unknown kernel `{key}`")))?;
        k.remove("file");
        k.insert("source".into(), toml::Value::String(source.to_string()));
        Ok(())
    }

    /// A hint for a launch of kernel `name` of `file` whose arguments do
    /// not match: the bundled launch plan that holds its inputs, if any.
    pub fn kernel_hint(file: &Path, name: Option<&str>) -> Option<String> {
        let plan = PlanFile::bundled_for_kernel(file, name).into_iter().next()?;
        let shown = plan
            .file_name()
            .map(|f| format!("gpu/plans/{}", f.to_string_lossy()))
            .unwrap_or_else(|| plan.display().to_string());
        Some(format!(
            "its inputs are structured data held by a launch plan; run the whole benchmark with: \
             simpipe gpu --plan {shown}"
        ))
    }

    /// Plans that launch the kernel `name` of `file` (any kernel of it when
    /// `name` is None), among the bundled launch plans
    /// (`examples/gpu/plans`). A kernel whose inputs are structured data
    /// (a graph, a sparse matrix) is run from its plan.
    pub fn bundled_for_kernel(file: &Path, name: Option<&str>) -> Vec<PathBuf> {
        let want = std::fs::canonicalize(file).unwrap_or_else(|_| file.to_path_buf());
        // The plans next to the kernel (an `examples/gpu` folder above it),
        // else those of the bundled examples.
        let near =
            want.ancestors().take(6).find(|a| a.ends_with("gpu") && a.join("plans").is_dir()).map(|a| a.join("plans"));
        let Some(dir) = near.or_else(|| crate::examples::root().map(|r| r.join("examples").join("gpu").join("plans")))
        else {
            return vec![];
        };
        let mut plans: Vec<PathBuf> =
            std::fs::read_dir(&dir).map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path())).collect()).unwrap_or_default();
        plans.retain(|p| crate::hostpath::has_extension(p, "toml"));
        plans.sort();
        plans
            .into_iter()
            .filter(|p| {
                let Ok(pf) = PlanFile::load(&p.to_string_lossy()) else { return false };
                pf.kernels().iter().any(|k| {
                    let same = k.file.as_ref().and_then(|f| std::fs::canonicalize(f).ok()).is_some_and(|f| f == want);
                    same && (name.is_none() || k.name.is_none() || k.name.as_deref() == name)
                })
            })
            .collect()
    }

    fn kernel(&self, name: &str, spec: &toml::Value) -> SimResult<super::Kernel> {
        let at = |m: &str| err(format!("kernel `{name}`: {m}"));
        let t = spec.as_table().ok_or_else(|| at("must be a table with `file` or `source`"))?;
        let kname = match t.get("name") {
            None => None,
            Some(v) => Some(v.as_str().ok_or_else(|| at("`name` must be a string"))?),
        };
        if let Some(k) = t.keys().find(|k| !["file", "source", "name"].contains(&k.as_str())) {
            return Err(at(&format!("unknown key `{k}` (file, source, name)")));
        }
        match (t.get("file"), t.get("source")) {
            (Some(f), None) => {
                let f = f.as_str().ok_or_else(|| at("`file` must be a string"))?;
                let path =
                    resolve_kernel(f, self.dir.as_deref()).ok_or_else(|| at(&format!("file `{f}` not found")))?;
                Ok(super::Kernel::from_file(&path, kname)?.0)
            }
            (None, Some(src)) => {
                let src = src.as_str().ok_or_else(|| at("`source` must be a string"))?;
                match kname {
                    Some(n) => super::assemble_all(src)?
                        .into_iter()
                        .find(|k| k.name == n)
                        .ok_or_else(|| at(&format!("no kernel `{n}` in the source"))),
                    None => super::assemble(src),
                }
            }
            _ => Err(at("needs exactly one of `file` and `source`")),
        }
    }

    /// Build on `gpu` and run; returns the result and the buffers.
    pub fn run(&self, gpu: &mut Gpu) -> SimResult<(PlanResult, Vec<PlanBuffer>)> {
        let (plan, bufs) = self.build(gpu)?;
        Ok((gpu.run_plan(&plan)?, bufs))
    }

    /// [`PlanFile::run`] in steps (see [`Gpu::run_plan_paced`]): `Ok(None)`
    /// once `stop` returned true.
    pub fn run_paced(
        &self,
        gpu: &mut Gpu,
        pace: &mut crate::pace::Pacer,
        stop: &mut dyn FnMut() -> bool,
    ) -> SimResult<Option<(PlanResult, Vec<PlanBuffer>)>> {
        let (plan, bufs) = self.build(gpu)?;
        Ok(gpu.run_plan_paced(&plan, pace, stop)?.map(|r| (r, bufs)))
    }
}

/// When kernel `k` declares its parameters' kinds (`.params buffer,
/// scalar, ...`, and every OpenCL or SPIR-V kernel): `args` must give one
/// value per parameter, a buffer name for a buffer and a number for a
/// scalar.
fn check_kinds(k: &super::Kernel, args: &[toml::Value]) -> Result<(), String> {
    use super::ParamKind;
    if k.param_kinds.is_empty() {
        return Ok(());
    }
    let name = |p: &ParamKind| match p {
        ParamKind::Buffer => "buffer",
        ParamKind::Scalar => "scalar",
    };
    if args.len() != k.param_kinds.len() {
        let kinds: Vec<&str> = k.param_kinds.iter().map(name).collect();
        return Err(format!(
            "kernel `{}` takes {} parameters ({}), but `args` gives {}",
            k.name,
            k.param_kinds.len(),
            kinds.join(", "),
            args.len()
        ));
    }
    for (i, (p, v)) in k.param_kinds.iter().zip(args).enumerate() {
        let got = match v {
            toml::Value::String(b) => Some((ParamKind::Buffer, format!("buffer `{b}`"))),
            toml::Value::Integer(_) | toml::Value::Float(_) => Some((ParamKind::Scalar, format!("the scalar {v}"))),
            _ => None,
        };
        if let Some((kind, what)) = got {
            if kind != *p {
                return Err(format!("kernel `{}`: parameter {i} is a {}, got {what}", k.name, name(p)));
            }
        }
    }
    Ok(())
}

/// A kernel file: relative to the plan, in the examples tree that holds the
/// plan, as given, or a bundled example.
fn resolve_kernel(f: &str, dir: Option<&Path>) -> Option<String> {
    if let Some(d) = dir {
        let p = d.join(f);
        if p.is_file() {
            return Some(p.to_string_lossy().into_owned());
        }
        // A bundled plan (`examples/gpu/plans/overlap.toml`) names kernels of
        // `examples/gpu`: take them from the plan's own examples tree, before
        // the current directory and the examples root, which may hold
        // another version's kernel of that name with other parameters.
        let d = if d.as_os_str().is_empty() { Path::new(".") } else { d };
        let d = crate::hostpath::canonicalize(d).unwrap_or_else(|_| d.to_path_buf());
        if let Some(root) = crate::examples::find_root(&[d]) {
            if let Some(p) = crate::examples::resolve_in(&root, f)
                .or_else(|| crate::examples::resolve_in(&root, &format!("gpu/{f}")))
            {
                return Some(p.to_string_lossy().into_owned());
            }
        }
    }
    if Path::new(f).is_file() {
        return Some(f.to_string());
    }
    crate::examples::resolve(f)
        .or_else(|| crate::examples::resolve(&format!("gpu/{f}")))
        .map(|p| p.to_string_lossy().into_owned())
}

fn dims(v: Option<&toml::Value>) -> Result<[u32; 3], String> {
    let one = |x: &toml::Value| {
        x.as_integer()
            .filter(|&n| (1..=u32::MAX as i64).contains(&n))
            .map(|n| n as u32)
            .ok_or("dimensions must be positive integers".to_string())
    };
    match v {
        None => Ok([1, 1, 1]),
        Some(toml::Value::Array(a)) if (1..=3).contains(&a.len()) => {
            let mut d = [1u32; 3];
            for (i, x) in a.iter().enumerate() {
                d[i] = one(x)?;
            }
            Ok(d)
        }
        Some(x @ toml::Value::Integer(_)) => Ok([one(x)?, 1, 1]),
        Some(_) => Err("`grid` and `block` are an integer or a list of 1 to 3 integers".into()),
    }
}

/// Parse buffer `name` (host data only; `addr` is 0).
fn host_buffer(name: &str, spec: &toml::Value) -> SimResult<PlanBuffer> {
    let at = |m: &str| err(format!("buffer `{name}`: {m}"));
    let t = spec.as_table().ok_or_else(|| at("must be a table"))?;
    if let Some(k) = t.keys().find(|k| !["type", "count", "init", "data", "seed"].contains(&k.as_str())) {
        return Err(at(&format!("unknown key `{k}` (type, count, init, data, seed)")));
    }
    let elem = Elem::parse(t.get("type").and_then(|v| v.as_str()).unwrap_or("u32"))?;
    let list = match (t.get("init"), t.get("data")) {
        (Some(toml::Value::Array(a)), None) | (None, Some(toml::Value::Array(a))) => Some(a.clone()),
        (Some(_), Some(_)) => return Err(at("give `init` or `data`, not both")),
        (None, Some(_)) => return Err(at("`data` must be a list of numbers")),
        _ => None,
    };
    let count = match t.get("count") {
        Some(v) => {
            v.as_integer().filter(|&n| n > 0 && n <= 1 << 28).ok_or_else(|| at("`count` must be 1..2^28"))? as usize
        }
        None => list.as_ref().map(|l| l.len()).filter(|&n| n > 0).ok_or_else(|| at("needs `count`"))?,
    };
    let num = |v: &toml::Value| -> SimResult<u32> {
        match (elem, v) {
            (Elem::F32, toml::Value::Float(f)) => Ok((*f as f32).to_bits()),
            (Elem::F32, toml::Value::Integer(i)) => Ok((*i as f32).to_bits()),
            (_, toml::Value::Integer(i)) if (i32::MIN as i64..=u32::MAX as i64).contains(i) => Ok(*i as u32),
            _ => Err(at(&format!("bad value `{v}` for {}", elem.name()))),
        }
    };
    let mut host = vec![0u32; count];
    let mut how = BufInit::Zero;
    if let Some(l) = list {
        how = BufInit::List;
        if l.len() != count {
            return Err(at(&format!("{} values for {count} elements", l.len())));
        }
        for (h, v) in host.iter_mut().zip(&l) {
            *h = num(v)?;
        }
    } else if let Some(init) = t.get("init") {
        // Each buffer starts the stream anew from its seed (see
        // `gpu::init`).
        let mut stream = match t.get("seed") {
            Some(v) => super::init::Stream::new(v.as_integer().ok_or_else(|| at("`seed` must be an integer"))? as u32),
            None => super::init::Stream::default(),
        };
        let kind = match init {
            toml::Value::String(s) => match s.as_str() {
                "zero" => super::init::Init::Zero,
                "iota" => super::init::Init::Iota,
                "ones" => super::init::Init::Ones,
                "rand" => super::init::Init::Rand,
                x => return Err(at(&format!("unknown init `{x}` (zero, iota, ones, rand, a number or a list)"))),
            },
            v => super::init::Init::Value(num(v)?),
        };
        how = match kind {
            super::init::Init::Zero => BufInit::Zero,
            super::init::Init::Iota => BufInit::Iota,
            super::init::Init::Ones => BufInit::Ones,
            super::init::Init::Rand => BufInit::Rand,
            super::init::Init::Value(x) => BufInit::Value(x),
        };
        stream.fill(elem, kind, 0, &mut host);
    }
    Ok(PlanBuffer { name: name.to_string(), elem, count, addr: 0, host, init: how })
}

fn buffer(gpu: &mut Gpu, name: &str, spec: &toml::Value) -> SimResult<PlanBuffer> {
    let mut b = host_buffer(name, spec)?;
    b.addr = gpu.try_alloc(4 * b.count as u64)?;
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::preset;

    const VADD: &str = r#"
        [buffers]
        a = { type = "f32", count = 1000, init = "iota" }
        b = { type = "f32", data = [1.5, 2.5] }
        c = { type = "f32", count = 1000 }
        n = { type = "u32", count = 4, init = 7 }

        [kernels]
        vadd = { file = "vector_add.simt" }

        [[command]]
        upload = "a"
        [[command]]
        stream = 1
        upload = "n"
        [[command]]
        launch = "vadd"
        grid = [4]
        block = 256
        args = ["a", "a", "c", 1000]
        [[command]]
        record = "done"
        [[command]]
        download = "c"
    "#;

    fn ex_dir() -> PathBuf {
        PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/gpu"))
    }

    #[test]
    fn a_plan_file_runs() {
        let pf = PlanFile::parse(VADD, Some(&ex_dir())).unwrap();
        let mut g = Gpu::new(preset("edu-small").unwrap()).unwrap();
        let (r, bufs) = pf.run(&mut g).unwrap();
        assert_eq!(bufs.len(), 4);
        let b = bufs.iter().find(|b| b.name == "b").unwrap();
        assert_eq!((b.count, f32::from_bits(b.host[1])), (2, 2.5));
        let c = r.download_f32s(4);
        assert_eq!(c.len(), 1000);
        assert!(c.iter().enumerate().all(|(i, &v)| v == 2.0 * i as f32));
        assert_eq!(r.kernels.len(), 1);
        assert!(r.events["done"] > 0);
        assert_eq!(r.commands[1].stream, 1);
        let n = bufs.iter().find(|b| b.name == "n").unwrap();
        assert_eq!(g.read_u32s(n.addr, 4), [7; 4]);
    }

    #[test]
    fn the_example_plans_overlap_streams() {
        let run = |f: &str| {
            let pf = PlanFile::load(&format!("{}/plans/{f}", ex_dir().display())).unwrap();
            let mut g = Gpu::new(preset(pf.preset.as_deref().unwrap()).unwrap()).unwrap();
            pf.run(&mut g).unwrap().0
        };
        let (two, one) = (run("overlap.toml"), run("serial.toml"));
        assert_eq!(two.downloads, one.downloads, "same results");
        assert_eq!(two.kernels.len(), 2);
        assert!(two.cycles < one.cycles, "{} vs {}", two.cycles, one.cycles);
        let x: Vec<f32> = one.download_f32s(3);
        assert!(x.iter().enumerate().all(|(i, &v)| v == i as f32 + 1.0));
    }

    #[test]
    fn a_bundled_plan_takes_its_kernels_from_its_own_examples_tree() {
        // Another examples tree (here an older version's, whose saxpy.simt
        // takes its parameters in another order): its plans use its kernels,
        // not those of the examples root or the current directory.
        let tmp = std::env::temp_dir().join(format!("simpipe-plan-kernels-{}", std::process::id()));
        let gpu = tmp.join("tree").join("examples").join("gpu");
        std::fs::create_dir_all(gpu.join("plans")).unwrap();
        std::fs::create_dir_all(tmp.join("tree").join("examples").join("bin")).unwrap();
        std::fs::create_dir_all(tmp.join("out")).unwrap();
        std::fs::write(gpu.join("saxpy.simt"), ".kernel saxpy\n    exit\n").unwrap();
        let got = resolve_kernel("saxpy.simt", Some(&gpu.join("plans")));
        let want = std::fs::canonicalize(gpu.join("saxpy.simt")).unwrap();
        assert_eq!(got.map(|g| std::fs::canonicalize(g).unwrap()), Some(want));
        // A plan outside any examples tree still finds the bundled kernel.
        let got = resolve_kernel("saxpy.simt", Some(&tmp.join("out")));
        assert!(got.is_some_and(|g| g.ends_with("saxpy.simt") && !g.starts_with(tmp.to_str().unwrap())));
        std::fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn plan_file_errors_are_specific() {
        let bad = |t: &str, want: &str| {
            let e = PlanFile::parse(t, Some(&ex_dir()))
                .and_then(|p| p.build(&mut Gpu::new(preset("edu-tiny").unwrap()).unwrap()).map(|_| ()))
                .unwrap_err()
                .to_string();
            assert!(e.contains(want), "{e} does not mention {want}");
        };
        bad("bogus = 1", "unknown key `bogus`");
        bad("[buffers]\na = { type = \"f64\", count = 1 }", "f64");
        bad("[[command]]\nupload = \"x\"", "unknown buffer `x`");
        bad("[[command]]\nupload = \"x\"\nwait = \"e\"", "exactly one");
        bad("[kernels]\nk = { file = \"nope.simt\" }", "not found");
        bad("[[command]]\nlaunch = \"k\"", "unknown kernel `k`");
        bad("[buffers]\na = { count = 2, data = [1] }", "1 values for 2");
        // Arguments are checked against the kernel's parameter kinds: the
        // v0.1.6 order of saxpy.simt (n, a, x, y) fails with a clear error
        // instead of faulting out of bounds.
        let saxpy = |args: &str| {
            format!(
                "[buffers]\nx = {{ count = 8 }}\ny = {{ count = 8 }}\n[kernels]\ns = {{ file = \"saxpy.simt\" }}\n\
                 [[command]]\nlaunch = \"s\"\nblock = 8\nargs = {args}"
            )
        };
        bad(&saxpy("[8, 2.0, \"x\", \"y\"]"), "command 1: kernel `saxpy`: parameter 0 is a buffer, got the scalar 8");
        bad(&saxpy("[\"x\", \"y\", \"x\", 2.0]"), "parameter 2 is a scalar, got buffer `x`");
        bad(
            &saxpy("[\"x\", \"y\", 8]"),
            "kernel `saxpy` takes 4 parameters (buffer, buffer, scalar, scalar), but `args` gives 3",
        );
        let pf = PlanFile::parse(&saxpy("[\"x\", \"y\", 8, 2.0]"), Some(&ex_dir())).unwrap();
        pf.build(&mut Gpu::new(preset("edu-tiny").unwrap()).unwrap()).unwrap();
    }
}
