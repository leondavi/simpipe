//! Bindings of `simpipe_core::archlib` (the architecture library and user
//! architectures) and TOML reading, used by `simpipe.arch`. Results cross
//! as JSON.

use std::path::Path;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde_json::{json, Value};
use simpipe_core::archlib::{self, ArchEntry, Resolved};

fn json_err(e: serde_json::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn entries(list: Vec<ArchEntry>) -> PyResult<String> {
    serde_json::to_string(&list).map_err(json_err)
}

fn resolved(r: &Resolved) -> Value {
    json!({
        "kind": r.kind,
        "value": r.value,
        "meta": r.meta,
        "file": r.file.as_ref().map(|f| f.display().to_string()),
    })
}

/// The built-in library entries (JSON list).
#[pyfunction]
fn arch_library(py: Python<'_>) -> PyResult<String> {
    entries(py.detach(archlib::library))
}

/// Every discovered architecture, user entries first (JSON list).
#[pyfunction]
fn arch_discover(py: Python<'_>) -> PyResult<String> {
    entries(py.detach(archlib::discover))
}

/// Resolve a path or architecture name (JSON object: kind, value, meta, file).
#[pyfunction]
fn arch_resolve(py: Python<'_>, arg: &str) -> PyResult<String> {
    let r = py.detach(|| archlib::resolve(arg)).map_err(PyValueError::new_err)?;
    serde_json::to_string(&resolved(&r)).map_err(json_err)
}

/// The complete CPU configuration (JSON) of `-c ARG`, read as the `simpipe`
/// command line reads it: a JSON or TOML file merged over `base` (unless it
/// names its own preset), else a library or user architecture by name.
#[pyfunction]
fn cpu_config_arg(py: Python<'_>, arg: &str, base: &str) -> PyResult<String> {
    let c = py.detach(|| archlib::cpu_config_arg(arg, base)).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(c.to_json())
}

/// A TOML document as JSON (a removed CPU cache level written `false`
/// becomes null).
#[pyfunction]
fn toml_to_json(text: &str) -> PyResult<String> {
    let v = archlib::parse_text(text, true).map_err(PyValueError::new_err)?;
    serde_json::to_string(&v).map_err(json_err)
}

/// The user architecture directories in search order (JSON list).
#[pyfunction]
fn arch_user_dirs() -> PyResult<String> {
    serde_json::to_string(&archlib::user_dirs().iter().map(|p| p.display().to_string()).collect::<Vec<_>>())
        .map_err(json_err)
}

/// Install architecture file `path` into the user architectures directory
/// as `name` (default: its `[arch].name`, else the file stem), copying the
/// directories of its Python units; returns the installed file's path.
#[pyfunction]
#[pyo3(signature = (path, name=None, overwrite=false))]
fn arch_install(py: Python<'_>, path: &str, name: Option<&str>, overwrite: bool) -> PyResult<String> {
    py.detach(|| {
        let plan = archlib::plan_install(Path::new(path), name)?;
        archlib::install(&plan, overwrite)
    })
    .map(|p| p.display().to_string())
    .map_err(PyValueError::new_err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(arch_library, m)?)?;
    m.add_function(wrap_pyfunction!(arch_discover, m)?)?;
    m.add_function(wrap_pyfunction!(arch_resolve, m)?)?;
    m.add_function(wrap_pyfunction!(cpu_config_arg, m)?)?;
    m.add_function(wrap_pyfunction!(toml_to_json, m)?)?;
    m.add_function(wrap_pyfunction!(arch_user_dirs, m)?)?;
    m.add_function(wrap_pyfunction!(arch_install, m)?)?;
    Ok(())
}
