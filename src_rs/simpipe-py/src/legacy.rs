//! Bindings of `simpipe_core::legacy` (the original simpipe v1 parameters),
//! wrapped by the `simpipe.legacy` Python module. Parameters, permutations
//! and results cross as JSON.

use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use serde_json::{json, Value};
use simpipe_core::legacy::{self, Axis, Params};

use crate::err;

fn parse_json(text: &str, what: &str) -> PyResult<Value> {
    serde_json::from_str(text).map_err(|e| PyValueError::new_err(format!("{what}: {e}")))
}

/// Check a parameter name; unknown names raise `KeyError`.
fn known(name: &str) -> PyResult<()> {
    legacy::lookup(name).map(|_| ()).map_err(|e| PyKeyError::new_err(e.to_string()))
}

/// v1 parameters from a JSON object of `NAME: value`, over the defaults.
fn params_from(json: &str) -> PyResult<Params> {
    let v = parse_json(json, "legacy parameters")?;
    let obj = v.as_object().ok_or_else(|| PyValueError::new_err("legacy parameters must be a JSON object"))?;
    let mut p = Params::default();
    for (k, v) in obj {
        known(k)?;
        p.set(k, v).map_err(err)?;
    }
    Ok(p)
}

/// The v1 parameter table as JSON: a list of objects with `name`,
/// `aliases`, `default`, `values`, `maps_to` and `about`.
#[pyfunction]
fn legacy_params() -> String {
    let d = Params::default();
    let table: Vec<Value> = legacy::PARAMS
        .iter()
        .map(|p| {
            json!({
                "name": p.name,
                "aliases": p.aliases,
                "default": d.get(p.name).expect("listed parameter"),
                "values": p.kind.values(),
                "maps_to": p.maps_to,
                "about": p.about,
            })
        })
        .collect();
    Value::Array(table).to_string()
}

/// The original regression permutations as JSON: `[[name, [values]], ...]`.
#[pyfunction]
fn legacy_rgr() -> String {
    Value::Array(legacy::default_rgr().into_iter().map(|a| json!([a.name, a.values])).collect()).to_string()
}

/// The engine configuration (JSON) that v1 parameters (a JSON object)
/// translate to.
#[pyfunction]
fn legacy_config(params_json: &str) -> PyResult<String> {
    Ok(params_from(params_json)?.to_config().map_err(err)?.to_json())
}

/// Replay a gem5 trace with v1 parameters (a JSON object); returns the
/// statistics as JSON.
#[pyfunction]
#[pyo3(signature = (trace, params_json, max_insts=0))]
fn legacy_run(py: Python<'_>, trace: &str, params_json: &str, max_insts: usize) -> PyResult<String> {
    let p = params_from(params_json)?;
    let trace = trace.to_string();
    py.detach(move || legacy::run(&trace, &p, max_insts)).map(|s| s.to_json()).map_err(err)
}

/// Run every point of the permutations (`[[name, [values]], ...]` as JSON)
/// over the base parameters on a gem5 trace, in parallel on `jobs` threads
/// (0: all). Returns the rows as a JSON list, in permutation order.
#[pyfunction]
#[pyo3(signature = (trace, rgr_json, params_json="{}", max_insts=0, jobs=0))]
fn legacy_regression(
    py: Python<'_>,
    trace: &str,
    rgr_json: &str,
    params_json: &str,
    max_insts: usize,
    jobs: usize,
) -> PyResult<String> {
    let base = params_from(params_json)?;
    let bad = || PyValueError::new_err("permutations must be a list of [name, [values...]] pairs");
    let mut axes = Vec::new();
    for a in parse_json(rgr_json, "permutations")?.as_array().ok_or_else(bad)? {
        let (Some(name), Some(values)) = (a.get(0).and_then(Value::as_str), a.get(1).and_then(Value::as_array)) else {
            return Err(bad());
        };
        known(name)?;
        axes.push(Axis::new(name, values.clone()));
    }
    let trace = trace.to_string();
    let rows = py.detach(move || legacy::regression(&trace, &base, &axes, max_insts, jobs)).map_err(err)?;
    Ok(serde_json::to_string(&rows).unwrap())
}

/// Add the `legacy_*` functions to the extension module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(legacy_params, m)?)?;
    m.add_function(wrap_pyfunction!(legacy_rgr, m)?)?;
    m.add_function(wrap_pyfunction!(legacy_config, m)?)?;
    m.add_function(wrap_pyfunction!(legacy_run, m)?)?;
    m.add_function(wrap_pyfunction!(legacy_regression, m)?)?;
    Ok(())
}
