//! Bindings of `simpipe_core::figure` (architecture figures as SVG).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use simpipe_core::config::SimConfig;
use simpipe_core::figure::{cpu_figure, gpu_figure, Detail, FigureOptions, Theme};
use simpipe_core::gpu::config::GpuConfig;

/// The SVG figure of a configuration (JSON) of kind `cpu` or `gpu`.
///
/// A CPU configuration may be partial (it is merged over its `preset`, as
/// everywhere else); a GPU configuration is complete, or partial with a
/// `preset` key.
#[pyfunction]
#[pyo3(signature = (config_json, kind="cpu", theme="light", detail="auto", width=1200))]
fn arch_figure(
    py: Python<'_>,
    config_json: &str,
    kind: &str,
    theme: &str,
    detail: &str,
    width: u32,
) -> PyResult<String> {
    let theme = Theme::from_name(theme)
        .ok_or_else(|| PyValueError::new_err(format!("unknown figure theme `{theme}` (light, dark)")))?;
    let detail = Detail::from_name(detail)
        .ok_or_else(|| PyValueError::new_err(format!("unknown figure detail `{detail}` (auto, chip, core)")))?;
    let o = FigureOptions { theme, detail, width, title: None };
    let v: serde_json::Value =
        serde_json::from_str(config_json).map_err(|e| PyValueError::new_err(format!("configuration: {e}")))?;
    match kind {
        "cpu" => {
            let cfg = SimConfig::from_partial(v).map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok(py.detach(|| cpu_figure(&cfg, &o)))
        }
        "gpu" => {
            let preset = v.get("preset").and_then(|p| p.as_str()).map(str::to_string);
            let cfg = match preset {
                Some(p) => GpuConfig::from_partial_over(v, &p),
                None => serde_json::from_value::<GpuConfig>(v)
                    .map_err(|e| simpipe_core::SimError::Config(format!("GPU configuration: {e}"))),
            }
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok(py.detach(|| gpu_figure(&cfg, &o)))
        }
        _ => Err(PyValueError::new_err(format!("unknown configuration kind `{kind}` (cpu, gpu)"))),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(arch_figure, m)?)?;
    Ok(())
}
