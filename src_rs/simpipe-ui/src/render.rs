//! How the desktop app draws, and what to do when the graphics cannot start.
//!
//! The app draws with wgpu, which picks Direct3D 12 on Windows, Metal on
//! macOS and Vulkan on Linux, then OpenGL. A computer without a graphics
//! driver still has a software device in most cases: Windows' Basic Render
//! Driver (WARP, through Direct3D 12) and Mesa's llvmpipe or lavapipe on
//! Linux, so virtual machines and remote desktops work. When wgpu cannot
//! start at all, the app tries again with its OpenGL renderer (glow).
//!
//! Environment variables:
//!
//! | Variable | Effect |
//! |---|---|
//! | `SIMPIPE_UI_RENDERER=wgpu\|glow` | Use this renderer only (no fallback) |
//! | `SIMPIPE_UI_SOFTWARE=1` | Draw on a software device (WARP, llvmpipe, lavapipe) even when a GPU is present |
//! | `WGPU_BACKEND=dx12\|vulkan\|metal\|gl` | The graphics API wgpu uses |
//! | `WGPU_POWER_PREF=low\|high` | Prefer the integrated or the discrete GPU |

use std::sync::Arc;

use eframe::egui_wgpu::{self, wgpu};
use eframe::Renderer;

/// The renderer named by `SIMPIPE_UI_RENDERER`, if any.
pub fn requested() -> Result<Option<Renderer>, String> {
    parse_renderer(std::env::var("SIMPIPE_UI_RENDERER").ok().as_deref())
}

/// A renderer by name: `wgpu`, or `glow` (also `gl`, `opengl`); `None` for
/// an empty or missing value.
pub fn parse_renderer(v: Option<&str>) -> Result<Option<Renderer>, String> {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("") | Some("auto") => Ok(None),
        Some("wgpu") => Ok(Some(Renderer::Wgpu)),
        Some("glow" | "gl" | "opengl") => Ok(Some(Renderer::Glow)),
        Some(other) => Err(format!("SIMPIPE_UI_RENDERER={other}: use wgpu or glow")),
    }
}

/// Whether `SIMPIPE_UI_SOFTWARE` asks for a software device.
pub fn software_requested() -> bool {
    truthy(std::env::var("SIMPIPE_UI_SOFTWARE").ok().as_deref())
}

/// `1`, `true`, `yes` or `on`, in any case.
pub fn truthy(v: Option<&str>) -> bool {
    matches!(v.map(|s| s.trim().to_ascii_lowercase()).as_deref(), Some("1" | "true" | "yes" | "on"))
}

/// `opts` set up to draw with `renderer`.
pub fn configure(mut opts: eframe::NativeOptions, renderer: Renderer, software: bool) -> eframe::NativeOptions {
    opts.renderer = renderer;
    if software {
        if let egui_wgpu::WgpuSetup::CreateNew(new) = &mut opts.wgpu_options.wgpu_setup {
            new.native_adapter_selector = Some(Arc::new(software_adapter));
        }
    }
    opts
}

/// Ask Mesa's OpenGL drivers for software drawing too (for the glow
/// fallback), unless the variable is set already. Call at start-up, before
/// other threads exist.
pub fn software_gl() {
    if std::env::var_os("LIBGL_ALWAYS_SOFTWARE").is_none() {
        std::env::set_var("LIBGL_ALWAYS_SOFTWARE", "1");
    }
}

/// The software device among `adapters` that can draw to `surface`.
fn software_adapter(adapters: &[wgpu::Adapter], surface: Option<&wgpu::Surface<'_>>) -> Result<wgpu::Adapter, String> {
    adapters
        .iter()
        .filter(|a| a.get_info().device_type == wgpu::DeviceType::Cpu)
        .find(|a| surface.is_none_or(|s| a.is_surface_supported(s)))
        .cloned()
        .ok_or_else(|| {
            let found: Vec<String> = adapters.iter().map(|a| describe_adapter(&a.get_info())).collect();
            format!(
                "SIMPIPE_UI_SOFTWARE is set, but there is no software graphics device (found: {})",
                found.join("; ")
            )
        })
}

fn describe_adapter(i: &wgpu::AdapterInfo) -> String {
    format!("{} ({:?}, {:?})", i.name, i.backend, i.device_type)
}

/// One line naming the renderer and device the app draws with, for bug
/// reports and the screenshot mode's `renderer.txt`.
pub fn describe(cc: &eframe::CreationContext<'_>) -> String {
    if let Some(rs) = &cc.wgpu_render_state {
        let i = rs.adapter.get_info();
        let driver =
            if i.driver.is_empty() { String::new() } else { format!(", driver {} {}", i.driver, i.driver_info) };
        return format!("wgpu: {}{driver}", describe_adapter(&i));
    }
    if let Some(gl) = &cc.gl {
        use eframe::glow::HasContext;
        // SAFETY: plain queries on the current context.
        let (renderer, version) = unsafe {
            (gl.get_parameter_string(eframe::glow::RENDERER), gl.get_parameter_string(eframe::glow::VERSION))
        };
        return format!("glow: {renderer} (OpenGL {version})");
    }
    "unknown renderer".into()
}

/// The message shown when no renderer could start.
pub fn failure_message(errors: &[(Renderer, String)]) -> String {
    let mut m = String::from("simpipe could not start its graphics.\n\n");
    for (r, e) in errors {
        m += &format!("{r}: {e}\n");
    }
    m += "\nUpdate the graphics driver, or try another renderer: set SIMPIPE_UI_RENDERER=glow, \
          SIMPIPE_UI_SOFTWARE=1 (software drawing) or WGPU_BACKEND=dx12, vulkan or gl. \
          The command line tool, simpipe, needs no graphics.";
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renderer_names() {
        assert_eq!(parse_renderer(None), Ok(None));
        assert_eq!(parse_renderer(Some("")), Ok(None));
        assert_eq!(parse_renderer(Some("auto")), Ok(None));
        assert_eq!(parse_renderer(Some("WGPU")), Ok(Some(Renderer::Wgpu)));
        for g in ["glow", "GL", " opengl "] {
            assert_eq!(parse_renderer(Some(g)), Ok(Some(Renderer::Glow)), "{g}");
        }
        assert!(parse_renderer(Some("vulkan")).unwrap_err().contains("wgpu or glow"));
    }

    #[test]
    fn switches() {
        for t in ["1", "true", "YES", "on"] {
            assert!(truthy(Some(t)), "{t}");
        }
        for f in [None, Some(""), Some("0"), Some("no"), Some("off")] {
            assert!(!truthy(f), "{f:?}");
        }
    }

    #[test]
    fn the_failure_message_names_every_attempt_and_the_knobs() {
        let m = failure_message(&[(Renderer::Wgpu, "no adapter".into()), (Renderer::Glow, "no OpenGL 2".into())]);
        assert!(m.contains("wgpu: no adapter") && m.contains("glow: no OpenGL 2"), "{m}");
        assert!(m.contains("SIMPIPE_UI_RENDERER=glow") && m.contains("SIMPIPE_UI_SOFTWARE=1"));
    }

    #[test]
    fn software_drawing_installs_an_adapter_selector() {
        let o = configure(eframe::NativeOptions::default(), Renderer::Glow, false);
        assert_eq!(o.renderer, Renderer::Glow);
        let o = configure(eframe::NativeOptions::default(), Renderer::Wgpu, true);
        match &o.wgpu_options.wgpu_setup {
            egui_wgpu::WgpuSetup::CreateNew(n) => assert!(n.native_adapter_selector.is_some()),
            _ => panic!("expected a new wgpu setup"),
        }
    }
}
