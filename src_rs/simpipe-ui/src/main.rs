//! simpipe desktop GUI.

// A Windows GUI program: started from Explorer or the Start menu, it opens no
// console window (debug builds keep the console for their messages).
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod arch;
mod catalog;
mod compare;
mod compare_view;
mod config_editor;
mod cores_tab;
mod cores_widgets;
mod demos;
mod export;
mod gpu_cores;
mod gpu_profile;
mod gpu_view;
mod pipeline;
mod session;
mod shots;
mod svg;
mod sweep;
mod theme;
mod views;
mod widgets;
mod wizard;
mod worker;

fn main() -> eframe::Result {
    // Screenshot / video modes render at a fixed 1600x900 window.
    let capture = std::env::var_os("SIMPIPE_UI_SHOTS").is_some()
        || std::env::var_os("SIMPIPE_UI_VIDEO").is_some()
        || std::env::var_os("SIMPIPE_UI_VIDEO_ARCH").is_some();
    let mut size = if capture { [1600.0, 900.0] } else { [1560.0, 960.0] };
    // SIMPIPE_UI_SIZE=WxH overrides the window size (layout checks).
    if let Some((w, h)) = std::env::var("SIMPIPE_UI_SIZE").ok().as_deref().and_then(|v| v.split_once('x')) {
        if let (Ok(w), Ok(h)) = (w.parse::<f32>(), h.parse::<f32>()) {
            size = [w.max(1100.0), h.max(680.0)];
        }
    }
    // Screenshot and video modes start from the defaults: the saved session
    // (its window size, scale and panel widths included) is neither read
    // nor written. eframe gets an empty folder of its own to use instead.
    let capture_store =
        capture.then(|| std::env::temp_dir().join(format!("simpipe-ui-capture-{}", std::process::id())));
    let sized = std::env::var_os("SIMPIPE_UI_SIZE").is_some();
    let mut viewport = eframe::egui::ViewportBuilder::default();
    if capture {
        // A covered window stops getting frames on some systems, which
        // would stall the capture: keep it above other windows.
        viewport = viewport.with_always_on_top();
    }
    let opts = eframe::NativeOptions {
        viewport: viewport
            .with_title("simpipe")
            .with_app_id("simpipe")
            .with_inner_size(size)
            .with_min_inner_size([1100.0, 680.0])
            .with_resizable(!capture)
            .with_icon(std::sync::Arc::new(
                eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon.png")).unwrap_or_default(),
            )),
        persistence_path: capture_store.clone(),
        // An explicit SIMPIPE_UI_SIZE wins over the remembered window size.
        persist_window: !capture && !sized,
        ..Default::default()
    };
    // A file passed on the command line is opened at start-up.
    let initial = std::env::args().nth(1).map(std::path::PathBuf::from);
    let r = eframe::run_native(
        "simpipe",
        opts,
        Box::new(move |cc| {
            let mut a = app::App::new(cc);
            if let Some(p) = &initial {
                a.open_path(p);
            }
            Ok(Box::new(a))
        }),
    );
    if let Some(d) = capture_store {
        let _ = std::fs::remove_dir_all(d);
    }
    r
}
