//! simpipe desktop GUI.

mod app;
mod arch;
mod catalog;
mod config_editor;
mod demos;
mod gpu_view;
mod pipeline;
mod shots;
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
    let opts = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("simpipe")
            .with_app_id("simpipe")
            .with_inner_size(size)
            .with_min_inner_size([1100.0, 680.0])
            .with_resizable(!capture)
            .with_icon(std::sync::Arc::new(
                eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon.png")).unwrap_or_default(),
            )),
        ..Default::default()
    };
    // A file passed on the command line is opened at start-up.
    let initial = std::env::args().nth(1).map(std::path::PathBuf::from);
    eframe::run_native(
        "simpipe",
        opts,
        Box::new(move |cc| {
            let mut a = app::App::new(cc);
            if let Some(p) = &initial {
                a.open_path(p);
            }
            Ok(Box::new(a))
        }),
    )
}
