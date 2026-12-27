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
mod console;
mod cores_tab;
mod cores_widgets;
mod delegated;
mod demos;
mod dialogs;
mod events;
mod export;
mod gpu_cores;
mod gpu_ipc;
mod gpu_plan_view;
mod gpu_profile;
mod gpu_view;
mod launch_issue;
mod machine_picker;
#[cfg(test)]
mod opencl_tests;
mod opencl_ui;
#[cfg(test)]
mod perf_tests;
mod pipeline;
#[cfg(test)]
mod plan_cores_tests;
#[cfg(test)]
mod program_matrix_tests;
mod programs;
mod pyflow;
mod pymode_ui;
mod render;
mod session;
mod settings;
#[cfg(test)]
mod settings_tests;
mod settings_ui;
mod shots;
mod svg;
mod sweep;
mod theme;
mod views;
mod widgets;
mod wizard;
mod worker;
#[cfg(test)]
mod workflow_tests;

fn main() -> eframe::Result {
    // Screenshot / video modes render at a fixed 1600x900 window.
    let capture = std::env::var_os("SIMPIPE_UI_SHOTS").is_some()
        || std::env::var_os("SIMPIPE_UI_VIDEO").is_some()
        || std::env::var_os("SIMPIPE_UI_VIDEO_ARCH").is_some();
    // Screenshot and video modes start from the defaults: the saved session
    // (its window size, scale and panel widths included) is neither read
    // nor written. eframe gets an empty folder of its own to use instead.
    let capture_store =
        capture.then(|| std::env::temp_dir().join(format!("simpipe-ui-capture-{}", std::process::id())));
    let software = render::software_requested();
    if software {
        render::software_gl();
    }
    // A file passed on the command line is opened at start-up.
    let initial = std::env::args_os().nth(1).map(std::path::PathBuf::from);
    let start = |renderer: eframe::Renderer| {
        let opts = render::configure(native_options(capture, capture_store.clone()), renderer, software);
        let initial = initial.clone();
        eframe::run_native(
            "simpipe",
            opts,
            Box::new(move |cc| {
                let line = render::describe(cc);
                if capture {
                    // Which device drew the captures (a software one on most
                    // build machines).
                    eprintln!("simpipe-ui: {line}");
                    if let Some(d) = std::env::var_os("SIMPIPE_UI_SHOTS") {
                        let d = std::path::Path::new(&d);
                        let _ = std::fs::create_dir_all(d);
                        let _ = std::fs::write(d.join("renderer.txt"), format!("{line}\n"));
                    }
                }
                #[cfg(windows)]
                win::taskbar_icon(cc);
                let mut a = app::App::new(cc);
                if let Some(p) = &initial {
                    a.open_path(p);
                }
                Ok(Box::new(a))
            }),
        )
    };
    // wgpu first, then OpenGL if wgpu cannot start; SIMPIPE_UI_RENDERER
    // picks one of them alone.
    let order = match render::requested() {
        Ok(Some(r)) => vec![r],
        Ok(None) => vec![eframe::Renderer::Wgpu, eframe::Renderer::Glow],
        Err(e) => {
            eprintln!("simpipe-ui: {e}");
            vec![eframe::Renderer::Wgpu, eframe::Renderer::Glow]
        }
    };
    let mut errors = vec![];
    let mut result = Ok(());
    for (i, &renderer) in order.iter().enumerate() {
        result = start(renderer);
        match &result {
            Ok(()) => break,
            Err(e) => {
                errors.push((renderer, e.to_string()));
                if let Some(next) = order.get(i + 1) {
                    eprintln!("simpipe-ui: the {renderer} renderer could not start ({e}); trying {next}");
                }
            }
        }
    }
    if let Some(d) = capture_store {
        let _ = std::fs::remove_dir_all(d);
    }
    if result.is_err() {
        let msg = render::failure_message(&errors);
        eprintln!("{msg}");
        // A Windows app started from Explorer has no console to print to.
        #[cfg(windows)]
        if !capture {
            let _ = rfd::MessageDialog::new()
                .set_level(rfd::MessageLevel::Error)
                .set_title("simpipe")
                .set_description(&msg)
                .show();
        }
    }
    result
}

/// The window and session settings (without the renderer).
fn native_options(capture: bool, capture_store: Option<std::path::PathBuf>) -> eframe::NativeOptions {
    let mut size = if capture { [1600.0, 900.0] } else { [1560.0, 960.0] };
    // SIMPIPE_UI_SIZE=WxH overrides the window size (layout checks).
    if let Some((w, h)) = std::env::var("SIMPIPE_UI_SIZE").ok().as_deref().and_then(|v| v.split_once('x')) {
        if let (Ok(w), Ok(h)) = (w.parse::<f32>(), h.parse::<f32>()) {
            size = [w.max(1100.0), h.max(680.0)];
        }
    }
    let sized = std::env::var_os("SIMPIPE_UI_SIZE").is_some();
    let mut viewport = eframe::egui::ViewportBuilder::default();
    if capture {
        // A covered window stops getting frames on some systems, which
        // would stall the capture: keep it above other windows.
        viewport = viewport.with_always_on_top();
    }
    eframe::NativeOptions {
        viewport: viewport
            .with_title("simpipe")
            .with_app_id("simpipe")
            .with_inner_size(size)
            .with_min_inner_size([1100.0, 680.0])
            .with_resizable(!capture)
            .with_icon(std::sync::Arc::new(
                eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon.png")).unwrap_or_default(),
            )),
        persistence_path: capture_store,
        // An explicit SIMPIPE_UI_SIZE wins over the remembered window size.
        persist_window: !capture && !sized,
        ..Default::default()
    }
}

/// Windows: the large icon of the window (taskbar, Alt+Tab), from the icon
/// resource of the executable (see build.rs). winit sets the small one only,
/// which the taskbar would scale up.
#[cfg(windows)]
mod win {
    use eframe::egui_wgpu::wgpu::rwh::{HasWindowHandle, RawWindowHandle};

    #[link(name = "user32")]
    extern "system" {
        fn LoadImageW(instance: isize, name: *const u16, kind: u32, cx: i32, cy: i32, flags: u32) -> isize;
        fn SendMessageW(window: isize, msg: u32, wparam: usize, lparam: isize) -> isize;
        fn GetSystemMetrics(index: i32) -> i32;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> isize;
    }

    const IMAGE_ICON: u32 = 1;
    const LR_SHARED: u32 = 0x8000;
    const WM_SETICON: u32 = 0x0080;
    const ICON_BIG: usize = 1;
    const SM_CXICON: i32 = 11;
    const SM_CYICON: i32 = 12;
    /// The id of the icon group in the resources.
    const ICON_ID: usize = 1;

    pub fn taskbar_icon(cc: &eframe::CreationContext<'_>) {
        let Ok(handle) = cc.window_handle() else { return };
        let RawWindowHandle::Win32(w) = handle.as_raw() else { return };
        // SAFETY: documented Win32 calls on this process's own module and
        // window; a missing resource returns 0, which is checked.
        unsafe {
            let module = GetModuleHandleW(std::ptr::null());
            let (cx, cy) = (GetSystemMetrics(SM_CXICON), GetSystemMetrics(SM_CYICON));
            let icon = LoadImageW(module, ICON_ID as *const u16, IMAGE_ICON, cx, cy, LR_SHARED);
            if icon != 0 {
                SendMessageW(w.hwnd.get(), WM_SETICON, ICON_BIG, icon);
            }
        }
    }
}
