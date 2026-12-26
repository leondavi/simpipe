//! Exports: the run's statistics as JSON (the format of `simpipe run
//! --json`, which the Compare tab loads back), the window or one plot as a
//! PNG image, and plots as SVG (redrawn from the plotted series by
//! [`crate::svg`]).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use eframe::egui::{self, Color32, ColorImage, Rect};

use crate::app::{App, Level, Mode};
use crate::session::{sc, RecentKind};
use crate::svg;
use crate::theme;
use crate::widgets::{self, Icon};

/// Size of exported SVG figures (pixels).
pub const SVG_SIZE: (f64, f64) = (960.0, 540.0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportKind {
    Png,
    Svg,
}

type Slot = Arc<Mutex<Option<Arc<ColorImage>>>>;

/// Frames a requested capture may take before the export gives up (the
/// renderer answers within a frame or two).
const CAPTURE_FRAMES: u16 = 120;

/// A PNG export in progress.
struct Job {
    path: PathBuf,
    /// Crop to this plot (by id), or the whole window.
    plot: Option<String>,
    /// Frames to wait before the capture, so menus have closed.
    wait: u8,
    requested: bool,
    /// Frames since the capture was requested.
    waited: u16,
}

/// PNG captures and the screen rectangles of exportable plots.
#[derive(Default)]
pub struct Exporter {
    job: Option<Job>,
    slot: Slot,
    /// Where each exportable plot was drawn (the last frame).
    rects: HashMap<String, Rect>,
}

impl Exporter {
    /// Record where a plot was drawn.
    pub fn note(&mut self, id: &str, rect: Rect) {
        self.rects.insert(id.to_string(), rect);
    }

    pub fn busy(&self) -> bool {
        self.job.is_some()
    }

    fn start(&mut self, path: PathBuf, plot: Option<String>) {
        // A capture of an abandoned export must not be saved under this name.
        self.slot.lock().unwrap().take();
        self.job = Some(Job { path, plot, wait: 2, requested: false, waited: 0 });
    }

    /// Drive a capture; returns the outcome when one finishes.
    fn poll(&mut self, ctx: &egui::Context) -> Option<Result<PathBuf, String>> {
        let job = self.job.as_mut()?;
        ctx.request_repaint();
        if !job.requested {
            if job.wait > 0 {
                job.wait -= 1;
            } else {
                let slot = self.slot.clone();
                let c2 = ctx.clone();
                ctx.request_screenshot(move |img| {
                    *slot.lock().unwrap() = Some(img);
                    c2.request_repaint();
                });
                job.requested = true;
            }
            return None;
        }
        let img = self.slot.lock().unwrap().take();
        let Some(img) = img else {
            job.waited += 1;
            if job.waited > CAPTURE_FRAMES {
                self.job = None;
                return Some(Err("the window could not be captured (the renderer sent no image)".into()));
            }
            return None;
        };
        let job = self.job.take()?;
        if img.width() == 0 || img.height() == 0 {
            return Some(Err("the window capture was empty".into()));
        }
        let out = match &job.plot {
            None => (*img).clone(),
            Some(id) => {
                let r = self.rects.get(id).copied().ok_or_else(|| format!("plot {id} is not on screen"));
                match r.and_then(|r| crop(&img, r, ctx.pixels_per_point()).ok_or_else(|| "empty plot area".into())) {
                    Ok(c) => c,
                    Err(e) => return Some(Err(e)),
                }
            }
        };
        Some(save_png(&job.path, &out).map(|_| job.path))
    }
}

/// The pixels of `rect` (in points) of a screenshot taken at
/// `pixels_per_point`, clipped to the image; None if nothing is left.
pub fn crop(img: &ColorImage, rect: Rect, pixels_per_point: f32) -> Option<ColorImage> {
    let [w, h] = img.resolution();
    let src = img.pixels();
    let px = |v: f32, max: usize| ((v * pixels_per_point).round().max(0.0) as usize).min(max);
    let (x0, x1) = (px(rect.min.x, w), px(rect.max.x, w));
    let (y0, y1) = (px(rect.min.y, h), px(rect.max.y, h));
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let mut pixels: Vec<Color32> = Vec::with_capacity((x1 - x0) * (y1 - y0));
    for y in y0..y1 {
        pixels.extend_from_slice(&src[y * w + x0..y * w + x1]);
    }
    Some(ColorImage::new([x1 - x0, y1 - y0], pixels))
}

/// `p` with `.<ext>` added when it has another extension or none.
pub fn with_extension(p: &Path, ext: &str) -> PathBuf {
    if simpipe_core::hostpath::has_extension(p, ext) {
        p.to_path_buf()
    } else {
        let mut s = p.as_os_str().to_os_string();
        s.push(".");
        s.push(ext);
        PathBuf::from(s)
    }
}

pub fn save_png(path: &Path, img: &ColorImage) -> Result<(), String> {
    let [w, h] = img.resolution();
    let rgba: Vec<u8> = img.pixels().iter().flat_map(|c| c.to_array()).collect();
    image::save_buffer(path, &rgba, w as u32, h as u32, image::ColorType::Rgba8)
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// A file name made of words: "CoreMark (RISC-V)" -> "coremark-risc-v".
pub fn file_stem(parts: &[&str]) -> String {
    let mut out = String::new();
    for p in parts {
        for ch in p.chars() {
            if ch.is_ascii_alphanumeric() {
                out.push(ch.to_ascii_lowercase());
            } else if !out.ends_with('-') && !out.is_empty() {
                out.push('-');
            }
        }
        if !out.ends_with('-') && !out.is_empty() {
            out.push('-');
        }
    }
    let s = out.trim_end_matches('-').to_string();
    if s.is_empty() {
        "simpipe".into()
    } else {
        s
    }
}

/// The small export button of a plot card: a menu with PNG and SVG.
/// `id` keeps each plot's menu apart.
pub fn plot_menu(ui: &mut egui::Ui, id: &str) -> Option<ExportKind> {
    ui.push_id(("plot_export", id), |ui| {
        let resp = widgets::icon_button(ui, Icon::Export, "Export this plot (PNG image or SVG figure)");
        let mut pick = None;
        egui::Popup::menu(&resp).width(220.0).show(|ui| {
            if ui.button("Save as PNG image...").on_hover_text("The plot as shown, in pixels").clicked() {
                pick = Some(ExportKind::Png);
                ui.close();
            }
            if ui.button("Save as SVG figure...").on_hover_text("Vector figure in a light style, for papers").clicked()
            {
                pick = Some(ExportKind::Svg);
                ui.close();
            }
        });
        pick
    })
    .inner
}

/// A card heading with the plot export menu at the right.
pub fn plot_header(ui: &mut egui::Ui, title: &str, id: &str) -> Option<ExportKind> {
    let mut pick = None;
    ui.horizontal(|ui| {
        ui.label(theme::h(title));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            pick = plot_menu(ui, id);
        });
    });
    ui.add_space(4.0);
    pick
}

/// sRGB of a theme colour, for SVG series.
pub fn rgb(c: Color32) -> [u8; 3] {
    [c.r(), c.g(), c.b()]
}

impl App {
    /// Drive PNG captures; call once per frame.
    pub(crate) fn export_frame(&mut self, ctx: &egui::Context) {
        match self.export.poll(ctx) {
            Some(Ok(p)) => {
                self.log(Level::Info, format!("image saved to {}", p.display()));
                self.toast(Level::Info, format!("Image saved: {}", crate::session::file_label(&p)));
            }
            Some(Err(e)) => self.log(Level::Error, format!("image not saved: {e}")),
            None => {}
        }
    }

    /// Export a plot: a PNG crop of the screen, or an SVG redrawn from `chart`.
    pub(crate) fn export_plot(&mut self, kind: ExportKind, id: &str, chart: svg::Chart) {
        let stem = file_stem(&[&self.program_name, &chart.title]);
        match kind {
            ExportKind::Png => {
                if let Some(p) = crate::dialogs::FileDialog::new()
                    .set_title("Save the plot as a PNG image")
                    .add_filter("PNG image", &["png"])
                    .set_file_name(format!("{stem}.png"))
                    .save_file()
                {
                    self.export.start(with_extension(&p, "png"), Some(id.to_string()));
                }
            }
            ExportKind::Svg => {
                if let Some(p) = crate::dialogs::FileDialog::new()
                    .set_title("Save the plot as an SVG figure")
                    .add_filter("SVG figure", &["svg"])
                    .set_file_name(format!("{stem}.svg"))
                    .save_file()
                {
                    let p = with_extension(&p, "svg");
                    let text = svg::render(&chart, SVG_SIZE.0, SVG_SIZE.1);
                    match std::fs::write(&p, text) {
                        Ok(_) => self.log(Level::Info, format!("figure saved to {}", p.display())),
                        Err(e) => self.log(Level::Error, format!("{}: {e}", p.display())),
                    }
                }
            }
        }
    }

    /// Export the window as a PNG image (Cmd+Shift+E).
    pub(crate) fn export_view_png(&mut self) {
        let tab = format!("{:?}", self.tab);
        let stem = file_stem(&["simpipe", &tab]);
        if let Some(p) = crate::dialogs::FileDialog::new()
            .set_title("Save the window as a PNG image")
            .add_filter("PNG image", &["png"])
            .set_file_name(format!("{stem}.png"))
            .save_file()
        {
            self.start_window_png(&p);
        }
    }

    /// Capture the window into the PNG file `p` (`.png` added when missing);
    /// the image is saved a few frames later, when the renderer answers.
    pub(crate) fn start_window_png(&mut self, p: &Path) {
        self.export.start(with_extension(p, "png"), None);
    }

    /// The statistics JSON of the current run (CPU) or launch (GPU), as the
    /// CLI's `--json` writes it.
    pub(crate) fn stats_json(&self) -> Option<(String, String)> {
        match self.mode {
            Mode::Cpu => {
                let s = self.snap.as_ref().filter(|s| s.stats.cycles > 0)?;
                Some((s.stats.to_json(), file_stem(&[&self.program_name, &self.preset, "stats"])))
            }
            Mode::Gpu => {
                let r = self.gpu_result.as_ref()?;
                Some((r.stats.to_json(), file_stem(&[&r.stats.kernel, &self.gpu_preset, "stats"])))
            }
        }
    }

    /// Export the statistics as JSON (Cmd+E).
    pub(crate) fn export_stats_json(&mut self) {
        let Some((text, stem)) = self.stats_json() else {
            let what = if self.mode == Mode::Cpu { "Run a program" } else { "Launch a kernel" };
            self.toast(Level::Info, format!("Nothing to export yet: {what} first."));
            return;
        };
        let partial = self.stats_partial();
        let Some(p) = crate::dialogs::FileDialog::new()
            .set_title(if partial { "Export statistics so far (JSON)" } else { "Export statistics (JSON)" })
            .add_filter("JSON", &["json"])
            .set_file_name(format!("{stem}.json"))
            .save_file()
        else {
            return;
        };
        self.write_stats_json(&p, &text);
    }

    /// Whether the CPU run is still going (its statistics are partial).
    fn stats_partial(&self) -> bool {
        self.mode == Mode::Cpu && self.snap.as_ref().is_some_and(|s| !s.done)
    }

    /// Write statistics `text` to `p` (`.json` added when missing); the path
    /// written.
    pub(crate) fn write_stats_json(&mut self, p: &Path, text: &str) -> Option<PathBuf> {
        let p = with_extension(p, "json");
        let partial = self.stats_partial();
        match std::fs::write(&p, text) {
            Ok(_) => {
                if self.mode == Mode::Cpu {
                    self.note_recent(&p, RecentKind::Results);
                }
                let note = if partial { " (the run is not finished: statistics so far)" } else { "" };
                self.log(Level::Info, format!("statistics saved to {}{note}", p.display()));
                let so_far = if partial { " (so far)" } else { "" };
                self.toast(Level::Info, format!("Statistics{so_far} saved: {}", crate::session::file_label(&p)));
                Some(p)
            }
            Err(e) => {
                self.log(Level::Error, format!("statistics not saved: {}: {e}", p.display()));
                None
            }
        }
    }

    /// File menu entries for exports (inside the More menu).
    pub(crate) fn export_menu_items(&mut self, ui: &mut egui::Ui) -> Option<u8> {
        let mut act = None;
        let can = self.stats_json().is_some();
        let r = ui.add_enabled(can, egui::Button::new("Export statistics (JSON)...").shortcut_text(sc("E")));
        if r.on_hover_text("The format of simpipe run --json; the Compare tab loads it back").clicked() {
            act = Some(1);
            ui.close();
        }
        if ui.add(egui::Button::new("Export window as PNG...").shortcut_text(sc("Shift+E"))).clicked() {
            act = Some(2);
            ui.close();
        }
        act
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::{pos2, Color32};

    fn img(w: usize, h: usize) -> ColorImage {
        let px = (0..w * h).map(|i| Color32::from_rgb((i % w) as u8, (i / w) as u8, 0)).collect();
        ColorImage::new([w, h], px)
    }

    #[test]
    fn crop_scales_points_to_pixels_and_clips() {
        let im = img(40, 20);
        // 2 pixels per point: points (5,2)-(10,6) are pixels (10,4)-(20,12).
        let c = crop(&im, Rect::from_min_max(pos2(5.0, 2.0), pos2(10.0, 6.0)), 2.0).unwrap();
        assert_eq!(c.resolution(), [10, 8]);
        assert_eq!(c.pixels()[0], Color32::from_rgb(10, 4, 0));
        assert_eq!(*c.pixels().last().unwrap(), Color32::from_rgb(19, 11, 0));
        // Partly outside: clipped to the image.
        let c = crop(&im, Rect::from_min_max(pos2(-5.0, -5.0), pos2(100.0, 3.0)), 1.0).unwrap();
        assert_eq!(c.resolution(), [40, 3]);
        // Entirely outside or empty: nothing.
        assert!(crop(&im, Rect::from_min_max(pos2(50.0, 0.0), pos2(60.0, 5.0)), 1.0).is_none());
        assert!(crop(&im, Rect::from_min_max(pos2(3.0, 3.0), pos2(3.0, 9.0)), 1.0).is_none());
    }

    #[test]
    fn png_files_round_trip() {
        let dir = std::env::temp_dir().join(format!("simpipe-ui-export-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.png");
        save_png(&p, &img(7, 3)).unwrap();
        let back = image::open(&p).unwrap().to_rgba8();
        assert_eq!((back.width(), back.height()), (7, 3));
        assert_eq!(back.get_pixel(6, 2).0, [6, 2, 0, 255]);
        std::fs::remove_dir_all(&dir).ok();
        assert!(save_png(Path::new("/nonexistent/dir/x.png"), &img(1, 1)).is_err());
    }

    #[test]
    fn file_stems_are_plain_words() {
        assert_eq!(file_stem(&["CoreMark (RISC-V)", "ooo-medium", "stats"]), "coremark-risc-v-ooo-medium-stats");
        assert_eq!(file_stem(&["", "IPC over time"]), "ipc-over-time");
        assert_eq!(file_stem(&["..."]), "simpipe");
    }
}
