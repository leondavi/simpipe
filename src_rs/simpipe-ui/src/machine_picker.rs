//! The machine picker: presets, the built-in architecture library and the
//! user's architectures, with chips for custom and Python units, plus
//! Import, Save as architecture and Open folder.

use std::path::{Path, PathBuf};
use std::time::Instant;

use eframe::egui::{self, vec2, Color32, CornerRadius, FontId, RichText, Sense, Stroke, StrokeKind};
use simpipe_core::archlib::{self, ArchKind, ArchSource};
use simpipe_core::config::{self, SimConfig};
use simpipe_core::gpu;

use crate::app::{gpu_preset_desc, ui_cpu_defaults, ui_gpu_defaults, App, Level, Mode};
use crate::theme;
use crate::widgets::{self, Icon, Kind};

/// One architecture of the picker.
#[derive(Clone, Debug, PartialEq)]
pub struct PickEntry {
    pub name: String,
    pub description: String,
    pub kind: ArchKind,
    pub source: ArchSource,
    pub path: Option<PathBuf>,
    /// The architecture has custom units (built-in or Python).
    pub custom: bool,
    /// Python modules it imports.
    pub needs_python: Vec<String>,
    pub error: Option<String>,
}

/// The architectures, read when the picker opens (at most every 2 s).
#[derive(Default)]
pub struct PickerCache {
    at: Option<Instant>,
    pub entries: Vec<PickEntry>,
    /// Screenshot mode: scroll the popup to the Library section.
    pub scroll_to_library: bool,
    /// Screenshot mode: scroll to "Your architectures" instead.
    pub scroll_to_user: bool,
    /// Screenshot mode: show this entry's tooltip.
    pub tip_for: Option<String>,
    /// An imported file waiting for the Import sheet's confirmation (it
    /// imports Python code, or replaces an installed architecture).
    pub import: Option<archlib::InstallPlan>,
}

/// A wrapped hint line, left-aligned (menus justify wrapped text otherwise).
fn hint_line(ui: &mut egui::Ui, text: RichText) {
    ui.with_layout(egui::Layout::top_down(egui::Align::Min), |ui| ui.label(text));
}

/// Whether a partial configuration tree has custom units.
fn has_custom(v: &serde_json::Value) -> bool {
    let nonempty = |x: Option<&serde_json::Value>| x.and_then(|u| u.as_array()).is_some_and(|a| !a.is_empty());
    nonempty(v.get("custom").and_then(|c| c.get("units"))) || nonempty(v.get("custom_units"))
}

/// Every library and user architecture.
pub fn list_entries() -> Vec<PickEntry> {
    archlib::discover()
        .into_iter()
        .map(|e| {
            let custom = e.error.is_none()
                && archlib::resolve(
                    e.path.as_deref().map(|p| p.to_string_lossy().into_owned()).as_deref().unwrap_or(&e.name),
                )
                .map(|r| has_custom(&r.value))
                .unwrap_or(false);
            PickEntry {
                description: e.meta.description.clone(),
                name: e.name,
                kind: e.kind,
                source: e.source,
                path: e.path,
                custom: custom || !e.needs_python.is_empty(),
                needs_python: e.needs_python,
                error: e.error,
            }
        })
        .collect()
}

/// A small chip (the stat-pill style, caption only).
pub(crate) fn chip(ui: &mut egui::Ui, text: &str, color: Color32) {
    let font = FontId::new(10.0, theme::semibold());
    let g = ui.painter().layout_no_wrap(text.to_uppercase(), font, color);
    let (r, _) = ui.allocate_exact_size(vec2(g.size().x + 14.0, 18.0), Sense::hover());
    ui.painter().rect(
        r,
        CornerRadius::same(9),
        theme::BG,
        Stroke::new(1.0, theme::mix(theme::BORDER, color, 0.45)),
        StrokeKind::Inside,
    );
    ui.painter().galley(egui::pos2(r.left() + 7.0, r.center().y - g.size().y / 2.0), g, color);
}

enum Pick {
    Preset(String),
    Arch(PickEntry),
    PythonOff,
    Import,
    Save,
    Folder,
}

impl App {
    /// The architectures for the picker (cached; the screenshot mode sets
    /// its own).
    fn picker_entries(&mut self) -> Vec<PickEntry> {
        let stale = self.picker.at.is_none_or(|t| t.elapsed().as_secs_f32() > 2.0);
        if stale && !self.session.capture {
            self.picker.entries = list_entries();
            self.picker.at = Some(Instant::now());
        }
        let kind = if self.mode == Mode::Gpu { ArchKind::Gpu } else { ArchKind::Cpu };
        self.picker.entries.iter().filter(|e| e.kind == kind).cloned().collect()
    }

    /// The popup of the MACHINE picker.
    pub(crate) fn machine_picker_popup(&mut self, resp: &egui::Response) {
        let (cur, presets): (String, Vec<(String, String)>) = match self.mode {
            Mode::Cpu => {
                (self.preset.clone(), config::PRESETS.iter().map(|(n, d)| (n.to_string(), d.to_string())).collect())
            }
            Mode::Gpu => {
                (self.gpu_preset.clone(), gpu::PRESETS.iter().map(|n| (n.to_string(), gpu_preset_desc(n))).collect())
            }
        };
        let mut pick = None;
        if std::mem::take(&mut self.picker_open_shot) {
            egui::Popup::open_id(&resp.ctx, egui::Popup::default_response_id(resp));
        }
        // Read the architectures and the Python-mode state only while the
        // popup is open: a closed picker costs nothing per frame.
        let open = resp.clicked() || egui::Popup::is_id_open(&resp.ctx, egui::Popup::default_response_id(resp));
        if !open {
            return;
        }
        let entries = self.picker_entries();
        let py_on = self.session.capture && self.session.settings.python_components
            || (!self.session.capture && simpipe_core::pymode::state().enabled);
        let scroll_lib = self.session.capture && self.picker.scroll_to_library;
        let scroll_user = self.session.capture && self.picker.scroll_to_user;
        let tip_for = if self.session.capture { self.picker.tip_for.clone() } else { None };
        egui::Popup::menu(resp).width(400.0).show(|ui| {
            egui::ScrollArea::vertical().max_height(420.0).show(ui, |ui| {
                ui.label(theme::caption("Presets"));
                for (k, (n, d)) in presets.iter().enumerate() {
                    let r = ui.add(egui::Button::selectable(*n == cur, RichText::new(n).family(theme::semibold())));
                    if scroll_lib && k + 1 == presets.len() {
                        // The end of the presets, the library and the user list.
                        r.scroll_to_me(Some(egui::Align::TOP));
                    }
                    hint_line(ui, theme::hint(d.clone()));
                    ui.add_space(2.0);
                    if r.clicked() {
                        pick = Some(Pick::Preset(n.clone()));
                        ui.close();
                    }
                }
                for (title, source) in [("Library", ArchSource::Library), ("Your architectures", ArchSource::User)] {
                    let list: Vec<&PickEntry> = entries.iter().filter(|e| e.source == source).collect();
                    if list.is_empty() && source == ArchSource::Library {
                        continue;
                    }
                    ui.add_space(6.0);
                    let c = ui.label(theme::caption(title));
                    if scroll_user && source == ArchSource::User {
                        c.scroll_to_me(Some(egui::Align::TOP));
                    }
                    if list.is_empty() {
                        hint_line(
                            ui,
                            theme::hint("None yet: import an architecture file, or save the current machine."),
                        );
                    }
                    for e in list {
                        let tip = tip_for.as_deref() == Some(e.name.as_str());
                        if let Some(p) = arch_row(ui, e, *e.name == cur, py_on, tip) {
                            pick = Some(p);
                            ui.close();
                        }
                    }
                }
                ui.add_space(4.0);
                ui.separator();
                if widgets::button(ui, Some(Icon::Upload), "Import architecture file...", Kind::Ghost).clicked() {
                    pick = Some(Pick::Import);
                    ui.close();
                }
                if self.mode == Mode::Cpu
                    && widgets::button(ui, Some(Icon::Save), "Save current machine as architecture...", Kind::Ghost)
                        .clicked()
                {
                    pick = Some(Pick::Save);
                    ui.close();
                }
                if widgets::button(ui, Some(Icon::Open), "Open architectures folder", Kind::Ghost).clicked() {
                    pick = Some(Pick::Folder);
                    ui.close();
                }
            });
        });
        match pick {
            Some(Pick::Preset(n)) => match self.mode {
                Mode::Cpu => self.set_preset(&n),
                Mode::Gpu => self.set_gpu_preset(&n),
            },
            Some(Pick::Arch(e)) => self.set_arch(&e.name, e.path.as_deref()),
            Some(Pick::PythonOff) => {
                self.session.settings_open = true;
                self.py.scroll_to = true;
            }
            Some(Pick::Import) => self.import_arch(),
            Some(Pick::Save) => self.save_arch(),
            Some(Pick::Folder) => {
                crate::pymode_ui::open_in_file_manager(&simpipe_core::pymode::home().join("architectures"))
            }
            None => {}
        }
    }

    /// Load architecture `name` (or the file `path`) as the machine.
    pub(crate) fn set_arch(&mut self, name: &str, path: Option<&Path>) {
        let arg = path.map(|p| p.to_string_lossy().into_owned()).unwrap_or_else(|| name.to_string());
        let r = match archlib::resolve(&arg) {
            Ok(r) => r,
            Err(e) => return self.log(Level::Error, e),
        };
        match r.kind {
            ArchKind::Cpu => match archlib::cpu_config(&r, "ooo-medium") {
                Ok(c) => {
                    self.mode = Mode::Cpu;
                    self.preset = name.to_string();
                    self.arch_file = r.file.clone();
                    self.cfg_editor.defaults = serde_json::to_value(&c).unwrap_or_default();
                    self.cfg_value = serde_json::to_value(ui_cpu_defaults(c)).unwrap_or_default();
                    self.apply_config();
                    if self.py_machine() {
                        self.log(
                            Level::Info,
                            format!("{name} has Python components: it runs in the Python environment"),
                        );
                    }
                }
                Err(e) => self.log(Level::Error, format!("{name}: {e}")),
            },
            ArchKind::Gpu => match archlib::gpu_config(&r, "edu-small") {
                Ok(c) => {
                    self.mode = Mode::Gpu;
                    self.gpu_preset = name.to_string();
                    self.gpu_editor.defaults = serde_json::to_value(&c).unwrap_or_default();
                    self.gpu_cfg_value = serde_json::to_value(ui_gpu_defaults(c)).unwrap_or_default();
                }
                Err(e) => self.log(Level::Error, format!("{name}: {e}")),
            },
        }
    }

    /// A preset or an architecture by name (Revert, session restore).
    pub(crate) fn set_machine(&mut self, name: &str) -> bool {
        if config::preset(name).is_some() {
            self.set_preset(name);
            return true;
        }
        match archlib::resolve(name) {
            Ok(r) if r.kind == ArchKind::Cpu => {
                self.set_arch(name, r.file.as_deref());
                true
            }
            _ => false,
        }
    }

    fn import_arch(&mut self) {
        if self.session.capture {
            return;
        }
        let Some(p) = crate::dialogs::FileDialog::new()
            .set_title("Import an architecture file")
            .add_filter("Architecture (TOML/JSON)", &["toml", "json"])
            .pick_file()
        else {
            return;
        };
        self.note_recent(&p, crate::session::RecentKind::Config);
        self.import_file(&p);
    }

    /// Import architecture file `p`: install a copy into the user
    /// architectures (with its Python component directories), then select
    /// it. A file that imports Python code, or that would replace an
    /// installed architecture, waits for the Import sheet. A file already
    /// in the architectures folder is selected as it is.
    pub(crate) fn import_file(&mut self, p: &Path) {
        let dir = archlib::user_dir();
        if let (Ok(f), Ok(d)) = (p.canonicalize(), dir.canonicalize()) {
            if f.starts_with(&d) {
                let name = archlib::discover()
                    .into_iter()
                    .find(|e| e.path.as_deref().and_then(|q| q.canonicalize().ok()).as_deref() == Some(f.as_path()))
                    .map(|e| e.name)
                    .unwrap_or_else(|| p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default());
                return self.set_arch(&name, Some(p));
            }
        }
        match archlib::plan_install(p, None) {
            Ok(plan) if plan.python.is_empty() && !plan.exists => self.finish_import(&plan),
            Ok(plan) => self.picker.import = Some(plan),
            Err(e) => self.log(Level::Error, e),
        }
    }

    fn finish_import(&mut self, plan: &archlib::InstallPlan) {
        match archlib::install(plan, plan.exists) {
            Ok(dest) => {
                self.picker.at = None;
                self.toast(Level::Info, format!("Imported {} into your architectures", plan.name));
                self.set_arch(&plan.name, Some(&dest));
            }
            Err(e) => self.log(Level::Error, e),
        }
    }

    /// The Import sheet: what the imported architecture will run and where
    /// it goes, with Import (or Replace) and Cancel.
    pub(crate) fn import_sheet(&mut self, ctx: &egui::Context) {
        use crate::pymode_ui::{buttons_right, python_code_list, sheet_modal, warning_card};
        let Some(plan) = self.picker.import.clone() else { return };
        let mut act = None;
        let width = 520.0f32.min(ctx.content_rect().width() - 80.0).max(300.0);
        let title = if plan.exists { "Replace architecture?" } else { "Import architecture?" };
        let resp = sheet_modal(ctx, "arch-import", title, width, |ui| {
            if !plan.python.is_empty() {
                warning_card(
                    ui,
                    &[
                        "This architecture runs Python code on your computer when it simulates.",
                        "Import it only if you trust where it came from.",
                    ],
                );
                ui.add_space(10.0);
                ui.label(theme::caption("Python code it will run"));
                python_code_list(ui, &plan.python);
                ui.add_space(8.0);
            }
            ui.label(theme::caption("Destination"));
            ui.label(RichText::new(plan.dest.display().to_string()).monospace().size(11.5).color(theme::TEXT_2));
            if !plan.copies.is_empty() {
                ui.label(theme::hint(format!(
                    "Its component folder{} {} copied next to it.",
                    if plan.copies.len() > 1 { "s" } else { "" },
                    if plan.copies.len() > 1 { "are" } else { "is" }
                )));
            }
            if plan.exists {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!(
                        "An architecture named {} is installed already: importing replaces it.",
                        plan.name
                    ))
                    .color(theme::WARN),
                );
            }
            ui.add_space(10.0);
            buttons_right(ui, |ui| {
                let label = if plan.exists { "Replace" } else { "Import" };
                if widgets::button(ui, None, label, Kind::Primary).clicked() {
                    act = Some(true);
                }
                if widgets::button(ui, None, "Cancel", Kind::Secondary).clicked() {
                    act = Some(false);
                }
            });
        });
        if resp.should_close() && act.is_none() {
            act = Some(false);
        }
        match act {
            Some(true) => {
                self.picker.import = None;
                if !self.session.capture {
                    self.finish_import(&plan);
                }
            }
            Some(false) => self.picker.import = None,
            None => {}
        }
    }

    /// Write the left panel's machine as an architecture file: the values
    /// that differ from its preset, plus `[arch]` metadata.
    fn save_arch(&mut self) {
        if self.session.capture {
            return;
        }
        let dir = simpipe_core::pymode::home().join("architectures");
        let _ = std::fs::create_dir_all(&dir);
        let Some(p) = crate::dialogs::FileDialog::new()
            .set_title("Save the machine as an architecture")
            .set_directory(&dir)
            .set_file_name("my-machine.toml")
            .add_filter("Architecture (TOML)", &["toml"])
            .save_file()
        else {
            return;
        };
        match arch_toml(&self.cfg_value, &p) {
            Ok(text) => match std::fs::write(&p, text) {
                Ok(()) => {
                    self.picker.at = None;
                    self.toast(Level::Info, format!("Saved {}", p.display()));
                }
                Err(e) => self.log(Level::Error, format!("{}: {e}", p.display())),
            },
            Err(e) => self.log(Level::Error, e),
        }
    }
}

/// The TOML of an architecture file for configuration tree `cfg`, saved as
/// `path`: `[arch]` metadata, `preset` and the keys that differ from it.
pub fn arch_toml(cfg: &serde_json::Value, path: &Path) -> Result<String, String> {
    let c: SimConfig = serde_json::from_value(cfg.clone()).map_err(|e| e.to_string())?;
    let base_name = config::PRESETS
        .iter()
        .map(|(n, _)| *n)
        .min_by_key(|n| {
            let b = serde_json::to_value(config::preset(n).unwrap()).unwrap();
            let mut d = serde_json::Map::new();
            diff(&b, cfg, &mut d);
            serde_json::to_string(&d).map(|s| s.len()).unwrap_or(usize::MAX)
        })
        .unwrap_or("ooo-medium");
    let base = serde_json::to_value(config::preset(base_name).unwrap()).unwrap();
    let mut partial = serde_json::Map::new();
    diff(&base, &serde_json::to_value(&c).unwrap(), &mut partial);
    let name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "machine".into());
    let mut doc = serde_json::Map::new();
    doc.insert(
        "arch".into(),
        serde_json::json!({"name": name, "description": format!("Saved from the simpipe app (based on {base_name})"), "kind": "cpu"}),
    );
    doc.insert("preset".into(), base_name.into());
    for (k, v) in partial {
        doc.insert(k, v);
    }
    let mut out = String::new();
    emit_table(&mut out, &[], &doc);
    Ok(out)
}

/// A TOML value (inline): JSON scalars and arrays are valid TOML literals,
/// tables become inline tables.
fn inline(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::Object(m) => {
            let items: Vec<String> = m.iter().map(|(k, v)| format!("{} = {}", key(k), inline(v))).collect();
            format!("{{ {} }}", items.join(", "))
        }
        serde_json::Value::Array(a) => format!("[{}]", a.iter().map(inline).collect::<Vec<_>>().join(", ")),
        other => other.to_string(),
    }
}

fn key(k: &str) -> String {
    if !k.is_empty() && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
        k.to_string()
    } else {
        serde_json::Value::String(k.to_string()).to_string()
    }
}

/// Emit `m` as the table at `path`: its plain keys, then its sub-tables
/// and arrays of tables.
fn emit_table(out: &mut String, path: &[String], m: &serde_json::Map<String, serde_json::Value>) {
    let is_table_array =
        |v: &serde_json::Value| v.as_array().is_some_and(|a| !a.is_empty() && a.iter().all(|x| x.is_object()));
    for (k, v) in m {
        if !v.is_object() && !is_table_array(v) {
            out.push_str(&format!("{} = {}\n", key(k), inline(v)));
        }
    }
    for (k, v) in m {
        let mut p = path.to_vec();
        p.push(key(k));
        if let Some(sub) = v.as_object() {
            out.push_str(&format!("\n[{}]\n", p.join(".")));
            emit_table(out, &p, sub);
        } else if is_table_array(v) {
            for item in v.as_array().unwrap() {
                out.push_str(&format!("\n[[{}]]\n", p.join(".")));
                emit_table(out, &p, item.as_object().unwrap());
            }
        }
    }
}

/// The keys of `new` whose values differ from `old` (nested tables kept
/// partial; arrays whole).
fn diff(old: &serde_json::Value, new: &serde_json::Value, out: &mut serde_json::Map<String, serde_json::Value>) {
    let (Some(o), Some(n)) = (old.as_object(), new.as_object()) else { return };
    for (k, nv) in n {
        match (o.get(k), nv) {
            (Some(ov), _) if ov == nv => {}
            (Some(ov @ serde_json::Value::Object(_)), serde_json::Value::Object(_)) => {
                let mut sub = serde_json::Map::new();
                diff(ov, nv, &mut sub);
                if !sub.is_empty() {
                    out.insert(k.clone(), serde_json::Value::Object(sub));
                }
            }
            _ => {
                if !nv.is_null() {
                    out.insert(k.clone(), nv.clone());
                }
            }
        }
    }
}

/// One architecture row: name, chips, description or load error. A
/// Python architecture is dimmed while Python mode is off.
fn arch_row(ui: &mut egui::Ui, e: &PickEntry, selected: bool, py_on: bool, force_tip: bool) -> Option<Pick> {
    let python = !e.needs_python.is_empty();
    // GPU Python components run from Python and `simpipe gpu`, not in the
    // app (its GPU runs are in-process).
    let gpu_python = python && e.kind == ArchKind::Gpu;
    let dim = (python && !py_on) || gpu_python || e.error.is_some();
    let mut out = None;
    let r = ui
        .horizontal(|ui| {
            let text =
                RichText::new(&e.name).family(theme::semibold()).color(if dim { theme::TEXT_3 } else { theme::TEXT });
            // A long name is cut with an ellipsis, leaving room for the chips
            // (the tooltip has all of it).
            let chips = if e.custom { 92.0 } else { 0.0 } + if python { 64.0 } else { 0.0 };
            let room = (ui.available_width() - chips).max(80.0);
            let r = ui
                .scope(|ui| {
                    ui.set_max_width(room);
                    ui.add(egui::Button::selectable(selected, text).wrap_mode(egui::TextWrapMode::Truncate))
                })
                .inner;
            if e.custom {
                chip(ui, "Custom unit", theme::ACCENT_2);
            }
            if python {
                chip(ui, "Python", if py_on { theme::WARN } else { theme::TEXT_3 });
            }
            r
        })
        .inner;
    match &e.error {
        Some(err) => hint_line(ui, RichText::new(err).size(11.5).color(theme::ERROR)),
        None if !e.description.is_empty() => hint_line(ui, theme::hint(e.description.clone())),
        None => {}
    }
    ui.add_space(2.0);
    let tip = if gpu_python {
        Some(format!(
            "{}: a GPU architecture with Python components ({}). The app does not run GPU Python components; \
             run it from Python (simpipe.gpu.Device) or with `simpipe gpu KERNEL -c {}`.",
            e.name,
            e.needs_python.join(", "),
            e.name
        ))
    } else if python && !py_on {
        Some(format!(
            "{}: uses Python components ({}). Turn on Python components in Settings to run it.",
            e.name,
            e.needs_python.join(", ")
        ))
    } else {
        e.path.as_ref().map(|p| format!("{}: {}", e.name, p.display()))
    };
    if force_tip {
        if let Some(t) = &tip {
            r.show_tooltip_text(t.clone());
        }
    }
    let r = match tip {
        Some(t) => r.on_hover_text(t),
        None => r,
    };
    if r.clicked() && e.error.is_none() && !gpu_python {
        out = Some(if python && !py_on { Pick::PythonOff } else { Pick::Arch(e.clone()) });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_picker_lists_the_library_and_user_architectures() {
        // A user architecture folder through SIMPIPE_ARCH_PATH (read only by
        // archlib), so the test leaves the real home alone.
        let dir = std::env::temp_dir().join(format!("simpipe-ui-picker-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("lab-gpu.toml"),
            "preset = \"edu-small\"\nnum_sms = 2\n\n[arch]\nname = \"lab-gpu\"\ndescription = \"two CUs\"\n",
        )
        .unwrap();
        std::fs::write(dir.join("broken.toml"), "preset = \"ooo-small\"\nooo = { rob_sise = 9 }\n").unwrap();
        std::env::set_var("SIMPIPE_ARCH_PATH", &dir);
        let entries = list_entries();
        std::env::remove_var("SIMPIPE_ARCH_PATH");
        let _ = std::fs::remove_dir_all(&dir);
        let find = |n: &str| entries.iter().find(|e| e.name == n).unwrap_or_else(|| panic!("{n} is not listed"));
        let lib = find("mac-soc");
        assert_eq!((lib.source, lib.kind), (ArchSource::Library, ArchKind::Cpu));
        assert!(lib.custom && lib.needs_python.is_empty());
        let py = find("tile-mma-gpu-py");
        assert_eq!(py.kind, ArchKind::Gpu);
        assert!(!py.needs_python.is_empty());
        let user = find("lab-gpu");
        assert_eq!((user.source, user.kind, user.description.as_str()), (ArchSource::User, ArchKind::Gpu, "two CUs"));
        assert!(user.error.is_none());
        let broken = find("broken");
        assert!(broken.error.as_deref().is_some_and(|e| e.contains("rob_sise")), "{:?}", broken.error);
    }

    #[test]
    fn saved_architectures_keep_only_the_changes() {
        let mut v = serde_json::to_value(config::preset("inorder-dual").unwrap()).unwrap();
        v["cores"] = 2.into();
        let p = std::env::temp_dir().join("my-dual.toml");
        let text = arch_toml(&v, &p).unwrap();
        assert!(text.contains("preset = \"inorder-dual\""), "{text}");
        assert!(text.contains("cores = 2"), "{text}");
        assert!(text.contains("name = \"my-dual\""), "{text}");
        // Short: only what differs, and it loads back.
        assert!(text.lines().count() < 20, "{text}");
        // It loads back over its preset (the `[arch]` table is metadata).
        let body: String = text.split("\n[arch]").next().unwrap().to_string();
        let mut tree = serde_json::Map::new();
        for line in body.lines().filter(|l| l.contains(" = ")) {
            let (k, v) = line.split_once(" = ").unwrap();
            tree.insert(k.into(), serde_json::from_str(v).unwrap());
        }
        let back = SimConfig::from_partial_over(serde_json::Value::Object(tree), "ooo-medium").unwrap();
        assert_eq!(back.cores, 2);
        assert_eq!(back.inorder, config::preset("inorder-dual").unwrap().inorder);
    }

    #[test]
    fn custom_units_are_detected_in_partial_trees() {
        assert!(has_custom(&serde_json::json!({"custom": {"units": [{"name": "mac"}]}})));
        assert!(has_custom(&serde_json::json!({"custom_units": [{"name": "t"}]})));
        assert!(!has_custom(&serde_json::json!({"custom": {"units": []}})));
        assert!(!has_custom(&serde_json::json!({"preset": "x"})));
    }
}
