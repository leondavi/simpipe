//! Launch problems explained: a GPU launch (or a program load) that cannot
//! run is shown as a short title, a plain explanation and the actions that
//! fix it (open the Launch tab, fill in the arguments the kernel declares,
//! open the kernel's launch plan), with the engine's own message kept as
//! the details.

use std::path::PathBuf;

use eframe::egui::{self, RichText};
use simpipe_core::gpu::{Kernel, ParamKind};

use crate::app::{App, Level, Tab};
use crate::theme;
use crate::widgets::{self, Kind};

/// What the user can do about an [`Issue`].
#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    /// Show the Launch tab.
    OpenLaunchTab,
    /// Replace the buffers and scalars with arguments of the kinds the
    /// kernel declares, then launch.
    FillArguments,
    /// Open the launch plan that holds the kernel's inputs.
    OpenPlan(PathBuf),
    /// Switch the execution model (the Launch tab's selector) to this one.
    UseModel(&'static str),
}

impl Action {
    fn label(&self) -> &'static str {
        match self {
            Action::OpenLaunchTab => "Open the Launch tab",
            Action::FillArguments => "Fill in and launch",
            Action::OpenPlan(_) => "Run its launch plan",
            Action::UseModel("simt") => "Switch to SIMT",
            Action::UseModel(_) => "Switch model",
        }
    }
}

/// A problem that kept a launch or a program from running.
#[derive(Clone, Debug, PartialEq)]
pub struct Issue {
    pub title: String,
    /// What happened and what to do, in plain words.
    pub summary: String,
    /// The engine's message, unchanged.
    pub detail: String,
    /// The fixes offered, the first one primary.
    pub actions: Vec<Action>,
}

impl Issue {
    /// The one-line form (the log and the toast).
    pub fn line(&self) -> String {
        format!("{}: {}", self.title, self.summary)
    }
}

fn strip_prefixes(raw: &str) -> &str {
    let mut s = raw.trim();
    loop {
        let before = s;
        for p in ["config error: ", "load error: ", "assembler error: ", "plan: ", "GPU launch failed: "] {
            s = s.strip_prefix(p).unwrap_or(s);
        }
        if s == before {
            return s;
        }
    }
}

/// `msg` without the engine's error categories (`config error: `,
/// `load error: `, `assembler error: `), at its start or after a `: `.
pub fn without_categories(msg: &str) -> String {
    let mut out = msg.to_string();
    for p in ["config error: ", "load error: ", "assembler error: "] {
        if let Some(r) = out.strip_prefix(p) {
            out = r.to_string();
        }
        out = out.replace(&format!(": {p}"), ": ");
    }
    out
}

/// The parameter kinds of `k`, in words ("buffer, buffer, scalar").
pub fn kinds_text(k: &Kernel) -> String {
    k.param_kinds
        .iter()
        .map(|p| match p {
            ParamKind::Buffer => "buffer",
            ParamKind::Scalar => "scalar",
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn count(n: usize, what: &str) -> String {
    format!("{n} {what}{}", if n == 1 { "" } else { "s" })
}

/// The launch arguments do not match the parameters `k` declares: `nb`
/// buffers and `ns` scalars were given. `plan` is a bundled launch plan
/// that holds its inputs.
pub fn argument_mismatch(k: &Kernel, nb: usize, ns: usize, plan: Option<PathBuf>, detail: String) -> Issue {
    let want_b = k.param_kinds.iter().filter(|p| **p == ParamKind::Buffer).count();
    let want_s = k.param_kinds.len() - want_b;
    let mut summary = format!(
        "kernel `{}` takes {} and {} ({}), but the launch gives {} and {}.",
        k.name,
        count(want_b, "buffer"),
        count(want_s, "scalar"),
        kinds_text(k),
        count(nb, "buffer"),
        count(ns, "scalar"),
    );
    let mut actions = Vec::new();
    if let Some(p) = plan {
        summary.push_str(&format!(
            " Its inputs are structured data held by the launch plan {}: run the plan to launch it with them.",
            p.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default()
        ));
        actions.push(Action::OpenPlan(p));
    } else {
        summary.push_str(" Set the arguments in the Launch tab, or fill them in from the parameter kinds.");
    }
    actions.push(Action::FillArguments);
    actions.push(Action::OpenLaunchTab);
    Issue { title: "The arguments do not match the kernel".into(), summary, detail, actions }
}

/// Explain an engine error of a launch (or of opening a GPU program).
pub fn explain(raw: &str) -> Issue {
    let detail = raw.trim().to_string();
    let msg = strip_prefixes(raw).to_string();
    let lower = msg.to_lowercase();
    let issue = |title: &str, summary: String, actions: Vec<Action>| Issue {
        title: title.into(),
        summary,
        detail: detail.clone(),
        actions,
    };
    if lower.contains("were given") && lower.contains("takes") {
        return issue(
            "The arguments do not match the kernel",
            format!("{msg}. Set the arguments in the Launch tab."),
            vec![Action::FillArguments, Action::OpenLaunchTab],
        );
    }
    if lower.contains("initializer") || lower.starts_with("bad scalar") || lower.contains("float scalar") {
        return issue(
            "An argument does not read",
            format!("{msg}. Buffers start as zeros, 0, 1, 2, ..., random values, ones or a constant number."),
            vec![Action::OpenLaunchTab],
        );
    }
    if lower.contains("simpipe_clang=") {
        return issue(
            "The OpenCL C compiler does not work",
            "SIMPIPE_CLANG names a compiler that cannot compile OpenCL C to SPIR-V. Point it at a clang with the \
             SPIR-V target, or unset it so that simpipe uses OpenCL support (Settings > OpenCL support)."
                .into(),
            vec![],
        );
    }
    if lower.contains("mimd") {
        return issue(
            "This kernel cannot run under MIMD",
            format!("{msg}. Run it under SIMT or ITS."),
            vec![Action::UseModel("simt"), Action::OpenLaunchTab],
        );
    }
    if lower.contains("registers per thread")
        || lower.contains("threads per")
        || lower.contains("local memory")
        || lower.contains("dimensions must")
        || lower.contains("cooperative")
        || lower.contains("resident")
    {
        return issue(
            "The device cannot run this launch",
            format!("{msg}. Change the grid or WG size in the Launch tab, or pick a larger GPU."),
            vec![Action::OpenLaunchTab],
        );
    }
    if lower.contains("max_cycles") || lower.contains("cycle limit") {
        return issue(
            "The launch reached its cycle limit",
            format!("{msg}. Raise max_cycles in the GPU configuration, or launch a smaller problem."),
            vec![Action::OpenLaunchTab],
        );
    }
    if lower.contains("deadlock") || lower.contains("blocked") {
        return issue("The launch stopped making progress", format!("{msg}."), vec![Action::OpenLaunchTab]);
    }
    if lower.contains("out of bounds") || lower.contains("unmapped") || lower.contains("fault") {
        return issue(
            "The kernel accessed memory outside its buffers",
            format!("{msg}. Check that the buffers are large enough for the grid, and the scalars (sizes) match."),
            vec![Action::OpenLaunchTab],
        );
    }
    if lower.contains("python") {
        return issue("Python components are off", format!("{msg}."), vec![]);
    }
    issue("The launch could not run", format!("{msg}."), vec![Action::OpenLaunchTab])
}

/// Arguments of the kinds `k` declares, for a grid of `threads` threads: a
/// buffer of `threads` f32 values for each buffer parameter (the first
/// counting up, the others zero), the thread count for each scalar.
pub fn fill_arguments(k: &Kernel, threads: u64) -> (Vec<crate::worker::BufSpec>, String) {
    use crate::worker::{BufSpec, BufType};
    let n = threads.clamp(1, 1 << 22) as usize;
    let mut buffers = Vec::new();
    let mut scalars = Vec::new();
    for p in &k.param_kinds {
        match p {
            ParamKind::Buffer => buffers.push(BufSpec {
                ty: BufType::F32,
                count: n,
                init: if buffers.is_empty() { "iota" } else { "zero" }.into(),
            }),
            ParamKind::Scalar => scalars.push(n.to_string()),
        }
    }
    (buffers, scalars.join(" "))
}

impl App {
    /// Show `issue`: an event (the engine's message in its details), a
    /// toast, and the sheet with its actions.
    pub(crate) fn report_issue(&mut self, issue: Issue) {
        // An OpenCL C kernel without a compiler: the sheet that sets one up.
        if issue.detail.contains(simpipe_core::gpu::opencl::NO_COMPILER) {
            self.log(
                Level::Warn,
                format!("OpenCL C needs a compiler: set up OpenCL support to open this kernel\n{}", issue.detail),
            );
            self.ocl_needed();
            return;
        }
        // One clear line as the event and the toast; the engine's message
        // in the event's details.
        let text = if issue.detail.is_empty() || issue.detail == issue.summary {
            issue.line()
        } else {
            format!("{}\n{}", issue.line(), issue.detail)
        };
        self.log(Level::Error, text);
        self.launch_issue = Some(issue);
    }

    fn issue_action(&mut self, a: Action) {
        match a {
            Action::OpenLaunchTab => self.tab = Tab::Launch,
            Action::FillArguments => {
                if let Ok(k) = &self.kernel {
                    let threads = self.grid.iter().map(|&d| d as u64).product::<u64>()
                        * self.block.iter().map(|&d| d as u64).product::<u64>();
                    let (b, s) = fill_arguments(k, threads);
                    self.buffers = b;
                    self.scalars = s;
                    self.gpu_plan = None;
                    self.tab = Tab::Launch;
                    self.launch_gpu();
                }
            }
            Action::OpenPlan(p) => {
                let focus = self.gpu_kernel_file.clone();
                match crate::programs::load_plan(&p, focus.as_ref().map(|(f, n)| (f.as_path(), n.as_deref()))) {
                    Ok(g) => {
                        self.open_gpu_program(g);
                        self.launch_gpu();
                        self.tab = Tab::GpuDashboard;
                    }
                    Err(e) => self.report_issue(explain(&e)),
                }
            }
            Action::UseModel(m) => {
                self.gpu_cfg_value["exec_model"] = serde_json::json!(m);
                self.tab = Tab::Launch;
            }
        }
    }

    /// The sheet of the current launch problem.
    pub(crate) fn launch_issue_sheet(&mut self, ctx: &egui::Context) {
        use crate::pymode_ui::{buttons_right, sheet_modal};
        let Some(issue) = self.launch_issue.clone() else { return };
        let width = 500.0f32.min(ctx.content_rect().width() - 80.0).max(300.0);
        let mut act: Option<Option<Action>> = None;
        let resp = sheet_modal(ctx, "launch-issue", &issue.title, width, |ui| {
            ui.add(egui::Label::new(RichText::new(&issue.summary).color(theme::TEXT)).wrap());
            if issue.detail != issue.summary {
                ui.add_space(6.0);
                egui::CollapsingHeader::new(theme::caption("Details")).id_salt("launch-issue-details").show(ui, |ui| {
                    ui.add(
                        egui::Label::new(RichText::new(&issue.detail).monospace().size(11.5).color(theme::TEXT_2))
                            .wrap(),
                    );
                });
            }
            ui.add_space(12.0);
            buttons_right(ui, |ui| {
                // Right to left: Close last on the right edge is the
                // secondary action; the first fix is the primary one.
                if widgets::button(ui, None, "Close", Kind::Secondary).clicked() {
                    act = Some(None);
                }
                for (i, a) in issue.actions.iter().enumerate().rev() {
                    let kind = if i == 0 { Kind::Primary } else { Kind::Secondary };
                    if widgets::button(ui, None, a.label(), kind).clicked() {
                        act = Some(Some(a.clone()));
                    }
                }
            });
        });
        if resp.should_close() && act.is_none() {
            act = Some(None);
        }
        if let Some(a) = act {
            self.launch_issue = None;
            if let Some(a) = a {
                self.issue_action(a);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kernel(params: &str) -> Kernel {
        simpipe_core::gpu::assemble(&format!(".kernel k\n.params {params}\nexit\n")).unwrap()
    }

    #[test]
    fn mismatches_name_the_parameters_and_offer_the_plan() {
        let k = kernel("buffer, buffer, scalar");
        let i = argument_mismatch(&k, 2, 2, Some(PathBuf::from("/x/tp-k.toml")), "raw".into());
        assert!(i.summary.contains("takes 2 buffers and 1 scalar (buffer, buffer, scalar)"), "{}", i.summary);
        assert!(i.summary.contains("gives 2 buffers and 2 scalars"));
        assert!(i.summary.contains("tp-k.toml"));
        assert_eq!(i.actions[0], Action::OpenPlan(PathBuf::from("/x/tp-k.toml")));
        let i = argument_mismatch(&k, 0, 0, None, "raw".into());
        assert_eq!(i.actions, vec![Action::FillArguments, Action::OpenLaunchTab]);
    }

    #[test]
    fn filled_arguments_bind() {
        let k = kernel("buffer, scalar, buffer, scalar");
        let (b, s) = fill_arguments(&k, 256);
        assert_eq!((b.len(), s.as_str()), (2, "256 256"));
        assert_eq!(b[0].init, "iota");
        let words: Vec<u32> = vec![0; b.len()];
        let sc: Vec<u32> = s.split(' ').map(|x| x.parse().unwrap()).collect();
        k.bind_args(&words, &sc).unwrap();
    }

    #[test]
    fn engine_errors_become_plain_titles() {
        let raw = "config error: kernel `spmv_jds_naive` takes 7 buffers and 1 scalar (parameters: buffer, buffer, \
                   buffer, buffer, buffer, buffer, buffer, scalar), but 2 buffers and 2 scalars were given";
        let i = explain(raw);
        assert_eq!(i.title, "The arguments do not match the kernel");
        assert!(!i.summary.contains("config error"));
        assert_eq!(i.detail, raw);
        assert_eq!(explain("bad f32 initializer `[1, 2]`").title, "An argument does not read");
        assert_eq!(
            explain("kernel uses 300 registers per thread, the GPU allows 255").title,
            "The device cannot run this launch"
        );
        assert!(!explain("config error: anything").summary.contains("config error"));
        assert_eq!(without_categories("x.toml: config error: bad"), "x.toml: bad");
        assert_eq!(without_categories("load error: f: no such file"), "f: no such file");
    }
}
