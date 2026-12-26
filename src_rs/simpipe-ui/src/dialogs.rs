//! Native file dialogs.
//!
//! [`FileDialog`] describes a dialog (title, filters, suggested name and
//! folder) and shows it with `rfd`. Tests answer the dialogs instead: they
//! queue answers with [`testing::answer`] and read what was asked with
//! [`testing::asked`], so the code that runs after a choice is exercised
//! without a window. Production builds always show the native dialog.

use std::path::{Path, PathBuf};

/// A file or folder dialog to show.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FileDialog {
    pub title: Option<String>,
    /// (name, extensions) in the order offered.
    pub filters: Vec<(String, Vec<String>)>,
    /// Suggested file name (save dialogs).
    pub file_name: Option<String>,
    pub directory: Option<PathBuf>,
}

thread_local! {
    /// The folders open and save dialogs start in (Settings > Files).
    static DEFAULT_DIRS: std::cell::RefCell<(Option<PathBuf>, Option<PathBuf>)> =
        const { std::cell::RefCell::new((None, None)) };
}

/// Set the folders dialogs start in when they name none (None: the
/// system's choice). Dialogs run on the UI thread.
pub fn set_default_dirs(open: Option<PathBuf>, save: Option<PathBuf>) {
    DEFAULT_DIRS.with(|d| *d.borrow_mut() = (open, save));
}

/// What a dialog was asked to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Purpose {
    Open,
    Save,
    Folder,
}

impl FileDialog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_title(mut self, t: impl Into<String>) -> Self {
        self.title = Some(t.into());
        self
    }

    pub fn add_filter(mut self, name: impl Into<String>, exts: &[&str]) -> Self {
        self.filters.push((name.into(), exts.iter().map(|e| e.to_string()).collect()));
        self
    }

    pub fn set_file_name(mut self, name: impl Into<String>) -> Self {
        self.file_name = Some(name.into());
        self
    }

    pub fn set_directory(mut self, dir: impl AsRef<Path>) -> Self {
        self.directory = Some(dir.as_ref().to_path_buf());
        self
    }

    pub fn pick_file(self) -> Option<PathBuf> {
        self.with_default_dir(Purpose::Open).show(Purpose::Open)
    }

    pub fn save_file(self) -> Option<PathBuf> {
        self.with_default_dir(Purpose::Save).show(Purpose::Save)
    }

    pub fn pick_folder(self) -> Option<PathBuf> {
        self.with_default_dir(Purpose::Folder).show(Purpose::Folder)
    }

    /// The dialog starting in the folder Settings > Files chose for its
    /// purpose, unless it names one itself (or that folder is gone).
    fn with_default_dir(mut self, purpose: Purpose) -> Self {
        if self.directory.is_none() {
            self.directory = DEFAULT_DIRS
                .with(|d| {
                    let d = d.borrow();
                    match purpose {
                        Purpose::Save => d.1.clone(),
                        Purpose::Open | Purpose::Folder => d.0.clone(),
                    }
                })
                .filter(|p| p.is_dir());
        }
        self
    }

    #[cfg(not(test))]
    fn show(self, purpose: Purpose) -> Option<PathBuf> {
        let mut d = rfd::FileDialog::new();
        if let Some(t) = &self.title {
            d = d.set_title(t);
        }
        for (name, exts) in &self.filters {
            d = d.add_filter(name, exts);
        }
        if let Some(n) = &self.file_name {
            d = d.set_file_name(n);
        }
        if let Some(dir) = &self.directory {
            d = d.set_directory(dir);
        }
        match purpose {
            Purpose::Open => d.pick_file(),
            Purpose::Save => d.save_file(),
            Purpose::Folder => d.pick_folder(),
        }
    }

    #[cfg(test)]
    fn show(self, purpose: Purpose) -> Option<PathBuf> {
        testing::take(self, purpose)
    }
}

#[cfg(test)]
pub mod testing {
    //! Scripted answers for the dialogs of one test thread.
    use super::{FileDialog, Purpose};
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::path::PathBuf;

    thread_local! {
        static ANSWERS: RefCell<VecDeque<Option<PathBuf>>> = const { RefCell::new(VecDeque::new()) };
        static ASKED: RefCell<Vec<(Purpose, FileDialog)>> = const { RefCell::new(Vec::new()) };
    }

    /// The next dialog returns `p` (None: the user cancels).
    pub fn answer(p: Option<PathBuf>) {
        ANSWERS.with(|a| a.borrow_mut().push_back(p));
    }

    /// The dialogs shown so far (and forget them).
    pub fn asked() -> Vec<(Purpose, FileDialog)> {
        ASKED.with(|a| std::mem::take(&mut *a.borrow_mut()))
    }

    pub(super) fn take(d: FileDialog, purpose: Purpose) -> Option<PathBuf> {
        ASKED.with(|a| a.borrow_mut().push((purpose, d.clone())));
        ANSWERS
            .with(|a| a.borrow_mut().pop_front())
            .unwrap_or_else(|| panic!("a {purpose:?} dialog ({:?}) was shown without a scripted answer", d.title))
    }
}
