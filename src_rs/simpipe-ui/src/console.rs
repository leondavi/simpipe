//! The Console tab: the simulated program's standard output and error.
//!
//! [`OutputBuffer`] keeps the most recent [`MAX_LINES`] lines (and at most
//! [`MAX_BYTES`] of text) in one string with an index of lines, so a program
//! that prints millions of lines costs a bounded amount of memory and every
//! append is O(its length). The view lays out only the rows on screen, with
//! a line-number gutter, a mark for standard error and Python component
//! output, optional soft wrap, search, row selection and follow mode.

use std::collections::VecDeque;

use eframe::egui::{self, pos2, vec2, Align2, Color32, CornerRadius, FontId, Key, Rect, Sense, Stroke, StrokeKind};
use serde::{Deserialize, Serialize};

use crate::app::{App, Level, Mode, Tab};
use crate::theme;
use crate::widgets::{self, fmt_sep, Icon};
use crate::worker::Snapshot;

/// Lines the Console keeps (the most recent ones).
pub const MAX_LINES: usize = 200_000;
/// Bytes of text the Console keeps at most.
pub const MAX_BYTES: usize = 32 << 20;
/// Bytes of a row: a longer line continues on the next rows (which share
/// its line number), so one row never costs more than this to lay out.
pub const MAX_LINE: usize = 4096;
/// Search matches counted at most.
pub const MAX_HITS: usize = 100_000;

/// What wrote a piece of output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutKind {
    /// The program's standard output.
    #[default]
    Out,
    /// The program's standard error.
    Err,
    /// A Python component's output (runs in the Python environment).
    Component,
    /// A note of the simulator, such as output that was not kept.
    Note,
}

/// Where a kind of output starts in a snapshot's text: from byte `at` on,
/// until the next segment. Text before the first segment is standard output
/// of the main thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutSeg {
    pub at: usize,
    pub kind: OutKind,
    /// The guest thread (0: the main thread).
    pub tid: u32,
}

/// Segments of `bytes` (positions from `start`) from the engine's stream
/// segments.
pub fn segs_from_engine(segs: &[simpipe_core::syscall::capture::OutputSeg], start: u64, len: usize) -> Vec<OutSeg> {
    segs.iter()
        .map(|s| OutSeg {
            at: (s.at.saturating_sub(start) as usize).min(len),
            kind: if s.stderr { OutKind::Err } else { OutKind::Out },
            tid: s.tid,
        })
        .collect()
}

/// Segments of `a + b` from those of `a` (`len_a` bytes) and `b`.
pub fn join_segs(mut a: Vec<OutSeg>, len_a: usize, b: &[OutSeg]) -> Vec<OutSeg> {
    if b.first().is_none_or(|s| s.at != 0) && (!a.is_empty() || !b.is_empty()) {
        // `b` starts with plain output.
        a.push(OutSeg { at: len_a, kind: OutKind::Out, tid: 0 });
    }
    a.extend(b.iter().map(|s| OutSeg { at: s.at + len_a, ..*s }));
    a
}

/// The segments after the first `cut` bytes were removed.
pub fn cut_segs(segs: &mut Vec<OutSeg>, cut: usize) {
    if cut == 0 || segs.is_empty() {
        return;
    }
    // The last segment starting at or before the cut covers the new start.
    let covering = segs.iter().rposition(|s| s.at <= cut);
    let kept: Vec<OutSeg> = match covering {
        Some(c) => {
            let mut v = vec![OutSeg { at: 0, ..segs[c] }];
            v.extend(segs[c + 1..].iter().map(|s| OutSeg { at: s.at - cut, ..*s }));
            v
        }
        None => segs.iter().map(|s| OutSeg { at: s.at - cut, ..*s }).collect(),
    };
    *segs = kept;
}

/// One row of the buffer.
#[derive(Clone, Copy, Debug)]
struct Line {
    /// Offset of its text in the store (counted from the store's origin).
    start: u64,
    len: u32,
    chars: u32,
    /// Line number from 1 (0 for notes); a continuation row shares it.
    no: u64,
    kind: OutKind,
    tid: u32,
    /// Continues the previous row (a line longer than [`MAX_LINE`]).
    cont: bool,
}

/// A row of the buffer, borrowed.
#[derive(Clone, Copy, Debug)]
pub struct Row<'a> {
    pub text: &'a str,
    pub kind: OutKind,
    pub tid: u32,
    pub no: u64,
    pub cont: bool,
    pub chars: usize,
}

/// The program output the Console keeps: a bounded ring of rows.
pub struct OutputBuffer {
    text: String,
    /// The store offset of `text[0]`.
    origin: u64,
    lines: VecDeque<Line>,
    /// Sequence number of `lines[0]`: rows are numbered from 0 since the
    /// last clear, so a row keeps its number while older ones are dropped.
    first_seq: u64,
    /// The last row may still grow (no newline yet).
    open: bool,
    next_no: u64,
    /// Rows dropped from the front to stay within the bounds.
    dropped: u64,
    /// Bytes of output the simulator or the snapshots left out.
    not_kept: u64,
    max_lines: usize,
    max_bytes: usize,
    /// Bumped by every clear (views reset their caches).
    epoch: u64,
    /// Guest threads seen (at most 64 listed).
    threads: Vec<u32>,
    /// Characters of the widest row since the last clear.
    max_chars: usize,
    /// Rows of standard error and component output kept.
    err_rows: u64,
    component_rows: u64,
}

impl Default for OutputBuffer {
    fn default() -> Self {
        Self::with_limits(MAX_LINES, MAX_BYTES)
    }
}

impl OutputBuffer {
    pub fn with_limits(max_lines: usize, max_bytes: usize) -> Self {
        OutputBuffer {
            text: String::new(),
            origin: 0,
            lines: VecDeque::new(),
            first_seq: 0,
            open: false,
            next_no: 1,
            dropped: 0,
            not_kept: 0,
            max_lines: max_lines.max(2),
            max_bytes: max_bytes.max(MAX_LINE * 2),
            epoch: 0,
            threads: Vec::new(),
            max_chars: 0,
            err_rows: 0,
            component_rows: 0,
        }
    }

    /// Keep at most `lines` lines from now on (with room for as many bytes
    /// as they usually take); older lines go at once.
    pub fn set_max_lines(&mut self, lines: usize) {
        self.max_lines = lines.max(2);
        self.max_bytes = MAX_BYTES.max(lines.saturating_mul(96)).min(128 << 20);
        self.enforce_bounds();
    }

    /// Lines kept at most.
    pub fn max_lines(&self) -> usize {
        self.max_lines
    }

    pub fn clear(&mut self) {
        let epoch = self.epoch + 1;
        *self = Self::with_limits(self.max_lines, self.max_bytes);
        self.epoch = epoch;
    }

    /// Rows kept.
    pub fn len(&self) -> usize {
        self.lines.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Sequence number of the first kept row.
    pub fn first_seq(&self) -> u64 {
        self.first_seq
    }

    /// Sequence number after the last row.
    pub fn end_seq(&self) -> u64 {
        self.first_seq + self.lines.len() as u64
    }

    /// Rows dropped to stay within the bounds since the last clear.
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Bytes of output left out before they reached the Console.
    pub fn not_kept(&self) -> u64 {
        self.not_kept
    }

    pub fn threads(&self) -> &[u32] {
        &self.threads
    }

    pub fn max_chars(&self) -> usize {
        self.max_chars
    }

    pub fn err_rows(&self) -> u64 {
        self.err_rows
    }

    pub fn component_rows(&self) -> u64 {
        self.component_rows
    }

    /// The last row can still grow.
    pub fn is_open(&self) -> bool {
        self.open
    }

    /// Bytes held by the text store (the memory the output costs, besides
    /// the row index).
    #[cfg(test)]
    pub fn store_bytes(&self) -> usize {
        self.text.capacity()
    }

    /// The highest line number kept.
    pub fn last_no(&self) -> u64 {
        self.next_no.saturating_sub(1)
    }

    /// Row `i` (0 = the oldest kept).
    pub fn row(&self, i: usize) -> Row<'_> {
        let l = &self.lines[i];
        let a = (l.start - self.origin) as usize;
        Row {
            text: &self.text[a..a + l.len as usize],
            kind: l.kind,
            tid: l.tid,
            no: l.no,
            cont: l.cont,
            chars: l.chars as usize,
        }
    }

    /// The row with sequence number `seq`, if it is kept.
    pub fn row_seq(&self, seq: u64) -> Option<Row<'_>> {
        let i = seq.checked_sub(self.first_seq)? as usize;
        (i < self.lines.len()).then(|| self.row(i))
    }

    /// Append program output of `kind` written by thread `tid`.
    pub fn push(&mut self, s: &str, kind: OutKind, tid: u32) {
        if s.is_empty() {
            return;
        }
        if kind == OutKind::Note {
            self.not_kept += gap_bytes(s).unwrap_or(0);
            return self.push_note(s);
        }
        if !self.threads.contains(&tid) && self.threads.len() < 64 {
            self.threads.push(tid);
        }
        let mut rest = s;
        while !rest.is_empty() {
            let (piece, nl) = match rest.find('\n') {
                Some(i) => (&rest[..i], true),
                None => (rest, false),
            };
            rest = &rest[piece.len() + nl as usize..];
            let piece = if nl { piece.strip_suffix('\r').unwrap_or(piece) } else { piece };
            self.append(piece, kind, tid);
            if nl {
                self.open = false;
            }
        }
    }

    /// A note of the simulator on a row of its own.
    pub fn push_note(&mut self, s: &str) {
        self.open = false;
        self.new_row(OutKind::Note, 0, false);
        let s = s.trim_end_matches('\n');
        let take = floor_boundary(s, MAX_LINE);
        self.extend_last(&s[..take]);
        self.open = false;
    }

    /// Move a snapshot's new output in.
    pub fn take(&mut self, s: &mut Snapshot) {
        if s.output_reset {
            self.clear();
        }
        if s.output_skipped > 0 {
            self.not_kept += s.output_skipped;
            self.push_note(&gap_text(s.output_skipped));
        }
        let text = std::mem::take(&mut s.output_new);
        let segs = std::mem::take(&mut s.output_segs);
        self.push_segmented(&text, &segs);
    }

    /// Append `text`, whose kinds `segs` give.
    pub fn push_segmented(&mut self, text: &str, segs: &[OutSeg]) {
        let mut at = 0;
        let mut kind = (OutKind::Out, 0);
        for s in segs {
            let end = floor_boundary(text, s.at.max(at));
            if end > at {
                self.push(&text[at..end], kind.0, kind.1);
            }
            at = end;
            kind = (s.kind, s.tid);
        }
        if at < text.len() {
            self.push(&text[at..], kind.0, kind.1);
        }
    }

    /// The whole output kept, as text (a row continuing a long line joins it).
    pub fn text_all(&self) -> String {
        self.text_range(self.first_seq, self.end_seq())
    }

    /// Rows `from..to` (sequence numbers) as text.
    pub fn text_range(&self, from: u64, to: u64) -> String {
        let from = from.max(self.first_seq);
        let to = to.min(self.end_seq());
        let mut out = String::new();
        for seq in from..to {
            let r = self.row((seq - self.first_seq) as usize);
            if seq > from && !r.cont {
                out.push('\n');
            }
            if r.kind == OutKind::Note {
                out.push_str("[simpipe: ");
                out.push_str(r.text);
                out.push(']');
            } else {
                out.push_str(r.text);
            }
        }
        if to > from && (to < self.end_seq() || !self.open) {
            out.push('\n');
        }
        out
    }

    fn append(&mut self, mut piece: &str, kind: OutKind, tid: u32) {
        let continues = self.open && self.lines.back().is_some_and(|l| l.kind == kind && l.tid == tid);
        if !continues {
            self.new_row(kind, tid, false);
        }
        loop {
            let len = self.lines.back().map_or(0, |l| l.len as usize);
            let room = MAX_LINE.saturating_sub(len);
            let mut take = floor_boundary(piece, room);
            if take == 0 && !piece.is_empty() {
                if len > 0 {
                    self.new_row(kind, tid, true);
                    continue;
                }
                // A character wider than a row (cannot happen with MAX_LINE >= 4).
                take = piece.chars().next().map_or(piece.len(), char::len_utf8);
            }
            self.extend_last(&piece[..take]);
            piece = &piece[take..];
            if piece.is_empty() {
                break;
            }
            self.new_row(kind, tid, true);
        }
    }

    fn extend_last(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        let chars = if s.is_ascii() { s.len() } else { s.chars().count() };
        self.text.push_str(s);
        if let Some(l) = self.lines.back_mut() {
            l.len += s.len() as u32;
            l.chars += chars as u32;
            self.max_chars = self.max_chars.max(l.chars as usize);
        }
    }

    fn new_row(&mut self, kind: OutKind, tid: u32, cont: bool) {
        let no = match kind {
            OutKind::Note => 0,
            _ if cont => self.lines.back().map_or(0, |l| l.no),
            _ => {
                self.next_no += 1;
                self.next_no - 1
            }
        };
        match kind {
            OutKind::Err => self.err_rows += 1,
            OutKind::Component => self.component_rows += 1,
            _ => {}
        }
        self.lines.push_back(Line {
            start: self.origin + self.text.len() as u64,
            len: 0,
            chars: 0,
            no,
            kind,
            tid,
            cont,
        });
        self.open = true;
        self.enforce_bounds();
    }

    /// Drop the oldest rows beyond the bounds (never the newest one), and
    /// compact the store once its dead prefix is large.
    fn enforce_bounds(&mut self) {
        while self.lines.len() > 1 {
            let dead = (self.lines[0].start - self.origin) as usize;
            if self.lines.len() <= self.max_lines && self.text.len() - dead <= self.max_bytes {
                break;
            }
            if let Some(l) = self.lines.pop_front() {
                match l.kind {
                    OutKind::Err => self.err_rows = self.err_rows.saturating_sub(1),
                    OutKind::Component => self.component_rows = self.component_rows.saturating_sub(1),
                    _ => {}
                }
            }
            self.first_seq += 1;
            self.dropped += 1;
        }
        let dead = self.lines.front().map_or(self.text.len(), |l| (l.start - self.origin) as usize);
        if dead > (1 << 16) && dead * 2 > self.text.len() {
            self.text.drain(..dead);
            self.origin += dead as u64;
        }
    }
}

/// The note shown where `bytes` of output were left out.
pub fn gap_text(bytes: u64) -> String {
    format!("{} bytes of program output not kept", fmt_sep(bytes))
}

/// The bytes a [`gap_text`] note counts.
fn gap_bytes(note: &str) -> Option<u64> {
    let n = note.trim().strip_suffix(" bytes of program output not kept")?;
    n.replace(',', "").parse().ok()
}

/// The largest char boundary of `s` at or below `i`.
fn floor_boundary(s: &str, i: usize) -> usize {
    if i >= s.len() {
        return s.len();
    }
    let mut i = i;
    while !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

// ------------------------------------------------------------------ search

/// A search match: bytes `start..end` of row `seq`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hit {
    pub seq: u64,
    pub start: u32,
    pub end: u32,
}

/// Case-insensitive (ASCII) search over the buffer, kept up to date as
/// output arrives: only new rows are scanned, and matches of dropped rows
/// are forgotten.
#[derive(Default)]
pub struct Search {
    needle: Vec<u8>,
    epoch: u64,
    /// Rows before this sequence number are scanned (the open last row is
    /// scanned again every time).
    scanned: u64,
    hits: VecDeque<Hit>,
    /// Matches of complete rows (the rest belong to the open row).
    complete: usize,
    pub cur: Option<usize>,
    pub capped: bool,
}

impl Search {
    pub fn hits(&self) -> &VecDeque<Hit> {
        &self.hits
    }

    pub fn count(&self) -> usize {
        self.hits.len()
    }

    /// Bring the matches of `query` up to date with `buf`.
    pub fn update(&mut self, buf: &OutputBuffer, query: &str) {
        let needle = query.as_bytes().to_ascii_lowercase();
        if needle != self.needle || buf.epoch() != self.epoch {
            *self = Search { needle, epoch: buf.epoch(), scanned: buf.first_seq(), ..Default::default() };
        }
        if self.needle.is_empty() {
            return;
        }
        // Forget the matches of dropped rows.
        while self.hits.front().is_some_and(|h| h.seq < buf.first_seq()) {
            self.hits.pop_front();
            self.complete = self.complete.saturating_sub(1);
            self.cur = self.cur.and_then(|c| c.checked_sub(1));
        }
        // The open row's matches are found again.
        self.hits.truncate(self.complete);
        self.scanned = self.scanned.max(buf.first_seq());
        let end = buf.end_seq();
        let complete_end = if buf.is_open() { end.saturating_sub(1) } else { end };
        while self.scanned < complete_end && !self.capped {
            self.scan(buf, self.scanned);
            if !self.capped {
                self.scanned += 1;
            }
        }
        self.complete = self.hits.len();
        if complete_end < end && !self.capped {
            self.scan(buf, complete_end);
        }
        if self.cur.is_some_and(|c| c >= self.hits.len()) {
            self.cur = self.hits.len().checked_sub(1);
        }
    }

    /// Add the matches of row `seq`.
    fn scan(&mut self, buf: &OutputBuffer, seq: u64) {
        let Some(r) = buf.row_seq(seq) else { return };
        if r.kind == OutKind::Note {
            return;
        }
        let (hits, capped) = (&mut self.hits, &mut self.capped);
        find_all(r.text.as_bytes(), &self.needle, |a, b| {
            if hits.len() >= MAX_HITS {
                *capped = true;
                return false;
            }
            hits.push_back(Hit { seq, start: a as u32, end: b as u32 });
            true
        });
    }

    /// Step to the next (or previous) match, starting at the first one at
    /// or after row `from` when none is current; returns its row.
    pub fn step(&mut self, forward: bool, from: u64) -> Option<u64> {
        let n = self.hits.len();
        if n == 0 {
            return None;
        }
        let i = match self.cur {
            Some(c) if forward => (c + 1) % n,
            Some(c) => (c + n - 1) % n,
            None => {
                let at = self.hits.partition_point(|h| h.seq < from);
                if forward {
                    at % n
                } else {
                    (at + n - 1) % n
                }
            }
        };
        self.cur = Some(i);
        Some(self.hits[i].seq)
    }
}

/// Call `f(start, end)` for every case-insensitive (ASCII) occurrence of
/// `needle` (already lowercase) in `hay`, without overlaps, until it returns
/// false.
fn find_all(hay: &[u8], needle: &[u8], mut f: impl FnMut(usize, usize) -> bool) {
    let n = needle.len();
    if n == 0 || hay.len() < n {
        return;
    }
    let first = needle[0];
    let mut i = 0;
    while i + n <= hay.len() {
        if hay[i].to_ascii_lowercase() == first
            && hay[i..i + n].iter().zip(needle).all(|(a, b)| a.to_ascii_lowercase() == *b)
        {
            if !f(i, i + n) {
                return;
            }
            i += n;
        } else {
            i += 1;
        }
    }
}

// ------------------------------------------------------------- wrapping

/// The first visual row of every buffer row in soft-wrap mode, kept in step
/// with the buffer (new rows appended, dropped rows forgotten).
#[derive(Default)]
struct WrapIndex {
    cols: usize,
    epoch: u64,
    first_seq: u64,
    starts: VecDeque<u64>,
}

fn rows_of(chars: usize, cols: usize) -> u64 {
    chars.div_ceil(cols.max(1)).max(1) as u64
}

impl WrapIndex {
    fn sync(&mut self, buf: &OutputBuffer, cols: usize) {
        if cols != self.cols || buf.epoch() != self.epoch || self.first_seq > buf.first_seq() {
            *self = WrapIndex { cols, epoch: buf.epoch(), first_seq: buf.first_seq(), starts: VecDeque::new() };
        }
        while self.first_seq < buf.first_seq() && !self.starts.is_empty() {
            self.starts.pop_front();
            self.first_seq += 1;
        }
        if self.starts.is_empty() {
            self.first_seq = buf.first_seq();
        }
        while self.starts.len() < buf.len() {
            let i = self.starts.len();
            let s = match i {
                0 => 0,
                _ => self.starts[i - 1] + rows_of(buf.row(i - 1).chars, cols),
            };
            self.starts.push_back(s);
        }
    }

    /// Visual rows from the first kept row to the end.
    fn total(&self, buf: &OutputBuffer) -> u64 {
        match self.starts.back() {
            Some(s) => s - self.starts[0] + rows_of(buf.row(buf.len() - 1).chars, self.cols),
            None => 0,
        }
    }

    /// The visual row where buffer row `i` starts.
    fn start(&self, i: usize) -> u64 {
        self.starts.get(i).map_or(0, |s| s - self.starts[0])
    }

    /// The buffer row at visual row `r`.
    fn row_at(&self, r: u64) -> usize {
        let base = self.starts.front().copied().unwrap_or(0);
        self.starts.partition_point(|s| *s - base <= r).saturating_sub(1)
    }
}

// --------------------------------------------------------------- the view

/// The Console's display options, kept in the saved session.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ConsolePrefs {
    pub wrap: bool,
    pub line_numbers: bool,
}

impl Default for ConsolePrefs {
    fn default() -> Self {
        ConsolePrefs { wrap: false, line_numbers: true }
    }
}

/// The Console: its output and its view state.
pub struct Console {
    pub buf: OutputBuffer,
    pub prefs: ConsolePrefs,
    /// Text size of the output (Settings > Appearance).
    pub font: f32,
    /// Keep the newest output in view (off once the user scrolls up).
    pub follow: bool,
    pub query: String,
    pub search: Search,
    /// Selected rows: (anchor, cursor) sequence numbers.
    pub sel: Option<(u64, u64)>,
    /// The row to bring into view on the next frame.
    pub jump: Option<u64>,
    /// The end of the output when following stopped (for the count of new rows).
    paused_at: u64,
    /// The top row and the offset into it, to keep the view still while old
    /// rows are dropped.
    anchor: Option<(u64, f32)>,
    /// The scroll offset the view set or last saw.
    expected: f32,
    /// First row of the buffer and the layout (wrap, columns) at the last frame.
    seen_first: u64,
    seen_layout: (bool, usize),
    wrap: WrapIndex,
    focus_search: bool,
}

impl Default for Console {
    fn default() -> Self {
        Console {
            buf: OutputBuffer::default(),
            prefs: ConsolePrefs::default(),
            font: 12.5,
            follow: true,
            query: String::new(),
            search: Search::default(),
            sel: None,
            jump: None,
            paused_at: 0,
            anchor: None,
            expected: 0.0,
            seen_first: 0,
            seen_layout: (false, 0),
            wrap: WrapIndex::default(),
            focus_search: false,
        }
    }
}

/// Geometry of the output view, from the fonts.
#[derive(Clone, Copy)]
struct Metrics {
    font: f32,
    row_h: f32,
    char_w: f32,
}

impl Console {
    pub fn clear(&mut self) {
        self.buf.clear();
        self.sel = None;
        self.jump = None;
        self.anchor = None;
        self.follow = true;
    }

    pub fn take(&mut self, s: &mut Snapshot) {
        self.buf.take(s);
    }

    /// The output kept, as text.
    pub fn text(&self) -> String {
        self.buf.text_all()
    }

    /// The selected rows as text, if any.
    pub fn selection_text(&self) -> Option<String> {
        let (a, b) = self.sel?;
        let (lo, hi) = (a.min(b), a.max(b));
        let t = self.buf.text_range(lo, hi + 1);
        (!t.is_empty()).then_some(t)
    }

    /// Rows added since following stopped.
    pub fn new_rows(&self) -> u64 {
        self.buf.end_seq().saturating_sub(self.paused_at.max(self.buf.first_seq()))
    }

    /// Stop following (the user scrolled up or jumped to a match).
    pub fn pause(&mut self) {
        if self.follow {
            self.follow = false;
            self.paused_at = self.buf.end_seq();
        }
    }

    /// Go to the next or previous search match.
    pub fn step_match(&mut self, forward: bool) {
        let from = self.anchor.map_or(self.buf.first_seq(), |a| a.0);
        if let Some(seq) = self.search.step(forward, from) {
            self.pause();
            self.jump = Some(seq);
        }
    }

    /// Select every row.
    pub fn select_all(&mut self) {
        if !self.buf.is_empty() {
            self.sel = Some((self.buf.first_seq(), self.buf.end_seq() - 1));
        }
    }
}

impl App {
    /// The Console's top row on screen and the offset into it (tests).
    #[cfg(test)]
    pub(crate) fn console_anchor(&self) -> Option<(u64, f32)> {
        self.console.anchor
    }

    pub(crate) fn console_tab(&mut self, ui: &mut egui::Ui) {
        let font = self.console.font;
        let fid = FontId::monospace(font);
        let m = Metrics {
            font,
            row_h: (ui.fonts_mut(|f| f.row_height(&fid)) + 4.0).round(),
            char_w: ui.fonts_mut(|f| f.glyph_width(&fid, '0')),
        };
        let gpu = self.mode == Mode::Gpu;
        self.console.search.update(&self.console.buf, &self.console.query);
        self.console_keys(ui);
        self.console_toolbar(ui, gpu);
        ui.add_space(8.0);
        let footer_h = 26.0;
        let h = (ui.available_height() - footer_h - 6.0).max(80.0);
        let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), h), Sense::hover());
        let p = ui.painter();
        p.rect(rect, CornerRadius::same(10), theme::BG, Stroke::new(1.0, theme::BORDER), StrokeKind::Inside);
        let inner = rect.shrink(1.0);
        if gpu {
            self.console_empty(ui, inner, true);
        } else if self.console.buf.is_empty() {
            self.console_empty(ui, inner, false);
        } else {
            self.marks.insert("console:out".into(), inner);
            let mut child =
                ui.new_child(egui::UiBuilder::new().max_rect(inner).layout(egui::Layout::top_down(egui::Align::Min)));
            child.set_clip_rect(inner);
            self.console_rows(&mut child, m);
            if !self.console.follow {
                self.jump_to_latest(ui, inner);
            }
        }
        ui.add_space(6.0);
        self.console_footer(ui, gpu);
    }

    /// Keyboard: Cmd+F searches, Cmd+A selects every row, copy copies the
    /// selection, Esc clears it, End follows the output again.
    fn console_keys(&mut self, ui: &mut egui::Ui) {
        let typing = ui.ctx().egui_wants_keyboard_input();
        let (find, all, copy, esc, end, home) = ui.input_mut(|i| {
            (
                i.consume_key(egui::Modifiers::COMMAND, Key::F),
                !typing && i.consume_key(egui::Modifiers::COMMAND, Key::A),
                !typing && i.events.iter().any(|e| matches!(e, egui::Event::Copy)),
                !typing && i.key_pressed(Key::Escape),
                !typing && i.consume_key(egui::Modifiers::NONE, Key::End),
                !typing && i.consume_key(egui::Modifiers::NONE, Key::Home),
            )
        });
        let c = &mut self.console;
        if find {
            c.focus_search = true;
        }
        if all {
            c.select_all();
        }
        if copy {
            if let Some(t) = c.selection_text() {
                ui.ctx().copy_text(t);
            }
        }
        if esc {
            c.sel = None;
        }
        if end {
            c.follow = true;
        }
        if home && !c.buf.is_empty() {
            c.pause();
            c.jump = Some(c.buf.first_seq());
        }
    }

    fn console_toolbar(&mut self, ui: &mut egui::Ui, gpu: bool) {
        let w = ui.available_width();
        // Narrow views: a shorter search field, then no title.
        let search_w = if w >= 760.0 {
            200.0
        } else if w >= 600.0 {
            150.0
        } else {
            120.0
        };
        let show_title = w >= 560.0;
        let mut action = None;
        ui.horizontal(|ui| {
            ui.set_min_height(30.0);
            if show_title {
                ui.label(theme::h("Program output"));
            }
            if gpu {
                return;
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let has = !self.console.buf.is_empty();
                ui.add_enabled_ui(has, |ui| {
                    if widgets::icon_button(ui, Icon::Close, "Clear the output (the run goes on)").clicked() {
                        action = Some("clear");
                    }
                    if widgets::icon_button(ui, Icon::Save, "Save the output to a text file").clicked() {
                        action = Some("save");
                    }
                    let tip =
                        if self.console.sel.is_some() { "Copy the selected lines" } else { "Copy all the output" };
                    if widgets::icon_button(ui, Icon::Copy, tip).clicked() {
                        action = Some("copy");
                    }
                });
                divider(ui);
                let c = &mut self.console;
                toggle_chip(ui, "Numbers", &mut c.prefs.line_numbers, "Show line numbers");
                toggle_chip(ui, "Wrap", &mut c.prefs.wrap, "Wrap long lines to the width of the view");
                divider(ui);
                ui.add_enabled_ui(!gpu, |ui| {
                    let n = c.search.count();
                    ui.add_enabled_ui(n > 0, |ui| {
                        if chevron_button(ui, false, "Next match (Enter)").clicked() {
                            c.step_match(true);
                        }
                        if chevron_button(ui, true, "Previous match (Shift+Enter)").clicked() {
                            c.step_match(false);
                        }
                    });
                    let count = match (c.query.is_empty(), n, c.search.cur) {
                        (true, _, _) => String::new(),
                        (false, 0, _) => "No matches".into(),
                        (false, n, Some(i)) => format!(
                            "{} of {}{}",
                            fmt_sep(i as u64 + 1),
                            fmt_sep(n as u64),
                            if c.search.capped { "+" } else { "" }
                        ),
                        (false, n, None) => {
                            format!("{}{} found", fmt_sep(n as u64), if c.search.capped { "+" } else { "" })
                        }
                    };
                    if !count.is_empty() {
                        let slot = if search_w >= 200.0 { 92.0 } else { 74.0 };
                        widgets::fixed_slot(ui, slot, |ui| {
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.label(egui::RichText::new(count).size(12.0).color(theme::TEXT_3));
                            });
                        });
                    }
                    let id = egui::Id::unique("console_search");
                    let r = search_field(ui, id, &mut c.query, "Search output", search_w);
                    if c.focus_search {
                        r.request_focus();
                        c.focus_search = false;
                    }
                    if r.changed() {
                        c.search.cur = None;
                    }
                    if r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                        let back = ui.input(|i| i.modifiers.shift);
                        c.step_match(!back);
                        r.request_focus();
                    }
                });
            });
        });
        match action {
            Some("clear") => self.console.clear(),
            Some("copy") => {
                let t = self.console.selection_text().unwrap_or_else(|| self.console.text());
                ui.ctx().copy_text(t);
                self.toast(Level::Info, "Output copied");
            }
            Some("save") => self.save_console(),
            _ => {}
        }
    }

    /// Ask for a file and write the output kept to it.
    pub(crate) fn save_console(&mut self) {
        let stem = std::path::Path::new(&self.program_name)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "program".into());
        let Some(p) = crate::dialogs::FileDialog::new()
            .set_title("Save the program output")
            .add_filter("Text", &["txt", "log"])
            .set_file_name(format!("{stem}-output.txt"))
            .save_file()
        else {
            return;
        };
        match std::fs::write(&p, self.console.text()) {
            Ok(()) => {
                self.log(Level::Info, format!("program output saved to {}", p.display()));
                self.toast(Level::Info, format!("Output saved: {}", crate::session::file_label(&p)));
            }
            Err(e) => self.log(Level::Error, format!("program output not saved: {}: {e}", p.display())),
        }
    }

    fn console_empty(&mut self, ui: &mut egui::Ui, rect: Rect, gpu: bool) {
        let p = ui.painter_at(rect);
        let c = rect.center() - vec2(0.0, 26.0);
        widgets::paint_icon(&p, Rect::from_center_size(c, vec2(26.0, 26.0)), Icon::Terminal, theme::TEXT_3);
        let (title, body) = if gpu {
            (
                "No device output",
                "Kernels on the simulated GPU do not print. Launch messages, warnings and errors are in the Events tab.",
            )
        } else if self.source.is_none() {
            ("No program loaded", "Load a program, then run it: its standard output and error appear here.")
        } else {
            ("No output yet", "The program's standard output and error appear here as it runs.")
        };
        p.text(c + vec2(0.0, 30.0), Align2::CENTER_CENTER, title, FontId::new(14.0, theme::semibold()), theme::TEXT_2);
        let g = p.layout(
            body.to_string(),
            FontId::proportional(13.0),
            theme::TEXT_3,
            (rect.width() - 48.0).clamp(120.0, 460.0),
        );
        let at = pos2(c.x - g.size().x / 2.0, c.y + 44.0);
        let gh = g.size().y;
        p.galley(at, g, theme::TEXT_3);
        if gpu {
            let r = Rect::from_center_size(pos2(c.x, at.y + gh + 26.0), vec2(120.0, 28.0));
            let mut child =
                ui.new_child(egui::UiBuilder::new().max_rect(r).layout(egui::Layout::top_down(egui::Align::Center)));
            if widgets::button(&mut child, None, "Open Events", widgets::Kind::Secondary).clicked() {
                self.tab = Tab::Events;
            }
        }
    }

    /// The rows on screen, the gutter, the selection and the matches.
    fn console_rows(&mut self, ui: &mut egui::Ui, m: Metrics) {
        let c = &mut self.console;
        let buf = &c.buf;
        let n = buf.len();
        let fid = FontId::monospace(m.font);
        let threads = buf.threads().len() > 1;
        let digits = buf.last_no().max(9999).to_string().len();
        let num_w = if c.prefs.line_numbers { digits as f32 * m.char_w + 18.0 } else { 0.0 };
        let tid_w = if threads { 6.0 * m.char_w + 10.0 } else { 0.0 };
        let mark_w = 8.0;
        let text_x = mark_w + num_w + tid_w + 10.0;
        let view_w = ui.available_width();
        let view_h = ui.available_height();
        let cols = (((view_w - text_x - 16.0) / m.char_w).floor() as usize).max(16);
        // Rows dropped from the front are announced by a note row on top.
        let top = (buf.dropped() > 0) as u64;
        let wrap = c.prefs.wrap;
        if wrap {
            c.wrap.sync(buf, cols);
        }
        let total = top + if wrap { c.wrap.total(buf) } else { n as u64 };
        let vstart = |c: &Console, i: usize| top + if wrap { c.wrap.start(i) } else { i as u64 };
        let content_h = total as f32 * m.row_h + 8.0;
        let content_w = if wrap { view_w } else { (text_x + buf.max_chars() as f32 * m.char_w + 24.0).max(view_w) };
        let max_off = (content_h - view_h).max(0.0);
        // The offset to set: the end while following, a row to bring into
        // view, or the same rows as before when old ones were dropped.
        let mut set = None;
        if let Some(seq) = c.jump.take() {
            if let Some(i) = seq.checked_sub(buf.first_seq()).map(|i| i as usize).filter(|i| *i < n) {
                let y = vstart(c, i) as f32 * m.row_h;
                set = Some((y - view_h / 3.0).clamp(0.0, max_off));
            }
        } else if c.follow {
            set = Some(max_off);
        } else if let Some((seq, dy)) = c.anchor {
            if c.seen_first != buf.first_seq() || c.seen_layout != (wrap, if wrap { cols } else { 0 }) {
                let i = seq.saturating_sub(buf.first_seq()) as usize;
                let y = if seq < buf.first_seq() {
                    0.0
                } else {
                    vstart(c, i.min(n.saturating_sub(1))) as f32 * m.row_h + dy
                };
                set = Some(y.clamp(0.0, max_off));
            }
        }
        c.seen_first = buf.first_seq();
        c.seen_layout = (wrap, if wrap { cols } else { 0 });
        // Offsets set past the last frame's end (the newest output while
        // following) must not spring back.
        ui.spacing_mut().scroll.kinetic.rubber_band = false;
        let area = if wrap { egui::ScrollArea::vertical() } else { egui::ScrollArea::both() };
        let mut area = area.id_salt(("console_out", buf.epoch())).auto_shrink([false, false]);
        if let Some(y) = set {
            area = area.vertical_scroll_offset(y);
            c.expected = y;
        }
        let first_seq = buf.first_seq();
        let mut press: Option<(u64, bool)> = None;
        let mut drag_to: Option<u64> = None;
        let out = area.show_viewport(ui, |ui, vp| {
            let (rect, resp) = ui.allocate_exact_size(vec2(content_w, content_h), Sense::click_and_drag());
            let c = &*c;
            let buf = &c.buf;
            let vis = Rect::from_min_size(rect.min + vp.min.to_vec2(), vp.size());
            let p = ui.painter_at(vis);
            // The row under a pointer position.
            let seq_at = |y: f32| -> Option<u64> {
                let r = ((y - rect.top()) / m.row_h).floor().max(0.0) as u64;
                if r < top || n == 0 {
                    return None;
                }
                let r = r - top;
                let i = if wrap { c.wrap.row_at(r) } else { (r as usize).min(n - 1) };
                Some(first_seq + i.min(n - 1) as u64)
            };
            if resp.is_pointer_button_down_on() || resp.clicked() || resp.drag_started() {
                if let Some(pos) = resp.interact_pointer_pos() {
                    if resp.drag_started() || resp.clicked() {
                        if let Some(s) = seq_at(pos.y) {
                            press = Some((s, ui.input(|i| i.modifiers.shift)));
                        }
                    } else if resp.dragged() {
                        drag_to = seq_at(pos.y);
                    }
                }
            }
            if resp.dragged() {
                if let Some(pos) = resp.interact_pointer_pos() {
                    drag_to = seq_at(pos.y);
                    // Dragging past an edge scrolls.
                    if pos.y < vis.top() + 8.0 {
                        ui.scroll_with_delta(vec2(0.0, m.row_h));
                    } else if pos.y > vis.bottom() - 8.0 {
                        ui.scroll_with_delta(vec2(0.0, -m.row_h));
                    }
                }
            }
            // The gutter: a band behind the line numbers.
            let gx = vis.left();
            if num_w + tid_w > 0.0 {
                let band = Rect::from_min_max(pos2(gx, vis.top()), pos2(gx + text_x - 6.0, vis.bottom()));
                p.rect_filled(band, CornerRadius::ZERO, theme::mix(theme::BG, theme::SURFACE, 0.7));
                p.line_segment([band.right_top(), band.right_bottom()], Stroke::new(1.0, theme::BORDER));
            }
            let r0 = ((vp.min.y / m.row_h).floor().max(0.0)) as u64;
            let r1 = (((vp.max.y / m.row_h).ceil()) as u64).min(total);
            let sel = c.sel.map(|(a, b)| (a.min(b), a.max(b)));
            let cur_hit = c.search.cur.and_then(|i| c.search.hits().get(i).copied());
            let hits = c.search.hits();
            let tx = rect.left() + text_x;
            let first_col = if wrap { 0 } else { ((vp.min.x - text_x) / m.char_w).floor().max(0.0) as usize };
            let vis_cols = (vp.width() / m.char_w).ceil() as usize + 2;
            let mut r = r0;
            while r < r1 {
                let y = rect.top() + r as f32 * m.row_h;
                if r < top {
                    note_row(
                        &p,
                        vis,
                        y,
                        m.row_h,
                        &format!(
                            "{} earlier lines not kept (the Console keeps the latest {})",
                            fmt_sep(buf.dropped()),
                            fmt_sep(buf.max_lines() as u64)
                        ),
                    );
                    r += 1;
                    continue;
                }
                let i = if wrap { c.wrap.row_at(r - top) } else { (r - top) as usize };
                if i >= n {
                    break;
                }
                let row = buf.row(i);
                let seq = first_seq + i as u64;
                let sub = if wrap { r - top - c.wrap.start(i) } else { 0 };
                let band = Rect::from_min_size(pos2(vis.left(), y), vec2(vis.width(), m.row_h));
                if sel.is_some_and(|(a, b)| seq >= a && seq <= b) {
                    p.rect_filled(band, CornerRadius::ZERO, theme::SELECT);
                }
                if row.kind == OutKind::Note {
                    note_row(&p, vis, y, m.row_h, row.text);
                    r += 1;
                    continue;
                }
                let cy = y + m.row_h / 2.0;
                // The kind mark.
                let mark = match row.kind {
                    OutKind::Err => Some(theme::ERROR),
                    OutKind::Component => Some(theme::CUSTOM_PY),
                    _ => None,
                };
                if let Some(mc) = mark {
                    let mr = Rect::from_min_size(pos2(gx + 3.0, y + 1.0), vec2(2.5, m.row_h - 2.0));
                    p.rect_filled(mr, CornerRadius::same(1), theme::mix(theme::BG, mc, 0.85));
                }
                if sub == 0 && num_w > 0.0 && !row.cont {
                    p.text(
                        pos2(gx + mark_w + num_w - 10.0, cy),
                        Align2::RIGHT_CENTER,
                        row.no.to_string(),
                        FontId::monospace(m.font - 1.0),
                        theme::TEXT_3,
                    );
                }
                if sub == 0 && threads {
                    let k = buf.threads().iter().position(|t| *t == row.tid).unwrap_or(0);
                    let label = if row.tid == 0 { "main".to_string() } else { format!("T{}", row.tid) };
                    let tc = theme::SERIES[k % theme::SERIES.len()];
                    p.text(
                        pos2(gx + mark_w + num_w + 4.0, cy),
                        Align2::LEFT_CENTER,
                        label,
                        FontId::monospace(m.font - 1.5),
                        theme::mix(theme::BG, tc, 0.85),
                    );
                }
                // The characters of this visual row on screen.
                let (c0, c1) = if wrap {
                    let a = sub as usize * cols;
                    (a, (a + cols).min(row.chars))
                } else {
                    (first_col.min(row.chars), (first_col + vis_cols).min(row.chars))
                };
                let (b0, b1) = char_range(row.text, row.chars, c0, c1);
                let x0 = tx + if wrap { 0.0 } else { c0 as f32 * m.char_w };
                // Search matches behind the text.
                let from = hits.partition_point(|h| h.seq < seq);
                for h in hits.iter().skip(from).take_while(|h| h.seq == seq) {
                    let (ha, hb) = (h.start as usize, h.end as usize);
                    if hb <= b0 || ha >= b1 {
                        continue;
                    }
                    let ca = c0 + row.text[b0..ha.max(b0)].chars().count();
                    let cb = c0 + row.text[b0..hb.min(b1)].chars().count();
                    let hr = Rect::from_min_max(
                        pos2(x0 + (ca - c0) as f32 * m.char_w - 1.0, y + 2.0),
                        pos2(x0 + (cb - c0) as f32 * m.char_w + 1.0, y + m.row_h - 2.0),
                    );
                    if cur_hit == Some(*h) {
                        p.rect(
                            hr,
                            CornerRadius::same(3),
                            theme::mix(theme::BG, theme::ACCENT_FILL, 0.75),
                            Stroke::new(1.0, theme::ACCENT),
                            StrokeKind::Outside,
                        );
                    } else {
                        p.rect_filled(hr, CornerRadius::same(3), theme::mix(theme::BG, theme::WARN, 0.30));
                    }
                }
                let color = match row.kind {
                    OutKind::Err => theme::mix(theme::TEXT, theme::ERROR, 0.55),
                    OutKind::Component => theme::mix(theme::TEXT, theme::CUSTOM_PY, 0.40),
                    _ => theme::TEXT,
                };
                if b1 > b0 {
                    p.text(pos2(x0, cy), Align2::LEFT_CENTER, &row.text[b0..b1], fid.clone(), color);
                }
                r += 1;
            }
            resp
        });
        widgets::note_hscroll(ui.ctx(), out.inner_rect);
        let resp = out.inner;
        resp.on_hover_cursor(egui::CursorIcon::Text);
        // Selection.
        let c = &mut self.console;
        if let Some((s, shift)) = press {
            c.sel = match (shift, c.sel) {
                (true, Some((a, _))) => Some((a, s)),
                _ => Some((s, s)),
            };
        }
        if let (Some(s), Some((a, _))) = (drag_to, c.sel) {
            c.sel = Some((a, s));
        }
        // Follow state: a scroll the view did not make is the user's.
        let off = out.state.clamped_offset().y;
        let max_off = (out.content_size.y - out.inner_rect.height()).max(0.0);
        let at_bottom = off >= max_off - 1.0;
        if (off - c.expected).abs() > 0.5 {
            if at_bottom {
                c.follow = true;
            } else {
                c.pause();
            }
        }
        c.expected = off;
        // Remember the top row, to keep it in view while old rows go.
        let n = c.buf.len();
        if n > 0 {
            let r = (off / m.row_h).floor().max(0.0) as u64;
            let (seq, dy) = if r < top {
                (c.buf.first_seq(), 0.0)
            } else {
                let rr = r - top;
                let i = if wrap { c.wrap.row_at(rr) } else { (rr as usize).min(n - 1) };
                let start = top + if wrap { c.wrap.start(i) } else { i as u64 };
                (c.buf.first_seq() + i as u64, off - start as f32 * m.row_h)
            };
            c.anchor = Some((seq, dy));
        }
    }

    /// The "Jump to latest" pill over the bottom of the output.
    fn jump_to_latest(&mut self, ui: &mut egui::Ui, area: Rect) {
        let n = self.console.new_rows();
        let label =
            if n > 0 { format!("Jump to latest  ·  {} new", fmt_sep(n)) } else { "Jump to latest".to_string() };
        let font = FontId::new(12.5, theme::semibold());
        let tw = widgets::text_width(ui, &label, font.clone());
        let r = Rect::from_center_size(pos2(area.center().x, area.bottom() - 26.0), vec2(tw + 46.0, 30.0));
        self.marks.insert("console:jump".into(), r);
        let resp = ui.interact(r, egui::Id::unique("console_jump_latest"), Sense::click());
        let p = ui.painter();
        let fill =
            if resp.hovered() { theme::mix(theme::ACCENT_FILL, Color32::WHITE, 0.12) } else { theme::ACCENT_FILL };
        p.rect_filled(r.translate(vec2(0.0, 3.0)).expand(1.0), CornerRadius::same(16), Color32::from_black_alpha(70));
        p.rect_filled(r, CornerRadius::same(15), fill);
        let a = pos2(r.left() + 18.0, r.center().y);
        let s = 4.0;
        p.line(
            vec![a + vec2(-s, -s * 0.6), a + vec2(0.0, s * 0.6), a + vec2(s, -s * 0.6)],
            Stroke::new(1.8, theme::ON_FILL),
        );
        p.text(pos2(r.left() + 32.0, r.center().y), Align2::LEFT_CENTER, label, font, theme::ON_FILL);
        if resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text("Follow the output again (End)").clicked()
        {
            self.console.follow = true;
        }
    }

    fn console_footer(&mut self, ui: &mut egui::Ui, gpu: bool) {
        let b = &self.console.buf;
        ui.horizontal(|ui| {
            ui.set_height(20.0);
            ui.spacing_mut().item_spacing.x = 6.0;
            let hint = |ui: &mut egui::Ui, t: String| ui.label(egui::RichText::new(t).size(12.0).color(theme::TEXT_3));
            if gpu {
                hint(ui, "GPU mode: device kernels have no console".into());
                return;
            }
            let lines = b.last_no();
            hint(ui, format!("{} {}", fmt_sep(lines), if lines == 1 { "line" } else { "lines" }));
            if b.err_rows() > 0 {
                footer_sep(ui);
                legend(ui, theme::ERROR, &format!("{} on standard error", fmt_sep(b.err_rows())));
            }
            if b.component_rows() > 0 {
                footer_sep(ui);
                legend(ui, theme::CUSTOM_PY, &format!("{} from Python components", fmt_sep(b.component_rows())));
            }
            if b.threads().len() > 1 {
                footer_sep(ui);
                hint(ui, format!("{} threads", b.threads().len()));
            }
            if b.dropped() > 0 || b.not_kept() > 0 {
                footer_sep(ui);
                let mut parts = Vec::new();
                if b.dropped() > 0 {
                    parts.push(format!("{} earlier lines dropped", fmt_sep(b.dropped())));
                }
                if b.not_kept() > 0 {
                    parts.push(format!("{} bytes not kept", fmt_sep(b.not_kept())));
                }
                ui.label(egui::RichText::new(parts.join(", ")).size(12.0).color(theme::WARN)).on_hover_text(format!(
                    "The Console keeps the latest {} lines. The simulator keeps the first 8 MiB and the last 8 MiB \
                     of a longer output; a note row marks where output was left out. Settings > Console and \
                     Events sets how many lines it keeps.",
                    fmt_sep(b.max_lines() as u64)
                ));
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let follow = self.console.follow;
                let (dot, state) = if follow { (theme::SUCCESS, "Following") } else { (theme::TEXT_3, "Paused") };
                ui.label(egui::RichText::new(state).size(12.0).color(theme::TEXT_3)).on_hover_text(if follow {
                    "New output scrolls into view; scroll up to stop following"
                } else {
                    "Scrolled away from the end; press End or Jump to latest to follow again"
                });
                widgets::icon(ui, Icon::Dot, 8.0, dot);
                ui.add_space(10.0);
                let (stdin, tip) = match &self.source {
                    Some(crate::worker::Source::Program { io, .. }) => match &io.stdin {
                        Some(p) => (
                            format!("stdin: {}", crate::session::file_label(p)),
                            format!("The program reads standard input from {}", p.display()),
                        ),
                        None => (
                            "stdin: empty".to_string(),
                            "The program reads end of file from standard input. Choose an input file in the import \
                             wizard's Configure step."
                                .to_string(),
                        ),
                    },
                    _ => ("stdin: none".to_string(), "Traces do not read input".to_string()),
                };
                ui.label(egui::RichText::new(stdin).size(12.0).color(theme::TEXT_3)).on_hover_text(tip);
            });
        });
    }
}

/// The byte range of characters `c0..c1` of `s` (`chars` characters).
fn char_range(s: &str, chars: usize, c0: usize, c1: usize) -> (usize, usize) {
    if chars == s.len() {
        return (c0.min(s.len()), c1.min(s.len()));
    }
    let mut it = s.char_indices().map(|(i, _)| i).chain(std::iter::once(s.len()));
    let b0 = it.nth(c0).unwrap_or(s.len());
    let b1 = if c1 > c0 { it.nth(c1 - c0 - 1).unwrap_or(s.len()) } else { b0 };
    (b0, b1)
}

/// A note row: the text between two thin rules.
fn note_row(p: &egui::Painter, vis: Rect, y: f32, h: f32, text: &str) {
    let cy = y + h / 2.0;
    let g = p.layout_no_wrap(text.to_string(), FontId::proportional(11.5), theme::TEXT_3);
    let cx = vis.center().x;
    let half = g.size().x / 2.0 + 10.0;
    let st = Stroke::new(1.0, theme::BORDER);
    p.line_segment([pos2(vis.left() + 16.0, cy), pos2(cx - half, cy)], st);
    p.line_segment([pos2(cx + half, cy), pos2(vis.right() - 16.0, cy)], st);
    p.galley(pos2(cx - g.size().x / 2.0, cy - g.size().y / 2.0), g, theme::TEXT_3);
}

/// A thin vertical divider between toolbar groups.
pub(crate) fn divider(ui: &mut egui::Ui) {
    let (r, _) = ui.allocate_exact_size(vec2(9.0, 18.0), Sense::hover());
    ui.painter().line_segment([r.center_top(), r.center_bottom()], Stroke::new(1.0, theme::BORDER));
}

fn footer_sep(ui: &mut egui::Ui) {
    ui.label(egui::RichText::new("·").size(12.0).color(theme::TEXT_3));
}

/// A colour mark and its meaning.
fn legend(ui: &mut egui::Ui, c: Color32, text: &str) {
    let (r, _) = ui.allocate_exact_size(vec2(3.0, 12.0), Sense::hover());
    ui.painter().rect_filled(r, CornerRadius::same(1), c);
    ui.label(egui::RichText::new(text).size(12.0).color(theme::TEXT_3));
}

/// A small on/off chip with a text label.
pub(crate) fn toggle_chip(ui: &mut egui::Ui, label: &str, on: &mut bool, tip: &str) -> egui::Response {
    let font = FontId::new(12.0, theme::semibold());
    let tw = widgets::text_width(ui, label, font.clone());
    let (r, mut resp) = ui.allocate_exact_size(vec2(tw + 20.0, 24.0), Sense::click());
    if resp.clicked() {
        *on = !*on;
        resp.mark_changed();
    }
    let state = *on;
    resp.widget_info(|| egui::WidgetInfo::selected(egui::Role::CheckBox, true, state, label));
    let hovered = resp.hovered();
    let (fill, stroke, fg) = if state {
        (theme::mix(theme::BG, theme::ACCENT_FILL, 0.32), theme::mix(theme::BG, theme::ACCENT, 0.55), theme::TEXT)
    } else if hovered {
        (theme::HOVER, theme::BORDER_STRONG, theme::TEXT)
    } else {
        (Color32::TRANSPARENT, theme::BORDER, theme::TEXT_2)
    };
    let p = ui.painter();
    p.rect(r, CornerRadius::same(6), fill, Stroke::new(1.0, stroke), StrokeKind::Inside);
    p.text(r.center(), Align2::CENTER_CENTER, label, font, fg);
    if resp.has_focus() {
        p.rect_stroke(r.expand(2.0), CornerRadius::same(8), Stroke::new(2.0, theme::ACCENT), StrokeKind::Outside);
    }
    resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(tip)
}

/// A square ghost button with an up or down chevron.
pub(crate) fn chevron_button(ui: &mut egui::Ui, up: bool, tip: &str) -> egui::Response {
    let (r, resp) = ui.allocate_exact_size(vec2(24.0, 24.0), Sense::click());
    let enabled = ui.is_enabled();
    let p = ui.painter();
    if resp.hovered() && enabled {
        p.rect_filled(r, CornerRadius::same(6), theme::HOVER);
    }
    let c = if !enabled {
        theme::mix(theme::BG, theme::TEXT_3, 0.6)
    } else if resp.hovered() {
        theme::TEXT
    } else {
        theme::TEXT_2
    };
    let s = 4.0;
    let m = r.center();
    let dy = if up { -s * 0.5 } else { s * 0.5 };
    p.line(vec![m + vec2(-s, -dy), m + vec2(0.0, dy), m + vec2(s, -dy)], Stroke::new(1.7, c));
    if resp.has_focus() {
        p.rect_stroke(r, CornerRadius::same(6), Stroke::new(2.0, theme::ACCENT), StrokeKind::Inside);
    }
    resp.on_hover_text(tip)
}

/// A search field with a leading magnifier and a clear button.
pub(crate) fn search_field(ui: &mut egui::Ui, id: egui::Id, text: &mut String, hint: &str, w: f32) -> egui::Response {
    let (r, _) = ui.allocate_exact_size(vec2(w, 26.0), Sense::hover());
    let focused = ui.memory(|m| m.has_focus(id));
    let p = ui.painter();
    p.rect(
        r,
        CornerRadius::same(6),
        theme::BG,
        Stroke::new(1.0, if focused { theme::ACCENT } else { theme::BORDER }),
        StrokeKind::Inside,
    );
    widgets::paint_icon(
        p,
        Rect::from_center_size(pos2(r.left() + 13.0, r.center().y), vec2(12.0, 12.0)),
        Icon::Search,
        theme::TEXT_3,
    );
    let clear_w = if text.is_empty() { 0.0 } else { 22.0 };
    let er =
        Rect::from_min_max(pos2(r.left() + 24.0, r.top() + 1.0), pos2(r.right() - 4.0 - clear_w, r.bottom() - 1.0));
    let mut child =
        ui.new_child(egui::UiBuilder::new().max_rect(er).layout(egui::Layout::left_to_right(egui::Align::Center)));
    let resp = child.add(
        egui::TextEdit::singleline(text)
            .id(id)
            .frame(egui::Frame::NONE)
            .hint_text(egui::RichText::new(hint).color(theme::TEXT_3))
            .desired_width(er.width())
            .font(FontId::proportional(13.0))
            .margin(egui::Margin::symmetric(2, 4)),
    );
    let mut resp = resp;
    if clear_w > 0.0 {
        let cr = Rect::from_center_size(pos2(r.right() - 14.0, r.center().y), vec2(18.0, 18.0));
        let cresp = ui.interact(cr, id.with("clear"), Sense::click());
        let c = if cresp.hovered() { theme::TEXT } else { theme::TEXT_3 };
        widgets::paint_icon(ui.painter(), cr.shrink(4.0), Icon::Close, c);
        if cresp.on_hover_text("Clear the search").clicked() {
            text.clear();
            resp.mark_changed();
        }
    }
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(b: &OutputBuffer) -> Vec<(String, OutKind)> {
        (0..b.len()).map(|i| (b.row(i).text.to_string(), b.row(i).kind)).collect()
    }

    #[test]
    fn lines_split_and_continue_across_pushes() {
        let mut b = OutputBuffer::default();
        b.push("hello ", OutKind::Out, 0);
        b.push("world\nsecond\r\n\nthird", OutKind::Out, 0);
        let r = rows(&b);
        let t: Vec<&str> = r.iter().map(|x| x.0.as_str()).collect();
        assert_eq!(t, ["hello world", "second", "", "third"]);
        assert!(b.is_open(), "the last line has no newline yet");
        b.push(" line\n", OutKind::Out, 0);
        assert_eq!(b.row(3).text, "third line");
        assert!(!b.is_open());
        assert_eq!(b.row(3).no, 4);
        assert_eq!(b.text_all(), "hello world\nsecond\n\nthird line\n");
    }

    #[test]
    fn streams_start_their_own_rows() {
        let mut b = OutputBuffer::default();
        b.push_segmented(
            "out1\nerr1\nout2",
            &[OutSeg { at: 5, kind: OutKind::Err, tid: 0 }, OutSeg { at: 10, kind: OutKind::Out, tid: 0 }],
        );
        b.push("err-tail", OutKind::Err, 0);
        let r = rows(&b);
        assert_eq!(
            r,
            vec![
                ("out1".into(), OutKind::Out),
                ("err1".into(), OutKind::Err),
                ("out2".into(), OutKind::Out),
                ("err-tail".into(), OutKind::Err),
            ]
        );
        assert_eq!(b.err_rows(), 2);
    }

    #[test]
    fn the_buffer_stays_within_its_bounds() {
        let mut b = OutputBuffer::with_limits(1000, 1 << 20);
        for i in 0..50_000 {
            b.push(&format!("line {i}\n"), OutKind::Out, 0);
        }
        assert_eq!(b.len(), 1000);
        assert_eq!(b.dropped(), 49_000);
        assert_eq!(b.first_seq(), 49_000);
        assert_eq!(b.row(0).text, "line 49000");
        assert_eq!(b.row(0).no, 49_001, "line numbers count every line");
        assert!(b.store_bytes() < 256 << 10, "the store is compacted: {} bytes", b.store_bytes());
        // The byte bound: long lines.
        let mut b = OutputBuffer::with_limits(1_000_000, 64 << 10);
        let long = "y".repeat(1000);
        for _ in 0..1000 {
            b.push(&long, OutKind::Out, 0);
            b.push("\n", OutKind::Out, 0);
        }
        let held: usize = (0..b.len()).map(|i| b.row(i).text.len()).sum();
        assert!(held <= (64 << 10) + 1000, "{held}");
        assert!(b.dropped() > 900);
    }

    #[test]
    fn long_lines_continue_on_more_rows() {
        let mut b = OutputBuffer::default();
        let s = "é".repeat(MAX_LINE); // two bytes each
        b.push(&s, OutKind::Out, 0);
        b.push("\nnext\n", OutKind::Out, 0);
        assert_eq!(b.len(), 3);
        assert!(b.row(1).cont && !b.row(0).cont);
        assert_eq!(b.row(0).no, b.row(1).no);
        assert_eq!(b.row(0).text.len() + b.row(1).text.len(), s.len());
        assert_eq!(b.row(2).no, 2);
        assert_eq!(b.text_all(), format!("{s}\nnext\n"));
    }

    #[test]
    fn gaps_and_resets_from_snapshots() {
        let mut b = OutputBuffer::default();
        let mut s = crate::worker::test_snapshot("first\n", true, 0);
        b.take(&mut s);
        let mut s = crate::worker::test_snapshot("after gap\n", false, 1234);
        b.take(&mut s);
        assert_eq!(rows(&b)[1], ("1,234 bytes of program output not kept".into(), OutKind::Note));
        assert_eq!(b.not_kept(), 1234);
        assert_eq!(b.row(2).no, 2, "notes have no line number");
        let mut s = crate::worker::test_snapshot("again\n", true, 0);
        let e = b.epoch();
        b.take(&mut s);
        assert_eq!(b.text_all(), "again\n");
        assert_eq!(b.epoch(), e + 1);
    }

    #[test]
    fn segments_survive_joins_and_cuts() {
        let a = vec![OutSeg { at: 2, kind: OutKind::Err, tid: 0 }];
        let b = [OutSeg { at: 1, kind: OutKind::Err, tid: 3 }];
        let j = join_segs(a, 4, &b);
        let at: Vec<(usize, OutKind, u32)> = j.iter().map(|s| (s.at, s.kind, s.tid)).collect();
        assert_eq!(at, vec![(2, OutKind::Err, 0), (4, OutKind::Out, 0), (5, OutKind::Err, 3)]);
        let mut c = j.clone();
        cut_segs(&mut c, 3);
        let at: Vec<(usize, OutKind)> = c.iter().map(|s| (s.at, s.kind)).collect();
        assert_eq!(at, vec![(0, OutKind::Err), (1, OutKind::Out), (2, OutKind::Err)]);
        let mut c = j;
        cut_segs(&mut c, 1);
        assert_eq!(c[0].at, 1, "a cut before the first segment shifts it");
    }

    #[test]
    fn search_counts_matches_and_follows_the_ring() {
        let mut b = OutputBuffer::with_limits(100, 1 << 20);
        let mut s = Search::default();
        for i in 0..50 {
            b.push(&format!("Step {i} error\n"), OutKind::Out, 0);
        }
        s.update(&b, "ERROR");
        assert_eq!(s.count(), 50);
        assert_eq!(s.step(true, 10), Some(10), "the first match at or after the top row");
        assert_eq!(s.step(true, 0), Some(11));
        assert_eq!(s.step(false, 0), Some(10));
        // New rows are scanned; dropped ones forgotten.
        for i in 50..130 {
            b.push(&format!("Step {i} error\n"), OutKind::Out, 0);
        }
        s.update(&b, "error");
        assert_eq!(s.count(), 100);
        assert_eq!(s.hits()[0].seq, 30);
        // The open row is searched as it grows.
        b.push("partial err", OutKind::Out, 0);
        s.update(&b, "error");
        assert_eq!(s.count(), 99, "one row dropped for the open row, which has no match yet");
        b.push("or here\n", OutKind::Out, 0);
        s.update(&b, "error");
        assert_eq!(s.count(), 100, "the completed row matches");
        assert_eq!(s.hits().back().unwrap().seq, b.end_seq() - 1);
        // Several matches in a row, no overlaps; a new query starts over.
        b.push("aaaa\n", OutKind::Out, 0);
        s.update(&b, "aa");
        assert_eq!(s.count(), 2);
        s.update(&b, "");
        assert_eq!(s.count(), 0);
    }

    #[test]
    fn wrap_index_maps_rows() {
        let mut b = OutputBuffer::default();
        b.push(&"x".repeat(25), OutKind::Out, 0);
        b.push("\nshort\n", OutKind::Out, 0);
        b.push(&"z".repeat(10), OutKind::Out, 0);
        let mut w = WrapIndex::default();
        w.sync(&b, 10);
        assert_eq!(w.total(&b), 3 + 1 + 1);
        assert_eq!((w.start(0), w.start(1), w.start(2)), (0, 3, 4));
        assert_eq!((w.row_at(0), w.row_at(2), w.row_at(3), w.row_at(4)), (0, 0, 1, 2));
        // The open row grows into a second visual row.
        b.push("zz", OutKind::Out, 0);
        w.sync(&b, 10);
        assert_eq!(w.total(&b), 6);
    }

    #[test]
    fn selection_copies_whole_rows() {
        let mut c = Console::default();
        c.buf.push("a\nb\nc\n", OutKind::Out, 0);
        c.sel = Some((2, 1));
        assert_eq!(c.selection_text().unwrap(), "b\nc\n");
        c.select_all();
        assert_eq!(c.selection_text().unwrap(), "a\nb\nc\n");
    }
}
