//! Bounded capture of a guest program's output ([`OutputCapture`]).
//!
//! A program can write any amount to its standard output and error. The
//! simulator keeps it for the report, the GUI and the APIs, but not without
//! limit: once the output outgrows [`HEAD_BYTES`] plus twice [`TAIL_BYTES`],
//! only its first [`HEAD_BYTES`] and at least its last [`TAIL_BYTES`] are
//! kept, joined by a note that says how many bytes were left out. Output
//! echoed to the terminal while simulating (`--echo`) is not affected: it
//! streams every byte as it is written. What is kept depends only on what
//! the program wrote, so it is deterministic.

use std::ops::Deref;

/// Bytes kept from the start of the output.
pub const HEAD_BYTES: usize = 8 << 20;
/// Bytes at least kept from the end of the output.
pub const TAIL_BYTES: usize = 8 << 20;

/// The output of a program as kept: all of it, or its start, a note and
/// its end. Reads as a byte slice.
#[derive(Clone, Debug)]
pub struct OutputCapture {
    /// Head, note and tail, contiguous.
    buf: Vec<u8>,
    head: usize,
    tail: usize,
    /// Length of the note in `buf` (0 before anything was left out).
    note: usize,
    /// Bytes left out so far.
    omitted: u64,
}

impl Default for OutputCapture {
    fn default() -> Self {
        Self::with_limits(HEAD_BYTES, TAIL_BYTES)
    }
}

impl OutputCapture {
    /// A capture that keeps the first `head` and at least the last `tail`
    /// bytes once the output is longer than `head + 2 * tail`.
    pub fn with_limits(head: usize, tail: usize) -> Self {
        OutputCapture { buf: Vec::new(), head, tail, note: 0, omitted: 0 }
    }

    /// A capture holding `bytes` as kept earlier (a restored checkpoint).
    pub fn from_kept(bytes: Vec<u8>) -> Self {
        OutputCapture { buf: bytes, ..Self::default() }
    }

    /// Append what the program wrote.
    pub fn push(&mut self, data: &[u8]) {
        self.buf.extend_from_slice(data);
        let kept_tail = self.buf.len().saturating_sub(self.head + self.note);
        // The tail may grow to twice its size before it is cut back, so
        // cutting (which moves the tail) costs O(1) per byte written.
        if kept_tail > self.tail.saturating_mul(2) {
            let cut = kept_tail - self.tail;
            self.omitted += cut as u64;
            let note = format!("\n[simpipe: {} bytes of program output omitted]\n", self.omitted);
            self.buf.splice(self.head..self.head + self.note + cut, note.bytes());
            self.note = note.len();
        }
    }

    /// Bytes of output left out (0 while everything is kept).
    pub fn omitted(&self) -> u64 {
        self.omitted
    }

    /// The output as kept.
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf
    }

    /// Bytes the program wrote in all, kept or not (the note not counted).
    pub fn written(&self) -> u64 {
        (self.buf.len() - self.note) as u64 + self.omitted
    }

    /// What the program wrote from position `from` on (a position counts
    /// every byte written, kept or not), as far as it is kept: the bytes
    /// left out before the returned ones (0 unless `from` falls in the
    /// omitted middle), and the next contiguous kept bytes, up to the end
    /// of the head or of the output. A live view that asks again from
    /// `from + skipped + bytes.len()` sees every kept byte once, in order,
    /// and learns the size of the gap, whatever was cut in between.
    pub fn since(&self, from: u64) -> (u64, &[u8]) {
        let total = self.written();
        let from = from.min(total);
        if self.note == 0 {
            return (0, &self.buf[from as usize..]);
        }
        let head = self.head as u64;
        if from < head {
            return (0, &self.buf[from as usize..self.head]);
        }
        let tail_len = self.buf.len() - self.head - self.note;
        let tail_start = total - tail_len as u64;
        let start = from.max(tail_start);
        let at = self.head + self.note + (start - tail_start) as usize;
        (start - from, &self.buf[at..])
    }
}

impl Deref for OutputCapture {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.buf
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_output_is_kept_whole() {
        let mut c = OutputCapture::with_limits(4, 4);
        c.push(b"0123456789ab");
        assert_eq!(c.as_bytes(), b"0123456789ab", "head + 2 x tail fits");
        assert_eq!(c.omitted(), 0);
    }

    #[test]
    fn long_output_keeps_head_note_and_tail() {
        let mut c = OutputCapture::with_limits(4, 4);
        c.push(b"0123456789abc");
        let s = String::from_utf8(c.to_vec()).unwrap();
        assert_eq!(s, "0123\n[simpipe: 5 bytes of program output omitted]\n9abc");
        assert_eq!(c.omitted(), 5);
        // Byte by byte: the tail grows to 2 x 4 and is cut back to 4.
        for b in b"defghijk" {
            c.push(&[*b]);
        }
        let s = String::from_utf8(c.to_vec()).unwrap();
        assert_eq!(s, "0123\n[simpipe: 10 bytes of program output omitted]\nefghijk");
        c.push(b"lm");
        let s = String::from_utf8(c.to_vec()).unwrap();
        assert_eq!(s, "0123\n[simpipe: 15 bytes of program output omitted]\njklm");
    }

    /// A reader following the output with `since` gets every kept byte
    /// once, in order, and the sizes of the gaps, while the middle is cut.
    #[test]
    fn readers_follow_the_output_across_cuts() {
        let data: Vec<u8> = (0..5_000u32).map(|i| (i % 251) as u8).collect();
        for (chunk, every) in [(7usize, 1usize), (13, 3), (1, 5), (400, 1)] {
            let mut c = OutputCapture::with_limits(100, 100);
            let (mut pos, mut got, mut gaps) = (0u64, Vec::new(), Vec::new());
            for (k, ch) in data.chunks(chunk).enumerate() {
                c.push(ch);
                assert_eq!(c.written(), (data.len().min((k + 1) * chunk)) as u64);
                if k % every == 0 {
                    loop {
                        let (skip, bytes) = c.since(pos);
                        if skip == 0 && bytes.is_empty() {
                            break;
                        }
                        if skip > 0 {
                            gaps.push((pos, skip));
                        }
                        // Every byte read is the program's byte at its position.
                        let at = (pos + skip) as usize;
                        assert_eq!(bytes, &data[at..at + bytes.len()], "chunk {chunk}");
                        got.extend_from_slice(bytes);
                        pos += skip + bytes.len() as u64;
                    }
                }
            }
            let (skip, bytes) = c.since(pos);
            pos += skip + bytes.len() as u64;
            got.extend_from_slice(bytes);
            assert_eq!(pos, data.len() as u64);
            assert_eq!(&got[..100], &data[..100], "the head");
            assert!(got.ends_with(&data[data.len() - 100..]), "the tail");
            let skipped: u64 = gaps.iter().map(|g| g.1).sum();
            assert_eq!(got.len() as u64 + skipped, data.len() as u64);
        }
        // Past the end: nothing.
        let mut c = OutputCapture::with_limits(4, 4);
        c.push(b"0123456789abc");
        assert_eq!(c.since(99), (0, &b""[..]));
        assert_eq!(c.since(2), (0, &b"23"[..]));
        assert_eq!(c.since(4), (5, &b"9abc"[..]));
    }

    #[test]
    fn memory_stays_bounded_whatever_the_write_sizes() {
        let data: Vec<u8> = (0..100_000u32).map(|i| (i % 251) as u8).collect();
        let mut whole = OutputCapture::with_limits(1000, 1000);
        whole.push(&data);
        let mut pieces = OutputCapture::with_limits(1000, 1000);
        for ch in data.chunks(7) {
            pieces.push(ch);
            assert!(pieces.len() <= 1000 + 2000 + 7 + 64, "{}", pieces.len());
        }
        // The same head; the tails hold at least the last 1000 bytes.
        assert_eq!(whole[..1000], pieces[..1000]);
        assert_eq!(whole[whole.len() - 1000..], data[data.len() - 1000..]);
        assert_eq!(pieces[pieces.len() - 1000..], data[data.len() - 1000..]);
        let kept = |c: &OutputCapture| c.len() as u64 - c.note as u64 + c.omitted();
        assert_eq!(kept(&whole), data.len() as u64);
        assert_eq!(kept(&pieces), data.len() as u64);
    }
}
