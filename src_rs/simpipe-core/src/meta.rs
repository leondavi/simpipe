//! Self-describing results: what produced a set of statistics.
//!
//! Every [`crate::stats::SimStats`] carries a [`RunMeta`] block with the
//! simulator version, the source revision it was built from (when known),
//! the complete configuration and SHA-256 digests of the configuration and
//! the programs, so a result file is enough to reproduce the run. Nothing in
//! it depends on the host (no host names, dates or directories), so results
//! stay bit-for-bit reproducible.

use serde::{Deserialize, Serialize};

use crate::config::SimConfig;

/// Source revision the engine was built from (`git rev-parse --short=12
/// HEAD` at build time), or empty when it was built outside a git checkout.
pub const GIT_HASH: &str = env!("SIMPIPE_GIT_HASH");

/// The version as `simpipe --version` prints it: the package version, plus
/// the short source revision (and `-dirty` for uncommitted changes) when
/// built from a git checkout that is not exactly the release tag, e.g.
/// `0.1.1 (414d517)`. A release build gives just `0.1.1`.
pub const LONG_VERSION: &str = env!("SIMPIPE_LONG_VERSION");

/// A program of a run: its file name (never a directory) and digest.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ProgramMeta {
    /// File name without directories; empty for programs given in memory.
    pub name: String,
    /// What was simulated: `elf`, `riscv-asm`, `x86-code` or `gem5-trace`.
    pub kind: String,
    /// SHA-256 of the program bytes (or of the trace files).
    pub sha256: String,
}

/// Provenance of a result.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct RunMeta {
    pub simpipe_version: String,
    /// See [`GIT_HASH`].
    pub git_hash: String,
    /// The command line that produced the result, when run from the CLI
    /// (`simpipe` followed by its arguments as given).
    #[serde(default)]
    pub command: Vec<String>,
    pub programs: Vec<ProgramMeta>,
    /// SHA-256 of the configuration as compact JSON (`config` below).
    pub config_sha256: String,
    /// The complete configuration, every parameter included.
    pub config: SimConfig,
    /// Problems that make the results misleading although the run
    /// succeeded (for example a warm-up that ran the program to its exit).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

impl RunMeta {
    pub fn new(cfg: &SimConfig, programs: Vec<ProgramMeta>) -> Self {
        RunMeta {
            simpipe_version: crate::VERSION.into(),
            git_hash: GIT_HASH.into(),
            command: Vec::new(),
            programs,
            config_sha256: config_sha256(cfg),
            config: cfg.clone(),
            warnings: Vec::new(),
        }
    }
}

/// SHA-256 of a configuration serialized as compact JSON.
pub fn config_sha256(cfg: &SimConfig) -> String {
    sha256_hex(serde_json::to_string(cfg).unwrap_or_default().as_bytes())
}

/// The file-name part of a path (what a guest program sees as `argv[0]`,
/// so results do not depend on the directory a program is run from).
pub fn file_name(path: &str) -> String {
    std::path::Path::new(path).file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_else(|| path.into())
}

/// SHA-256 digest of `data` as lowercase hex (FIPS 180-4).
pub fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    h.finish_hex()
}

/// SHA-256 digest of the file at `path` as lowercase hex, read in chunks
/// (memory stays small whatever the file's size). `progress` is called
/// after each chunk with the bytes hashed so far; returning `false` stops
/// with an `Interrupted` error.
pub fn sha256_file(path: &std::path::Path, mut progress: impl FnMut(u64) -> bool) -> std::io::Result<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut done = 0u64;
    loop {
        let n = match f.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        h.update(&buf[..n]);
        done += n as u64;
        if !progress(done) {
            return Err(std::io::Error::new(std::io::ErrorKind::Interrupted, "cancelled"));
        }
    }
    Ok(h.finish_hex())
}

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
    0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
    0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
    0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
    0xc67178f2,
];

/// Incremental SHA-256 (FIPS 180-4): feed the message in pieces with
/// [`Sha256::update`], then take the digest.
#[derive(Clone)]
pub struct Sha256 {
    h: [u32; 8],
    block: [u8; 64],
    filled: usize,
    len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Sha256 {
            h: [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19],
            block: [0; 64],
            filled: 0,
            len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.len = self.len.wrapping_add(data.len() as u64);
        if self.filled > 0 {
            let n = (64 - self.filled).min(data.len());
            self.block[self.filled..self.filled + n].copy_from_slice(&data[..n]);
            self.filled += n;
            data = &data[n..];
            if self.filled < 64 {
                return;
            }
            let block = self.block;
            self.compress(&block);
            self.filled = 0;
        }
        let mut chunks = data.chunks_exact(64);
        for block in &mut chunks {
            self.compress(block.try_into().unwrap());
        }
        let rest = chunks.remainder();
        self.block[..rest.len()].copy_from_slice(rest);
        self.filled = rest.len();
    }

    /// The digest as lowercase hex.
    pub fn finish_hex(mut self) -> String {
        let bit_len = self.len.wrapping_mul(8);
        let mut pad = [0u8; 72];
        pad[0] = 0x80;
        let zeros = (119 - self.filled) % 64;
        pad[1 + zeros..9 + zeros].copy_from_slice(&bit_len.to_be_bytes());
        self.update(&pad[..9 + zeros]);
        debug_assert_eq!(self.filled, 0);
        self.h.iter().map(|x| format!("{x:08x}")).collect()
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, word) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, y) in self.h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_the_standard_test_vectors() {
        assert_eq!(sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // Padding that spills into a second block.
        assert_eq!(sha256_hex(&[b'a'; 64]), "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb");
    }

    #[test]
    fn sha256_in_pieces_and_from_a_file_matches_the_whole() {
        let data: Vec<u8> = (0..10_000u32).map(|i| (i * 7 + i / 13) as u8).collect();
        let want = sha256_hex(&data);
        for split in [1, 7, 63, 64, 65, 128, 1000] {
            let mut h = Sha256::new();
            for piece in data.chunks(split) {
                h.update(piece);
            }
            assert_eq!(h.finish_hex(), want, "pieces of {split}");
        }
        // Every padding length, fed byte by byte and at once.
        for n in 0..130 {
            let mut h = Sha256::new();
            data[..n].iter().for_each(|b| h.update(&[*b]));
            assert_eq!(h.finish_hex(), sha256_hex(&data[..n]), "{n} bytes");
        }
        let path = std::env::temp_dir().join(format!("simpipe-sha-{}", std::process::id()));
        std::fs::write(&path, &data).unwrap();
        let mut seen = 0;
        assert_eq!(
            sha256_file(&path, |n| {
                seen = n;
                true
            })
            .unwrap(),
            want
        );
        assert_eq!(seen, data.len() as u64);
        let e = sha256_file(&path, |_| false).unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::Interrupted);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn file_name_strips_directories() {
        assert_eq!(file_name("/home/user/bench/prog.elf"), "prog.elf");
        assert_eq!(file_name("prog"), "prog");
        assert_eq!(file_name("./a/b"), "b");
    }
}
