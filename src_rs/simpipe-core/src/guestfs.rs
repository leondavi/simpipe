//! Deterministic in-memory file system of a guest program ([`GuestFs`]).
//!
//! The files given before the run (`--file`/`--mount`, Python `files=`,
//! [`crate::sim::RunIo::files`]) are its initial contents; the program can
//! then create, write, truncate, rename and delete files and directories.
//! Everything stays in memory: the host is never touched during the run, and
//! the files the program created or changed can be read afterwards
//! ([`GuestFs::written_files`]) or written to a host directory
//! ([`write_tree`], `--out-dir`).
//!
//! Writes are copy-on-write: a changed input file gets its own copy, and the
//! recorded SHA-256 of an input ([`GuestFile::sha256`]) stays that of the
//! data given. Every result is deterministic: timestamps are fixed (zero),
//! directories list in name order, and inode numbers depend on paths and the
//! order of operations only (see [`GuestFs`]).
//!
//! Paths given to this module are absolute and normalized (no `.`, `..` or
//! repeated slashes); [`crate::syscall::LinuxEnv`] resolves them and keeps
//! `/dev` to itself. Errors are negative Linux errno values.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::syscall::sha256;

const ENOENT: i64 = 2;
const EBADF: i64 = 9;
const EACCES: i64 = 13;
const EBUSY: i64 = 16;
const EEXIST: i64 = 17;
const ENOTDIR: i64 = 20;
const EISDIR: i64 = 21;
const EINVAL: i64 = 22;
const EFBIG: i64 = 27;
const ENOSPC: i64 = 28;
const ENOTEMPTY: i64 = 39;

/// `open` flags (the same values on x86-64 and asm-generic targets).
pub const O_ACCMODE: u64 = 3;
pub const O_WRONLY: u64 = 1;
pub const O_RDWR: u64 = 2;
pub const O_CREAT: u64 = 0o100;
pub const O_EXCL: u64 = 0o200;
pub const O_TRUNC: u64 = 0o1000;
pub const O_APPEND: u64 = 0o2000;
pub const O_DIRECTORY: u64 = 0o200000;
/// `O_TMPFILE` includes `O_DIRECTORY`.
pub const O_TMPFILE: u64 = 0o20000000 | O_DIRECTORY;
/// `renameat2` flags.
pub const RENAME_NOREPLACE: u64 = 1;
pub const RENAME_EXCHANGE: u64 = 2;

/// Largest file the guest can make (writing or truncating beyond it fails
/// with `EFBIG`). Files are sparse: only the bytes up to the last one
/// written take host memory, and those count against the byte budget of
/// [`GuestFs::set_limit`] (`ENOSPC` beyond it).
pub const MAX_FILE_SIZE: u64 = 1 << 32;

const S_IFDIR: u32 = 0o040000;
const S_IFREG: u32 = 0o100000;
/// Inode numbers of nodes the program creates: this bit plus a counter,
/// disjoint from the path-derived numbers of [`inode`] (below 2^49).
const CREATED_INO: u64 = 1 << 56;

/// Inode number of an absolute normalized guest path. It depends on the
/// path alone (not on the order files were added, so a `--mount` gives the
/// same numbers on every host) and differs between files and directories:
/// tree walkers such as `nftw` take a repeated inode for a cycle.
pub fn inode(path: &str) -> u64 {
    if path == "/" {
        return 2;
    }
    let h = sha256(path.as_bytes());
    (u64::from_le_bytes(h[..8].try_into().unwrap()) >> 16) | 1 << 48
}

/// Parent directory of an absolute normalized path (`/` for `/`).
pub fn parent(path: &str) -> &str {
    match path.rfind('/') {
        Some(0) | None => "/",
        Some(i) => &path[..i],
    }
}

/// `path` is `dir` or below it.
fn within(path: &str, dir: &str) -> bool {
    dir == "/" || path == dir || path.strip_prefix(dir).is_some_and(|r| r.starts_with('/'))
}

/// An input file: a snapshot of host data taken before the run, with its
/// SHA-256 digest for the record.
#[derive(Clone, Debug)]
pub struct GuestFile {
    pub path: String,
    pub data: Arc<Vec<u8>>,
    pub sha256: [u8; 32],
}

/// A name in the file system.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entry {
    /// A regular file: key of its [`Inode`].
    File(u64),
    /// A directory with its inode number and permission bits.
    Dir { ino: u64, mode: u32 },
}

/// A regular file's contents and metadata. It outlives its last name while
/// a descriptor still refers to it (an unlinked file stays readable and
/// writable through its descriptors, as on Linux).
#[derive(Clone, Debug)]
pub struct Inode {
    /// Contents up to the last byte written, shared with the input it came
    /// from until first written. The bytes from here to `size` are zeros
    /// that take no memory (a file extended by truncation or a seek).
    pub data: Arc<Vec<u8>>,
    /// Length of the file (`st_size`), at least `data.len()`.
    pub size: u64,
    /// `st_ino`.
    pub ino: u64,
    /// Permission bits (`st_mode & 0o7777`).
    pub mode: u32,
    /// Names referring to it (0 once unlinked; there are no hard links).
    pub nlink: u32,
}

/// What an open file description refers to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Target {
    /// A regular file (key of its [`Inode`]).
    File(u64),
    /// A directory, by path (kept up to date by renames).
    Dir(String),
}

/// An open file description: what `open` creates and `dup` shares, so
/// duplicated descriptors share the file offset and flags.
#[derive(Clone, Debug)]
pub struct OpenFile {
    pub target: Target,
    /// File offset (for a directory: the next entry to list).
    pub pos: u64,
    /// Access mode (`O_ACCMODE` bits) and `O_APPEND`.
    pub flags: u64,
    /// Descriptors referring to it.
    pub refs: u32,
}

impl OpenFile {
    fn readable(&self) -> bool {
        matches!(self.flags & O_ACCMODE, 0 | O_RDWR)
    }
    fn writable(&self) -> bool {
        matches!(self.flags & O_ACCMODE, O_WRONLY | O_RDWR)
    }
}

/// File metadata for `fstat`/`newfstatat`/`statx`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatInfo {
    pub mode: u32,
    pub size: u64,
    pub ino: u64,
    pub nlink: u32,
}

/// The guest file system. Its state is exactly these fields (all plain
/// data, so the whole structure can be cloned or serialized):
///
/// - `inputs`: the files given before the run, as given (path, contents,
///   SHA-256), in the order added; the record of the run's inputs.
/// - `tree`: every name, by absolute path: regular files (inode key) and
///   directories (inode number, mode). `/` is always present; `/dev` is
///   not stored here (the environment provides it).
/// - `inodes`: regular files by key: contents, inode number, mode, links.
/// - `open`: open file descriptions by key (target, offset, flags,
///   reference count); descriptors refer to them by key.
/// - `next_key`: next key for `inodes` and `open`.
/// - `created`: nodes the program has created so far; the next one gets
///   inode number `CREATED_INO | created`. Inputs and their directories
///   keep path-derived numbers ([`inode`]).
/// - `umask`: the process file mode creation mask.
#[derive(Clone, Debug)]
pub struct GuestFs {
    pub(crate) inputs: Vec<GuestFile>,
    pub(crate) tree: BTreeMap<String, Entry>,
    pub(crate) inodes: BTreeMap<u64, Inode>,
    pub(crate) open: BTreeMap<u64, OpenFile>,
    pub(crate) next_key: u64,
    pub(crate) created: u64,
    pub(crate) umask: u32,
    /// Bytes of file contents held in memory beyond the inputs as given
    /// (the files the program wrote).
    pub(crate) held: u64,
    /// Most bytes `held` may grow to (see [`GuestFs::set_limit`]).
    pub(crate) limit: u64,
}

impl Default for GuestFs {
    fn default() -> Self {
        Self::new()
    }
}

impl GuestFs {
    /// An empty file system: just `/`.
    pub fn new() -> Self {
        GuestFs {
            inputs: Vec::new(),
            // `/tmp` (world-writable, sticky) is where tmpfile() and mkstemp()
            // create their files.
            tree: BTreeMap::from([
                ("/".to_string(), Entry::Dir { ino: 2, mode: 0o755 }),
                ("/tmp".to_string(), Entry::Dir { ino: inode("/tmp"), mode: 0o1777 }),
            ]),
            inodes: BTreeMap::new(),
            open: BTreeMap::new(),
            next_key: 0,
            created: 0,
            umask: 0o022,
            held: 0,
            limit: u64::MAX,
        }
    }

    /// Bytes of file contents the program's writes hold in memory: the
    /// files it created and the copies of inputs it changed (sparse ranges
    /// take none).
    pub fn held(&self) -> u64 {
        self.held
    }

    /// Let the files hold at most `limit` bytes ([`GuestFs::held`]) from
    /// now on: a write or truncation that would need more fails with
    /// `ENOSPC`. The Linux environment sets it from the guest memory limit,
    /// which files and memory pages share (`sim.max_guest_mem_mb`).
    pub fn set_limit(&mut self, limit: u64) {
        self.limit = limit;
    }

    /// Bytes inode `k` holds in memory beyond the inputs (0 while its
    /// contents are an input's, as given).
    pub(crate) fn held_by(&self, k: u64) -> u64 {
        let d = &self.inodes[&k].data;
        if self.inputs.iter().any(|f| Arc::ptr_eq(&f.data, d)) {
            0
        } else {
            d.len() as u64
        }
    }

    /// Account for a file whose held bytes change from `before` to `after`,
    /// or fail with `ENOSPC` if growing them would pass the limit.
    fn charge(&mut self, before: u64, after: u64) -> Result<(), i64> {
        let held = self.held - before.min(self.held) + after;
        if after > before && held > self.limit {
            return Err(-ENOSPC);
        }
        self.held = held;
        Ok(())
    }

    fn key(&mut self) -> u64 {
        self.next_key += 1;
        self.next_key
    }

    fn new_ino(&mut self) -> u64 {
        self.created += 1;
        CREATED_INO | self.created
    }

    /// Add an input file at the absolute normalized `path` (mode 0644),
    /// creating its directories (mode 0755) and replacing an earlier input
    /// at the same path.
    pub fn add_input(&mut self, path: &str, data: Vec<u8>) -> Result<(), String> {
        if matches!(self.tree.get(path), Some(Entry::Dir { .. }))
            || self.tree.range(format!("{path}/")..).next().is_some_and(|(k, _)| k.starts_with(&format!("{path}/")))
        {
            return Err(format!("guest path {path} conflicts with a directory or file"));
        }
        let mut dir = parent(path);
        let mut dirs = Vec::new();
        while dir != "/" {
            match self.tree.get(dir) {
                Some(Entry::File(_)) => return Err(format!("guest path {path} conflicts with a directory or file")),
                Some(Entry::Dir { .. }) => break,
                None => dirs.push(dir.to_string()),
            }
            dir = parent(dir);
        }
        for d in dirs {
            self.tree.insert(d.clone(), Entry::Dir { ino: inode(&d), mode: 0o755 });
        }
        let file = GuestFile { sha256: sha256(&data), data: Arc::new(data), path: path.to_string() };
        match self.tree.get(path) {
            // Inputs are added before the run, so a file here is an input.
            Some(Entry::File(k)) => {
                let n = self.inodes.get_mut(k).unwrap();
                n.data = file.data.clone();
                n.size = file.data.len() as u64;
                if let Some(f) = self.inputs.iter_mut().find(|f| f.path == file.path) {
                    *f = file;
                }
            }
            _ => {
                let k = self.key();
                let size = file.data.len() as u64;
                self.inodes.insert(k, Inode { data: file.data.clone(), size, ino: inode(path), mode: 0o644, nlink: 1 });
                self.tree.insert(path.to_string(), Entry::File(k));
                self.inputs.push(file);
            }
        }
        Ok(())
    }

    /// The input files, as given.
    pub fn inputs(&self) -> &[GuestFile] {
        &self.inputs
    }

    /// The entry at `path`.
    pub fn entry(&self, path: &str) -> Option<Entry> {
        self.tree.get(path).copied()
    }

    /// The direct children of directory `dir`, in name order: (name, entry).
    pub fn children<'a>(&'a self, dir: &str) -> impl Iterator<Item = (&'a str, Entry)> + 'a {
        let prefix = if dir == "/" { "/".to_string() } else { format!("{dir}/") };
        let skip = prefix.len();
        self.tree.range(prefix.clone()..).take_while(move |(k, _)| k.starts_with(&prefix)).filter_map(move |(k, e)| {
            let name = &k[skip..];
            (!name.is_empty() && !name.contains('/')).then_some((name, *e))
        })
    }

    /// An inode by key.
    pub fn inode(&self, key: u64) -> Option<&Inode> {
        self.inodes.get(&key)
    }

    /// Metadata of the entry at `path`.
    pub fn stat_entry(&self, e: Entry) -> StatInfo {
        match e {
            Entry::Dir { ino, mode } => StatInfo { mode: S_IFDIR | mode, size: 4096, ino, nlink: 1 },
            Entry::File(k) => {
                let n = &self.inodes[&k];
                StatInfo { mode: S_IFREG | n.mode, size: n.size, ino: n.ino, nlink: n.nlink }
            }
        }
    }

    /// The open file description `key`.
    pub fn description(&self, key: u64) -> Option<&OpenFile> {
        self.open.get(&key)
    }

    /// Another descriptor refers to description `key` (`dup`).
    pub fn retain(&mut self, key: u64) {
        if let Some(o) = self.open.get_mut(&key) {
            o.refs += 1;
        }
    }

    /// A descriptor referring to description `key` was closed: the
    /// description goes with its last descriptor, and an unlinked file with
    /// its last description.
    pub fn release(&mut self, key: u64) {
        let Some(o) = self.open.get_mut(&key) else { return };
        o.refs -= 1;
        if o.refs == 0 {
            if let Some(OpenFile { target: Target::File(k), .. }) = self.open.remove(&key) {
                self.collect(k);
            }
        }
    }

    /// Drop inode `k` if nothing refers to it any more.
    fn collect(&mut self, k: u64) {
        let open = self.open.values().any(|o| o.target == Target::File(k));
        if !open && self.inodes.get(&k).is_some_and(|n| n.nlink == 0) {
            let held = self.held_by(k);
            self.held -= held.min(self.held);
            self.inodes.remove(&k);
        }
    }

    fn describe(&mut self, target: Target, flags: u64) -> u64 {
        let k = self.key();
        self.open.insert(k, OpenFile { target, pos: 0, flags: flags & (O_ACCMODE | O_APPEND), refs: 1 });
        k
    }

    /// Open directory `path` for listing without looking it up (for the
    /// environment's own directories).
    pub fn open_dir(&mut self, path: &str) -> u64 {
        self.describe(Target::Dir(path.to_string()), 0)
    }

    /// The directory a parent path names, for creating an entry in it.
    fn check_parent(&self, path: &str) -> Result<(), i64> {
        match self.tree.get(parent(path)) {
            Some(Entry::Dir { .. }) => Ok(()),
            Some(Entry::File(_)) => Err(-ENOTDIR),
            None => Err(-ENOENT),
        }
    }

    /// `open(path, flags, mode)`: returns the new description and whether it
    /// is a directory. `slash`: the path was given with a trailing slash.
    pub fn open(&mut self, path: &str, flags: u64, mode: u32, slash: bool) -> Result<(u64, bool), i64> {
        let acc = flags & O_ACCMODE;
        let write = matches!(acc, O_WRONLY | O_RDWR);
        if flags & O_TMPFILE == O_TMPFILE {
            // An unnamed file in directory `path`.
            match self.tree.get(path) {
                None => return Err(-ENOENT),
                Some(Entry::File(_)) => return Err(-ENOTDIR),
                Some(Entry::Dir { .. }) if !write => return Err(-EINVAL),
                Some(Entry::Dir { .. }) => {}
            }
            let (k, ino) = (self.key(), self.new_ino());
            let mode = mode & 0o7777 & !self.umask;
            self.inodes.insert(k, Inode { data: Arc::default(), size: 0, ino, mode, nlink: 0 });
            return Ok((self.describe(Target::File(k), flags), false));
        }
        if flags & O_CREAT != 0 && flags & O_DIRECTORY != 0 {
            return Err(-EINVAL);
        }
        let k = match self.tree.get(path).copied() {
            None if flags & O_CREAT == 0 => return Err(-ENOENT),
            None if slash => return Err(-EISDIR),
            None => {
                self.check_parent(path)?;
                let (k, ino) = (self.key(), self.new_ino());
                let mode = mode & 0o7777 & !self.umask;
                self.inodes.insert(k, Inode { data: Arc::default(), size: 0, ino, mode, nlink: 1 });
                self.tree.insert(path.to_string(), Entry::File(k));
                // The creator may write even if the new mode forbids it.
                return Ok((self.describe(Target::File(k), flags), false));
            }
            Some(_) if flags & (O_CREAT | O_EXCL) == O_CREAT | O_EXCL => return Err(-EEXIST),
            Some(Entry::Dir { .. }) if write || flags & (O_CREAT | O_TRUNC) != 0 => return Err(-EISDIR),
            Some(Entry::Dir { .. }) => return Ok((self.describe(Target::Dir(path.to_string()), 0), true)),
            Some(Entry::File(_)) if flags & O_DIRECTORY != 0 => return Err(-ENOTDIR),
            Some(Entry::File(k)) => k,
        };
        let n = self.inodes.get_mut(&k).unwrap();
        let need_r = matches!(acc, 0 | O_RDWR);
        let need_w = write || flags & O_TRUNC != 0;
        if (need_r && n.mode & 0o400 == 0) || (need_w && n.mode & 0o200 == 0) {
            return Err(-EACCES);
        }
        if flags & O_TRUNC != 0 && n.size != 0 {
            let held = self.held_by(k);
            self.held -= held.min(self.held);
            let n = self.inodes.get_mut(&k).unwrap();
            n.data = Arc::default();
            n.size = 0;
        }
        Ok((self.describe(Target::File(k), flags), false))
    }

    /// The regular file a description refers to (`None` for a directory).
    fn file_of(&self, key: u64) -> Option<u64> {
        match self.open.get(&key)?.target {
            Target::File(k) => Some(k),
            Target::Dir(_) => None,
        }
    }

    /// Size of the regular file of description `key`.
    pub fn size(&self, key: u64) -> Option<u64> {
        self.file_of(key).map(|k| self.inodes[&k].size)
    }

    /// Set the offset of description `key`.
    pub fn set_pos(&mut self, key: u64, pos: u64) {
        if let Some(o) = self.open.get_mut(&key) {
            o.pos = pos;
        }
    }

    /// Set or clear `O_APPEND` on description `key` (`F_SETFL`).
    pub fn set_append(&mut self, key: u64, on: bool) {
        if let Some(o) = self.open.get_mut(&key) {
            o.flags = (o.flags & !O_APPEND) | if on { O_APPEND } else { 0 };
        }
    }

    /// Read up to `len` bytes at `at` (or at and advancing the offset).
    pub fn read(&mut self, key: u64, at: Option<u64>, len: usize) -> Result<Vec<u8>, i64> {
        let o = self.open.get(&key).ok_or(-EBADF)?;
        let Target::File(k) = o.target else { return Err(-EISDIR) };
        if !o.readable() {
            return Err(-EBADF);
        }
        let Inode { data, size, .. } = &self.inodes[&k];
        let start = at.unwrap_or(o.pos);
        let off = start.min(*size);
        let n = (len as u64).min(size - off) as usize;
        // Past `data` the file reads as zeros.
        let mut out = vec![0u8; n];
        if let Some(have) = data.get(off as usize..) {
            let m = have.len().min(n);
            out[..m].copy_from_slice(&have[..m]);
        }
        if at.is_none() {
            // Past the end nothing is read and the offset stays.
            self.open.get_mut(&key).unwrap().pos = start + n as u64;
        }
        Ok(out)
    }

    /// Write `buf` at `at` (or at and advancing the offset; with `O_APPEND`
    /// always at the end, as Linux does even for `pwrite`). Writing past
    /// the end fills the gap with zeros. Returns the bytes written, or
    /// `EFBIG` past [`MAX_FILE_SIZE`] and `ENOSPC` past the byte budget.
    pub fn write(&mut self, key: u64, at: Option<u64>, buf: &[u8]) -> Result<usize, i64> {
        let o = self.open.get(&key).ok_or(-EBADF)?;
        let Target::File(k) = o.target else { return Err(-EBADF) };
        if !o.writable() {
            return Err(-EBADF);
        }
        if buf.is_empty() {
            return Ok(0);
        }
        let (pos, append) = (o.pos, o.flags & O_APPEND != 0);
        let n = &self.inodes[&k];
        let off = if append { n.size } else { at.unwrap_or(pos) };
        if off >= MAX_FILE_SIZE {
            return Err(-EFBIG);
        }
        let len = (buf.len() as u64).min(MAX_FILE_SIZE - off) as usize;
        let (off, end) = (off as usize, off as usize + len);
        // The written copy holds everything up to the end of the write.
        let after = n.data.len().max(end) as u64;
        self.charge(self.held_by(k), after)?;
        let n = self.inodes.get_mut(&k).unwrap();
        let d = Arc::make_mut(&mut n.data);
        if d.len() < end {
            d.resize(end, 0);
        }
        d[off..end].copy_from_slice(&buf[..len]);
        n.size = n.size.max(end as u64);
        if at.is_none() {
            self.open.get_mut(&key).unwrap().pos = end as u64;
        }
        Ok(len)
    }

    /// Set the length of inode `k`. Growing takes no memory (the new bytes
    /// are sparse zeros); shrinking drops the bytes past `len`.
    fn resize(&mut self, k: u64, len: u64) -> Result<(), i64> {
        if len > MAX_FILE_SIZE {
            return Err(-EFBIG);
        }
        if (len as usize) < self.inodes[&k].data.len() {
            self.charge(self.held_by(k), len)?;
            let n = self.inodes.get_mut(&k).unwrap();
            match Arc::get_mut(&mut n.data) {
                Some(d) => {
                    d.truncate(len as usize);
                    d.shrink_to_fit();
                }
                // Shared with an input: copy just the part that stays.
                None => n.data = Arc::new(n.data[..len as usize].to_vec()),
            }
        }
        self.inodes.get_mut(&k).unwrap().size = len;
        Ok(())
    }

    /// `ftruncate`: the description must be open for writing.
    pub fn truncate_open(&mut self, key: u64, len: u64) -> Result<(), i64> {
        let o = self.open.get(&key).ok_or(-EBADF)?;
        match o.target {
            Target::File(k) if o.writable() => self.resize(k, len),
            _ => Err(-EINVAL),
        }
    }

    /// `truncate`: the file's mode must allow writing.
    pub fn truncate_path(&mut self, path: &str, len: u64) -> Result<(), i64> {
        match self.tree.get(path).copied() {
            None => Err(-ENOENT),
            Some(Entry::Dir { .. }) => Err(-EISDIR),
            Some(Entry::File(k)) if self.inodes[&k].mode & 0o200 == 0 => Err(-EACCES),
            Some(Entry::File(k)) => self.resize(k, len),
        }
    }

    /// Contents of the file of description `key` for a private mapping
    /// (`EACCES` unless open for reading), up to its last byte written: the
    /// rest of the file is zeros.
    pub fn map_data(&self, key: u64) -> Result<&[u8], i64> {
        let o = self.open.get(&key).ok_or(-EBADF)?;
        match o.target {
            Target::File(k) if o.readable() => Ok(&self.inodes[&k].data),
            _ => Err(-EACCES),
        }
    }

    /// Remove the name of a file (`unlink`).
    pub fn unlink(&mut self, path: &str) -> Result<(), i64> {
        match self.tree.get(path).copied() {
            None => Err(-ENOENT),
            Some(Entry::Dir { .. }) => Err(-EISDIR),
            Some(Entry::File(k)) => {
                self.tree.remove(path);
                self.inodes.get_mut(&k).unwrap().nlink -= 1;
                self.collect(k);
                Ok(())
            }
        }
    }

    /// Remove an empty directory (`rmdir`).
    pub fn rmdir(&mut self, path: &str) -> Result<(), i64> {
        match self.tree.get(path) {
            None => Err(-ENOENT),
            Some(Entry::File(_)) => Err(-ENOTDIR),
            Some(Entry::Dir { .. }) if path == "/" => Err(-EBUSY),
            Some(Entry::Dir { .. }) if self.children(path).next().is_some() => Err(-ENOTEMPTY),
            Some(Entry::Dir { .. }) => {
                self.tree.remove(path);
                Ok(())
            }
        }
    }

    /// Create a directory (`mkdir`).
    pub fn mkdir(&mut self, path: &str, mode: u32) -> Result<(), i64> {
        if self.tree.contains_key(path) {
            return Err(-EEXIST);
        }
        self.check_parent(path)?;
        let ino = self.new_ino();
        self.tree.insert(path.to_string(), Entry::Dir { ino, mode: mode & 0o7777 & !self.umask });
        Ok(())
    }

    /// Change the permission bits of the entry at `path` (`chmod`).
    pub fn chmod_path(&mut self, path: &str, mode: u32) -> Result<(), i64> {
        match self.tree.get_mut(path) {
            None => Err(-ENOENT),
            Some(Entry::Dir { mode: m, .. }) => {
                *m = mode & 0o7777;
                Ok(())
            }
            Some(&mut Entry::File(k)) => {
                self.inodes.get_mut(&k).unwrap().mode = mode & 0o7777;
                Ok(())
            }
        }
    }

    /// Change the permission bits of the file of description `key` (`fchmod`).
    pub fn chmod_open(&mut self, key: u64, mode: u32) -> Result<(), i64> {
        match self.open.get(&key).ok_or(-EBADF)?.target.clone() {
            Target::File(k) => {
                self.inodes.get_mut(&k).unwrap().mode = mode & 0o7777;
                Ok(())
            }
            Target::Dir(p) => self.chmod_path(&p, mode).or(Ok(())),
        }
    }

    /// The process file mode creation mask; returns the previous one.
    pub fn set_umask(&mut self, mask: u32) -> u32 {
        std::mem::replace(&mut self.umask, mask & 0o777)
    }

    /// Remove `path` and everything below it, returning the entries with
    /// their paths relative to `path` ("" for `path` itself).
    fn take_subtree(&mut self, path: &str) -> Vec<(String, Entry)> {
        let keys: Vec<String> = std::iter::once(path.to_string())
            .chain(
                self.tree
                    .range(format!("{path}/")..)
                    .take_while(|(k, _)| k.starts_with(&format!("{path}/")))
                    .map(|(k, _)| k.clone()),
            )
            .collect();
        keys.into_iter().filter_map(|k| self.tree.remove(&k).map(|e| (k[path.len()..].to_string(), e))).collect()
    }

    /// Directory descriptions under `from` now refer to the same place under `to`.
    fn move_open_dirs(&mut self, from: &str, to: &str, skip: &[u64]) -> Vec<u64> {
        let mut moved = Vec::new();
        for (k, o) in self.open.iter_mut() {
            if let Target::Dir(p) = &mut o.target {
                if !skip.contains(k) && within(p, from) && from != "/" {
                    *p = format!("{to}{}", &p[from.len()..]);
                    moved.push(*k);
                }
            }
        }
        moved
    }

    /// `renameat2(old, new, flags)` with `RENAME_NOREPLACE` and
    /// `RENAME_EXCHANGE`. `new_slash`: `new` was given with a trailing slash.
    pub fn rename(&mut self, old: &str, new: &str, flags: u64, new_slash: bool) -> Result<(), i64> {
        let exchange = flags & RENAME_EXCHANGE != 0;
        if flags & !(RENAME_NOREPLACE | RENAME_EXCHANGE) != 0 || flags == RENAME_NOREPLACE | RENAME_EXCHANGE {
            return Err(-EINVAL);
        }
        let src = self.tree.get(old).copied().ok_or(-ENOENT)?;
        self.check_parent(new)?;
        let dst = self.tree.get(new).copied();
        if flags & RENAME_NOREPLACE != 0 && dst.is_some() {
            return Err(-EEXIST);
        }
        if exchange && dst.is_none() {
            return Err(-ENOENT);
        }
        let src_dir = matches!(src, Entry::Dir { .. });
        let dst_dir = matches!(dst, Some(Entry::Dir { .. }));
        if exchange && new_slash && !dst_dir {
            return Err(-ENOTDIR);
        }
        if !src_dir && !exchange && new_slash {
            return Err(-ENOTDIR);
        }
        if old == "/" || new == "/" {
            return Err(-EBUSY);
        }
        if within(new, old) && new != old {
            return Err(-EINVAL); // into its own subtree
        }
        if within(old, new) && new != old {
            return Err(if exchange { -EINVAL } else { -ENOTEMPTY });
        }
        if old == new {
            return Ok(());
        }
        if exchange {
            let a = self.take_subtree(old);
            let b = self.take_subtree(new);
            for (rel, e) in a {
                self.tree.insert(format!("{new}{rel}"), e);
            }
            for (rel, e) in b {
                self.tree.insert(format!("{old}{rel}"), e);
            }
            let moved = self.move_open_dirs(old, new, &[]);
            self.move_open_dirs(new, old, &moved);
            return Ok(());
        }
        match dst {
            Some(Entry::Dir { .. }) if !src_dir => return Err(-EISDIR),
            Some(Entry::File(_)) if src_dir => return Err(-ENOTDIR),
            Some(Entry::Dir { .. }) if self.children(new).next().is_some() => return Err(-ENOTEMPTY),
            Some(Entry::Dir { .. }) => {
                self.tree.remove(new);
            }
            Some(Entry::File(_)) => self.unlink(new)?,
            None => {}
        }
        for (rel, e) in self.take_subtree(old) {
            self.tree.insert(format!("{new}{rel}"), e);
        }
        self.move_open_dirs(old, new, &[]);
        Ok(())
    }

    /// Regular files the program created or changed, by path: every file
    /// whose contents differ from the input at the same path (or that has no
    /// input there), in path order. Deleted files are not included.
    pub fn written_files(&self) -> Vec<(String, Vec<u8>)> {
        let inputs: BTreeMap<&str, &Arc<Vec<u8>>> = self.inputs.iter().map(|f| (f.path.as_str(), &f.data)).collect();
        let mut out = Vec::new();
        for (path, e) in &self.tree {
            if let Entry::File(k) = e {
                let Inode { data, size, .. } = &self.inodes[k];
                let (have, size) = (data.len(), *size as usize);
                let same = inputs.get(path.as_str()).is_some_and(|d| {
                    d.len() == size
                        && (Arc::ptr_eq(d, data) || (d[..have] == data[..] && d[have..].iter().all(|&b| b == 0)))
                });
                if !same {
                    let mut v = data.to_vec();
                    v.resize(size, 0);
                    out.push((path.clone(), v));
                }
            }
        }
        out
    }
}

/// Write `files` (guest path, contents; see [`GuestFs::written_files`])
/// under the host directory `dir`, each at its guest path relative to `dir`
/// (`/out/r.txt` -> `DIR/out/r.txt`), creating directories as needed.
/// Refuses paths that would leave `dir` (`..` components, or a symbolic
/// link on the way). Returns the number of files written; see
/// [`write_tree_report`] for the files written under another name.
pub fn write_tree(dir: &std::path::Path, files: &[(String, Vec<u8>)]) -> crate::SimResult<usize> {
    write_tree_report(dir, files).map(|w| w.count)
}

/// What [`write_tree_report`] wrote.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WrittenTree {
    /// Files written.
    pub count: usize,
    /// The guest files written under another name than their guest path,
    /// with the host file used, in the order written: names the host does
    /// not allow (on Windows `CON`, `a:b` or `x.`; see
    /// [`crate::hostpath::windows_file_name_for`]) and names that would
    /// overwrite a file written just before, such as `A.txt` after `a.txt`
    /// on a file system that ignores case (written as `A~2.txt`).
    pub renamed: Vec<(String, std::path::PathBuf)>,
}

/// [`write_tree`], reporting the files it had to rename so that none
/// overwrites another on this host.
pub fn write_tree_report(dir: &std::path::Path, files: &[(String, Vec<u8>)]) -> crate::SimResult<WrittenTree> {
    write_tree_as(dir, files, cfg!(windows))
}

/// [`write_tree_report`] with the file name rules of Windows (`windows`) or
/// of the other systems, so both are tested on any host.
fn write_tree_as(dir: &std::path::Path, files: &[(String, Vec<u8>)], windows: bool) -> crate::SimResult<WrittenTree> {
    use crate::SimError;
    use std::collections::{HashMap, HashSet};
    use std::path::PathBuf;
    let io = |p: &std::path::Path, e: std::io::Error| SimError::Other(format!("{}: {e}", p.display()));
    std::fs::create_dir_all(dir).map_err(|e| io(dir, e))?;
    let mut out = WrittenTree::default();
    // The host paths written so far (relative, `/`-separated), exactly and
    // in lower case.
    let mut exact: HashSet<String> = HashSet::new();
    let mut folded: HashMap<String, PathBuf> = HashMap::new();
    for (guest, data) in files {
        let parts: Vec<&str> = guest.split('/').filter(|c| !c.is_empty()).collect();
        let bad = |c: &&str| matches!(*c, "." | "..") || c.contains('\0');
        if parts.is_empty() || parts.iter().any(bad) {
            return Err(SimError::Other(format!("guest path {guest} cannot be written under {}", dir.display())));
        }
        let mut names: Vec<String> = parts
            .iter()
            .map(|c| if windows { crate::hostpath::windows_file_name_for(c).into_owned() } else { c.to_string() })
            .collect();
        let mut path = PathBuf::from(dir);
        for (i, c) in names[..names.len() - 1].iter().enumerate() {
            path.push(c);
            match std::fs::symlink_metadata(&path) {
                Ok(m) if m.file_type().is_symlink() => {
                    return Err(SimError::Other(format!(
                        "{}: a symbolic link; refusing to write guest file {guest} through it",
                        path.display()
                    )))
                }
                Ok(m) if !m.is_dir() => {
                    return Err(SimError::Other(format!(
                        "{}: not a directory (writing guest file {guest}, component {})",
                        path.display(),
                        i + 1
                    )))
                }
                Ok(_) => {}
                Err(_) => std::fs::create_dir(&path).map_err(|e| io(&path, e))?,
            }
        }
        // A file written earlier in this call would be overwritten: the same
        // host name (two guest names mapped onto one), or a name that differs
        // only in case where the file system ignores case (the earlier file
        // answers to the new name). Pick `name~2`, `name~3`, ... instead.
        let leaf = names.len() - 1;
        let collides = |names: &[String], path: &std::path::Path| {
            let rel = names.join("/");
            exact.contains(&rel) || folded.get(&rel.to_lowercase()).is_some_and(|earlier| same_file(earlier, path))
        };
        let original = names[leaf].clone();
        let mut n = 2;
        while collides(&names, &path.join(&names[leaf])) {
            let (stem, ext) = match original.rfind('.') {
                Some(i) if i > 0 => original.split_at(i),
                _ => (original.as_str(), ""),
            };
            names[leaf] = format!("{stem}~{n}{ext}");
            n += 1;
            let rel = names.join("/");
            if !exact.contains(&rel) && !folded.contains_key(&rel.to_lowercase()) {
                break;
            }
        }
        path.push(&names[leaf]);
        match std::fs::symlink_metadata(&path) {
            Ok(m) if m.file_type().is_symlink() => {
                return Err(SimError::Other(format!(
                    "{}: a symbolic link; refusing to write guest file {guest} through it",
                    path.display()
                )))
            }
            _ => {}
        }
        std::fs::write(&path, data).map_err(|e| io(&path, e))?;
        let rel = names.join("/");
        if names.iter().map(String::as_str).ne(parts.iter().copied()) {
            out.renamed.push((guest.clone(), path.clone()));
        }
        folded.insert(rel.to_lowercase(), path.clone());
        exact.insert(rel);
        out.count += 1;
    }
    Ok(out)
}

/// Whether `b` names the file `a` (which exists), as two names that differ
/// only in case do on a file system that ignores case.
fn same_file(a: &std::path::Path, b: &std::path::Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        match (std::fs::metadata(a), std::fs::metadata(b)) {
            (Ok(x), Ok(y)) => x.dev() == y.dev() && x.ino() == y.ino(),
            _ => false,
        }
    }
    // Windows file systems ignore case (the rare folders set to respect it
    // aside), so a name that differs only in case is the same file.
    #[cfg(not(unix))]
    {
        let _ = a;
        b.exists()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fs_with(files: &[(&str, &[u8])]) -> GuestFs {
        let mut fs = GuestFs::new();
        for (p, d) in files {
            fs.add_input(p, d.to_vec()).unwrap();
        }
        fs
    }

    fn names(fs: &GuestFs, dir: &str) -> Vec<String> {
        fs.children(dir).map(|(n, _)| n.to_string()).collect()
    }

    #[test]
    fn tmp_exists_and_is_world_writable() {
        let mut fs = GuestFs::new();
        assert_eq!(fs.entry("/tmp"), Some(Entry::Dir { ino: inode("/tmp"), mode: 0o1777 }));
        assert_eq!(fs.mkdir("/tmp", 0o777), Err(-EEXIST));
        let (o, _) = fs.open("/tmp/x", O_RDWR | O_CREAT, 0o600, false).unwrap();
        assert_eq!(fs.write(o, None, b"hi"), Ok(2));
        assert_eq!(names(&fs, "/tmp"), ["x"]);
    }

    #[test]
    fn inputs_make_directories_and_keep_their_digest() {
        let mut fs = fs_with(&[("/a/b/c.txt", b"abc"), ("/a/d", b"d")]);
        assert_eq!(names(&fs, "/"), ["a", "tmp"]);
        assert_eq!(names(&fs, "/a"), ["b", "d"]);
        assert_eq!(fs.entry("/a/b"), Some(Entry::Dir { ino: inode("/a/b"), mode: 0o755 }));
        assert!(fs.add_input("/a/b", vec![]).is_err(), "a directory");
        assert!(fs.add_input("/a/d/x", vec![]).is_err(), "below a file");
        fs.add_input("/a/d", b"new".to_vec()).unwrap();
        assert_eq!(fs.inputs().len(), 2);
        assert_eq!(fs.inputs()[1].sha256, sha256(b"new"));
        assert!(fs.written_files().is_empty(), "inputs are not output");
        // Changing an input copies it; the record keeps the input.
        let (o, _) = fs.open("/a/d", O_RDWR, 0, false).unwrap();
        assert_eq!(fs.write(o, None, b"N").unwrap(), 1);
        assert_eq!(&fs.inputs()[1].data[..], b"new");
        assert_eq!(fs.written_files(), [("/a/d".to_string(), b"New".to_vec())]);
        // Writing the input's bytes back makes it unchanged again.
        fs.write(o, Some(0), b"n").unwrap();
        assert!(fs.written_files().is_empty());
    }

    #[test]
    fn create_write_read_append_truncate() {
        let mut fs = GuestFs::new();
        assert_eq!(fs.open("/f", O_WRONLY, 0, false), Err(-ENOENT));
        let (w, dir) = fs.open("/f", O_WRONLY | O_CREAT | O_TRUNC, 0o666, false).unwrap();
        assert!(!dir);
        assert_eq!(fs.stat_entry(fs.entry("/f").unwrap()).mode, S_IFREG | 0o644, "umask 022");
        assert_eq!(fs.write(w, None, b"hello").unwrap(), 5);
        assert_eq!(fs.read(w, None, 5), Err(-EBADF), "write-only");
        let (r, _) = fs.open("/f", 0, 0, false).unwrap();
        assert_eq!(fs.read(r, None, 100).unwrap(), b"hello");
        assert_eq!(fs.write(r, None, b"x"), Err(-EBADF), "read-only");
        fs.set_pos(r, 20);
        assert_eq!(fs.read(r, None, 5).unwrap(), b"");
        assert_eq!(fs.description(r).unwrap().pos, 20, "reading past the end keeps the offset");
        // A write past the end leaves a zero-filled hole.
        fs.set_pos(w, 8);
        fs.write(w, None, b"!").unwrap();
        assert_eq!(fs.read(r, Some(0), 100).unwrap(), b"hello\0\0\0!");
        // O_APPEND writes at the end, even with an offset (pwrite).
        let (a, _) = fs.open("/f", O_WRONLY | O_APPEND, 0, false).unwrap();
        fs.write(a, Some(0), b"A").unwrap();
        fs.write(a, None, b"B").unwrap();
        assert_eq!(fs.read(r, Some(0), 100).unwrap(), b"hello\0\0\0!AB");
        assert_eq!(fs.description(a).unwrap().pos, 11);
        // O_EXCL, O_TRUNC, ftruncate both ways.
        assert_eq!(fs.open("/f", O_CREAT | O_EXCL | O_WRONLY, 0o644, false), Err(-EEXIST));
        fs.truncate_open(w, 3).unwrap();
        assert_eq!(fs.size(r), Some(3));
        fs.truncate_open(w, 6).unwrap();
        assert_eq!(fs.read(r, Some(0), 100).unwrap(), b"hel\0\0\0");
        assert_eq!(fs.truncate_open(r, 0), Err(-EINVAL), "not open for writing");
        assert_eq!(fs.truncate_open(w, MAX_FILE_SIZE + 1), Err(-EFBIG));
        fs.open("/f", O_RDWR | O_TRUNC, 0, false).unwrap();
        assert_eq!(fs.size(r), Some(0));
        fs.set_pos(w, MAX_FILE_SIZE);
        assert_eq!(fs.write(w, None, b"x"), Err(-EFBIG));
        assert_eq!(fs.write(w, None, b""), Ok(0), "an empty write does nothing");
        assert_eq!(fs.size(r), Some(0));
    }

    #[test]
    fn files_are_sparse_and_held_bytes_are_counted() {
        let mut fs = fs_with(&[("/in", b"input")]);
        let (w, _) = fs.open("/f", O_RDWR | O_CREAT, 0o644, false).unwrap();
        // Growing by truncation takes no memory.
        fs.truncate_open(w, 1 << 20).unwrap();
        assert_eq!((fs.size(w), fs.held()), (Some(1 << 20), 0));
        assert_eq!(fs.stat_entry(fs.entry("/f").unwrap()).size, 1 << 20);
        assert_eq!(fs.read(w, Some((1 << 20) - 2), 10).unwrap(), [0, 0], "the sparse tail reads as zeros");
        // A write holds the file up to its end, zeros before it included.
        fs.write(w, Some(10), b"abc").unwrap();
        assert_eq!(fs.held(), 13);
        assert_eq!(fs.read(w, Some(8), 7).unwrap(), b"\0\0abc\0\0");
        assert_eq!(fs.size(w), Some(1 << 20), "a write inside the file keeps its size");
        // Unchanged inputs hold nothing; a changed one holds its copy.
        let (i, _) = fs.open("/in", O_RDWR, 0, false).unwrap();
        assert_eq!(fs.held(), 13);
        fs.truncate_open(i, 1 << 16).unwrap();
        assert_eq!(fs.held(), 13, "extending an input shares its data");
        fs.truncate_open(i, 2).unwrap();
        assert_eq!(fs.held(), 15, "shrinking copies the part that stays");
        let files = fs.written_files();
        assert_eq!(files.iter().map(|f| (f.0.as_str(), f.1.len())).collect::<Vec<_>>(), [("/f", 1 << 20), ("/in", 2)]);
        assert_eq!(&files[0].1[8..15], b"\0\0abc\0\0");
        // Shrinking, truncating on open and deleting give the bytes back.
        fs.truncate_open(w, 11).unwrap();
        assert_eq!(fs.held(), 13);
        fs.open("/in", O_WRONLY | O_TRUNC, 0, false).unwrap();
        assert_eq!(fs.held(), 11);
        fs.unlink("/f").unwrap();
        assert_eq!(fs.held(), 11, "an unlinked file lives while open");
        fs.release(w);
        assert_eq!(fs.held(), 0);
    }

    #[test]
    fn writes_past_the_byte_budget_fail_with_enospc() {
        let mut fs = GuestFs::new();
        fs.set_limit(100);
        let (w, _) = fs.open("/f", O_RDWR | O_CREAT, 0o644, false).unwrap();
        assert_eq!(fs.write(w, None, &[7; 60]), Ok(60));
        assert_eq!(fs.write(w, None, &[7; 41]), Err(-ENOSPC));
        assert_eq!((fs.size(w), fs.held()), (Some(60), 60), "a refused write changes nothing");
        assert_eq!(fs.write(w, Some(200), b"x"), Err(-ENOSPC), "the gap before a write counts");
        // Any number of files share the one budget, sparse sizes are free.
        let (v, _) = fs.open("/g", O_RDWR | O_CREAT, 0o644, false).unwrap();
        fs.truncate_open(v, MAX_FILE_SIZE).unwrap();
        assert_eq!(fs.write(v, Some(0), &[1; 40]), Ok(40));
        assert_eq!(fs.write(v, Some(40), b"x"), Err(-ENOSPC));
        assert_eq!(fs.truncate_open(v, MAX_FILE_SIZE + 1), Err(-EFBIG));
        // Freeing makes room again.
        fs.truncate_open(w, 0).unwrap();
        assert_eq!(fs.write(v, Some(40), &[1; 60]), Ok(60));
        assert_eq!(fs.held(), 100);
    }

    #[test]
    fn permissions_follow_the_mode() {
        let mut fs = GuestFs::new();
        let (w, _) = fs.open("/ro", O_WRONLY | O_CREAT, 0o444, false).unwrap();
        assert_eq!(fs.write(w, None, b"ok").unwrap(), 2, "the creator may write");
        assert_eq!(fs.open("/ro", O_WRONLY, 0, false), Err(-EACCES));
        assert_eq!(fs.open("/ro", O_TRUNC, 0, false), Err(-EACCES));
        assert_eq!(fs.truncate_path("/ro", 0), Err(-EACCES));
        fs.chmod_path("/ro", 0o600).unwrap();
        assert!(fs.open("/ro", O_RDWR, 0, false).is_ok());
        assert_eq!(fs.set_umask(0o077), 0o022);
        fs.mkdir("/d", 0o777).unwrap();
        assert_eq!(fs.entry("/d"), Some(Entry::Dir { ino: CREATED_INO | 2, mode: 0o700 }));
    }

    #[test]
    fn unlinked_files_live_while_open() {
        let mut fs = GuestFs::new();
        let (o, _) = fs.open("/t", O_RDWR | O_CREAT, 0o600, false).unwrap();
        fs.write(o, None, b"data").unwrap();
        fs.retain(o); // dup
        fs.unlink("/t").unwrap();
        assert_eq!(fs.entry("/t"), None);
        assert_eq!(fs.unlink("/t"), Err(-ENOENT));
        assert_eq!(fs.read(o, Some(0), 10).unwrap(), b"data");
        fs.write(o, None, b"more").unwrap();
        let k = fs.file_of(o).unwrap();
        assert_eq!(fs.inode(k).unwrap().nlink, 0);
        assert!(fs.written_files().is_empty(), "deleted files are not output");
        fs.release(o);
        assert!(fs.inode(k).is_some(), "still open through the duplicate");
        fs.release(o);
        assert!(fs.inode(k).is_none() && fs.open.is_empty());
        // O_TMPFILE: an unnamed file.
        assert_eq!(fs.open("/", O_TMPFILE, 0o600, false).map(|_| ()), Err(-EINVAL), "needs write access");
        let (t, _) = fs.open("/", O_TMPFILE | O_RDWR, 0o600, false).unwrap();
        fs.write(t, None, b"tmp").unwrap();
        assert_eq!(names(&fs, "/"), ["tmp"]);
        fs.release(t);
        assert!(fs.inodes.is_empty());
    }

    #[test]
    fn directories_mkdir_rmdir_and_errors() {
        let mut fs = fs_with(&[("/d/f", b"f")]);
        assert_eq!(fs.mkdir("/d", 0o755), Err(-EEXIST));
        assert_eq!(fs.mkdir("/x/y", 0o755), Err(-ENOENT));
        assert_eq!(fs.mkdir("/d/f/y", 0o755), Err(-ENOTDIR));
        fs.mkdir("/d/sub", 0o755).unwrap();
        assert_eq!(names(&fs, "/d"), ["f", "sub"]);
        assert_eq!(fs.rmdir("/d"), Err(-ENOTEMPTY));
        assert_eq!(fs.rmdir("/d/f"), Err(-ENOTDIR));
        assert_eq!(fs.rmdir("/"), Err(-EBUSY));
        assert_eq!(fs.unlink("/d"), Err(-EISDIR));
        assert_eq!(fs.open("/d", O_WRONLY, 0, false), Err(-EISDIR));
        assert_eq!(fs.open("/d", O_CREAT, 0o644, false), Err(-EISDIR));
        assert_eq!(fs.open("/d/f", O_DIRECTORY, 0, false), Err(-ENOTDIR));
        assert_eq!(fs.open("/d/n", O_CREAT | O_DIRECTORY, 0, false), Err(-EINVAL));
        assert_eq!(fs.open("/d/n", O_CREAT | O_WRONLY, 0o644, true), Err(-EISDIR), "trailing slash");
        assert_eq!(fs.open("/nodir/n", O_CREAT | O_WRONLY, 0o644, false), Err(-ENOENT));
        assert_eq!(fs.open("/d", 0, 0, false).map(|r| r.1), Ok(true));
        fs.rmdir("/d/sub").unwrap();
        fs.unlink("/d/f").unwrap();
        fs.rmdir("/d").unwrap();
        assert_eq!(names(&fs, "/"), ["tmp"]);
        // Names that share a prefix are not children.
        let fs = fs_with(&[("/a/b", b""), ("/a-b", b""), ("/a/b2/c", b"")]);
        assert_eq!(names(&fs, "/a"), ["b", "b2"]);
        assert_eq!(names(&fs, "/"), ["a", "a-b", "tmp"]);
    }

    #[test]
    fn rename_follows_linux() {
        let mut fs = fs_with(&[("/a", b"A"), ("/b", b"B"), ("/d/x", b"X"), ("/e/y", b"Y")]);
        let a_ino = fs.stat_entry(fs.entry("/a").unwrap()).ino;
        // Replace a file; its inode moves with it.
        fs.rename("/a", "/b", 0, false).unwrap();
        assert_eq!(fs.entry("/a"), None);
        assert_eq!(fs.stat_entry(fs.entry("/b").unwrap()).ino, a_ino);
        assert_eq!(fs.written_files(), [("/b".to_string(), b"A".to_vec())]);
        assert_eq!(fs.rename("/a", "/c", 0, false), Err(-ENOENT));
        assert_eq!(fs.rename("/b", "/d/x", RENAME_NOREPLACE, false), Err(-EEXIST));
        assert_eq!(fs.rename("/b", "/b", RENAME_NOREPLACE, false), Err(-EEXIST));
        assert_eq!(fs.rename("/b", "/b", 0, false), Ok(()));
        assert_eq!(fs.rename("/b", "/d", 0, false), Err(-EISDIR));
        assert_eq!(fs.rename("/d", "/b", 0, false), Err(-ENOTDIR));
        assert_eq!(fs.rename("/d", "/e", 0, false), Err(-ENOTEMPTY));
        assert_eq!(fs.rename("/d", "/d/x/z", 0, false), Err(-ENOTDIR));
        assert_eq!(fs.rename("/d", "/d/sub", 0, false), Err(-EINVAL));
        assert_eq!(fs.rename("/b", "/nodir/b", 0, false), Err(-ENOENT));
        assert_eq!(fs.rename("/b", "/c", 0, true), Err(-ENOTDIR));
        assert_eq!(fs.rename("/b", "/c", 4, false), Err(-EINVAL), "RENAME_WHITEOUT");
        assert_eq!(fs.rename("/b", "/c", 3, false), Err(-EINVAL));
        // Move a directory with its contents and an open listing of it.
        let (dfd, _) = fs.open("/d", 0, 0, false).unwrap();
        fs.rename("/d", "/m", RENAME_NOREPLACE, false).unwrap();
        assert_eq!(names(&fs, "/"), ["b", "e", "m", "tmp"]);
        assert!(matches!(fs.entry("/m/x"), Some(Entry::File(_))));
        assert_eq!(fs.description(dfd).unwrap().target, Target::Dir("/m".into()));
        // An empty directory may be replaced by a directory.
        fs.mkdir("/empty", 0o755).unwrap();
        fs.rename("/m", "/empty", 0, false).unwrap();
        assert_eq!(names(&fs, "/empty"), ["x"]);
        // Exchange swaps two names.
        assert_eq!(fs.rename("/b", "/none", RENAME_EXCHANGE, false), Err(-ENOENT));
        fs.rename("/b", "/empty", RENAME_EXCHANGE, false).unwrap();
        assert!(matches!(fs.entry("/b"), Some(Entry::Dir { .. })));
        assert!(matches!(fs.entry("/empty"), Some(Entry::File(_))));
        assert_eq!(names(&fs, "/b"), ["x"]);
        assert_eq!(fs.description(dfd).unwrap().target, Target::Dir("/b".into()));
    }

    #[test]
    fn write_tree_maps_names_windows_forbids() {
        let dir = std::env::temp_dir().join(format!("simpipe-guestfs-win-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let f = |p: &str| (p.to_string(), p.as_bytes().to_vec());
        let files = vec![
            f("/out/CON"),
            f("/out/nul.txt"),
            f("/out/a:b"),
            f("/out/a%3Ab"),
            f("/out/what?.txt"),
            f("/out/dots."),
            f("/aux/ok.txt"),
            f("/out/plain.txt"),
            f("/out/x.tar.gz"),
            f("/out/X.tar.gz"),
        ];
        let w = write_tree_as(&dir, &files, true).unwrap();
        assert_eq!(w.count, files.len());
        let read = |p: &str| std::fs::read_to_string(dir.join(p)).unwrap();
        assert_eq!(read("out/CON_"), "/out/CON");
        assert_eq!(read("out/nul_.txt"), "/out/nul.txt");
        assert_eq!(read("out/a%3Ab"), "/out/a:b");
        // `a%3Ab` is a guest name of its own and must not overwrite `a:b`.
        assert_eq!(read("out/a%3Ab~2"), "/out/a%3Ab");
        assert_eq!(read("out/what%3F.txt"), "/out/what?.txt");
        assert_eq!(read("out/dots%2E"), "/out/dots.");
        assert_eq!(read("aux_/ok.txt"), "/aux/ok.txt");
        assert_eq!(read("out/plain.txt"), "/out/plain.txt");
        let renamed: Vec<&str> = w.renamed.iter().map(|(g, _)| g.as_str()).collect();
        let mut expect =
            vec!["/out/CON", "/out/nul.txt", "/out/a:b", "/out/a%3Ab", "/out/what?.txt", "/out/dots.", "/aux/ok.txt"];
        // On a file system that ignores case `X.tar.gz` would replace
        // `x.tar.gz`; elsewhere both keep their names.
        let folds = dir.join("out/X.TAR.GZ").exists();
        if folds {
            expect.push("/out/X.tar.gz");
            assert_eq!(read("out/x.tar.gz"), "/out/x.tar.gz");
            assert_eq!(read("out/X.tar~2.gz"), "/out/X.tar.gz");
        } else {
            assert_eq!(read("out/X.tar.gz"), "/out/X.tar.gz");
        }
        assert_eq!(renamed, expect);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn write_tree_keeps_posix_names_elsewhere_and_never_overwrites_by_case() {
        let dir = std::env::temp_dir().join(format!("simpipe-guestfs-case-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let f = |p: &str| (p.to_string(), p.as_bytes().to_vec());
        let files = vec![f("/r/Readme"), f("/r/README"), f("/r/readme")];
        let w = write_tree_as(&dir, &files, false).unwrap();
        assert_eq!(w.count, 3);
        let folds = dir.join("r/rEADME").exists();
        let read = |p: &str| std::fs::read_to_string(dir.join(p)).unwrap();
        if folds {
            // macOS and Windows by default: three files all the same.
            assert_eq!(read("r/Readme"), "/r/Readme");
            assert_eq!(read("r/README~2"), "/r/README");
            assert_eq!(read("r/readme~3"), "/r/readme");
            assert_eq!(w.renamed.len(), 2);
        } else {
            for p in ["/r/Readme", "/r/README", "/r/readme"] {
                assert_eq!(read(&p[1..]), p);
            }
            assert!(w.renamed.is_empty());
        }
        // Names that are fine on Unix are kept there.
        #[cfg(unix)]
        {
            let w = write_tree_as(&dir, &[f("/u/CON"), f("/u/a:b")], false).unwrap();
            assert!(w.renamed.is_empty());
            assert_eq!(read("u/a:b"), "/u/a:b");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn write_tree_stays_inside_the_directory() {
        let dir = std::env::temp_dir().join(format!("simpipe-guestfs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let files = vec![("/out/r.txt".to_string(), b"r".to_vec()), ("/top".to_string(), b"t".to_vec())];
        assert_eq!(write_tree(&dir, &files).unwrap(), 2);
        assert_eq!(std::fs::read(dir.join("out/r.txt")).unwrap(), b"r");
        assert_eq!(std::fs::read(dir.join("top")).unwrap(), b"t");
        for bad in ["/../escape", "/a/../../b", "/", "/a/./b"] {
            assert!(write_tree(&dir, &[(bad.to_string(), vec![])]).is_err(), "{bad}");
        }
        assert!(!dir.parent().unwrap().join("escape").exists());
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(std::env::temp_dir(), dir.join("link")).unwrap();
            assert!(write_tree(&dir, &[("/link/x".to_string(), vec![])]).is_err());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
