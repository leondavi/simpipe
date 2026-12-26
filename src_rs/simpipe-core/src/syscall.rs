//! Deterministic Linux user-mode environment shared by CPU frontends.
//!
//! Syscalls use the asm-generic numbering (as on RISC-V); other ISAs map
//! their numbers onto it and select their structure layouts with
//! [`LinuxEnv::set_abi`]. Everything is deterministic: time comes from the
//! process's simulated clock ([`crate::guest_time`]: core cycles of the
//! timing model, or 1 instruction = 1 ns in a functional run) plus the time
//! slept, `getrandom` and `/dev/urandom` use a fixed-seed generator and host files
//! are never opened by the guest: the files it may read are snapshots taken
//! before the run ([`LinuxEnv::add_file`]; what it writes stays in memory,
//! see [`crate::guestfs`]), so
//! simulations are bit-for-bit reproducible.
//!
//! Signals are tracked (actions, mask, pending set) but not delivered to
//! handlers: a signal whose default action terminates ends the program with
//! exit code 128 + signal (as a shell reports it), an ignored one is
//! discarded, and one caught by a handler stops the simulation with an
//! `Unsupported` error.

use std::collections::BTreeMap;

use crate::guestfs::{self, inode, Entry, GuestFs, StatInfo};
use crate::loader::LoadedImage;
use crate::mem::GuestMemory;
use crate::types::SimError;

pub mod capture;
mod ckpt;

pub const STACK_TOP: u64 = 0x7fff_f000_0000;
/// The stack limit that `getrlimit(RLIMIT_STACK)` reports. Only the top
/// `STACK_SIZE` bytes below [`STACK_TOP`] are a mapped region, so with
/// strict memory a stack that grows past the limit faults, as on Linux
/// (SIGSEGV); without it the stack may grow into the reserve below.
pub const STACK_SIZE: u64 = 8 << 20;
pub const MMAP_BASE: u64 = 0x2000_0000_0000;
/// Mappings end below this, leaving the stack 4 GiB to grow into.
pub(crate) const MMAP_LIMIT: u64 = STACK_TOP - (1 << 32);

/// `addr` lies in the reserve below the stack limit: an access there that
/// strict memory refuses is a stack overflow.
pub(crate) fn below_stack_limit(addr: u64) -> bool {
    (MMAP_LIMIT..STACK_TOP - STACK_SIZE).contains(&addr)
}

pub mod nr {
    pub const GETCWD: u64 = 17;
    pub const DUP: u64 = 23;
    pub const DUP3: u64 = 24;
    pub const FCNTL: u64 = 25;
    pub const IOCTL: u64 = 29;
    pub const FACCESSAT: u64 = 48;
    pub const CHDIR: u64 = 49;
    pub const OPENAT: u64 = 56;
    pub const CLOSE: u64 = 57;
    pub const GETDENTS64: u64 = 61;
    pub const LSEEK: u64 = 62;
    pub const READ: u64 = 63;
    pub const WRITE: u64 = 64;
    pub const READV: u64 = 65;
    pub const WRITEV: u64 = 66;
    pub const PREAD64: u64 = 67;
    pub const READLINKAT: u64 = 78;
    pub const NEWFSTATAT: u64 = 79;
    pub const FSTAT: u64 = 80;
    pub const EXIT: u64 = 93;
    pub const EXIT_GROUP: u64 = 94;
    pub const SET_TID_ADDRESS: u64 = 96;
    pub const FUTEX: u64 = 98;
    pub const SET_ROBUST_LIST: u64 = 99;
    pub const NANOSLEEP: u64 = 101;
    pub const CLOCK_GETTIME: u64 = 113;
    pub const CLOCK_GETRES: u64 = 114;
    pub const CLOCK_NANOSLEEP: u64 = 115;
    pub const SCHED_GETAFFINITY: u64 = 123;
    pub const SCHED_YIELD: u64 = 124;
    pub const KILL: u64 = 129;
    pub const TKILL: u64 = 130;
    pub const TGKILL: u64 = 131;
    pub const RT_SIGACTION: u64 = 134;
    pub const RT_SIGPROCMASK: u64 = 135;
    pub const RT_SIGPENDING: u64 = 136;
    pub const TIMES: u64 = 153;
    pub const UNAME: u64 = 160;
    pub const GETRLIMIT: u64 = 163;
    pub const GETTIMEOFDAY: u64 = 169;
    pub const GETPID: u64 = 172;
    pub const GETPPID: u64 = 173;
    pub const GETUID: u64 = 174;
    pub const GETEUID: u64 = 175;
    pub const GETGID: u64 = 176;
    pub const GETEGID: u64 = 177;
    pub const GETTID: u64 = 178;
    pub const SYSINFO: u64 = 179;
    pub const BRK: u64 = 214;
    pub const MUNMAP: u64 = 215;
    pub const MREMAP: u64 = 216;
    pub const MMAP: u64 = 222;
    pub const MPROTECT: u64 = 226;
    pub const MADVISE: u64 = 233;
    pub const RISCV_FLUSH_ICACHE: u64 = 259;
    pub const PRLIMIT64: u64 = 261;
    pub const GETRANDOM: u64 = 278;
    pub const STATX: u64 = 291;
    /// Simpipe extension: region-of-interest markers (`sim_roi_begin/end`).
    pub const SIMPIPE_ROI: u64 = 0x5150;
    // Writable guest files.
    pub const MKDIRAT: u64 = 34;
    pub const UNLINKAT: u64 = 35;
    pub const TRUNCATE: u64 = 45;
    pub const FTRUNCATE: u64 = 46;
    pub const FCHMOD: u64 = 52;
    pub const FCHMODAT: u64 = 53;
    pub const PWRITE64: u64 = 68;
    pub const PREADV: u64 = 69;
    pub const PWRITEV: u64 = 70;
    pub const SYNC: u64 = 81;
    pub const FSYNC: u64 = 82;
    pub const FDATASYNC: u64 = 83;
    pub const UMASK: u64 = 166;
    pub const RENAMEAT2: u64 = 276;
    pub const FACCESSAT2: u64 = 439;
    pub const CLONE: u64 = 220;
    pub const CLONE3: u64 = 435;
    // Scheduling.
    pub const SCHED_SETPARAM: u64 = 118;
    pub const SCHED_SETSCHEDULER: u64 = 119;
    pub const SCHED_GETSCHEDULER: u64 = 120;
    pub const SCHED_GETPARAM: u64 = 121;
    pub const SCHED_SETAFFINITY: u64 = 122;
    pub const SCHED_GET_PRIORITY_MAX: u64 = 125;
    pub const SCHED_GET_PRIORITY_MIN: u64 = 126;
    pub const GETCPU: u64 = 168;
    pub const MEMBARRIER: u64 = 283;
    pub const RSEQ: u64 = 293;
}

const ENOENT: i64 = 2;
const ENXIO: i64 = 6;
const EBUSY: i64 = 16;
const ENODEV: i64 = 19;
const EIO: i64 = 5;
const EEXIST: i64 = 17;
const ESRCH: i64 = 3;
const EBADF: i64 = 9;
const EFAULT: i64 = 14;
const ENOMEM: i64 = 12;
const EINVAL: i64 = 22;
const ENOTTY: i64 = 25;
const EACCES: i64 = 13;
const EXDEV: i64 = 18;
const ENOTDIR: i64 = 20;
const EISDIR: i64 = 21;
const ESPIPE: i64 = 29;
const ERANGE: i64 = 34;
const ENOTEMPTY: i64 = 39;
const ENOSYS: i64 = 38;

/// The process and thread id the guest sees.
pub const PID: u64 = 1000;
/// File descriptors above this are out of range (RLIMIT_NOFILE).
const MAX_FD: u64 = 1024;
const SIGKILL: u64 = 9;
const SIGSTOP: u64 = 19;
const SIG_DFL: u64 = 0;
const SIG_IGN: u64 = 1;
const AT_EMPTY_PATH: u64 = 0x1000;
const AT_FDCWD: i64 = -100;
const TIMER_ABSTIME: u64 = 1;
const NS: u64 = 1_000_000_000;

/// Structure layouts of the calling ISA's Linux ABI.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Abi {
    /// asm-generic (RISC-V, AArch64): 128-byte `struct stat`, no `sa_restorer`.
    #[default]
    Generic,
    /// x86-64: 144-byte `struct stat`, `sa_restorer` in `struct sigaction`.
    X86_64,
}

/// What an open file descriptor refers to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fd {
    Stdin,
    Stdout,
    Stderr,
    /// A regular file: key of its open file description in the file
    /// system (`GuestFs::open`), shared by duplicated descriptors.
    File {
        ofd: u64,
    },
    /// A directory: key of its open file description.
    Dir {
        ofd: u64,
    },
    Null,
    Zero,
    Urandom,
}

pub use crate::guestfs::GuestFile;

/// A path in the guest file system.
enum Node {
    /// A regular file (key of its inode).
    File(u64),
    Dir,
    Dev(Fd),
}

const S_IFCHR: u32 = 0o020000;
const S_IFDIR: u32 = 0o040000;
#[cfg(test)]
const S_IFREG: u32 = 0o100000;

/// Devices under `/dev`.
const DEVICES: [(&str, Fd); 4] =
    [("null", Fd::Null), ("zero", Fd::Zero), ("urandom", Fd::Urandom), ("random", Fd::Urandom)];

/// Normalize `path` against the absolute directory `base`: resolves `.`,
/// `..` and repeated slashes; the result is absolute without a trailing slash.
fn normalize(base: &str, path: &str) -> String {
    let mut parts: Vec<&str> =
        if path.starts_with('/') { Vec::new() } else { base.split('/').filter(|p| !p.is_empty()).collect() };
    for c in path.split('/') {
        match c {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            c => parts.push(c),
        }
    }
    format!("/{}", parts.join("/"))
}

/// `/dev` and the paths below it, which the environment provides.
fn reserved(path: &str) -> bool {
    path == "/dev" || path.starts_with("/dev/")
}

/// The last component of a path as given (`.` for `dir/.`, `..` for `a/..`).
fn last_component(path: &str) -> &str {
    path.trim_end_matches('/').rsplit('/').next().unwrap_or("")
}

/// A NUL-terminated guest string (at most 4096 bytes, as PATH_MAX).
fn read_cstr(mem: &mut GuestMemory, addr: u64) -> String {
    let mut v = Vec::new();
    for i in 0..4096 {
        match mem.read_u8(addr.wrapping_add(i)) {
            0 => break,
            c => v.push(c),
        }
    }
    String::from_utf8_lossy(&v).into_owned()
}

/// SHA-256 digest (FIPS 180-4).
pub fn sha256(data: &[u8]) -> [u8; 32] {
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
    let mut h: [u32; 8] =
        [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&((data.len() as u64) * 8).to_be_bytes());
    for block in msg.chunks(64) {
        let mut w = [0u32; 64];
        for (i, c) in block.chunks(4).enumerate() {
            w[i] = u32::from_be_bytes(c.try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut v = h;
        for i in 0..64 {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7].wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            let t2 = s0.wrapping_add(maj);
            v = [t1.wrapping_add(t2), v[0], v[1], v[2], v[3].wrapping_add(t1), v[4], v[5], v[6]];
        }
        for (x, y) in h.iter_mut().zip(v) {
            *x = x.wrapping_add(y);
        }
    }
    let mut out = [0u8; 32];
    for (i, x) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&x.to_be_bytes());
    }
    out
}

/// Result of a syscall that the frontend must act upon.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SysOutcome {
    Ret(i64),
    Exit(i64),
}

#[derive(Clone, Debug)]
pub struct LinuxEnv {
    pub brk: u64,
    pub brk_base: u64,
    pub mmap_top: u64,
    /// Program output (standard output and error) as kept: all of it, or
    /// its start and end once it is long (see [`capture`]).
    pub stdout: capture::OutputCapture,
    pub stdin: Vec<u8>,
    stdin_pos: usize,
    /// Echo program output to the host stdout as it is produced.
    pub echo: bool,
    rng: u64,
    /// Region-of-interest toggles seen (instret at each marker).
    pub roi_events: Vec<(u64, bool)>,
    /// The process clock at each marker of `roi_events`: (cycle, begin,
    /// whether the clock followed the timing simulation).
    pub roi_marks: Vec<(u64, bool, bool)>,
    pub syscall_count: u64,
    /// Free ranges (start -> length) below `mmap_top`, from munmap.
    mmap_free: BTreeMap<u64, u64>,
    /// Unimplemented syscalls seen: number -> count.
    unknown: BTreeMap<u64, u64>,
    /// Treat an unimplemented syscall as an error (see `take_strict_error`).
    strict: bool,
    strict_error: Option<String>,
    abi: Abi,
    /// Open file descriptors.
    fds: BTreeMap<u64, Fd>,
    /// Signal actions (handler, flags, restorer, mask) by signal number.
    sigact: Vec<[u64; 4]>,
    sigmask: u64,
    sigpending: u64,
    /// Time slept (nanoseconds), added to the simulated clock for wall time.
    slept_ns: u64,
    /// The process's simulated clock (cycles and CPU time).
    pub clock: crate::guest_time::GuestClock,
    /// The guest file system: files, directories and open file
    /// descriptions (see [`GuestFs`] for its state).
    pub(crate) fs: GuestFs,
    /// Current working directory.
    cwd: String,
    /// Threads, futexes and their scheduling, for a multithreaded process
    /// (`sim.multithreaded`; see [`crate::threads`]). Without it `clone`
    /// is unsupported and futexes return at once.
    pub threads: Option<Box<crate::threads::ThreadTable>>,
    /// GPU of a heterogeneous simulation (see `hetero`).
    pub gpu: Option<crate::hetero::DeviceHandle>,
    /// The core's custom units and the hart's index in the core
    /// (`SIMPIPE_CX`; see `crate::ext`).
    pub custom: Option<(crate::ext::CustomPort, u32)>,
    /// A custom unit's failure in the last system call (see
    /// [`LinuxEnv::take_unit_error`]).
    unit_error: Option<SimError>,
}

const PAGE: u64 = 4096;
/// Largest single read/write/iovec transfer.
const MAX_IO: u64 = 1 << 24;
/// Linux IOV_MAX.
const IOV_MAX: u64 = 1024;

#[inline]
fn page_up(v: u64) -> Option<u64> {
    v.checked_add(PAGE - 1).map(|x| x & !(PAGE - 1))
}

impl LinuxEnv {
    pub fn new(brk: u64) -> Self {
        LinuxEnv {
            brk,
            brk_base: brk,
            mmap_top: MMAP_BASE,
            stdout: Default::default(),
            stdin: Vec::new(),
            stdin_pos: 0,
            echo: false,
            rng: 0x9E37_79B9_7F4A_7C15,
            roi_events: Vec::new(),
            roi_marks: Vec::new(),
            syscall_count: 0,
            mmap_free: BTreeMap::new(),
            unknown: BTreeMap::new(),
            strict: false,
            strict_error: None,
            abi: Abi::Generic,
            fds: BTreeMap::from([(0, Fd::Stdin), (1, Fd::Stdout), (2, Fd::Stderr)]),
            sigact: vec![[0; 4]; 65],
            sigmask: 0,
            sigpending: 0,
            slept_ns: 0,
            clock: Default::default(),
            fs: GuestFs::new(),
            cwd: "/".into(),
            threads: None,
            gpu: None,
            custom: None,
            unit_error: None,
        }
    }

    /// Give the guest a file at `path` (absolute, or relative to `/`)
    /// before the run, replacing an earlier file at the same path. The
    /// program may change it; the change stays in the guest file system.
    pub fn add_file(&mut self, path: &str, data: Vec<u8>) -> Result<(), String> {
        let path = normalize("/", path);
        if path == "/" || reserved(&path) {
            return Err(format!("guest path {path} is reserved"));
        }
        self.fs.add_input(&path, data)
    }

    /// The files given to the guest before the run, as given.
    pub fn files(&self) -> &[GuestFile] {
        self.fs.inputs()
    }

    /// The guest file system.
    pub fn fs(&self) -> &GuestFs {
        &self.fs
    }

    /// Regular files the program created or changed: (guest path, contents),
    /// in path order (see [`GuestFs::written_files`]).
    pub fn written_files(&self) -> Vec<(String, Vec<u8>)> {
        self.fs.written_files()
    }

    /// Look up an absolute normalized path.
    fn node(&self, path: &str) -> Option<Node> {
        if let Some(name) = path.strip_prefix("/dev/") {
            return DEVICES.iter().find(|(n, _)| *n == name).map(|&(_, fd)| Node::Dev(fd));
        }
        if path == "/dev" {
            return Some(Node::Dir);
        }
        Some(match self.fs.entry(path)? {
            Entry::File(k) => Node::File(k),
            Entry::Dir { .. } => Node::Dir,
        })
    }

    /// Path of the directory an open directory descriptor refers to.
    fn dir_path(&self, ofd: u64) -> String {
        match self.fs.description(ofd).map(|o| &o.target) {
            Some(guestfs::Target::Dir(p)) => p.clone(),
            _ => "/".into(),
        }
    }

    /// Inode number of directory `path`.
    fn dir_ino(&self, path: &str) -> u64 {
        match self.fs.entry(path) {
            Some(Entry::Dir { ino, .. }) => ino,
            _ => inode(path),
        }
    }

    /// Resolve a path argument relative to `dirfd`; `Err` is a negative errno.
    fn resolve(&self, mem: &mut GuestMemory, dirfd: u64, path_addr: u64) -> Result<String, i64> {
        if path_addr == 0 {
            return Err(-EFAULT);
        }
        let path = read_cstr(mem, path_addr);
        self.resolve_str(dirfd, &path)
    }

    /// [`LinuxEnv::resolve`] of a path string.
    fn resolve_str(&self, dirfd: u64, path: &str) -> Result<String, i64> {
        if path.is_empty() {
            return Err(-ENOENT);
        }
        let base = if path.starts_with('/') || dirfd as i64 == AT_FDCWD {
            self.cwd.clone()
        } else {
            match self.fds.get(&dirfd) {
                Some(Fd::Dir { ofd }) => self.dir_path(*ofd),
                Some(_) => return Err(-ENOTDIR),
                None => return Err(-EBADF),
            }
        };
        // `..` steps out of the directory before it, which must be one (as
        // on Linux: `file/..` is ENOTDIR, `missing/..` ENOENT); the walk is
        // lexical, so `..` never leaves `/`.
        let mut parts: Vec<&str> =
            if path.starts_with('/') { Vec::new() } else { base.split('/').filter(|p| !p.is_empty()).collect() };
        for c in path.split('/') {
            match c {
                "" | "." => {}
                ".." => {
                    let cur = format!("/{}", parts.join("/"));
                    match self.node(&cur) {
                        Some(Node::Dir) => {}
                        Some(_) => return Err(-ENOTDIR),
                        None => return Err(-ENOENT),
                    }
                    parts.pop();
                }
                c => parts.push(c),
            }
        }
        let p = normalize(&base, path);
        // A path through a file or device, or a file named with a trailing
        // slash, is not a directory.
        let not_dir = |n: &str| self.node(n).is_some_and(|n| !matches!(n, Node::Dir));
        if (path.ends_with('/') && not_dir(&p)) || p.match_indices('/').skip(1).any(|(i, _)| not_dir(&p[..i])) {
            return Err(-ENOTDIR);
        }
        Ok(p)
    }

    /// Entries of a directory: `.`, `..`, then the children in name order
    /// (name, is_dir, inode number). A removed directory has none.
    fn dir_entries(&self, path: &str) -> Vec<(String, bool, u64)> {
        if !matches!(self.node(path), Some(Node::Dir)) {
            return Vec::new();
        }
        let mut names: BTreeMap<String, (bool, u64)> = BTreeMap::new();
        if path == "/" {
            names.insert("dev".into(), (true, inode("/dev")));
        }
        if path == "/dev" {
            for (n, _) in DEVICES {
                names.insert(n.into(), (false, inode(&format!("/dev/{n}"))));
            }
        }
        for (name, e) in self.fs.children(path) {
            names.insert(name.into(), (matches!(e, Entry::Dir { .. }), self.fs.stat_entry(e).ino));
        }
        let mut v = vec![
            (".".to_string(), true, self.dir_ino(path)),
            ("..".to_string(), true, self.dir_ino(guestfs::parent(path))),
        ];
        v.extend(names.into_iter().map(|(n, (d, i))| (n, d, i)));
        v
    }

    /// Metadata of node `n` at the absolute normalized `path`.
    fn node_stat(&self, path: &str, n: &Node) -> StatInfo {
        match n {
            Node::File(k) => self.fs.stat_entry(Entry::File(*k)),
            Node::Dir => match self.fs.entry(path) {
                Some(e) => self.fs.stat_entry(e),
                None => StatInfo { mode: S_IFDIR | 0o755, size: 4096, ino: inode(path), nlink: 1 },
            },
            Node::Dev(_) => StatInfo { mode: S_IFCHR | 0o666, size: 0, ino: inode(path), nlink: 1 },
        }
    }

    /// Read up to `len` bytes from descriptor `fd` (at `at`, or at and
    /// advancing the file offset when `None`) into guest memory.
    fn read_fd(&mut self, mem: &mut GuestMemory, fd: u64, addr: u64, len: u64, at: Option<u64>) -> i64 {
        let len = len.min(MAX_IO);
        match self.fds.get(&fd).copied() {
            Some(Fd::Stdin) if at.is_none() => self.read_stdin(mem, addr, len) as i64,
            Some(Fd::Stdin) => -ESPIPE,
            Some(Fd::File { ofd }) => match self.fs.read(ofd, at, len as usize) {
                Ok(data) => {
                    mem.write_bytes(addr, &data);
                    data.len() as i64
                }
                Err(e) => e,
            },
            Some(Fd::Dir { .. }) => -EISDIR,
            Some(Fd::Null) => 0,
            Some(Fd::Zero) => {
                mem.write_bytes(addr, &vec![0u8; len as usize]);
                len as i64
            }
            Some(Fd::Urandom) => {
                for i in 0..len {
                    let r = self.next_rand() as u8;
                    mem.write_u8(addr.wrapping_add(i), r);
                }
                len as i64
            }
            Some(Fd::Stdout | Fd::Stderr) | None => -EBADF,
        }
    }

    /// Write up to `len` bytes from guest memory to descriptor `fd` (at
    /// `at`, or at and advancing the file offset when `None`).
    fn write_fd(&mut self, mem: &mut GuestMemory, fd: u64, addr: u64, len: u64, at: Option<u64>) -> i64 {
        // A transfer larger than MAX_IO is a partial write.
        let len = len.min(MAX_IO);
        let read = |mem: &mut GuestMemory| {
            let mut buf = vec![0u8; len as usize];
            mem.read_bytes(addr, &mut buf);
            buf
        };
        match self.fds.get(&fd).copied() {
            // The terminal cannot seek.
            Some(Fd::Stdin | Fd::Stdout | Fd::Stderr) if at.is_some() => -ESPIPE,
            Some(f @ (Fd::Stdout | Fd::Stderr)) => {
                let buf = read(mem);
                self.emit(&buf, f == Fd::Stderr);
                len as i64
            }
            Some(Fd::Null | Fd::Zero | Fd::Urandom) => len as i64,
            Some(Fd::File { ofd }) => {
                let buf = read(mem);
                self.fs.write(ofd, at, &buf).map_or_else(|e| e, |n| n as i64)
            }
            Some(Fd::Stdin | Fd::Dir { .. }) | None => -EBADF,
        }
    }

    /// `readv`/`writev` (and `preadv`/`pwritev` at offset `at`): transfer
    /// the `cnt` iovecs at `iov` in order, stopping at a short transfer.
    fn rw_vec(&mut self, mem: &mut GuestMemory, fd: u64, iov: u64, cnt: u64, at: Option<u64>, write: bool) -> i64 {
        // An empty transfer checks the descriptor.
        let check = if write { self.write_fd(mem, fd, 0, 0, at) } else { self.read_fd(mem, fd, 0, 0, at) };
        if check < 0 {
            return check;
        }
        if cnt > IOV_MAX {
            return -EINVAL;
        }
        let mut total = 0u64;
        for i in 0..cnt {
            let base = mem.read_u64(iov.wrapping_add(i * 16));
            let len = mem.read_u64(iov.wrapping_add(i * 16 + 8)).min(MAX_IO - total);
            let at = at.map(|o| o.saturating_add(total));
            let n = if write { self.write_fd(mem, fd, base, len, at) } else { self.read_fd(mem, fd, base, len, at) };
            if n < 0 {
                return if total == 0 { n } else { total as i64 };
            }
            total += n as u64;
            if (n as u64) < len || total == MAX_IO {
                break;
            }
        }
        total as i64
    }

    /// Open `path` in the file system (`open_addr`: the path as given).
    fn fs_open(&mut self, mem: &mut GuestMemory, path: &str, open_addr: u64, flags: u64, mode: u64) -> Result<Fd, i64> {
        let slash = read_cstr(mem, open_addr).ends_with('/');
        let (ofd, dir) = self.fs.open(path, flags, mode as u32, slash)?;
        Ok(if dir { Fd::Dir { ofd } } else { Fd::File { ofd } })
    }

    /// Make descriptor `n` refer to what `f` refers to (closing what `n`
    /// referred to): a file or directory shares its open file description.
    fn install_fd(&mut self, n: u64, f: Fd) {
        if let Fd::File { ofd } | Fd::Dir { ofd } = f {
            self.fs.retain(ofd);
        }
        if let Some(old) = self.fds.insert(n, f) {
            self.release_fd(old);
        }
    }

    /// A descriptor referring to `f` was closed.
    fn release_fd(&mut self, f: Fd) {
        if let Fd::File { ofd } | Fd::Dir { ofd } = f {
            self.fs.release(ofd);
        }
    }

    /// Select the structure layouts of the calling ISA.
    pub fn set_abi(&mut self, abi: Abi) {
        self.abi = abi;
    }

    /// Wall-clock time in nanoseconds when the instruction after `instret`
    /// retired instructions runs: simulated time plus time slept.
    pub fn now_ns(&self, instret: u64) -> u64 {
        // Clocks stop at the kernel's KTIME_MAX (2^63 - 1 ns, year 2262).
        self.clock.ns(instret).saturating_add(self.slept_ns).min(i64::MAX as u64)
    }

    /// CPU time in nanoseconds (simulated time, without time slept).
    pub fn cpu_ns(&self, instret: u64) -> u64 {
        self.clock.ns(instret)
    }

    /// Time slept so far in nanoseconds.
    pub fn slept_ns(&self) -> u64 {
        self.slept_ns
    }

    /// Restore the time slept (checkpoints).
    pub fn set_slept_ns(&mut self, ns: u64) {
        self.slept_ns = ns;
    }

    /// Unimplemented syscalls seen so far: syscall number -> count.
    pub fn unknown_syscalls(&self) -> &BTreeMap<u64, u64> {
        &self.unknown
    }

    /// In strict mode an unimplemented syscall still returns -ENOSYS to the
    /// guest, but `take_strict_error` reports it so the frontend can stop.
    pub fn set_strict(&mut self, on: bool) {
        self.strict = on;
    }

    /// Record an unimplemented syscall (`num` in the calling ISA's numbering).
    pub fn note_unknown(&mut self, num: u64) {
        *self.unknown.entry(num).or_insert(0) += 1;
        if self.strict {
            self.strict_error = Some(format!("syscall {num}"));
        }
    }

    /// What the last syscall could not do, for the frontend to stop with an
    /// `Unsupported` error (cleared on read): an unimplemented syscall in
    /// strict mode, or a signal caught by a handler.
    pub fn take_strict_error(&mut self) -> Option<String> {
        self.strict_error.take()
    }

    /// A custom unit's failure in the last system call (`SIMPIPE_CX`, or
    /// the flush of queued operations at exit), as the error of the
    /// instruction at `pc`.
    pub fn take_unit_error(&mut self, pc: u64) -> Option<SimError> {
        let mut e = self.unit_error.take()?;
        if let SimError::Component { pc: p, .. } = &mut e {
            *p = pc;
        }
        Some(e)
    }

    /// `SIMPIPE_CX(slot, func, rs1, rs2)`: call a custom unit without the
    /// `cx` instruction (x86-64, portable C), with the instruction's
    /// functions: 0..123 call the unit, 127 is `cx.setarg` (rs1 = the value,
    /// rs2 = the register) and 126 `cx.fence`. `-ENODEV` for an empty slot,
    /// `-EINVAL` for a reserved function.
    #[cold]
    fn cx_syscall(&mut self, a: [u64; 6], mem: &mut GuestMemory) -> i64 {
        use crate::isa::riscv::decode::{CX_FENCE, CX_MAX_FUNC, CX_SETARG};
        let Some((port, hart)) = &self.custom else { return -ENODEV };
        let mut u = port.lock();
        if !u.has_slot(a[0]) {
            return -ENODEV;
        }
        let (slot, m) = (a[0] as u8, &mut crate::ext::GuestUnitMemory(mem));
        let r = match a[1] {
            f if f <= CX_MAX_FUNC as u64 => u.call(*hart, slot, f as u8, a[2], a[3], 0, None, m),
            f if f == CX_SETARG as u64 && a[3] < 8 => {
                u.setarg(*hart, slot, a[3] as u8, a[2]);
                Ok(0)
            }
            f if f == CX_FENCE as u64 => u.fence(*hart, slot, 0, None, m).map(|_| 0),
            _ => return -EINVAL,
        };
        match r {
            Ok(rd) => rd as i64,
            Err(e) => {
                drop(u);
                self.unit_error = Some(e);
                -EIO
            }
        }
    }

    /// Complete the queued custom-unit operations of the exiting hart.
    fn cx_exit(&mut self, mem: &mut GuestMemory) {
        if let Some((port, hart)) = &self.custom {
            if let Err(e) = port.lock().flush_hart(*hart, 0, &mut crate::ext::GuestUnitMemory(mem)) {
                self.unit_error = Some(e);
            }
        }
    }

    /// Whether descriptor `fd` may be mapped with protection `prot` and
    /// `flags` (0, or a negative errno). A file mapping is a private copy of
    /// the file: it needs read access, and a shared writable mapping (which
    /// would write the file back) is not supported.
    fn map_check(&self, fd: u64, prot: u64, flags: u64) -> i64 {
        const PROT_WRITE: u64 = 2;
        let Some(&Fd::File { ofd }) = self.fds.get(&fd) else { return 0 };
        let Some(o) = self.fs.description(ofd) else { return -EBADF };
        if self.fs.map_data(ofd).is_err() {
            return -EACCES;
        }
        if matches!(flags & 3, 1 | 3) && prot & PROT_WRITE != 0 {
            return if o.flags & guestfs::O_ACCMODE == guestfs::O_RDWR { -ENODEV } else { -EACCES };
        }
        0
    }

    /// Lowest free descriptor at or above `min`.
    fn free_fd(&self, min: u64) -> Option<u64> {
        (min..MAX_FD).find(|f| !self.fds.contains_key(f))
    }

    /// Metadata of an open descriptor.
    fn stat_of(&self, fd: u64) -> Option<StatInfo> {
        Some(match *self.fds.get(&fd)? {
            Fd::Stdin | Fd::Stdout | Fd::Stderr => StatInfo { mode: S_IFCHR | 0o620, size: 0, ino: 4, nlink: 1 },
            Fd::File { ofd } => match self.fs.description(ofd)?.target {
                guestfs::Target::File(k) => self.fs.stat_entry(Entry::File(k)),
                guestfs::Target::Dir(_) => return None,
            },
            Fd::Dir { ofd } => self.node_stat(&self.dir_path(ofd), &Node::Dir),
            d @ (Fd::Null | Fd::Zero | Fd::Urandom) => {
                let name = DEVICES.iter().find(|e| e.1 == d).map_or("null", |e| e.0);
                self.node_stat(&format!("/dev/{name}"), &Node::Dev(d))
            }
        })
    }

    /// Write `struct statx` (basic statistics).
    fn write_statx(&self, mem: &mut GuestMemory, addr: u64, st: &StatInfo) {
        let mut b = [0u8; 256];
        b[0..4].copy_from_slice(&0x7ffu32.to_le_bytes()); // stx_mask: STATX_BASIC_STATS
        b[4..8].copy_from_slice(&4096u32.to_le_bytes());
        b[16..20].copy_from_slice(&st.nlink.to_le_bytes());
        b[20..24].copy_from_slice(&1000u32.to_le_bytes());
        b[24..28].copy_from_slice(&1000u32.to_le_bytes());
        b[28..30].copy_from_slice(&(st.mode as u16).to_le_bytes());
        b[32..40].copy_from_slice(&st.ino.to_le_bytes());
        b[40..48].copy_from_slice(&st.size.to_le_bytes());
        b[48..56].copy_from_slice(&st.size.div_ceil(512).to_le_bytes());
        mem.write_bytes(addr, &b);
    }

    /// Write `struct stat` in the ABI's layout.
    fn write_stat(&self, mem: &mut GuestMemory, addr: u64, st: &StatInfo) {
        let mut b = [0u8; 144];
        let w32 = |b: &mut [u8; 144], o: usize, v: u32| b[o..o + 4].copy_from_slice(&v.to_le_bytes());
        let w64 = |b: &mut [u8; 144], o: usize, v: u64| b[o..o + 8].copy_from_slice(&v.to_le_bytes());
        let len = match self.abi {
            Abi::Generic => {
                w64(&mut b, 8, st.ino);
                w32(&mut b, 16, st.mode);
                w32(&mut b, 20, st.nlink); // st_nlink
                w32(&mut b, 24, 1000); // st_uid
                w32(&mut b, 28, 1000); // st_gid
                w64(&mut b, 48, st.size);
                w32(&mut b, 56, 4096); // st_blksize
                w64(&mut b, 64, st.size.div_ceil(512)); // st_blocks
                128
            }
            Abi::X86_64 => {
                w64(&mut b, 8, st.ino);
                w64(&mut b, 16, st.nlink as u64); // st_nlink
                w32(&mut b, 24, st.mode);
                w32(&mut b, 28, 1000);
                w32(&mut b, 32, 1000);
                w64(&mut b, 48, st.size);
                w64(&mut b, 56, 4096);
                w64(&mut b, 64, st.size.div_ceil(512));
                144
            }
        };
        mem.write_bytes(addr, &b[..len]);
    }

    /// Words in the kernel's `struct sigaction` for this ABI.
    fn sigaction_words(&self) -> usize {
        match self.abi {
            Abi::Generic => 3,
            Abi::X86_64 => 4,
        }
    }

    /// Send signal `sig` to the process. Returns the exit if the signal
    /// terminates it.
    fn send_signal(&mut self, sig: u64) -> Option<SysOutcome> {
        self.sigpending |= 1 << (sig - 1);
        self.deliver_pending()
    }

    /// Act on pending signals that are not blocked.
    fn deliver_pending(&mut self) -> Option<SysOutcome> {
        while let Some(bit) = (0..64).find(|b| (self.sigpending & !self.sigmask) >> b & 1 != 0) {
            self.sigpending &= !(1 << bit);
            let sig = bit + 1;
            let handler = self.sigact[sig as usize][0];
            let default_ignored = matches!(sig, 17 | 18 | 23 | 28) || (20..=22).contains(&sig) || sig == SIGSTOP;
            if sig != SIGKILL && sig != SIGSTOP && handler != SIG_DFL {
                if handler != SIG_IGN {
                    self.strict_error = Some(format!("delivery of signal {sig} to a handler"));
                }
                continue;
            }
            if !default_ignored {
                return Some(SysOutcome::Exit(128 + sig as i64));
            }
        }
        None
    }

    /// Reserve `len` bytes (page multiple) of the mmap region: first fit in
    /// the ranges released by munmap, else above the highest mapping, below
    /// the stack's reserve (`None`: out of address space).
    fn mmap_alloc(&mut self, len: u64) -> Option<u64> {
        let hit = self.mmap_free.iter().find(|(_, &l)| l >= len).map(|(&a, &l)| (a, l));
        if let Some((a, l)) = hit {
            self.mmap_free.remove(&a);
            if l > len {
                self.mmap_free.insert(a + len, l - len);
            }
            return Some(a);
        }
        let a = self.mmap_top;
        if a.checked_add(len)? > MMAP_LIMIT {
            return None;
        }
        self.mmap_top += len;
        Some(a)
    }

    /// Mark `[addr, addr+len)` as in use (MAP_FIXED): remove it from the free
    /// ranges and raise `mmap_top` above it if needed.
    fn mmap_claim(&mut self, addr: u64, len: u64) {
        let end = addr + len;
        let overlapping: Vec<(u64, u64)> =
            self.mmap_free.range(..end).filter(|(&a, &l)| a + l > addr).map(|(&a, &l)| (a, l)).collect();
        for (a, l) in overlapping {
            self.mmap_free.remove(&a);
            if a < addr {
                self.mmap_free.insert(a, addr - a);
            }
            if a + l > end {
                self.mmap_free.insert(end, a + l - end);
            }
        }
        if addr >= MMAP_BASE && end > self.mmap_top {
            // The gap between the old top and the new mapping becomes free (no
            // free range ends at `mmap_top`, so there is nothing to merge).
            if addr > self.mmap_top {
                self.mmap_free.insert(self.mmap_top, addr - self.mmap_top);
            }
            self.mmap_top = end;
        }
    }

    /// Return `[addr, addr+len)` (clipped to the mmap region) to the free ranges.
    fn mmap_free_range(&mut self, addr: u64, len: u64) {
        let lo = addr.max(MMAP_BASE);
        let hi = (addr + len).min(self.mmap_top);
        if lo >= hi {
            return;
        }
        // Remove the range first so overlaps with existing free ranges merge cleanly.
        self.mmap_claim(lo, hi - lo);
        let (mut lo, mut hi) = (lo, hi);
        if let Some((&a, &l)) = self.mmap_free.range(..lo).next_back() {
            if a + l == lo {
                self.mmap_free.remove(&a);
                lo = a;
            }
        }
        if let Some(l) = self.mmap_free.remove(&hi) {
            hi += l;
        }
        if hi == self.mmap_top {
            self.mmap_top = lo;
        } else {
            self.mmap_free.insert(lo, hi - lo);
        }
    }

    /// Keep what the program wrote to standard output or error (`stderr`),
    /// with the stream and the writing thread (see [`capture::OutputSeg`]).
    fn emit(&mut self, data: &[u8], stderr: bool) {
        if self.echo {
            use std::io::Write;
            let _ = std::io::stdout().write_all(data);
            let _ = std::io::stdout().flush();
        }
        let tid = self.threads.as_ref().map_or(0, |t| t.current_tid());
        self.stdout.push_from(data, stderr, tid);
    }

    /// Build the initial process stack (argc, argv, envp, auxv) and return sp.
    pub fn setup_stack(mem: &mut GuestMemory, img: &LoadedImage, args: &[String], envs: &[String]) -> u64 {
        // Touch the stack pages lazily: GuestMemory allocates on write. The
        // region is the RLIMIT_STACK that getrlimit reports, which strict
        // memory enforces; without strict memory the stack may grow down to
        // the end of the mmap region.
        mem.map_region(STACK_TOP - STACK_SIZE, STACK_SIZE);
        let mut sp = STACK_TOP - 64;
        let push_str = |mem: &mut GuestMemory, s: &str, sp: &mut u64| -> u64 {
            *sp -= s.len() as u64 + 1;
            mem.write_bytes(*sp, s.as_bytes());
            mem.write_u8(*sp + s.len() as u64, 0);
            *sp
        };
        let argv: Vec<u64> = args.iter().map(|a| push_str(mem, a, &mut sp)).collect();
        let envp: Vec<u64> = envs.iter().map(|e| push_str(mem, e, &mut sp)).collect();
        let platform = push_str(mem, "simpipe", &mut sp);
        sp &= !15;
        sp -= 16;
        let random = sp;
        mem.write_bytes(
            random,
            &[0x5a, 0x17, 0x3c, 0x9e, 0x42, 0x11, 0x87, 0x6d, 0xa3, 0x05, 0xf1, 0x2b, 0x77, 0xc8, 0x90, 0x01],
        );
        // AT_HWCAP: the implemented features (x86: CPUID.1:EDX; RISC-V: one
        // bit per single-letter extension, IMAFDCV, as Linux reports them;
        // the others are reported by riscv_hwprobe).
        let hwcap = match img.isa {
            crate::types::Isa::X86 => crate::isa::x86::CPUID1_EDX as u64,
            _ => b"imafdcv".iter().fold(0, |m, c| m | 1 << (c - b'a')),
        };
        let execfn = argv.first().copied().unwrap_or(0);
        let auxv: [(u64, u64); 15] = [
            (3, img.phdr_addr),        // AT_PHDR
            (4, img.phentsize as u64), // AT_PHENT
            (5, img.phnum as u64),     // AT_PHNUM
            (6, 4096),                 // AT_PAGESZ
            (9, img.entry),            // AT_ENTRY
            (11, 1000),                // AT_UID
            (12, 1000),                // AT_EUID
            (13, 1000),                // AT_GID
            (14, 1000),                // AT_EGID
            (16, hwcap),               // AT_HWCAP
            (17, 100),                 // AT_CLKTCK
            (23, 0),                   // AT_SECURE
            (25, random),              // AT_RANDOM
            (31, execfn),              // AT_EXECFN
            (15, platform),            // AT_PLATFORM
        ];
        let words = 1 + argv.len() + 1 + envp.len() + 1 + (auxv.len() + 1) * 2;
        sp -= (words * 8) as u64;
        sp &= !15;
        let mut p = sp;
        let mut put = |mem: &mut GuestMemory, v: u64| {
            mem.write_u64(p, v);
            p += 8;
        };
        put(mem, argv.len() as u64);
        for a in &argv {
            put(mem, *a);
        }
        put(mem, 0);
        for e in &envp {
            put(mem, *e);
        }
        put(mem, 0);
        for (k, v) in auxv {
            put(mem, k);
            put(mem, v);
        }
        put(mem, 0);
        put(mem, 0);
        sp
    }

    fn next_rand(&mut self) -> u64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        self.rng
    }

    /// Execute a syscall with asm-generic number `num`.
    pub fn syscall(&mut self, num: u64, a: [u64; 6], mem: &mut GuestMemory, instret: u64) -> SysOutcome {
        // The files and the memory pages share the memory limit: the files
        // may grow into what the pages leave, and what they hold is
        // reserved from the pages.
        self.fs.set_limit(mem.bytes_outside_pages());
        let out = self.syscall_inner(num, a, mem, instret);
        mem.set_reserved_bytes(self.fs.held());
        out
    }

    fn syscall_inner(&mut self, num: u64, a: [u64; 6], mem: &mut GuestMemory, instret: u64) -> SysOutcome {
        self.syscall_count += 1;
        // The thread table's timeouts need the time (computed only then).
        let ns = if self.threads.is_some() { self.now_ns(instret) } else { 0 };
        if let Some(t) = self.threads.as_mut() {
            t.set_now_ns(ns);
            if let Some(out) = t.syscall(num, a, mem, self.abi) {
                return out;
            }
        }
        if let (Some(dev), crate::hetero::nr::FIRST..=crate::hetero::nr::LAST) = (&self.gpu, num) {
            return SysOutcome::Ret(dev.syscall(num, a, mem));
        }
        use nr::*;
        let a = int_fd_args(num, a);
        let ret = match num {
            EXIT | EXIT_GROUP => {
                if self.custom.is_some() {
                    self.cx_exit(mem);
                }
                return SysOutcome::Exit(a[0] as i32 as i64);
            }
            crate::ext::SIMPIPE_CX => self.cx_syscall(a, mem),
            WRITE => self.write_fd(mem, a[0], a[1], a[2], None),
            PWRITE64 => {
                if (a[3] as i64) < 0 {
                    -EINVAL
                } else {
                    self.write_fd(mem, a[0], a[1], a[2], Some(a[3]))
                }
            }
            WRITEV => self.rw_vec(mem, a[0], a[1], a[2], None, true),
            PWRITEV => {
                if (a[3] as i64) < 0 {
                    -EINVAL
                } else {
                    self.rw_vec(mem, a[0], a[1], a[2], Some(a[3]), true)
                }
            }
            READ => self.read_fd(mem, a[0], a[1], a[2], None),
            PREAD64 => {
                if (a[3] as i64) < 0 {
                    -EINVAL
                } else {
                    self.read_fd(mem, a[0], a[1], a[2], Some(a[3]))
                }
            }
            READV => self.rw_vec(mem, a[0], a[1], a[2], None, false),
            PREADV => {
                if (a[3] as i64) < 0 {
                    -EINVAL
                } else {
                    self.rw_vec(mem, a[0], a[1], a[2], Some(a[3]), false)
                }
            }
            OPENAT => {
                use guestfs::{O_CREAT, O_DIRECTORY, O_EXCL, O_TRUNC};
                let flags = a[2];
                let write = flags & guestfs::O_ACCMODE != 0;
                let raw = if a[1] == 0 { String::new() } else { read_cstr(mem, a[1]) };
                // O_CREAT with a trailing slash cannot make a regular file:
                // EISDIR once the directories before it resolve (Linux).
                let create_dir = flags & O_CREAT != 0 && raw.len() > 1 && raw.ends_with('/');
                let resolved = match create_dir {
                    true => self.resolve_str(a[0], raw.trim_end_matches('/')).and_then(|p| {
                        // The directory it would be created in must exist.
                        let parent = p.rsplit_once('/').map_or("/", |(d, _)| if d.is_empty() { "/" } else { d });
                        match self.node(parent) {
                            Some(Node::Dir) => Err(-EISDIR),
                            _ => Err(-ENOENT),
                        }
                    }),
                    false => self.resolve(mem, a[0], a[1]),
                };
                match resolved {
                    Err(e) => e,
                    // The descriptor is taken before the file is created.
                    Ok(_) if self.free_fd(0).is_none() => -24, // EMFILE
                    Ok(path) => {
                        let fd = match self.node(&path) {
                            // The environment's own nodes: /dev and its devices.
                            Some(n) if reserved(&path) => match n {
                                _ if flags & (O_CREAT | O_EXCL) == O_CREAT | O_EXCL => Err(-EEXIST),
                                Node::Dir if write || flags & (O_CREAT | O_TRUNC) != 0 => Err(-EISDIR),
                                Node::Dir => Ok(Fd::Dir { ofd: self.fs.open_dir(&path) }),
                                _ if flags & O_DIRECTORY != 0 => Err(-ENOTDIR),
                                Node::Dev(d) => Ok(d),
                                Node::File(_) => Err(-ENOENT),
                            },
                            // Nothing can be created in /dev.
                            None if reserved(&path) && flags & O_CREAT != 0 => Err(-EACCES),
                            None if reserved(&path) => Err(-ENOENT),
                            _ => self.fs_open(mem, &path, a[1], flags, a[3]),
                        };
                        match fd {
                            Err(e) => e,
                            Ok(f) => {
                                let n = self.free_fd(0).unwrap();
                                self.fds.insert(n, f);
                                n as i64
                            }
                        }
                    }
                }
            }
            FACCESSAT | FACCESSAT2 => match self.resolve(mem, a[0], a[1]) {
                Err(e) => e,
                Ok(path) => match self.node(&path) {
                    None => -ENOENT,
                    Some(Node::Dev(_)) => 0,
                    // The owner's permission bits (R_OK 4, W_OK 2, X_OK 1).
                    Some(n) => {
                        let mode = self.node_stat(&path, &n).mode;
                        if (mode >> 6) & a[2] as u32 & 7 == a[2] as u32 & 7 {
                            0
                        } else {
                            -EACCES
                        }
                    }
                },
            },
            CHDIR => match self.resolve(mem, AT_FDCWD as u64, a[0]) {
                Err(e) => e,
                Ok(path) => match self.node(&path) {
                    Some(Node::Dir) => {
                        self.cwd = path;
                        0
                    }
                    Some(_) => -ENOTDIR,
                    None => -ENOENT,
                },
            },
            GETDENTS64 => match self.fds.get(&a[0]).copied() {
                Some(Fd::Dir { ofd }) => {
                    let path = self.dir_path(ofd);
                    let pos = self.fs.description(ofd).map_or(0, |o| o.pos);
                    let entries = self.dir_entries(&path);
                    let (mut off, mut k) = (0u64, pos.min(entries.len() as u64) as usize);
                    while k < entries.len() {
                        let (name, is_dir, ino) = &entries[k];
                        let reclen = (19 + name.len() as u64 + 1).next_multiple_of(8);
                        if off + reclen > a[2] {
                            break;
                        }
                        let rec = a[1].wrapping_add(off);
                        mem.write_u64(rec, *ino); // d_ino
                        mem.write_u64(rec.wrapping_add(8), k as u64 + 1); // d_off: next entry
                        mem.write_u16(rec.wrapping_add(16), reclen as u16);
                        mem.write_u8(rec.wrapping_add(18), if *is_dir { 4 } else { 8 }); // DT_DIR / DT_REG
                        mem.write_bytes(rec.wrapping_add(19), name.as_bytes());
                        mem.write_bytes(
                            rec.wrapping_add(19 + name.len() as u64),
                            &vec![0u8; (reclen - 19) as usize - name.len()],
                        );
                        off += reclen;
                        k += 1;
                    }
                    if off == 0 && k < entries.len() {
                        -EINVAL // buffer too small for one entry
                    } else {
                        if k as u64 > pos {
                            self.fs.set_pos(ofd, k as u64);
                        }
                        off as i64
                    }
                }
                Some(_) => -ENOTDIR,
                None => -EBADF,
            },
            CLOSE => match self.fds.remove(&a[0]) {
                Some(f) => {
                    self.release_fd(f);
                    0
                }
                None => -EBADF,
            },
            NEWFSTATAT | STATX => {
                // newfstatat(dirfd, path, statbuf, flags) /
                // statx(dirfd, path, flags, mask, statxbuf). An empty path
                // with AT_EMPTY_PATH is fstat on dirfd.
                let (flags, out) = if num == STATX { (a[2], a[4]) } else { (a[3], a[2]) };
                let empty_path = a[1] != 0 && mem.read_u8(a[1]) == 0;
                let st = if flags & AT_EMPTY_PATH != 0 && empty_path {
                    if a[0] as i64 == AT_FDCWD {
                        Ok(self.node_stat(&self.cwd, &Node::Dir))
                    } else {
                        self.stat_of(a[0]).ok_or(-EBADF)
                    }
                } else {
                    self.resolve(mem, a[0], a[1])
                        .and_then(|p| self.node(&p).map(|n| self.node_stat(&p, &n)).ok_or(-ENOENT))
                };
                match st {
                    Ok(st) if num == STATX => {
                        self.write_statx(mem, out, &st);
                        0
                    }
                    Ok(st) => {
                        self.write_stat(mem, out, &st);
                        0
                    }
                    Err(e) => e,
                }
            }
            READLINKAT => -ENOENT,
            FSTAT => match self.stat_of(a[0]) {
                Some(st) => {
                    self.write_stat(mem, a[1], &st);
                    0
                }
                None => -EBADF,
            },
            IOCTL => {
                if self.fds.contains_key(&a[0]) {
                    -ENOTTY
                } else {
                    -EBADF
                }
            }
            LSEEK => match self.fds.get(&a[0]).copied() {
                None => -EBADF,
                Some(Fd::Stdin | Fd::Stdout | Fd::Stderr) => -ESPIPE,
                Some(Fd::Null | Fd::Zero | Fd::Urandom) => 0,
                Some(f @ (Fd::File { ofd } | Fd::Dir { ofd })) => {
                    // Directory offsets are entry indices (from getdents64's d_off).
                    let cur = self.fs.description(ofd).map_or(0, |o| o.pos);
                    let (file, end) = match f {
                        Fd::File { .. } => (true, self.fs.size(ofd).unwrap_or(0)),
                        _ => (false, self.dir_entries(&self.dir_path(ofd)).len() as u64),
                    };
                    let off = a[1] as i64;
                    let p = match a[2] {
                        0 => Ok(off),
                        1 => (cur as i64).checked_add(off).ok_or(-EINVAL),
                        2 => (end as i64).checked_add(off).ok_or(-EINVAL),
                        // SEEK_DATA, SEEK_HOLE: files have no holes but the end.
                        3 | 4 if file && (off < 0 || off as u64 >= end) => Err(-ENXIO),
                        3 if file => Ok(off),
                        4 if file => Ok(end as i64),
                        _ => Err(-EINVAL),
                    };
                    match p {
                        Ok(p) if p >= 0 => {
                            self.fs.set_pos(ofd, p as u64);
                            p
                        }
                        Ok(_) => -EINVAL,
                        Err(e) => e,
                    }
                }
            },
            DUP => match (self.fds.get(&a[0]).copied(), self.free_fd(0)) {
                (None, _) => -EBADF,
                (Some(_), None) => -24, // EMFILE
                (Some(f), Some(n)) => {
                    self.install_fd(n, f);
                    n as i64
                }
            },
            DUP3 => {
                // dup3(old, new, flags); x86 dup2 (old == new allowed) maps here
                // with flags = u64::MAX.
                match self.fds.get(&a[0]).copied() {
                    None => -EBADF,
                    Some(_) if a[1] >= MAX_FD => -EBADF,
                    Some(_) if a[0] == a[1] => {
                        if a[2] == u64::MAX {
                            a[1] as i64
                        } else {
                            -EINVAL
                        }
                    }
                    Some(_) if a[2] != u64::MAX && a[2] & !0o2000000 != 0 => -EINVAL,
                    Some(f) => {
                        self.install_fd(a[1], f);
                        a[1] as i64
                    }
                }
            }
            FCNTL => match self.fds.get(&a[0]).copied() {
                None => -EBADF,
                Some(f) => match a[1] {
                    // F_DUPFD, F_DUPFD_CLOEXEC
                    0 | 1030 => match self.free_fd(a[2]) {
                        _ if a[2] >= MAX_FD => -EINVAL,
                        None => -24,
                        Some(n) => {
                            self.install_fd(n, f);
                            n as i64
                        }
                    },
                    1 | 2 => 0, // F_GETFD, F_SETFD
                    // F_SETFL: of the flags kept, only O_APPEND can change.
                    4 => {
                        if let Fd::File { ofd } = f {
                            self.fs.set_append(ofd, a[2] & guestfs::O_APPEND != 0);
                        }
                        0
                    }
                    // F_GETFL: O_WRONLY for the outputs, O_RDWR for devices,
                    // O_RDONLY with O_DIRECTORY for directories, and the
                    // access mode and O_APPEND a file was opened with.
                    3 => match f {
                        Fd::Stdout | Fd::Stderr => 1,
                        Fd::Null | Fd::Zero | Fd::Urandom => 2,
                        Fd::Dir { .. } => 0o200000,
                        Fd::File { ofd } => self.fs.description(ofd).map_or(0, |o| o.flags as i64),
                        Fd::Stdin => 0,
                    },
                    _ => -EINVAL,
                },
            },
            FTRUNCATE => match self.fds.get(&a[0]).copied() {
                None => -EBADF,
                Some(_) if (a[1] as i64) < 0 => -EINVAL,
                Some(Fd::File { ofd }) => self.fs.truncate_open(ofd, a[1]).map_or_else(|e| e, |()| 0),
                Some(_) => -EINVAL,
            },
            TRUNCATE => match self.resolve(mem, AT_FDCWD as u64, a[0]) {
                Err(e) => e,
                Ok(_) if (a[1] as i64) < 0 => -EINVAL,
                Ok(path) => match self.node(&path) {
                    Some(Node::Dev(_)) => -EINVAL,
                    Some(Node::Dir) if reserved(&path) => -EISDIR,
                    _ => self.fs.truncate_path(&path, a[1]).map_or_else(|e| e, |()| 0),
                },
            },
            FSYNC | FDATASYNC => {
                if self.fds.contains_key(&a[0]) {
                    0
                } else {
                    -EBADF
                }
            }
            SYNC => 0,
            MKDIRAT => match self.resolve(mem, a[0], a[1]) {
                Err(e) => e,
                Ok(path) if self.node(&path).is_some() => -EEXIST,
                Ok(path) if reserved(&path) => -EACCES,
                Ok(path) => self.fs.mkdir(&path, a[2] as u32).map_or_else(|e| e, |()| 0),
            },
            UNLINKAT => {
                const AT_REMOVEDIR: u64 = 0x200;
                let rmdir = a[2] & AT_REMOVEDIR != 0;
                match self.resolve(mem, a[0], a[1]) {
                    _ if a[2] & !AT_REMOVEDIR != 0 => -EINVAL,
                    Err(e) => e,
                    Ok(path) if path == "/dev" => {
                        if rmdir {
                            -EBUSY
                        } else {
                            -EISDIR
                        }
                    }
                    Ok(path) if reserved(&path) => {
                        if self.node(&path).is_some() {
                            -EACCES
                        } else {
                            -ENOENT
                        }
                    }
                    Ok(path) if rmdir => match last_component(&read_cstr(mem, a[1])) {
                        "." => -EINVAL,
                        ".." => -ENOTEMPTY,
                        _ => self.fs.rmdir(&path).map_or_else(|e| e, |()| 0),
                    },
                    Ok(path) => self.fs.unlink(&path).map_or_else(|e| e, |()| 0),
                }
            }
            RENAMEAT2 => {
                // renameat2(olddirfd, old, newdirfd, new, flags)
                match (self.resolve(mem, a[0], a[1]), self.resolve(mem, a[2], a[3])) {
                    (Err(e), _) | (_, Err(e)) => e,
                    (Ok(old), _) if self.node(&old).is_none() => -ENOENT,
                    (Ok(old), Ok(new)) if reserved(&old) || reserved(&new) => {
                        if old == "/dev" {
                            -EBUSY
                        } else if reserved(&old) != reserved(&new) {
                            -EXDEV // /dev is another file system
                        } else {
                            -EACCES
                        }
                    }
                    (Ok(old), Ok(new)) => {
                        let slash = read_cstr(mem, a[3]).ends_with('/');
                        self.fs.rename(&old, &new, a[4], slash).map_or_else(|e| e, |()| 0)
                    }
                }
            }
            FCHMODAT => match self.resolve(mem, a[0], a[1]) {
                Err(e) => e,
                Ok(path) => match self.node(&path) {
                    None => -ENOENT,
                    Some(Node::Dev(_)) => 0,
                    Some(_) if reserved(&path) => 0,
                    Some(_) => self.fs.chmod_path(&path, a[2] as u32).map_or_else(|e| e, |()| 0),
                },
            },
            FCHMOD => match self.fds.get(&a[0]).copied() {
                None => -EBADF,
                Some(Fd::File { ofd } | Fd::Dir { ofd }) => {
                    self.fs.chmod_open(ofd, a[1] as u32).map_or_else(|e| e, |()| 0)
                }
                Some(_) => 0,
            },
            UMASK => self.fs.set_umask(a[0] as u32) as i64,
            GETCWD => {
                // The raw syscall returns the length written, including the NUL.
                let len = self.cwd.len() as u64 + 1;
                if a[1] < len {
                    -ERANGE
                } else {
                    mem.write_bytes(a[0], self.cwd.as_bytes());
                    mem.write_u8(a[0].wrapping_add(len - 1), 0);
                    len as i64
                }
            }
            SET_TID_ADDRESS | GETPID | GETTID => PID as i64,
            GETPPID => 1,
            GETUID | GETEUID | GETGID | GETEGID => 1000,
            RT_SIGACTION => {
                let (sig, words) = (a[0], self.sigaction_words());
                if a[3] != 8 || sig == 0 || sig > 64 || (a[1] != 0 && (sig == SIGKILL || sig == SIGSTOP)) {
                    -EINVAL
                } else {
                    if a[2] != 0 {
                        let old = self.sigact[sig as usize];
                        for (k, w) in old.iter().take(words).enumerate() {
                            mem.write_u64(a[2].wrapping_add(8 * k as u64), *w);
                        }
                    }
                    if a[1] != 0 {
                        let mut act = [0u64; 4];
                        for (k, w) in act.iter_mut().take(words).enumerate() {
                            *w = mem.read_u64(a[1].wrapping_add(8 * k as u64));
                        }
                        self.sigact[sig as usize] = act;
                        if act[0] == SIG_IGN {
                            self.sigpending &= !(1 << (sig - 1));
                        }
                    }
                    0
                }
            }
            RT_SIGPROCMASK => {
                if a[3] != 8 || (a[1] != 0 && a[0] > 2) {
                    -EINVAL
                } else {
                    if a[2] != 0 {
                        mem.write_u64(a[2], self.sigmask);
                    }
                    if a[1] != 0 {
                        let set = mem.read_u64(a[1]);
                        self.sigmask = match a[0] {
                            0 => self.sigmask | set,
                            1 => self.sigmask & !set,
                            _ => set,
                        } & !(1 << (SIGKILL - 1) | 1 << (SIGSTOP - 1));
                        if let Some(exit) = self.deliver_pending() {
                            return exit;
                        }
                    }
                    0
                }
            }
            RT_SIGPENDING => {
                // Pending signals are the blocked ones (others were acted on).
                if a[1] > 8 {
                    -EINVAL
                } else {
                    let set = (self.sigpending & self.sigmask).to_le_bytes();
                    mem.write_bytes(a[0], &set[..a[1] as usize]);
                    0
                }
            }
            KILL | TKILL | TGKILL => {
                let (target, sig) = match num {
                    TGKILL => (if a[0] as i64 == PID as i64 { a[1] } else { u64::MAX }, a[2]),
                    TKILL => (a[0], a[1]),
                    // kill: this process, its group (0) or every process (-1).
                    _ => (if matches!(a[0] as i64, 0 | -1) { PID } else { a[0] }, a[1]),
                };
                // The process, or (tkill, tgkill) one of its threads.
                let thread = num != KILL && self.threads.as_ref().is_some_and(|t| t.is_live_thread(target));
                if sig > 64 {
                    -EINVAL
                } else if target != PID && !thread {
                    -ESRCH
                } else if sig == 0 {
                    0
                } else {
                    match self.send_signal(sig) {
                        Some(exit) => return exit,
                        None => 0,
                    }
                }
            }
            SET_ROBUST_LIST | SCHED_YIELD | MPROTECT | FUTEX => 0,
            MADVISE => {
                const MADV_DONTNEED: u64 = 4;
                if a[0] & (PAGE - 1) != 0 {
                    -EINVAL
                } else {
                    // Private anonymous pages read as zero after MADV_DONTNEED.
                    if a[2] == MADV_DONTNEED {
                        if let Some(len) = page_up(a[1]) {
                            mem.unmap_range(a[0], len);
                        }
                    }
                    0
                }
            }
            CLOCK_GETTIME | CLOCK_GETRES => {
                // Simulated time (see `crate::guest_time`). CPU-time clocks
                // (2, 3 and the negative per-process/thread ids) exclude
                // time slept.
                let id = a[0] as i32;
                if id == 10 || id > 11 {
                    -EINVAL
                } else if num == CLOCK_GETRES {
                    if a[1] != 0 {
                        mem.write_u64(a[1], 0);
                        mem.write_u64(a[1].wrapping_add(8), 1);
                    }
                    0
                } else if a[1] == 0 {
                    -EFAULT
                } else {
                    let t = if id < 0 || id == 2 || id == 3 { self.cpu_ns(instret) } else { self.now_ns(instret) };
                    mem.write_u64(a[1], t / NS);
                    mem.write_u64(a[1].wrapping_add(8), t % NS);
                    0
                }
            }
            GETTIMEOFDAY => {
                let t = self.now_ns(instret);
                if a[0] != 0 {
                    mem.write_u64(a[0], t / NS);
                    mem.write_u64(a[0].wrapping_add(8), (t / 1000) % 1_000_000);
                }
                if a[1] != 0 {
                    mem.write_u64(a[1], 0); // struct timezone: UTC, no DST
                }
                0
            }
            CLOCK_NANOSLEEP | NANOSLEEP => {
                // Sleeping advances the wall clocks by the time requested.
                let (id, flags, req) = if num == NANOSLEEP { (1, 0, a[0]) } else { (a[0] as i32, a[1], a[2]) };
                let (sec, nsec) = (mem.read_u64(req) as i64, mem.read_u64(req.wrapping_add(8)));
                if id == 10 || id > 11 || id == 3 || sec < 0 || nsec >= NS {
                    -EINVAL
                } else if id < 0 || id == 2 {
                    0 // a CPU-time sleep: the wall clocks do not move
                } else {
                    let t = (sec as u64).saturating_mul(NS).saturating_add(nsec);
                    let now = self.now_ns(instret);
                    let d = if flags & TIMER_ABSTIME != 0 { t.saturating_sub(now) } else { t };
                    self.slept_ns = self.slept_ns.saturating_add(d).min(i64::MAX as u64);
                    0
                }
            }
            TIMES => {
                // Clock ticks at 100 Hz; all time is user time of this process.
                let ticks = self.cpu_ns(instret) / 10_000_000;
                if a[0] != 0 {
                    let mut b = [0u8; 32]; // struct tms: utime, stime, cutime, cstime
                    b[..8].copy_from_slice(&ticks.to_le_bytes());
                    mem.write_bytes(a[0], &b);
                }
                (self.now_ns(instret) / 10_000_000) as i64
            }
            SCHED_GETAFFINITY => {
                // One CPU: the mask is one long with bit 0 set.
                if a[0] != 0 && a[0] != PID {
                    -ESRCH
                } else if a[1] < 8 || a[1] & 7 != 0 {
                    -EINVAL
                } else {
                    mem.write_u64(a[2], 1);
                    8
                }
            }
            SCHED_SETAFFINITY => {
                // One CPU: a mask must include it.
                if a[0] != 0 && a[0] != PID {
                    -ESRCH
                } else if a[1] == 0 || mem.read_u8(a[2]) & 1 == 0 {
                    -EINVAL
                } else {
                    0
                }
            }
            GETCPU => {
                // getcpu(cpu, node, cache): CPU 0 of node 0.
                for p in [a[0], a[1]] {
                    if p != 0 {
                        mem.write_u32(p, 0);
                    }
                }
                0
            }
            // Every thread uses the default time-sharing policy (SCHED_OTHER,
            // priority 0); real-time policies need privileges.
            SCHED_GETSCHEDULER | SCHED_GETPARAM | SCHED_SETSCHEDULER | SCHED_SETPARAM
                if a[0] != 0 && a[0] != PID && !self.threads.as_ref().is_some_and(|t| t.is_live_thread(a[0])) =>
            {
                -ESRCH
            }
            SCHED_GETSCHEDULER => 0,
            SCHED_GETPARAM => {
                if a[1] == 0 {
                    -EINVAL
                } else {
                    mem.write_u32(a[1], 0);
                    0
                }
            }
            SCHED_SETSCHEDULER | SCHED_SETPARAM => {
                let (policy, param) = if num == SCHED_SETSCHEDULER { (a[1] & 0xff, a[2]) } else { (0, a[1]) };
                if param == 0 {
                    -EINVAL
                } else if policy != 0 || mem.read_u32(param) != 0 {
                    -1 // EPERM
                } else {
                    0
                }
            }
            SCHED_GET_PRIORITY_MAX | SCHED_GET_PRIORITY_MIN => match a[0] {
                1 | 2 => {
                    if num == SCHED_GET_PRIORITY_MAX {
                        99
                    } else {
                        1
                    }
                }
                0 | 3 | 5 => 0, // SCHED_OTHER, SCHED_BATCH, SCHED_IDLE
                _ => -EINVAL,
            },
            // Restartable sequences are optional: glibc and others fall back
            // when the kernel lacks them, so this is not an unknown call.
            RSEQ => -ENOSYS,
            // membarrier: MEMBARRIER_CMD_QUERY reports no commands (callers
            // fall back to their own fences); the others are not available.
            MEMBARRIER => {
                if a[0] == 0 {
                    0
                } else {
                    -EINVAL
                }
            }
            UNAME => {
                let fields = ["Linux", "simpipe", "6.1.0-simpipe", "#1 SMP", "riscv64", ""];
                for (i, f) in fields.iter().enumerate() {
                    let mut b = [0u8; 65];
                    b[..f.len()].copy_from_slice(f.as_bytes());
                    mem.write_bytes(a[0].wrapping_add(i as u64 * 65), &b);
                }
                0
            }
            GETRLIMIT | PRLIMIT64 => {
                // getrlimit(resource, old) / prlimit64(pid, resource, new, old).
                let (res, out) = if num == PRLIMIT64 { (a[1], a[3]) } else { (a[0], a[1]) };
                if num == PRLIMIT64 && a[0] != 0 && a[0] != PID {
                    -ESRCH
                } else if res >= 16 {
                    -EINVAL
                } else {
                    // The stack and descriptor limits are real; nothing else is limited.
                    let lim = match res {
                        3 => (STACK_SIZE, u64::MAX), // RLIMIT_STACK
                        7 => (MAX_FD, MAX_FD),       // RLIMIT_NOFILE
                        _ => (u64::MAX, u64::MAX),
                    };
                    if out != 0 {
                        mem.write_u64(out, lim.0);
                        mem.write_u64(out.wrapping_add(8), lim.1);
                    }
                    0
                }
            }
            SYSINFO => {
                // struct sysinfo (64-bit): uptime@0, loads[3]@8, totalram@32,
                // freeram@40, ..., procs(u16)@80, ..., mem_unit(u32)@104.
                let mut b = [0u8; 112];
                b[0..8].copy_from_slice(&(self.now_ns(instret) / NS).to_le_bytes());
                b[32..40].copy_from_slice(&(1u64 << 32).to_le_bytes());
                b[40..48].copy_from_slice(&(1u64 << 31).to_le_bytes());
                b[80..82].copy_from_slice(&1u16.to_le_bytes());
                b[104..108].copy_from_slice(&1u32.to_le_bytes());
                mem.write_bytes(a[0], &b);
                0
            }
            BRK => {
                // brk(0) and failures return the current break.
                if a[0] < self.brk_base || a[0] > self.brk_base + (1 << 34) {
                    self.brk as i64
                } else {
                    // Memory released by shrinking reads as zero when regrown.
                    let (new_end, old_end) = (page_up(a[0]).unwrap_or(0), page_up(self.brk).unwrap_or(0));
                    if new_end < old_end {
                        mem.unmap_range(new_end, old_end - new_end);
                        mem.unmap_region(new_end, old_end - new_end);
                    } else {
                        mem.map_region(self.brk_base, new_end - self.brk_base);
                    }
                    self.brk = a[0];
                    self.brk as i64
                }
            }
            MMAP => {
                let flags = a[3];
                const MAP_FIXED: u64 = 0x10;
                const MAP_ANON: u64 = 0x20;
                let map_err = if flags & MAP_ANON == 0 { self.map_check(a[4], a[2], flags) } else { 0 };
                match page_up(a[1]) {
                    _ if a[1] == 0 => -EINVAL,
                    None => -ENOMEM,
                    Some(len) if len > 1 << 46 => -ENOMEM,
                    Some(_)
                        if flags & MAP_ANON == 0
                            && !matches!(self.fds.get(&a[4]), Some(Fd::File { .. } | Fd::Zero)) =>
                    {
                        -EBADF
                    }
                    Some(_) if flags & MAP_ANON == 0 && a[5] & (PAGE - 1) != 0 => -EINVAL,
                    Some(_) if map_err != 0 => map_err,
                    Some(len) => {
                        let addr = if flags & MAP_FIXED != 0 {
                            if a[0] & (PAGE - 1) != 0 || a[0].checked_add(len).is_none() {
                                return SysOutcome::Ret(-EINVAL);
                            }
                            // Replaces whatever was mapped there with zero pages.
                            mem.unmap_range(a[0], len);
                            self.mmap_claim(a[0], len);
                            a[0]
                        } else {
                            // Ranges handed out again were unmapped (zeroed) by munmap.
                            match self.mmap_alloc(len) {
                                Some(a) => a,
                                None => return SysOutcome::Ret(-ENOMEM),
                            }
                        };
                        mem.map_region(addr, len);
                        // A file mapping is a private copy of the file's pages.
                        if let (0, Some(&Fd::File { ofd })) = (flags & MAP_ANON, self.fds.get(&a[4])) {
                            let data = self.fs.map_data(ofd).unwrap_or_default();
                            let off = (a[5] as usize).min(data.len());
                            let n = (a[1] as usize).min(data.len() - off);
                            mem.write_bytes(addr, &data[off..off + n]);
                        }
                        addr as i64
                    }
                }
            }
            MUNMAP => {
                if a[0] & (PAGE - 1) != 0 || a[1] == 0 {
                    -EINVAL
                } else {
                    match page_up(a[1]).and_then(|l| a[0].checked_add(l).map(|_| l)) {
                        None => -EINVAL,
                        Some(len) => {
                            mem.unmap_range(a[0], len);
                            mem.unmap_region(a[0], len);
                            self.mmap_free_range(a[0], len);
                            0
                        }
                    }
                }
            }
            MREMAP => -ENOMEM,
            GETRANDOM => {
                let n = a[1].min(1 << 16);
                for i in 0..n {
                    let r = self.next_rand() as u8;
                    mem.write_u8(a[0].wrapping_add(i), r);
                }
                n as i64
            }
            SIMPIPE_ROI => {
                self.roi_events.push((instret, a[0] != 0));
                self.roi_marks.push((self.clock.cycles(instret), a[0] != 0, self.clock.is_timed()));
                0
            }
            RISCV_FLUSH_ICACHE => 0, // the frontend drops its decode cache
            CLONE | CLONE3 => {
                // Threads need a multithreaded process (`sim.multithreaded`).
                let isa_num = match (self.abi, num) {
                    (Abi::X86_64, CLONE) => 56,
                    _ => num,
                };
                self.note_unknown(isa_num);
                -ENOSYS
            }
            _ => {
                self.note_unknown(num);
                -ENOSYS
            }
        };
        SysOutcome::Ret(ret)
    }

    /// Copy up to `len` bytes of the remaining stdin to `addr`; returns the count.
    fn read_stdin(&mut self, mem: &mut GuestMemory, addr: u64, len: u64) -> u64 {
        let n = (len.min(MAX_IO) as usize).min(self.stdin.len() - self.stdin_pos);
        mem.write_bytes(addr, &self.stdin[self.stdin_pos..self.stdin_pos + n]);
        self.stdin_pos += n;
        n as u64
    }
}

/// The descriptor arguments of `num` (asm-generic numbers) truncated to the
/// C `int` they are, as the Linux kernel does: the upper half of the
/// register is ignored, so `AT_FDCWD` passed zero-extended (0xffff_ff9c, as
/// x86-64 glibc does) still means the current directory.
fn int_fd_args(num: u64, mut a: [u64; 6]) -> [u64; 6] {
    use nr::*;
    let slots: &[usize] = match num {
        READ | WRITE | READV | WRITEV | PREAD64 | PWRITE64 | PREADV | PWRITEV | CLOSE | LSEEK | FSTAT | FSYNC
        | FDATASYNC | FTRUNCATE | FCHMOD | FCNTL | IOCTL | DUP | GETDENTS64 | OPENAT | FACCESSAT | FACCESSAT2
        | NEWFSTATAT | STATX | READLINKAT | MKDIRAT | UNLINKAT | FCHMODAT => &[0],
        DUP3 => &[0, 1],
        RENAMEAT2 => &[0, 2],
        MMAP => &[4],
        _ => &[],
    };
    for &i in slots {
        a[i] = a[i] as u32 as i32 as i64 as u64;
    }
    a
}

#[cfg(test)]
mod tests {
    use super::nr::*;
    use super::*;

    fn call(env: &mut LinuxEnv, mem: &mut GuestMemory, num: u64, a: &[u64]) -> i64 {
        let mut args = [0u64; 6];
        args[..a.len()].copy_from_slice(a);
        match env.syscall(num, args, mem, 123_456_789_012) {
            SysOutcome::Ret(v) => v,
            SysOutcome::Exit(c) => panic!("unexpected exit {c}"),
        }
    }

    #[test]
    fn readv_scatters_stdin() {
        let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
        env.stdin = b"hello world".to_vec();
        // iovecs at 0x1000: {0x2000, 4}, {0x3000, 100}
        mem.write_u64(0x1000, 0x2000);
        mem.write_u64(0x1008, 4);
        mem.write_u64(0x1010, 0x3000);
        mem.write_u64(0x1018, 100);
        assert_eq!(call(&mut env, &mut mem, READV, &[0, 0x1000, 2]), 11);
        let mut b = [0u8; 7];
        mem.read_bytes(0x3000, &mut b);
        assert_eq!((mem.read_u32(0x2000), &b), (u32::from_le_bytes(*b"hell"), b"o world"));
        assert_eq!(call(&mut env, &mut mem, READV, &[0, 0x1000, 2]), 0); // EOF
        assert_eq!(call(&mut env, &mut mem, READV, &[5, 0x1000, 2]), -EBADF);
        assert_eq!(call(&mut env, &mut mem, READ, &[3, 0x1000, 2]), -EBADF);
        assert_eq!(call(&mut env, &mut mem, READV, &[0, 0x1000, 2000]), -EINVAL);
    }

    #[test]
    fn write_returns_bytes_written() {
        let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
        assert_eq!(call(&mut env, &mut mem, WRITE, &[1, 0x1000, 5]), 5);
        // Larger than one transfer: a partial write reports what was written.
        assert_eq!(call(&mut env, &mut mem, WRITE, &[1, 0x1000, MAX_IO + 10]), MAX_IO as i64);
        assert_eq!(env.stdout.len() as u64, 5 + MAX_IO);
        assert_eq!(call(&mut env, &mut mem, WRITE, &[7, 0x1000, 5]), -EBADF);
        assert_eq!(call(&mut env, &mut mem, WRITEV, &[1, 0x1000, 1025]), -EINVAL);
    }

    #[test]
    fn brk_semantics() {
        let base = 0x10_0000;
        let (mut env, mut mem) = (LinuxEnv::new(base), GuestMemory::new());
        assert_eq!(call(&mut env, &mut mem, BRK, &[0]), base as i64);
        assert_eq!(call(&mut env, &mut mem, BRK, &[base + 0x5000]), (base + 0x5000) as i64);
        // Failure returns the current break, not -errno.
        assert_eq!(call(&mut env, &mut mem, BRK, &[base - 0x1000]), (base + 0x5000) as i64);
        assert_eq!(call(&mut env, &mut mem, BRK, &[1 << 62]), (base + 0x5000) as i64);
        // Shrink and regrow: the released memory reads as zero.
        mem.write_u64(base + 0x3000, 0xdead);
        call(&mut env, &mut mem, BRK, &[base + 0x1000]);
        call(&mut env, &mut mem, BRK, &[base + 0x5000]);
        assert_eq!(mem.read_u64(base + 0x3000), 0);
    }

    #[test]
    fn mmap_munmap() {
        let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
        const ANON: u64 = 0x22; // MAP_PRIVATE | MAP_ANONYMOUS
        const FIXED: u64 = 0x10;
        let m = |env: &mut LinuxEnv, mem: &mut GuestMemory, addr: u64, len: u64, flags: u64| {
            call(env, mem, MMAP, &[addr, len, 3, flags, u64::MAX, 0])
        };
        assert_eq!(m(&mut env, &mut mem, 0, 0, ANON), -EINVAL);
        assert_eq!(m(&mut env, &mut mem, 0, 4096, 0x2), -EBADF); // file mapping
        let a = m(&mut env, &mut mem, 0, 10, ANON) as u64;
        assert_eq!(a & 0xfff, 0);
        let b = m(&mut env, &mut mem, 0, 3 * 4096, ANON) as u64;
        assert!(b >= a + 4096);
        mem.write_u64(b + 8, 0x1234);
        // munmap + MAP_FIXED over the same range gives zeroed memory.
        assert_eq!(call(&mut env, &mut mem, MUNMAP, &[b, 3 * 4096]), 0);
        assert_eq!(m(&mut env, &mut mem, b, 4096, ANON | FIXED), b as i64);
        assert_eq!(mem.read_u64(b + 8), 0);
        // MAP_FIXED replaces live contents too.
        mem.write_u64(b + 16, 7);
        assert_eq!(m(&mut env, &mut mem, b, 4096, ANON | FIXED), b as i64);
        assert_eq!(mem.read_u64(b + 16), 0);
        assert_eq!(m(&mut env, &mut mem, b + 1, 4096, ANON | FIXED), -EINVAL);
        // The rest of the unmapped range is reused by later mappings.
        let c = m(&mut env, &mut mem, 0, 2 * 4096, ANON) as u64;
        assert_eq!(c, b + 4096);
        assert_eq!(call(&mut env, &mut mem, MUNMAP, &[c + 1, 4096]), -EINVAL);
        assert_eq!(call(&mut env, &mut mem, MUNMAP, &[c, 0]), -EINVAL);
        // Repeated large map/unmap does not grow the address space.
        let top = env.mmap_top;
        for _ in 0..50 {
            let x = m(&mut env, &mut mem, 0, 16 << 20, ANON) as u64;
            mem.write_u64(x + (8 << 20), 1);
            call(&mut env, &mut mem, MUNMAP, &[x, 16 << 20]);
        }
        assert_eq!(env.mmap_top, top);
        assert!(mem.num_pages() < 8);
    }

    #[test]
    fn time_and_info_structs() {
        let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
        // instret = 123456789012 -> 123.456789012 s, deterministic.
        assert_eq!(call(&mut env, &mut mem, CLOCK_GETTIME, &[1, 0x1000]), 0);
        assert_eq!((mem.read_u64(0x1000), mem.read_u64(0x1008)), (123, 456_789_012));
        assert_eq!(call(&mut env, &mut mem, CLOCK_GETTIME, &[1, 0]), -EFAULT);
        assert_eq!(call(&mut env, &mut mem, GETTIMEOFDAY, &[0x1100, 0]), 0);
        assert_eq!((mem.read_u64(0x1100), mem.read_u64(0x1108)), (123, 456_789));
        assert_eq!(call(&mut env, &mut mem, GETTIMEOFDAY, &[0, 0]), 0);
        assert!(!mem.is_mapped(0));
        assert_eq!(call(&mut env, &mut mem, TIMES, &[0x1200]), 12_345);
        assert_eq!(mem.read_u64(0x1200), 12_345);
        assert_eq!(call(&mut env, &mut mem, SYSINFO, &[0x1300]), 0);
        assert_eq!(mem.read_u64(0x1300 + 8), 0); // loads[0]
        assert_eq!(mem.read_u64(0x1300 + 32), 1 << 32); // totalram
        assert_eq!(mem.read_u32(0x1300 + 104), 1); // mem_unit
    }

    #[test]
    fn unknown_syscalls_are_counted() {
        let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
        assert_eq!(call(&mut env, &mut mem, 4242, &[]), -ENOSYS);
        assert_eq!(call(&mut env, &mut mem, 4242, &[]), -ENOSYS);
        assert_eq!(env.take_strict_error(), None);
        env.set_strict(true);
        assert_eq!(call(&mut env, &mut mem, 77, &[]), -ENOSYS);
        assert_eq!(env.take_strict_error().as_deref(), Some("syscall 77"));
        assert_eq!(env.take_strict_error(), None);
        assert_eq!(env.unknown_syscalls().iter().map(|(&k, &v)| (k, v)).collect::<Vec<_>>(), vec![(77, 1), (4242, 2)]);
        assert_eq!(call(&mut env, &mut mem, RISCV_FLUSH_ICACHE, &[0, 0, 0]), 0);
    }

    #[test]
    fn getcwd_returns_length_and_checks_size() {
        let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
        mem.write_u64(0x1000, u64::MAX);
        // Too small a buffer: ERANGE, and nothing is written.
        assert_eq!(call(&mut env, &mut mem, GETCWD, &[0x1000, 1]), -ERANGE);
        assert_eq!(mem.read_u64(0x1000), u64::MAX);
        // The raw syscall returns the length including the terminating NUL.
        assert_eq!(call(&mut env, &mut mem, GETCWD, &[0x1000, 64]), 2);
        assert_eq!(mem.read_u16(0x1000), u16::from_le_bytes(*b"/\0"));
    }

    #[test]
    fn exit_and_exit_group() {
        let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
        assert_eq!(env.syscall(EXIT, [0x1_0000_0003, 0, 0, 0, 0, 0], &mut mem, 0), SysOutcome::Exit(3));
        assert_eq!(env.syscall(EXIT_GROUP, [u64::MAX, 0, 0, 0, 0, 0], &mut mem, 0), SysOutcome::Exit(-1));
    }

    fn exit_of(env: &mut LinuxEnv, mem: &mut GuestMemory, num: u64, a: &[u64]) -> SysOutcome {
        let mut args = [0u64; 6];
        args[..a.len()].copy_from_slice(a);
        env.syscall(num, args, mem, 0)
    }

    #[test]
    fn descriptor_table() {
        let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
        // dup returns the lowest free descriptor, which then writes to stdout.
        assert_eq!(call(&mut env, &mut mem, DUP, &[1]), 3);
        mem.write_bytes(0x1000, b"hi");
        assert_eq!(call(&mut env, &mut mem, WRITE, &[3, 0x1000, 2]), 2);
        assert_eq!(&env.stdout[..], b"hi");
        assert_eq!(call(&mut env, &mut mem, CLOSE, &[3]), 0);
        assert_eq!(call(&mut env, &mut mem, CLOSE, &[3]), -EBADF);
        assert_eq!(call(&mut env, &mut mem, WRITE, &[3, 0x1000, 2]), -EBADF);
        assert_eq!(call(&mut env, &mut mem, DUP, &[9]), -EBADF);
        // dup3 onto a chosen descriptor; equal descriptors are invalid.
        assert_eq!(call(&mut env, &mut mem, DUP3, &[2, 7, 0]), 7);
        assert_eq!(call(&mut env, &mut mem, DUP3, &[2, 2, 0]), -EINVAL);
        assert_eq!(call(&mut env, &mut mem, DUP3, &[2, 2, u64::MAX]), 2, "dup2");
        // fcntl: F_DUPFD at or above the argument, F_GETFL access modes.
        assert_eq!(call(&mut env, &mut mem, FCNTL, &[1, 0, 10]), 10);
        assert_eq!(call(&mut env, &mut mem, FCNTL, &[1, 3, 0]), 1);
        assert_eq!(call(&mut env, &mut mem, FCNTL, &[0, 3, 0]), 0);
        assert_eq!(call(&mut env, &mut mem, FCNTL, &[42, 1, 0]), -EBADF);
        // After closing stdout, writes and fstat fail; reads need stdin.
        assert_eq!(call(&mut env, &mut mem, CLOSE, &[1]), 0);
        assert_eq!(call(&mut env, &mut mem, WRITE, &[1, 0x1000, 2]), -EBADF);
        assert_eq!(call(&mut env, &mut mem, FSTAT, &[1, 0x2000]), -EBADF);
        assert_eq!(call(&mut env, &mut mem, READ, &[2, 0x1000, 2]), -EBADF);
        assert_eq!(call(&mut env, &mut mem, LSEEK, &[0, 0, 1]), -ESPIPE);
        assert_eq!(call(&mut env, &mut mem, LSEEK, &[1, 0, 1]), -EBADF);
        assert_eq!(call(&mut env, &mut mem, IOCTL, &[1, 0x5401, 0]), -EBADF);
        assert_eq!(call(&mut env, &mut mem, IOCTL, &[2, 0x5401, 0]), -ENOTTY);
    }

    #[test]
    fn stat_layouts_follow_the_abi() {
        let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
        assert_eq!(call(&mut env, &mut mem, FSTAT, &[1, 0x2000]), 0);
        assert_eq!(mem.read_u32(0x2000 + 16), 0o020620, "generic st_mode");
        // newfstatat(fd, "", AT_EMPTY_PATH) is fstat.
        mem.write_u8(0x3000, 0);
        assert_eq!(call(&mut env, &mut mem, NEWFSTATAT, &[2, 0x3000, 0x4000, AT_EMPTY_PATH]), 0);
        assert_eq!(mem.read_u32(0x4000 + 16), 0o020620);
        assert_eq!(call(&mut env, &mut mem, NEWFSTATAT, &[5, 0x3000, 0x4000, AT_EMPTY_PATH]), -EBADF);
        env.set_abi(Abi::X86_64);
        assert_eq!(call(&mut env, &mut mem, FSTAT, &[0, 0x5000]), 0);
        assert_eq!(mem.read_u32(0x5000 + 24), 0o020620, "x86-64 st_mode");
        assert_eq!(mem.read_u64(0x5000 + 16), 1, "x86-64 st_nlink");
    }

    #[test]
    fn signal_actions_mask_and_default_termination() {
        let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
        // Install a handler for SIGUSR1 (10) and read it back with the old action.
        mem.write_u64(0x1000, 0x40_1234);
        mem.write_u64(0x1008, 0x4000_0000);
        mem.write_u64(0x1010, 0x55);
        assert_eq!(call(&mut env, &mut mem, RT_SIGACTION, &[10, 0x1000, 0, 8]), 0);
        assert_eq!(call(&mut env, &mut mem, RT_SIGACTION, &[10, 0, 0x2000, 8]), 0);
        assert_eq!((mem.read_u64(0x2000), mem.read_u64(0x2008), mem.read_u64(0x2010)), (0x40_1234, 0x4000_0000, 0x55));
        assert_eq!(call(&mut env, &mut mem, RT_SIGACTION, &[9, 0x1000, 0, 8]), -EINVAL, "SIGKILL");
        assert_eq!(call(&mut env, &mut mem, RT_SIGACTION, &[10, 0x1000, 0, 4]), -EINVAL, "sigsetsize");
        // The mask is kept and reported; SIGKILL cannot be blocked.
        mem.write_u64(0x3000, 1 << 11 | 1 << 8);
        assert_eq!(call(&mut env, &mut mem, RT_SIGPROCMASK, &[0, 0x3000, 0, 8]), 0);
        assert_eq!(call(&mut env, &mut mem, RT_SIGPROCMASK, &[2, 0, 0x3008, 8]), 0);
        assert_eq!(mem.read_u64(0x3008), 1 << 11);
        assert_eq!(call(&mut env, &mut mem, RT_SIGPROCMASK, &[7, 0x3000, 0, 8]), -EINVAL);
        // Signal 0 probes; other processes do not exist.
        assert_eq!(call(&mut env, &mut mem, KILL, &[PID, 0]), 0);
        assert_eq!(call(&mut env, &mut mem, KILL, &[1234, 6]), -ESRCH);
        // Ignored by default (SIGCHLD) or by SIG_IGN: nothing happens.
        assert_eq!(call(&mut env, &mut mem, TKILL, &[PID, 17]), 0);
        mem.write_u64(0x1000, SIG_IGN);
        assert_eq!(call(&mut env, &mut mem, RT_SIGACTION, &[15, 0x1000, 0, 8]), 0);
        assert_eq!(call(&mut env, &mut mem, TGKILL, &[PID, PID, 15]), 0);
        // A blocked SIGABRT stays pending and terminates the program when
        // unblocked, with exit code 128 + 6 (musl's abort/raise sequence).
        mem.write_u64(0x3000, 1 << 5);
        assert_eq!(call(&mut env, &mut mem, RT_SIGPROCMASK, &[0, 0x3000, 0, 8]), 0);
        assert_eq!(call(&mut env, &mut mem, TKILL, &[PID, 6]), 0);
        assert_eq!(exit_of(&mut env, &mut mem, RT_SIGPROCMASK, &[1, 0x3000, 0, 8]), SysOutcome::Exit(134));
        // A signal caught by a handler cannot be delivered: reported, not ignored.
        let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
        mem.write_u64(0x1000, 0x40_1234);
        call(&mut env, &mut mem, RT_SIGACTION, &[10, 0x1000, 0, 8]);
        assert_eq!(call(&mut env, &mut mem, KILL, &[0, 10]), 0);
        assert_eq!(env.take_strict_error().as_deref(), Some("delivery of signal 10 to a handler"));
        // x86-64 struct sigaction has four words (sa_restorer).
        let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
        env.set_abi(Abi::X86_64);
        for k in 0..4 {
            mem.write_u64(0x1000 + 8 * k, k + 1);
        }
        call(&mut env, &mut mem, RT_SIGACTION, &[2, 0x1000, 0, 8]);
        call(&mut env, &mut mem, RT_SIGACTION, &[2, 0, 0x2000, 8]);
        assert_eq!(mem.read_u64(0x2018), 4);
    }

    #[test]
    fn sleeping_advances_the_clocks() {
        let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
        mem.write_u64(0x1000, 2);
        mem.write_u64(0x1008, 500);
        assert_eq!(call(&mut env, &mut mem, CLOCK_NANOSLEEP, &[1, 0, 0x1000, 0]), 0);
        assert_eq!(call(&mut env, &mut mem, NANOSLEEP, &[0x1000, 0]), 0);
        // instret 123456789012 + 2 * 2.0000005 s
        assert_eq!(call(&mut env, &mut mem, CLOCK_GETTIME, &[1, 0x2000]), 0);
        assert_eq!((mem.read_u64(0x2000), mem.read_u64(0x2008)), (127, 456_790_012));
        // CPU time does not include sleeping.
        assert_eq!(call(&mut env, &mut mem, CLOCK_GETTIME, &[2, 0x2000]), 0);
        assert_eq!(mem.read_u64(0x2000), 123);
        // An absolute deadline in the past does not move the clock.
        mem.write_u64(0x1000, 5);
        mem.write_u64(0x1008, 0);
        assert_eq!(call(&mut env, &mut mem, CLOCK_NANOSLEEP, &[1, TIMER_ABSTIME, 0x1000, 0]), 0);
        assert_eq!(env.now_ns(123_456_789_012), 123_456_789_012 + 4_000_001_000);
        // Invalid requests and clocks.
        mem.write_u64(0x1008, NS);
        assert_eq!(call(&mut env, &mut mem, NANOSLEEP, &[0x1000, 0]), -EINVAL);
        assert_eq!(call(&mut env, &mut mem, CLOCK_GETTIME, &[99, 0x2000]), -EINVAL);
        assert_eq!(call(&mut env, &mut mem, CLOCK_GETRES, &[1, 0x2000]), 0);
        assert_eq!((mem.read_u64(0x2000), mem.read_u64(0x2008)), (0, 1));
        // Sleeping "forever" saturates the clocks instead of overflowing
        // them (a panic in debug builds, time running backwards otherwise).
        mem.write_u64(0x1000, i64::MAX as u64);
        mem.write_u64(0x1008, 0);
        for _ in 0..2 {
            assert_eq!(call(&mut env, &mut mem, NANOSLEEP, &[0x1000, 0]), 0);
            assert_eq!(call(&mut env, &mut mem, CLOCK_GETTIME, &[0, 0x2000]), 0);
            assert_eq!(mem.read_u64(0x2000), i64::MAX as u64 / NS);
        }
    }

    #[test]
    fn affinity_and_madvise() {
        let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
        assert_eq!(call(&mut env, &mut mem, SCHED_GETAFFINITY, &[0, 128, 0x1000]), 8);
        assert_eq!(mem.read_u64(0x1000), 1);
        assert_eq!(call(&mut env, &mut mem, SCHED_GETAFFINITY, &[0, 4, 0x1000]), -EINVAL);
        mem.write_u64(0x5000, 7);
        assert_eq!(call(&mut env, &mut mem, MADVISE, &[0x5000, 4096, 4]), 0);
        assert_eq!(mem.read_u64(0x5000), 0, "MADV_DONTNEED zero-fills");
        mem.write_u64(0x5000, 7);
        assert_eq!(call(&mut env, &mut mem, MADVISE, &[0x5000, 4096, 8]), 0);
        assert_eq!(mem.read_u64(0x5000), 7, "MADV_FREE may keep the data");
        assert_eq!(call(&mut env, &mut mem, MADVISE, &[0x5001, 4096, 4]), -EINVAL);
    }

    #[test]
    fn auxv_reports_hwcap_clktck_and_execfn() {
        let mut mem = GuestMemory::new();
        let img = LoadedImage {
            isa: crate::types::Isa::Riscv,
            entry: 0x1_0000,
            phdr_addr: 0,
            phnum: 0,
            phentsize: 56,
            brk: 0x2_0000,
            symbols: Vec::new(),
            text_ranges: Vec::new(),
            tohost: None,
        };
        let sp = LinuxEnv::setup_stack(&mut mem, &img, &["prog".into()], &[]);
        let mut p = sp + 8 * 4; // argc, argv[0], NULL, (no env) NULL
        let mut aux = BTreeMap::new();
        loop {
            let (k, v) = (mem.read_u64(p), mem.read_u64(p + 8));
            if k == 0 {
                break;
            }
            aux.insert(k, v);
            p += 16;
        }
        assert_eq!(aux[&16], 0x0020_112d, "AT_HWCAP: IMAFDCV");
        assert_eq!(aux[&17], 100, "AT_CLKTCK");
        assert_eq!(aux[&23], 0, "AT_SECURE");
        assert_eq!(aux[&31], mem.read_u64(sp + 8), "AT_EXECFN is argv[0]");
    }

    #[test]
    fn strict_memory_enforces_the_reported_stack_limit() {
        use crate::mem::guest::MemFault;
        let img = LoadedImage {
            isa: crate::types::Isa::Riscv,
            entry: 0x1_0000,
            phdr_addr: 0,
            phnum: 0,
            phentsize: 56,
            brk: 0x2_0000,
            symbols: Vec::new(),
            text_ranges: Vec::new(),
            tohost: None,
        };
        let bottom = STACK_TOP - STACK_SIZE;
        // Without strict memory the stack may grow past the limit.
        let mut mem = GuestMemory::new();
        LinuxEnv::setup_stack(&mut mem, &img, &["prog".into()], &[]);
        mem.write_u64(bottom - 0x10_0000, 1);
        assert_eq!(mem.take_fault(), None);
        // With it, the last byte inside the limit is fine and the first one
        // below faults with a stack overflow.
        let mut mem = GuestMemory::new();
        LinuxEnv::setup_stack(&mut mem, &img, &["prog".into()], &[]);
        mem.set_strict(true);
        mem.write_u64(bottom, 2);
        assert_eq!((mem.take_fault(), mem.read_u64(bottom)), (None, 2));
        mem.write_u64(bottom - 8, 3);
        let fault = mem.take_fault();
        assert_eq!(fault, Some(MemFault::Unmapped { addr: bottom - 8, write: true }));
        let msg = fault.unwrap().error(0x1_0040).to_string();
        assert!(msg.contains("stack overflow") && msg.contains("8 MiB stack limit (RLIMIT_STACK)"), "{msg}");
        // Other wild accesses keep the plain message.
        let msg = MemFault::Unmapped { addr: 0x10, write: false }.error(0x1_0040).to_string();
        assert_eq!(msg, "memory fault: access to unmapped address 0x10 at pc 0x10040");
    }

    #[test]
    fn sha256_known_answers() {
        let hex = |d: [u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
        assert_eq!(hex(sha256(b"")), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(hex(sha256(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(
            hex(sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    fn put_str(mem: &mut GuestMemory, addr: u64, s: &str) -> u64 {
        mem.write_bytes(addr, s.as_bytes());
        mem.write_u8(addr + s.len() as u64, 0);
        addr
    }

    #[test]
    fn input_files_and_directories() {
        let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
        env.add_file("/data/in.txt", b"hello world\n".to_vec()).unwrap();
        env.add_file("data/sub/x.bin", vec![1, 2, 3]).unwrap();
        assert!(env.add_file("/dev/foo", vec![]).is_err());
        assert!(env.add_file("/data", vec![]).is_err(), "a directory");
        assert_eq!(env.files()[0].sha256, sha256(b"hello world\n"));
        let cwd = AT_FDCWD as u64;
        let p = put_str(&mut mem, 0x1000, "/data/./sub/../in.txt");
        let fd = call(&mut env, &mut mem, OPENAT, &[cwd, p, 0, 0]);
        assert_eq!(fd, 3);
        assert_eq!(call(&mut env, &mut mem, READ, &[3, 0x2000, 5]), 5);
        assert_eq!(call(&mut env, &mut mem, READ, &[3, 0x2005, 100]), 7);
        assert_eq!(call(&mut env, &mut mem, READ, &[3, 0x2005, 100]), 0, "end of file");
        let mut b = [0u8; 12];
        mem.read_bytes(0x2000, &mut b);
        assert_eq!(&b, b"hello world\n");
        assert_eq!(call(&mut env, &mut mem, PREAD64, &[3, 0x3000, 5, 6]), 5);
        assert_eq!(mem.read_u32(0x3000), u32::from_le_bytes(*b"worl"));
        assert_eq!(call(&mut env, &mut mem, LSEEK, &[3, (-2i64) as u64, 2]), 10);
        assert_eq!(call(&mut env, &mut mem, LSEEK, &[3, (-20i64) as u64, 1]), -EINVAL);
        assert_eq!(call(&mut env, &mut mem, FSTAT, &[3, 0x4000]), 0);
        assert_eq!((mem.read_u32(0x4000 + 16), mem.read_u64(0x4000 + 48)), (S_IFREG | 0o644, 12));
        assert_eq!(call(&mut env, &mut mem, WRITE, &[3, 0x2000, 1]), -EBADF, "opened read-only");
        let q = put_str(&mut mem, 0x1100, "/data/new");
        assert_eq!(call(&mut env, &mut mem, OPENAT, &[cwd, q, 0, 0]), -ENOENT);
        assert_eq!(call(&mut env, &mut mem, NEWFSTATAT, &[cwd, q, 0x4000, 0]), -ENOENT);
        assert_eq!(call(&mut env, &mut mem, FACCESSAT, &[cwd, p, 4]), 0);
        assert_eq!(call(&mut env, &mut mem, FACCESSAT, &[cwd, p, 2]), 0, "inputs are writable");
        assert_eq!(call(&mut env, &mut mem, FACCESSAT, &[cwd, p, 1]), -EACCES, "but not executable");
        // Directories: stat, listing, relative lookups and chdir.
        let d = put_str(&mut mem, 0x1200, "/data");
        assert_eq!(call(&mut env, &mut mem, NEWFSTATAT, &[cwd, d, 0x4000, 0]), 0);
        assert_eq!(mem.read_u32(0x4000 + 16), S_IFDIR | 0o755);
        let dfd = call(&mut env, &mut mem, OPENAT, &[cwd, d, 0o200000, 0]) as u64;
        let n = call(&mut env, &mut mem, GETDENTS64, &[dfd, 0x5000, 4096]) as u64;
        let mut names = Vec::new();
        let mut off = 0;
        while off < n {
            let reclen = mem.read_u16(0x5000 + off + 16) as u64;
            let mut name = Vec::new();
            let mut k = 19;
            while mem.read_u8(0x5000 + off + k) != 0 {
                name.push(mem.read_u8(0x5000 + off + k));
                k += 1;
            }
            names.push((String::from_utf8(name).unwrap(), mem.read_u8(0x5000 + off + 18)));
            off += reclen;
        }
        assert_eq!(names, [(".".into(), 4), ("..".into(), 4), ("in.txt".into(), 8), ("sub".into(), 4)]);
        assert_eq!(call(&mut env, &mut mem, GETDENTS64, &[dfd, 0x5000, 4096]), 0);
        let r = put_str(&mut mem, 0x1300, "sub/x.bin");
        let xfd = call(&mut env, &mut mem, OPENAT, &[dfd, r, 0, 0]) as u64;
        assert_eq!(call(&mut env, &mut mem, READ, &[xfd, 0x6000, 8]), 3);
        let s = put_str(&mut mem, 0x1400, "/data/sub");
        assert_eq!(call(&mut env, &mut mem, CHDIR, &[s]), 0);
        assert_eq!(call(&mut env, &mut mem, GETCWD, &[0x7000, 64]), 10);
        let x = put_str(&mut mem, 0x1500, "x.bin");
        assert!(call(&mut env, &mut mem, OPENAT, &[cwd, x, 0, 0]) > 0);
        // A private file mapping copies the file.
        let m = call(&mut env, &mut mem, MMAP, &[0, 4096, 1, 2, 3, 0]) as u64;
        assert_eq!(mem.read_u64(m), u64::from_le_bytes(*b"hello wo"));
        // Devices.
        let path = put_str(&mut mem, 0x1600, "/dev/null");
        let null = call(&mut env, &mut mem, OPENAT, &[cwd, path, 2, 0]) as u64;
        assert_eq!(call(&mut env, &mut mem, WRITE, &[null, 0x2000, 7]), 7);
        assert_eq!(call(&mut env, &mut mem, READ, &[null, 0x2000, 7]), 0);
        let path = put_str(&mut mem, 0x1700, "/dev/zero");
        let zero = call(&mut env, &mut mem, OPENAT, &[cwd, path, 0, 0]) as u64;
        assert_eq!(call(&mut env, &mut mem, READ, &[zero, 0x2000, 8]), 8);
        assert_eq!(mem.read_u64(0x2000), 0);
        let path = put_str(&mut mem, 0x1800, "/dev/urandom");
        let ur = call(&mut env, &mut mem, OPENAT, &[cwd, path, 0, 0]) as u64;
        assert_eq!(call(&mut env, &mut mem, READ, &[ur, 0x2000, 8]), 8);
        assert_ne!(mem.read_u64(0x2000), 0);
    }

    /// Names listed by getdents64 on directory `path`.
    fn dir_names(env: &mut LinuxEnv, mem: &mut GuestMemory, path: &str) -> Vec<String> {
        let p = put_str(mem, 0xd000, path);
        let fd = call(env, mem, OPENAT, &[AT_FDCWD as u64, p, 0o200000, 0]) as u64;
        let n = call(env, mem, GETDENTS64, &[fd, 0xd100, 4096]) as u64;
        let (mut off, mut names) = (0, Vec::new());
        while off < n {
            let mut name = Vec::new();
            let mut k = 19;
            while mem.read_u8(0xd100 + off + k) != 0 {
                name.push(mem.read_u8(0xd100 + off + k));
                k += 1;
            }
            names.push(String::from_utf8(name).unwrap());
            off += mem.read_u16(0xd100 + off + 16) as u64;
        }
        assert_eq!(call(env, mem, CLOSE, &[fd]), 0);
        names
    }

    /// `st_size` and `st_mode` of `path` (generic `struct stat`), or the error.
    fn size_mode(env: &mut LinuxEnv, mem: &mut GuestMemory, path: &str) -> Result<(u64, u32), i64> {
        let p = put_str(mem, 0xe000, path);
        match call(env, mem, NEWFSTATAT, &[AT_FDCWD as u64, p, 0xf000, 0]) {
            0 => Ok((mem.read_u64(0xf000 + 48), mem.read_u32(0xf000 + 16))),
            e => Err(e),
        }
    }

    fn bytes(mem: &mut GuestMemory, addr: u64, n: usize) -> Vec<u8> {
        let mut b = vec![0u8; n];
        mem.read_bytes(addr, &mut b);
        b
    }

    #[test]
    fn files_and_memory_share_the_memory_limit() {
        let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
        mem.set_max_pages(16); // 64 KiB in all
        let p = put_str(&mut mem, 0x1000, "/f"); // one page
        let fd = call(&mut env, &mut mem, OPENAT, &[AT_FDCWD as u64, p, 0o102, 0o644]) as u64; // O_RDWR|O_CREAT
                                                                                               // A size far beyond the limit is free: the file is sparse.
        assert_eq!(call(&mut env, &mut mem, FTRUNCATE, &[fd, 1 << 32]), 0);
        assert_eq!(call(&mut env, &mut mem, FTRUNCATE, &[fd, (1 << 32) + 1]), -27, "EFBIG");
        assert_eq!(mem.num_pages(), 1);
        // Writing holds memory: 15 pages are left for files.
        mem.write_bytes(0x2000, &[9; 4096]); // a second page
        assert_eq!(call(&mut env, &mut mem, PWRITE64, &[fd, 0x2000, 4096, 13 * 4096]), 4096);
        assert_eq!(env.fs().held(), 14 * 4096);
        assert_eq!(call(&mut env, &mut mem, PWRITE64, &[fd, 0x2000, 1, 14 * 4096]), -28, "ENOSPC");
        // What the files hold is reserved from the pages.
        mem.write_u8(0x9000, 1);
        assert!(mem.take_fault().is_some(), "no page left for memory");
        // Shrinking the file gives it back.
        assert_eq!(call(&mut env, &mut mem, FTRUNCATE, &[fd, 4096]), 0);
        mem.write_u8(0x9000, 1);
        assert!(mem.take_fault().is_none());
    }

    #[test]
    fn sparse_files_and_kept_output_survive_a_checkpoint() {
        let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
        env.add_file("/in", b"input".to_vec()).unwrap();
        let p = put_str(&mut mem, 0x1000, "/f");
        let fd = call(&mut env, &mut mem, OPENAT, &[AT_FDCWD as u64, p, 0o102, 0o644]) as u64;
        mem.write_bytes(0x2000, b"abc");
        assert_eq!(call(&mut env, &mut mem, PWRITE64, &[fd, 0x2000, 3, 100]), 3);
        assert_eq!(call(&mut env, &mut mem, FTRUNCATE, &[fd, 1 << 20]), 0);
        assert_eq!(call(&mut env, &mut mem, WRITE, &[1, 0x2000, 3]), 3);
        let mut e = crate::checkpoint::Enc::default();
        env.save_checkpoint(&mut e, 0);
        let back = LinuxEnv::restore_checkpoint(&mut crate::checkpoint::Dec::new(&e.buf), 0).unwrap();
        assert_eq!(back.written_files(), env.written_files());
        assert_eq!(back.written_files()[0].1.len(), 1 << 20);
        // The zeros come back sparse and the unchanged input shared.
        assert_eq!((back.fs().held(), env.fs().held()), (103, 103));
        assert_eq!(&back.stdout[..], b"abc");
    }

    #[test]
    fn writable_files() {
        let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
        env.add_file("/in/data.txt", b"input".to_vec()).unwrap();
        let cwd = AT_FDCWD as u64;
        let open = |env: &mut LinuxEnv, mem: &mut GuestMemory, path: &str, flags: u64, mode: u64| {
            let p = put_str(mem, 0x1000, path);
            call(env, mem, OPENAT, &[cwd, p, flags, mode])
        };
        let write = |env: &mut LinuxEnv, mem: &mut GuestMemory, fd: i64, data: &[u8]| {
            mem.write_bytes(0x2000, data);
            call(env, mem, WRITE, &[fd as u64, 0x2000, data.len() as u64])
        };
        // Create, write, read back through a second descriptor.
        let w = open(&mut env, &mut mem, "/out.txt", 0o1101, 0o666); // O_WRONLY|O_CREAT|O_TRUNC
        assert_eq!(w, 3);
        assert_eq!(write(&mut env, &mut mem, w, b"hello"), 5);
        assert_eq!(size_mode(&mut env, &mut mem, "/out.txt"), Ok((5, S_IFREG | 0o644)));
        assert_eq!(call(&mut env, &mut mem, READ, &[w as u64, 0x3000, 5]), -EBADF, "write-only");
        assert_eq!(call(&mut env, &mut mem, FCNTL, &[w as u64, 3, 0]), 1, "F_GETFL: O_WRONLY");
        let r = open(&mut env, &mut mem, "/out.txt", 0, 0);
        assert_eq!(call(&mut env, &mut mem, READ, &[r as u64, 0x3000, 100]), 5);
        assert_eq!(bytes(&mut mem, 0x3000, 5), b"hello");
        assert_eq!(write(&mut env, &mut mem, r, b"x"), -EBADF, "read-only");
        // lseek past the end, then a write leaves a zero-filled hole.
        assert_eq!(call(&mut env, &mut mem, LSEEK, &[w as u64, 8, 0]), 8);
        assert_eq!(write(&mut env, &mut mem, w, b"!"), 1);
        assert_eq!(call(&mut env, &mut mem, PREAD64, &[r as u64, 0x3000, 100, 0]), 9);
        assert_eq!(bytes(&mut mem, 0x3000, 9), b"hello\0\0\0!");
        assert_eq!(call(&mut env, &mut mem, LSEEK, &[r as u64, 0, 3]), 0, "SEEK_DATA");
        assert_eq!(call(&mut env, &mut mem, LSEEK, &[r as u64, 2, 4]), 9, "SEEK_HOLE: the end");
        assert_eq!(call(&mut env, &mut mem, LSEEK, &[r as u64, 9, 3]), -ENXIO);
        // pwrite does not move the offset; O_APPEND always writes at the end.
        mem.write_bytes(0x2000, b"HE");
        assert_eq!(call(&mut env, &mut mem, PWRITE64, &[w as u64, 0x2000, 2, 0]), 2);
        assert_eq!(call(&mut env, &mut mem, LSEEK, &[w as u64, 0, 1]), 9);
        assert_eq!(call(&mut env, &mut mem, PWRITE64, &[1, 0x2000, 2, 0]), -ESPIPE);
        let a = open(&mut env, &mut mem, "/out.txt", 0o2001, 0); // O_WRONLY|O_APPEND
        assert_eq!(call(&mut env, &mut mem, FCNTL, &[a as u64, 3, 0]), 0o2001);
        assert_eq!(write(&mut env, &mut mem, a, b"AB"), 2);
        // writev / pwritev / preadv on files.
        mem.write_bytes(0x2100, b"cdef");
        for (i, (base, len)) in [(0x2100u64, 2u64), (0x2102, 2)].iter().enumerate() {
            mem.write_u64(0x2200 + 16 * i as u64, *base);
            mem.write_u64(0x2208 + 16 * i as u64, *len);
        }
        assert_eq!(call(&mut env, &mut mem, WRITEV, &[a as u64, 0x2200, 2]), 4);
        assert_eq!(call(&mut env, &mut mem, PWRITEV, &[w as u64, 0x2200, 1, 5]), 2);
        mem.write_u64(0x2300, 0x3000);
        mem.write_u64(0x2308, 100);
        assert_eq!(call(&mut env, &mut mem, PREADV, &[r as u64, 0x2300, 1, 0]), 15);
        assert_eq!(bytes(&mut mem, 0x3000, 15), b"HEllocd\0!ABcdef");
        // A private mapping copies the current contents.
        let m = call(&mut env, &mut mem, MMAP, &[0, 4096, 1, 2, r as u64, 0]) as u64;
        assert_eq!(bytes(&mut mem, m, 15), b"HEllocd\0!ABcdef");
        assert_eq!(call(&mut env, &mut mem, MMAP, &[0, 4096, 1, 2, w as u64, 0]), -EACCES, "write-only");
        let rw = open(&mut env, &mut mem, "/out.txt", 2, 0);
        assert_eq!(call(&mut env, &mut mem, MMAP, &[0, 4096, 3, 1, rw as u64, 0]), -ENODEV, "shared, writable");
        assert_eq!(call(&mut env, &mut mem, MMAP, &[0, 4096, 3, 1, r as u64, 0]), -EACCES);
        // Truncation.
        assert_eq!(call(&mut env, &mut mem, FTRUNCATE, &[w as u64, 3]), 0);
        assert_eq!(size_mode(&mut env, &mut mem, "/out.txt").unwrap().0, 3);
        assert_eq!(call(&mut env, &mut mem, FTRUNCATE, &[r as u64, 0]), -EINVAL, "not open for writing");
        assert_eq!(call(&mut env, &mut mem, FTRUNCATE, &[w as u64, u64::MAX]), -EINVAL);
        let p = put_str(&mut mem, 0x1000, "/out.txt");
        assert_eq!(call(&mut env, &mut mem, TRUNCATE, &[p, 6]), 0);
        assert_eq!(call(&mut env, &mut mem, PREAD64, &[r as u64, 0x3000, 100, 0]), 6);
        assert_eq!(bytes(&mut mem, 0x3000, 6), b"HEl\0\0\0");
        let p = put_str(&mut mem, 0x1000, "/in");
        assert_eq!(call(&mut env, &mut mem, TRUNCATE, &[p, 0]), -EISDIR);
        let p = put_str(&mut mem, 0x1000, "/dev/null");
        assert_eq!(call(&mut env, &mut mem, TRUNCATE, &[p, 0]), -EINVAL);
        // O_EXCL, and O_TRUNC on open.
        assert_eq!(open(&mut env, &mut mem, "/out.txt", 0o301, 0o644), -EEXIST);
        let t = open(&mut env, &mut mem, "/out.txt", 0o1002, 0);
        assert_eq!(size_mode(&mut env, &mut mem, "/out.txt").unwrap().0, 0);
        assert_eq!(write(&mut env, &mut mem, t, b"final"), 5);
        assert_eq!(call(&mut env, &mut mem, FSYNC, &[t as u64]), 0);
        assert_eq!(call(&mut env, &mut mem, FDATASYNC, &[99]), -EBADF);
        // Directories: mkdirat, getdents64 listing created files, rmdir.
        let p = put_str(&mut mem, 0x1000, "/out");
        assert_eq!(call(&mut env, &mut mem, MKDIRAT, &[cwd, p, 0o777]), 0);
        assert_eq!(call(&mut env, &mut mem, MKDIRAT, &[cwd, p, 0o777]), -EEXIST);
        assert_eq!(size_mode(&mut env, &mut mem, "/out"), Ok((4096, S_IFDIR | 0o755)));
        let p = put_str(&mut mem, 0x1000, "/dev/new");
        assert_eq!(call(&mut env, &mut mem, MKDIRAT, &[cwd, p, 0o777]), -EACCES);
        let s = put_str(&mut mem, 0x1100, "/out");
        assert_eq!(call(&mut env, &mut mem, CHDIR, &[s]), 0);
        let f = open(&mut env, &mut mem, "b.txt", 0o101, 0o600);
        assert_eq!(write(&mut env, &mut mem, f, b"bee"), 3);
        assert!(open(&mut env, &mut mem, "a.txt", 0o101, 0o644) > 0);
        assert_eq!(dir_names(&mut env, &mut mem, "/out"), [".", "..", "a.txt", "b.txt"]);
        assert_eq!(dir_names(&mut env, &mut mem, "/"), [".", "..", "dev", "in", "out", "out.txt", "tmp"]);
        let p = put_str(&mut mem, 0x1000, "/out");
        assert_eq!(call(&mut env, &mut mem, UNLINKAT, &[cwd, p, 0x200]), -ENOTEMPTY);
        assert_eq!(call(&mut env, &mut mem, UNLINKAT, &[cwd, p, 0]), -EISDIR);
        let p = put_str(&mut mem, 0x1000, "/out/.");
        assert_eq!(call(&mut env, &mut mem, UNLINKAT, &[cwd, p, 0x200]), -EINVAL);
        let p = put_str(&mut mem, 0x1000, "/dev/null");
        assert_eq!(call(&mut env, &mut mem, UNLINKAT, &[cwd, p, 0]), -EACCES);
        assert_eq!(open(&mut env, &mut mem, "/dev/new", 0o101, 0o644), -EACCES);
        // Rename: replace, RENAME_NOREPLACE, errors.
        let (o, n) = (put_str(&mut mem, 0x1000, "a.txt"), put_str(&mut mem, 0x1100, "/out/b.txt"));
        assert_eq!(call(&mut env, &mut mem, RENAMEAT2, &[cwd, o, cwd, n, 1]), -EEXIST);
        assert_eq!(call(&mut env, &mut mem, RENAMEAT2, &[cwd, o, cwd, n, 0]), 0);
        assert_eq!(call(&mut env, &mut mem, RENAMEAT2, &[cwd, o, cwd, n, 0]), -ENOENT);
        assert_eq!(size_mode(&mut env, &mut mem, "/out/b.txt"), Ok((0, S_IFREG | 0o644)));
        // The replaced file is still open: its descriptor keeps working.
        assert_eq!(call(&mut env, &mut mem, PREAD64, &[f as u64, 0x3000, 10, 0]), -EBADF, "O_WRONLY");
        assert_eq!(call(&mut env, &mut mem, FSTAT, &[f as u64, 0x4000]), 0);
        assert_eq!((mem.read_u64(0x4000 + 48), mem.read_u32(0x4000 + 20)), (3, 0), "size 3, unlinked");
        let n2 = put_str(&mut mem, 0x1200, "/dev/x");
        assert_eq!(call(&mut env, &mut mem, RENAMEAT2, &[cwd, n, cwd, n2, 0]), -EXDEV, "/dev is another file system");
        // unlink with the file still open (dup'd descriptors share the offset).
        let u = open(&mut env, &mut mem, "/tmp.bin", 0o102, 0o644); // O_RDWR|O_CREAT
        assert_eq!(write(&mut env, &mut mem, u, b"0123456789"), 10);
        let d = call(&mut env, &mut mem, DUP, &[u as u64]);
        let p = put_str(&mut mem, 0x1000, "/tmp.bin");
        assert_eq!(call(&mut env, &mut mem, UNLINKAT, &[cwd, p, 0]), 0);
        assert_eq!(size_mode(&mut env, &mut mem, "/tmp.bin"), Err(-ENOENT));
        assert_eq!(call(&mut env, &mut mem, LSEEK, &[u as u64, 2, 0]), 2);
        assert_eq!(call(&mut env, &mut mem, READ, &[d as u64, 0x3000, 3]), 3);
        assert_eq!(bytes(&mut mem, 0x3000, 3), b"234");
        assert_eq!(call(&mut env, &mut mem, LSEEK, &[u as u64, 0, 1]), 5, "shared offset");
        assert_eq!(call(&mut env, &mut mem, CLOSE, &[u as u64]), 0);
        assert_eq!(call(&mut env, &mut mem, READ, &[d as u64, 0x3000, 100]), 5);
        // Permission bits: umask, fchmod, access.
        assert_eq!(call(&mut env, &mut mem, UMASK, &[0o077]), 0o022);
        let x = open(&mut env, &mut mem, "/x", 0o101, 0o777);
        assert_eq!(size_mode(&mut env, &mut mem, "/x").unwrap().1, S_IFREG | 0o700);
        assert_eq!(call(&mut env, &mut mem, FCHMOD, &[x as u64, 0o444]), 0);
        let p = put_str(&mut mem, 0x1000, "/x");
        assert_eq!(call(&mut env, &mut mem, FACCESSAT, &[cwd, p, 2]), -EACCES);
        assert_eq!(open(&mut env, &mut mem, "/x", 1, 0), -EACCES);
        assert_eq!(call(&mut env, &mut mem, FCHMODAT, &[cwd, p, 0o644]), 0);
        assert_eq!(call(&mut env, &mut mem, FACCESSAT, &[cwd, p, 6]), 0);
        // What the program wrote, by path; inputs are not included.
        assert_eq!(
            env.written_files(),
            [
                ("/out.txt".to_string(), b"final".to_vec()),
                ("/out/b.txt".to_string(), vec![]),
                ("/x".to_string(), vec![])
            ]
        );
        assert_eq!(&env.files()[0].data[..], b"input");
    }

    /// `st_ino` of `path` (generic `struct stat`).
    fn ino_of(env: &mut LinuxEnv, mem: &mut GuestMemory, path: &str) -> u64 {
        let p = put_str(mem, 0xe000, path);
        assert_eq!(call(env, mem, NEWFSTATAT, &[AT_FDCWD as u64, p, 0xf000, 0]), 0, "{path}");
        mem.read_u64(0xf000 + 8)
    }

    #[test]
    fn inodes_identify_paths() {
        // Every directory used to have inode 2, so musl's nftw took each
        // subdirectory for a cycle back to its parent and skipped it; file
        // inodes followed the order files were added (host `read_dir` order
        // for `--mount`).
        let mut inos = Vec::new();
        for order in [["/t/a", "/t/s/b", "/t/s/u/c"], ["/t/s/u/c", "/t/s/b", "/t/a"]] {
            let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
            for f in order {
                env.add_file(f, f.as_bytes().to_vec()).unwrap();
            }
            let paths = ["/", "/t", "/t/a", "/t/s", "/t/s/b", "/t/s/u", "/t/s/u/c", "/dev", "/dev/null"];
            let v: Vec<u64> = paths.iter().map(|p| ino_of(&mut env, &mut mem, p)).collect();
            let distinct: std::collections::BTreeSet<_> = v.iter().collect();
            assert_eq!(distinct.len(), v.len(), "{v:?}");
            // fstat of an open descriptor and getdents64's d_ino agree with stat.
            let p = put_str(&mut mem, 0x1000, "/t/s");
            let fd = call(&mut env, &mut mem, OPENAT, &[AT_FDCWD as u64, p, 0o200000, 0]) as u64;
            assert_eq!(call(&mut env, &mut mem, FSTAT, &[fd, 0x2000]), 0);
            assert_eq!(mem.read_u64(0x2008), v[3]);
            let n = call(&mut env, &mut mem, GETDENTS64, &[fd, 0x3000, 4096]) as u64;
            let (mut off, mut d_inos) = (0, Vec::new());
            while off < n {
                d_inos.push(mem.read_u64(0x3000 + off));
                off += mem.read_u16(0x3000 + off + 16) as u64;
            }
            assert_eq!(d_inos, [v[3], v[1], v[4], v[5]], ". .. b u");
            let p = put_str(&mut mem, 0x1000, "/dev/zero");
            let fd = call(&mut env, &mut mem, OPENAT, &[AT_FDCWD as u64, p, 0, 0]) as u64;
            call(&mut env, &mut mem, FSTAT, &[fd, 0x2000]);
            assert_eq!(mem.read_u64(0x2008), ino_of(&mut env, &mut mem, "/dev/zero"));
            inos.push(v);
        }
        assert_eq!(inos[0], inos[1], "independent of the order files were added");
    }

    #[test]
    fn path_lookup_errors_follow_linux() {
        let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
        env.add_file("/d/f", b"x".to_vec()).unwrap();
        let cwd = AT_FDCWD as u64;
        let open = |env: &mut LinuxEnv, mem: &mut GuestMemory, path: &str, flags: u64| {
            let p = put_str(mem, 0x1000, path);
            call(env, mem, OPENAT, &[cwd, p, flags, 0])
        };
        // A file used as a directory.
        assert_eq!(open(&mut env, &mut mem, "/d/f/", 0), -ENOTDIR);
        assert_eq!(open(&mut env, &mut mem, "/d/f/x", 0), -ENOTDIR);
        assert_eq!(open(&mut env, &mut mem, "/d/f/x", 0o101), -ENOTDIR);
        assert_eq!(open(&mut env, &mut mem, "/dev/null/x", 0), -ENOTDIR);
        let p = put_str(&mut mem, 0x1000, "/d/f/x");
        assert_eq!(call(&mut env, &mut mem, NEWFSTATAT, &[cwd, p, 0x2000, 0]), -ENOTDIR);
        assert_eq!(open(&mut env, &mut mem, "/d/g/x", 0), -ENOENT);
        // O_CREAT | O_EXCL on an existing file or directory.
        assert_eq!(open(&mut env, &mut mem, "/d/f", 0o300), -EEXIST);
        assert_eq!(open(&mut env, &mut mem, "/d", 0o300), -EEXIST);
        assert_eq!(open(&mut env, &mut mem, "/d/f", 0o100), 3, "O_CREAT alone opens it");
        assert_eq!(open(&mut env, &mut mem, "/d/", 0o200000), 4);
        // `..` steps out of a directory only: not out of a file or a missing
        // name, and never above `/`.
        assert_eq!(open(&mut env, &mut mem, "/d/f/../f", 0), -ENOTDIR);
        assert_eq!(open(&mut env, &mut mem, "/d/g/../f", 0), -ENOENT);
        assert_eq!(open(&mut env, &mut mem, "/d/../d/f", 0), 5);
        assert_eq!(open(&mut env, &mut mem, "/../../d/f", 0), 6);
        // O_CREAT with a trailing slash: EISDIR, existing or not, once the
        // directories before it resolve.
        assert_eq!(open(&mut env, &mut mem, "/d/f/", 0o101), -EISDIR);
        assert_eq!(open(&mut env, &mut mem, "/d/new/", 0o101), -EISDIR);
        assert_eq!(open(&mut env, &mut mem, "/d/g/new/", 0o101), -ENOENT);
        assert_eq!(open(&mut env, &mut mem, "/d/f/x/", 0o101), -ENOTDIR);
        // Renaming into or out of /dev crosses file systems.
        let (p, q) = (put_str(&mut mem, 0x1000, "/d/f"), put_str(&mut mem, 0x1100, "/dev/x"));
        assert_eq!(call(&mut env, &mut mem, RENAMEAT2, &[cwd, p, cwd, q, 0]), -EXDEV);
        let n = put_str(&mut mem, 0x1200, "/dev/null");
        assert_eq!(call(&mut env, &mut mem, RENAMEAT2, &[cwd, n, cwd, p, 0]), -EXDEV);
    }

    #[test]
    fn mmap_stops_below_the_stack() {
        let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
        let big = 1u64 << 46;
        let a = call(&mut env, &mut mem, MMAP, &[0, big, 3, 0x22, u64::MAX, 0]);
        assert_eq!(a as u64, MMAP_BASE);
        // A second 64 TiB mapping used to overlap the stack.
        assert_eq!(call(&mut env, &mut mem, MMAP, &[0, big, 3, 0x22, u64::MAX, 0]), -ENOMEM);
        assert_eq!(call(&mut env, &mut mem, MUNMAP, &[a as u64, big]), 0);
        assert_eq!(call(&mut env, &mut mem, MMAP, &[0, big, 3, 0x22, u64::MAX, 0]), a);
    }

    #[test]
    fn resource_limits_per_resource() {
        // Every resource used to report the 8 MiB stack limit: sysconf
        // (_SC_OPEN_MAX) gave 8388608 descriptors, RLIMIT_AS 8 MiB of memory.
        let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
        let lim = |env: &mut LinuxEnv, mem: &mut GuestMemory, r: u64| {
            assert_eq!(call(env, mem, GETRLIMIT, &[r, 0x1000]), 0);
            let g = (mem.read_u64(0x1000), mem.read_u64(0x1008));
            assert_eq!(call(env, mem, PRLIMIT64, &[0, r, 0, 0x2000]), 0);
            assert_eq!(g, (mem.read_u64(0x2000), mem.read_u64(0x2008)));
            g
        };
        assert_eq!(lim(&mut env, &mut mem, 3), (STACK_SIZE, u64::MAX));
        assert_eq!(lim(&mut env, &mut mem, 7), (1024, 1024));
        assert_eq!(lim(&mut env, &mut mem, 9), (u64::MAX, u64::MAX)); // RLIMIT_AS
        assert_eq!(call(&mut env, &mut mem, GETRLIMIT, &[16, 0x1000]), -EINVAL);
        assert_eq!(call(&mut env, &mut mem, PRLIMIT64, &[77, 3, 0, 0x1000]), -ESRCH);
    }

    #[test]
    fn pending_signals_are_reported() {
        let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
        mem.write_u64(0x1000, 1 << 9); // SIGUSR1
        assert_eq!(call(&mut env, &mut mem, RT_SIGPROCMASK, &[0, 0x1000, 0, 8]), 0);
        assert_eq!(call(&mut env, &mut mem, KILL, &[PID, 10]), 0);
        assert_eq!(call(&mut env, &mut mem, RT_SIGPENDING, &[0x2000, 8]), 0);
        assert_eq!(mem.read_u64(0x2000), 1 << 9);
        assert_eq!(call(&mut env, &mut mem, RT_SIGPENDING, &[0x2000, 16]), -EINVAL);
        mem.write_u64(0x1100, SIG_IGN);
        call(&mut env, &mut mem, RT_SIGACTION, &[10, 0x1100, 0, 8]);
        assert_eq!(call(&mut env, &mut mem, RT_SIGPENDING, &[0x2000, 8]), 0);
        assert_eq!(mem.read_u64(0x2000), 0, "ignoring discards it");
    }

    #[test]
    fn descriptor_arguments_are_c_ints() {
        // x86-64 glibc passes AT_FDCWD zero-extended; the kernel reads the
        // low 32 bits of every descriptor argument.
        let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
        let cwd32 = AT_FDCWD as u32 as u64;
        let p = put_str(&mut mem, 0x1000, "rel.txt");
        let fd = call(&mut env, &mut mem, OPENAT, &[cwd32, p, 0o1101, 0o644]);
        assert_eq!(fd, 3, "relative open through a zero-extended AT_FDCWD");
        assert_eq!(call(&mut env, &mut mem, NEWFSTATAT, &[cwd32, p, 0x4000, 0]), 0);
        assert_eq!(call(&mut env, &mut mem, FACCESSAT, &[cwd32, p, 0]), 0);
        let d = put_str(&mut mem, 0x1100, "dir");
        assert_eq!(call(&mut env, &mut mem, MKDIRAT, &[cwd32, d, 0o755]), 0);
        let q = put_str(&mut mem, 0x1200, "dir/moved.txt");
        assert_eq!(call(&mut env, &mut mem, RENAMEAT2, &[cwd32, p, cwd32, q, 0]), 0);
        assert_eq!(call(&mut env, &mut mem, UNLINKAT, &[cwd32, q, 0]), 0);
        assert_eq!(call(&mut env, &mut mem, READLINKAT, &[cwd32, q, 0x2000, 64]), -ENOENT);
        // Garbage in the upper half of a descriptor is ignored.
        let hi = 0xdead_beef_0000_0000;
        mem.write_bytes(0x2000, b"abc");
        assert_eq!(call(&mut env, &mut mem, WRITE, &[hi | fd as u64, 0x2000, 3]), 3);
        assert_eq!(call(&mut env, &mut mem, FSTAT, &[hi | fd as u64, 0x4000]), 0);
        assert_eq!(call(&mut env, &mut mem, DUP3, &[hi | fd as u64, hi | 7, 0]), 7);
        assert_eq!(call(&mut env, &mut mem, CLOSE, &[hi | 7]), 0);
        assert_eq!(call(&mut env, &mut mem, CLOSE, &[hi | fd as u64]), 0);
        // A negative int is still a bad descriptor.
        assert_eq!(call(&mut env, &mut mem, CLOSE, &[0xffff_ffff]), -EBADF);
        assert_eq!(call(&mut env, &mut mem, NEWFSTATAT, &[0xffff_fff0, p, 0x4000, 0]), -EBADF);
    }

    #[test]
    fn wild_guest_pointers_wrap() {
        // Guest addresses next to the top of the address space used to
        // overflow in the address arithmetic (a panic in debug builds).
        let top = u64::MAX - 3;
        let cwd = AT_FDCWD as u64;
        for (n, a) in [
            (WRITEV, [1, top, 2, 0]),
            (READV, [0, top, 2, 0]),
            (OPENAT, [cwd, top, 0, 0]),
            (RT_SIGACTION, [10, top, top, 8]),
            (RT_SIGPROCMASK, [0, top, top, 8]),
            (GETRANDOM, [top, 64, 0, 0]),
            (CLOCK_GETTIME, [0, top, 0, 0]),
            (CLOCK_GETRES, [0, top, 0, 0]),
            (NANOSLEEP, [top, 0, 0, 0]),
            (GETCWD, [top, 64, 0, 0]),
            (UNAME, [top, 0, 0, 0]),
            (GETTIMEOFDAY, [top, top, 0, 0]),
            (GETRLIMIT, [3, top, 0, 0]),
            (GETDENTS64, [3, top, 4096, 0]),
            (READ, [4, top, 64, 0]),
        ] {
            let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
            env.add_file("/f", vec![1; 100]).unwrap();
            let p = put_str(&mut mem, 0x1000, "/");
            call(&mut env, &mut mem, OPENAT, &[cwd, p, 0, 0]);
            let p = put_str(&mut mem, 0x1000, "/dev/urandom");
            call(&mut env, &mut mem, OPENAT, &[cwd, p, 0, 0]);
            env.syscall(n, [a[0], a[1], a[2], a[3], 0, 0], &mut mem, 1);
        }
    }

    /// xorshift64 for the randomized tests.
    fn rng(x: &mut u64) -> u64 {
        *x ^= *x << 13;
        *x ^= *x >> 7;
        *x ^= *x << 17;
        *x
    }

    #[test]
    fn mmap_allocator_never_hands_out_live_pages() {
        const ANON: u64 = 0x22;
        const FIXED: u64 = 0x10;
        let p0 = MMAP_BASE / PAGE;
        for seed in 1..40u64 {
            let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
            let mut live = std::collections::BTreeSet::new();
            let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            for step in 0..400 {
                let r = rng(&mut x);
                let len = 1 + (r >> 8) % 24;
                let at = p0 + (r >> 20) % 160;
                match r % 4 {
                    0 | 1 => {
                        let a = call(&mut env, &mut mem, MMAP, &[0, len * PAGE, 3, ANON, u64::MAX, 0]) as u64;
                        assert_eq!(a % PAGE, 0);
                        for pg in a / PAGE..a / PAGE + len {
                            assert!(pg >= p0 && live.insert(pg), "seed {seed} step {step}: page {pg:#x} reused");
                        }
                    }
                    2 => {
                        let a = call(&mut env, &mut mem, MMAP, &[at * PAGE, len * PAGE, 3, ANON | FIXED, u64::MAX, 0]);
                        assert_eq!(a as u64, at * PAGE);
                        live.extend(at..at + len);
                    }
                    _ => {
                        assert_eq!(call(&mut env, &mut mem, MUNMAP, &[at * PAGE, len * PAGE]), 0);
                        for pg in at..at + len {
                            live.remove(&pg);
                        }
                    }
                }
                // Free ranges: disjoint, below the top, never over a live page.
                let mut prev_end = 0;
                for (&a, &l) in &env.mmap_free {
                    assert!(l > 0 && a >= prev_end && a + l <= env.mmap_top, "seed {seed} step {step}");
                    assert!(live.range(a / PAGE..(a + l) / PAGE).next().is_none(), "seed {seed} step {step}");
                    prev_end = a + l;
                }
                assert!(live.range(env.mmap_top / PAGE..).next().is_none(), "seed {seed} step {step}: above top");
            }
        }
    }

    #[test]
    fn descriptor_table_matches_a_reference_model() {
        #[derive(Clone, Copy, PartialEq, Debug)]
        enum R {
            Out,
            In,
            /// A file and its open file description (an index into `pos`).
            File(usize, usize),
            /// A directory's open file description.
            Dir(usize),
            Dev,
        }
        let files: [&[u8]; 2] = [b"0123456789abcdef", b"xyz"];
        let paths = ["/f/a", "/f/b", "/f", "/missing", "/dev/null", "/f/a/x"];
        for seed in 1..60u64 {
            let (mut env, mut mem) = (LinuxEnv::new(0x10_0000), GuestMemory::new());
            env.add_file("/f/a", files[0].to_vec()).unwrap();
            env.add_file("/f/b", files[1].to_vec()).unwrap();
            for (i, p) in paths.iter().enumerate() {
                put_str(&mut mem, 0x1000 + 0x100 * i as u64, p);
            }
            let mut model: BTreeMap<u64, R> = BTreeMap::from([(0, R::In), (1, R::Out), (2, R::Out)]);
            // Offsets of the open file descriptions, shared by duplicates.
            let mut pos: Vec<u64> = Vec::new();
            let lowest = |m: &BTreeMap<u64, R>, min: u64| (min..).find(|f| !m.contains_key(f)).unwrap();
            let mut x = seed.wrapping_mul(0x2545_f491_4f6c_dd1d);
            for step in 0..300 {
                let r = rng(&mut x);
                let fd = (r >> 8) % 8;
                let ctx = format!("seed {seed} step {step} op {} fd {fd}", r % 9);
                match r % 9 {
                    0 => {
                        let k = ((r >> 16) % paths.len() as u64) as usize;
                        let got = call(&mut env, &mut mem, OPENAT, &[AT_FDCWD as u64, 0x1000 + 0x100 * k as u64, 0, 0]);
                        let want = match k {
                            0 | 1 => Ok(R::File(k, pos.len())),
                            2 => Ok(R::Dir(pos.len())),
                            3 => Err(-ENOENT),
                            4 => Ok(R::Dev),
                            _ => Err(-ENOTDIR),
                        };
                        match want {
                            Ok(f) => {
                                let n = lowest(&model, 0);
                                assert_eq!(got, n as i64, "{ctx}");
                                if matches!(f, R::File(..) | R::Dir(_)) {
                                    pos.push(0);
                                }
                                model.insert(n, f);
                            }
                            Err(e) => assert_eq!(got, e, "{ctx}"),
                        }
                    }
                    1 => {
                        let got = call(&mut env, &mut mem, CLOSE, &[fd]);
                        assert_eq!(got, if model.remove(&fd).is_some() { 0 } else { -EBADF }, "{ctx}");
                    }
                    2 => {
                        let got = call(&mut env, &mut mem, DUP, &[fd]);
                        match model.get(&fd).copied() {
                            Some(f) => {
                                let n = lowest(&model, 0);
                                assert_eq!(got, n as i64, "{ctx}");
                                model.insert(n, f);
                            }
                            None => assert_eq!(got, -EBADF, "{ctx}"),
                        }
                    }
                    3 => {
                        let new = (r >> 16) % 8;
                        let got = call(&mut env, &mut mem, DUP3, &[fd, new, 0]);
                        match model.get(&fd).copied() {
                            None => assert_eq!(got, -EBADF, "{ctx}"),
                            Some(_) if new == fd => assert_eq!(got, -EINVAL, "{ctx}"),
                            Some(f) => {
                                assert_eq!(got, new as i64, "{ctx}");
                                model.insert(new, f);
                            }
                        }
                    }
                    4 | 5 => {
                        let len = (r >> 16) % 7;
                        let got = call(&mut env, &mut mem, READ, &[fd, 0x8000, len]);
                        match model.get(&fd).copied() {
                            None | Some(R::Out) => assert_eq!(got, -EBADF, "{ctx}"),
                            Some(R::In) | Some(R::Dev) => assert_eq!(got, 0, "{ctx}"),
                            Some(R::Dir(_)) => assert_eq!(got, -EISDIR, "{ctx}"),
                            Some(R::File(i, o)) => {
                                let d = files[i];
                                let n = (len as usize).min(d.len().saturating_sub(pos[o] as usize));
                                assert_eq!(got, n as i64, "{ctx}");
                                let mut b = vec![0u8; n];
                                mem.read_bytes(0x8000, &mut b);
                                let at = (pos[o] as usize).min(d.len());
                                assert_eq!(b, &d[at..at + n], "{ctx}");
                                // Duplicates share the description and so the offset.
                                pos[o] += n as u64;
                            }
                        }
                    }
                    6 => {
                        let whence = (r >> 16) % 4;
                        let off = ((r >> 24) % 24) as i64 - 6;
                        let got = call(&mut env, &mut mem, LSEEK, &[fd, off as u64, whence]);
                        match model.get(&fd).copied() {
                            None => assert_eq!(got, -EBADF, "{ctx}"),
                            Some(R::In | R::Out) => assert_eq!(got, -ESPIPE, "{ctx}"),
                            Some(R::Dev) => assert_eq!(got, 0, "{ctx}"),
                            Some(R::File(_, o) | R::Dir(o)) => {
                                let end = match model[&fd] {
                                    R::File(i, _) => files[i].len() as i64,
                                    _ => 4, // ., .., a, b
                                };
                                let base = [Some(0), Some(pos[o] as i64), Some(end), None][whence as usize];
                                let data = matches!(model[&fd], R::File(..)) && whence == 3;
                                match base.map(|b| b + off) {
                                    // SEEK_DATA: a file is data up to its end.
                                    _ if data && (off < 0 || off >= end) => assert_eq!(got, -ENXIO, "{ctx}"),
                                    _ if data => {
                                        assert_eq!(got, off, "{ctx}");
                                        pos[o] = off as u64;
                                    }
                                    Some(p) if p >= 0 => {
                                        assert_eq!(got, p, "{ctx}");
                                        pos[o] = p as u64;
                                    }
                                    _ => assert_eq!(got, -EINVAL, "{ctx}"),
                                }
                            }
                        }
                    }
                    7 => {
                        let got = call(&mut env, &mut mem, FSTAT, &[fd, 0x9000]);
                        assert_eq!(got, if model.contains_key(&fd) { 0 } else { -EBADF }, "{ctx}");
                        if let Some(R::File(i, _)) = model.get(&fd) {
                            assert_eq!(mem.read_u64(0x9000 + 48), files[*i].len() as u64, "{ctx}");
                        }
                    }
                    _ => {
                        let got = call(&mut env, &mut mem, GETDENTS64, &[fd, 0xa000, 64]);
                        match model.get(&fd).copied() {
                            None => assert_eq!(got, -EBADF, "{ctx}"),
                            Some(R::Dir(o)) => {
                                // 24-byte records: 2 fit in 64 bytes.
                                let n = 4u64.saturating_sub(pos[o]).min(2);
                                assert_eq!(got, 24 * n as i64, "{ctx}");
                                pos[o] += n;
                            }
                            Some(_) => assert_eq!(got, -ENOTDIR, "{ctx}"),
                        }
                    }
                }
                let open: Vec<u64> = env.fds.keys().copied().collect();
                assert_eq!(open, model.keys().copied().collect::<Vec<_>>(), "{ctx}");
            }
        }
    }
}
