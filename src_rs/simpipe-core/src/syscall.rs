//! Deterministic Linux user-mode environment shared by CPU frontends.
//!
//! Syscalls use the asm-generic numbering (as on RISC-V); other ISAs map
//! their numbers onto it and select their structure layouts with
//! [`LinuxEnv::set_abi`]. Everything is deterministic: time is derived from
//! the retired instruction count (1 instruction = 1 ns) plus the time slept,
//! `getrandom` uses a fixed-seed generator and no host files are opened, so
//! simulations are bit-for-bit reproducible.
//!
//! Signals are tracked (actions, mask, pending set) but not delivered to
//! handlers: a signal whose default action terminates ends the program with
//! exit code 128 + signal (as a shell reports it), an ignored one is
//! discarded, and one caught by a handler stops the simulation with an
//! `Unsupported` error.

use std::collections::BTreeMap;

use crate::loader::LoadedImage;
use crate::mem::GuestMemory;

pub const STACK_TOP: u64 = 0x7fff_f000_0000;
pub const STACK_SIZE: u64 = 8 << 20;
pub const MMAP_BASE: u64 = 0x2000_0000_0000;

pub mod nr {
    pub const GETCWD: u64 = 17;
    pub const DUP: u64 = 23;
    pub const DUP3: u64 = 24;
    pub const FCNTL: u64 = 25;
    pub const IOCTL: u64 = 29;
    pub const FACCESSAT: u64 = 48;
    pub const OPENAT: u64 = 56;
    pub const CLOSE: u64 = 57;
    pub const LSEEK: u64 = 62;
    pub const READ: u64 = 63;
    pub const WRITE: u64 = 64;
    pub const READV: u64 = 65;
    pub const WRITEV: u64 = 66;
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
}

const ENOENT: i64 = 2;
const ESRCH: i64 = 3;
const EBADF: i64 = 9;
const EFAULT: i64 = 14;
const ENOMEM: i64 = 12;
const EINVAL: i64 = 22;
const ENOTTY: i64 = 25;
const ESPIPE: i64 = 29;
const ERANGE: i64 = 34;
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
}

/// File metadata for `fstat`/`newfstatat`.
struct StatInfo {
    mode: u32,
    size: u64,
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
    pub stdout: Vec<u8>,
    pub stdin: Vec<u8>,
    stdin_pos: usize,
    /// Echo program output to the host stdout as it is produced.
    pub echo: bool,
    rng: u64,
    /// Region-of-interest toggles seen (instret at each marker).
    pub roi_events: Vec<(u64, bool)>,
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
    /// Time slept (nanoseconds), added to the instruction-derived clocks.
    slept_ns: u64,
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
            stdout: Vec::new(),
            stdin: Vec::new(),
            stdin_pos: 0,
            echo: false,
            rng: 0x9E37_79B9_7F4A_7C15,
            roi_events: Vec::new(),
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
        }
    }

    /// Select the structure layouts of the calling ISA.
    pub fn set_abi(&mut self, abi: Abi) {
        self.abi = abi;
    }

    /// Wall-clock time in nanoseconds: retired instructions plus time slept.
    pub fn now_ns(&self, instret: u64) -> u64 {
        instret + self.slept_ns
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

    /// Lowest free descriptor at or above `min`.
    fn free_fd(&self, min: u64) -> Option<u64> {
        (min..MAX_FD).find(|f| !self.fds.contains_key(f))
    }

    /// Metadata of an open descriptor.
    fn stat_of(&self, fd: u64) -> Option<StatInfo> {
        self.fds.get(&fd).map(|_| StatInfo { mode: 0o020620, size: 0 })
    }

    /// Write `struct stat` in the ABI's layout.
    fn write_stat(&self, mem: &mut GuestMemory, addr: u64, st: &StatInfo) {
        let mut b = [0u8; 144];
        let w32 = |b: &mut [u8; 144], o: usize, v: u32| b[o..o + 4].copy_from_slice(&v.to_le_bytes());
        let w64 = |b: &mut [u8; 144], o: usize, v: u64| b[o..o + 8].copy_from_slice(&v.to_le_bytes());
        let len = match self.abi {
            Abi::Generic => {
                w32(&mut b, 16, st.mode);
                w32(&mut b, 20, 1); // st_nlink
                w32(&mut b, 24, 1000); // st_uid
                w32(&mut b, 28, 1000); // st_gid
                w64(&mut b, 48, st.size);
                w32(&mut b, 56, 4096); // st_blksize
                w64(&mut b, 64, st.size.div_ceil(512)); // st_blocks
                128
            }
            Abi::X86_64 => {
                w64(&mut b, 16, 1); // st_nlink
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
    /// the ranges released by munmap, else above the highest mapping.
    fn mmap_alloc(&mut self, len: u64) -> u64 {
        let hit = self.mmap_free.iter().find(|(_, &l)| l >= len).map(|(&a, &l)| (a, l));
        if let Some((a, l)) = hit {
            self.mmap_free.remove(&a);
            if l > len {
                self.mmap_free.insert(a + len, l - len);
            }
            return a;
        }
        let a = self.mmap_top;
        self.mmap_top += len;
        a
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

    fn emit(&mut self, data: &[u8]) {
        if self.echo {
            use std::io::Write;
            let _ = std::io::stdout().write_all(data);
            let _ = std::io::stdout().flush();
        }
        self.stdout.extend_from_slice(data);
    }

    /// Build the initial process stack (argc, argv, envp, auxv) and return sp.
    pub fn setup_stack(mem: &mut GuestMemory, img: &LoadedImage, args: &[String], envs: &[String]) -> u64 {
        // Touch the stack pages lazily: GuestMemory allocates on write.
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
        // bit per base extension letter, IMAFDC).
        let hwcap = match img.isa {
            crate::types::Isa::X86 => crate::isa::x86::CPUID1_EDX as u64,
            _ => [b'i', b'm', b'a', b'f', b'd', b'c'].iter().fold(0, |m, c| m | 1 << (c - b'a')),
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
        self.syscall_count += 1;
        use nr::*;
        let ret = match num {
            EXIT | EXIT_GROUP => return SysOutcome::Exit(a[0] as i32 as i64),
            WRITE => match self.fds.get(&a[0]) {
                Some(Fd::Stdout | Fd::Stderr) => {
                    // A transfer larger than MAX_IO is a partial write.
                    let mut buf = vec![0u8; a[2].min(MAX_IO) as usize];
                    mem.read_bytes(a[1], &mut buf);
                    self.emit(&buf);
                    buf.len() as i64
                }
                _ => -EBADF,
            },
            WRITEV => {
                if !matches!(self.fds.get(&a[0]), Some(Fd::Stdout | Fd::Stderr)) {
                    -EBADF
                } else if a[2] > IOV_MAX {
                    -EINVAL
                } else {
                    let mut total = 0u64;
                    for i in 0..a[2] {
                        let base = mem.read_u64(a[1] + i * 16);
                        let len = mem.read_u64(a[1] + i * 16 + 8).min(MAX_IO - total);
                        let mut buf = vec![0u8; len as usize];
                        mem.read_bytes(base, &mut buf);
                        self.emit(&buf);
                        total += len;
                        if total == MAX_IO {
                            break;
                        }
                    }
                    total as i64
                }
            }
            READ => match self.fds.get(&a[0]) {
                Some(Fd::Stdin) => self.read_stdin(mem, a[1], a[2]) as i64,
                _ => -EBADF,
            },
            READV => {
                if self.fds.get(&a[0]) != Some(&Fd::Stdin) {
                    -EBADF
                } else if a[2] > IOV_MAX {
                    -EINVAL
                } else {
                    let mut total = 0u64;
                    for i in 0..a[2] {
                        let base = mem.read_u64(a[1] + i * 16);
                        let len = mem.read_u64(a[1] + i * 16 + 8);
                        let n = self.read_stdin(mem, base, len);
                        total += n;
                        if n < len {
                            break;
                        }
                    }
                    total as i64
                }
            }
            CLOSE => {
                if self.fds.remove(&a[0]).is_some() {
                    0
                } else {
                    -EBADF
                }
            }
            NEWFSTATAT => {
                // Only fstat-style calls on open descriptors (empty path with
                // AT_EMPTY_PATH) succeed: there is no file system.
                let empty_path = a[1] != 0 && mem.read_u8(a[1]) == 0;
                if a[3] & AT_EMPTY_PATH != 0 && empty_path {
                    match self.stat_of(a[0]) {
                        Some(st) => {
                            self.write_stat(mem, a[2], &st);
                            0
                        }
                        None => -EBADF,
                    }
                } else {
                    -ENOENT
                }
            }
            OPENAT | FACCESSAT | READLINKAT | STATX => -ENOENT,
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
            LSEEK => {
                if self.fds.contains_key(&a[0]) {
                    -ESPIPE
                } else {
                    -EBADF
                }
            }
            DUP => match (self.fds.get(&a[0]).copied(), self.free_fd(0)) {
                (None, _) => -EBADF,
                (Some(_), None) => -24, // EMFILE
                (Some(f), Some(n)) => {
                    self.fds.insert(n, f);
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
                        self.fds.insert(a[1], f);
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
                            self.fds.insert(n, f);
                            n as i64
                        }
                    },
                    1 | 2 | 4 => 0, // F_GETFD, F_SETFD, F_SETFL
                    // F_GETFL: O_RDONLY for stdin, O_WRONLY for the outputs.
                    3 => (f != Fd::Stdin) as i64,
                    _ => -EINVAL,
                },
            },
            GETCWD => {
                // The raw syscall returns the length written, including the NUL.
                if a[1] < 2 {
                    -ERANGE
                } else {
                    mem.write_bytes(a[0], b"/\0");
                    2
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
                            mem.write_u64(a[2] + 8 * k as u64, *w);
                        }
                    }
                    if a[1] != 0 {
                        let mut act = [0u64; 4];
                        for (k, w) in act.iter_mut().take(words).enumerate() {
                            *w = mem.read_u64(a[1] + 8 * k as u64);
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
            KILL | TKILL | TGKILL => {
                let (target, sig) = match num {
                    TGKILL => (if a[0] as i64 == PID as i64 { a[1] } else { u64::MAX }, a[2]),
                    TKILL => (a[0], a[1]),
                    // kill: this process, its group (0) or every process (-1).
                    _ => (if matches!(a[0] as i64, 0 | -1) { PID } else { a[0] }, a[1]),
                };
                if sig > 64 {
                    -EINVAL
                } else if target != PID {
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
                // 1 instruction == 1 ns. CPU-time clocks (2, 3 and the
                // negative per-process/thread ids) exclude time slept.
                let id = a[0] as i32;
                if id == 10 || id > 11 {
                    -EINVAL
                } else if num == CLOCK_GETRES {
                    if a[1] != 0 {
                        mem.write_u64(a[1], 0);
                        mem.write_u64(a[1] + 8, 1);
                    }
                    0
                } else if a[1] == 0 {
                    -EFAULT
                } else {
                    let t = if id < 0 || id == 2 || id == 3 { instret } else { self.now_ns(instret) };
                    mem.write_u64(a[1], t / NS);
                    mem.write_u64(a[1] + 8, t % NS);
                    0
                }
            }
            GETTIMEOFDAY => {
                let t = self.now_ns(instret);
                if a[0] != 0 {
                    mem.write_u64(a[0], t / NS);
                    mem.write_u64(a[0] + 8, (t / 1000) % 1_000_000);
                }
                if a[1] != 0 {
                    mem.write_u64(a[1], 0); // struct timezone: UTC, no DST
                }
                0
            }
            CLOCK_NANOSLEEP | NANOSLEEP => {
                // Sleeping advances the wall clocks by the time requested.
                let (id, flags, req) = if num == NANOSLEEP { (1, 0, a[0]) } else { (a[0] as i32, a[1], a[2]) };
                let (sec, nsec) = (mem.read_u64(req) as i64, mem.read_u64(req + 8));
                if id == 10 || id > 11 || id == 3 || sec < 0 || nsec >= NS {
                    -EINVAL
                } else if id < 0 || id == 2 {
                    0 // a CPU-time sleep: the wall clocks do not move
                } else {
                    let t = (sec as u64).saturating_mul(NS).saturating_add(nsec);
                    let now = self.now_ns(instret);
                    self.slept_ns += if flags & TIMER_ABSTIME != 0 { t.saturating_sub(now) } else { t };
                    0
                }
            }
            TIMES => {
                // Clock ticks at 100 Hz; all time is user time of this process.
                let ticks = instret / 10_000_000;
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
            UNAME => {
                let fields = ["Linux", "simpipe", "6.1.0-simpipe", "#1 SMP", "riscv64", ""];
                for (i, f) in fields.iter().enumerate() {
                    let mut b = [0u8; 65];
                    b[..f.len()].copy_from_slice(f.as_bytes());
                    mem.write_bytes(a[0] + (i as u64) * 65, &b);
                }
                0
            }
            GETRLIMIT | PRLIMIT64 => {
                let out = if num == PRLIMIT64 { a[3] } else { a[1] };
                if out != 0 {
                    mem.write_u64(out, STACK_SIZE);
                    mem.write_u64(out + 8, u64::MAX);
                }
                0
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
                    }
                    self.brk = a[0];
                    self.brk as i64
                }
            }
            MMAP => {
                let flags = a[3];
                const MAP_FIXED: u64 = 0x10;
                const MAP_ANON: u64 = 0x20;
                match page_up(a[1]) {
                    _ if a[1] == 0 => -EINVAL,
                    None => -ENOMEM,
                    Some(len) if len > 1 << 46 => -ENOMEM,
                    Some(_) if flags & MAP_ANON == 0 => -EBADF, // no files can be opened
                    Some(len) if flags & MAP_FIXED != 0 => {
                        if a[0] & (PAGE - 1) != 0 || a[0].checked_add(len).is_none() {
                            -EINVAL
                        } else {
                            // Replaces whatever was mapped there with zero pages.
                            mem.unmap_range(a[0], len);
                            self.mmap_claim(a[0], len);
                            a[0] as i64
                        }
                    }
                    Some(len) => {
                        let addr = self.mmap_alloc(len);
                        // Ranges handed out again were unmapped (zeroed) by munmap.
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
                    mem.write_u8(a[0] + i, r);
                }
                n as i64
            }
            SIMPIPE_ROI => {
                self.roi_events.push((instret, a[0] != 0));
                0
            }
            RISCV_FLUSH_ICACHE => 0, // the frontend drops its decode cache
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
        assert_eq!(env.stdout, b"hi");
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
        assert_eq!(aux[&16], 0x112d, "AT_HWCAP: IMAFDC");
        assert_eq!(aux[&17], 100, "AT_CLKTCK");
        assert_eq!(aux[&23], 0, "AT_SECURE");
        assert_eq!(aux[&31], mem.read_u64(sp + 8), "AT_EXECFN is argv[0]");
    }
}
