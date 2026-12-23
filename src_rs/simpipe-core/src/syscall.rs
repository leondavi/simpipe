//! Deterministic Linux user-mode environment shared by CPU frontends.
//!
//! Syscalls use the asm-generic numbering (as on RISC-V); other ISAs map
//! their numbers onto it. Everything is deterministic: time is derived from
//! the retired instruction count, `getrandom` uses a fixed-seed generator and
//! no host files are opened, so simulations are bit-for-bit reproducible.

use std::collections::BTreeMap;

use crate::loader::LoadedImage;
use crate::mem::GuestMemory;

pub const STACK_TOP: u64 = 0x7fff_f000_0000;
pub const STACK_SIZE: u64 = 8 << 20;
pub const MMAP_BASE: u64 = 0x2000_0000_0000;

pub mod nr {
    pub const GETCWD: u64 = 17;
    pub const DUP: u64 = 23;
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
    pub const CLOCK_GETTIME: u64 = 113;
    pub const CLOCK_NANOSLEEP: u64 = 115;
    pub const SCHED_YIELD: u64 = 124;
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
const EBADF: i64 = 9;
const EFAULT: i64 = 14;
const ENOMEM: i64 = 12;
const EINVAL: i64 = 22;
const ENOTTY: i64 = 25;
const ERANGE: i64 = 34;
const ENOSYS: i64 = 38;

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
    strict_error: Option<u64>,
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
        }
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
            self.strict_error = Some(num);
        }
    }

    /// The number of an unimplemented syscall hit in strict mode (cleared on read).
    pub fn take_strict_error(&mut self) -> Option<u64> {
        self.strict_error.take()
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
        let auxv: [(u64, u64); 11] = [
            (3, img.phdr_addr),        // AT_PHDR
            (4, img.phentsize as u64), // AT_PHENT
            (5, img.phnum as u64),     // AT_PHNUM
            (6, 4096),                 // AT_PAGESZ
            (9, img.entry),            // AT_ENTRY
            (11, 1000),                // AT_UID
            (12, 1000),                // AT_EUID
            (13, 1000),                // AT_GID
            (14, 1000),                // AT_EGID
            (25, random),              // AT_RANDOM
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
            WRITE => {
                let fd = a[0];
                if fd == 1 || fd == 2 {
                    // A transfer larger than MAX_IO is a partial write.
                    let mut buf = vec![0u8; a[2].min(MAX_IO) as usize];
                    mem.read_bytes(a[1], &mut buf);
                    self.emit(&buf);
                    buf.len() as i64
                } else {
                    -EBADF
                }
            }
            WRITEV => {
                let fd = a[0];
                if fd != 1 && fd != 2 {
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
            READ => {
                if a[0] == 0 {
                    self.read_stdin(mem, a[1], a[2]) as i64
                } else {
                    -EBADF
                }
            }
            READV => {
                if a[0] != 0 {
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
            CLOSE => 0,
            OPENAT | FACCESSAT | READLINKAT | NEWFSTATAT | STATX => -ENOENT,
            FSTAT => {
                if a[0] <= 2 {
                    // struct stat (riscv64/aarch64 generic layout, 128 bytes): char device.
                    let mut st = [0u8; 128];
                    st[16..20].copy_from_slice(&(0o020620u32).to_le_bytes()); // st_mode
                    st[56..60].copy_from_slice(&(4096u32).to_le_bytes()); // st_blksize
                    mem.write_bytes(a[1], &st);
                    0
                } else {
                    -EBADF
                }
            }
            IOCTL => -ENOTTY,
            LSEEK => -29, // ESPIPE
            DUP => a[0] as i64,
            FCNTL => 0,
            GETCWD => {
                // The raw syscall returns the length written, including the NUL.
                if a[1] < 2 {
                    -ERANGE
                } else {
                    mem.write_bytes(a[0], b"/\0");
                    2
                }
            }
            SET_TID_ADDRESS | GETPID | GETTID => 1000,
            GETPPID => 1,
            GETUID | GETEUID | GETGID | GETEGID => 1000,
            SET_ROBUST_LIST | RT_SIGACTION | RT_SIGPROCMASK | SCHED_YIELD | MPROTECT | MADVISE | FUTEX | TGKILL => 0,
            CLOCK_GETTIME => {
                // 1 instruction == 1 ns of notional time, for every clock.
                if a[1] == 0 {
                    -EFAULT
                } else {
                    mem.write_u64(a[1], instret / 1_000_000_000);
                    mem.write_u64(a[1] + 8, instret % 1_000_000_000);
                    0
                }
            }
            GETTIMEOFDAY => {
                if a[0] != 0 {
                    mem.write_u64(a[0], instret / 1_000_000_000);
                    mem.write_u64(a[0] + 8, (instret / 1000) % 1_000_000);
                }
                0
            }
            CLOCK_NANOSLEEP => 0,
            TIMES => {
                // Clock ticks at 100 Hz; all time is user time of this process.
                let ticks = instret / 10_000_000;
                if a[0] != 0 {
                    let mut b = [0u8; 32]; // struct tms: utime, stime, cutime, cstime
                    b[..8].copy_from_slice(&ticks.to_le_bytes());
                    mem.write_bytes(a[0], &b);
                }
                ticks as i64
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
                b[0..8].copy_from_slice(&(instret / 1_000_000_000).to_le_bytes());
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
        assert_eq!(env.take_strict_error(), Some(77));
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
}
