//! Deterministic Linux user-mode environment shared by CPU frontends.
//!
//! Syscalls use the asm-generic numbering (as on RISC-V); other ISAs map
//! their numbers onto it. Everything is deterministic: time is derived from
//! the retired instruction count, `getrandom` uses a fixed-seed generator and
//! no host files are opened, so simulations are bit-for-bit reproducible.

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
    pub const PRLIMIT64: u64 = 261;
    pub const GETRANDOM: u64 = 278;
    pub const STATX: u64 = 291;
    /// Simpipe extension: region-of-interest markers (`sim_roi_begin/end`).
    pub const SIMPIPE_ROI: u64 = 0x5150;
}

const ENOENT: i64 = 2;
const EBADF: i64 = 9;
const ENOMEM: i64 = 12;
const EINVAL: i64 = 22;
const ENOTTY: i64 = 25;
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
                    let mut buf = vec![0u8; a[2].min(1 << 24) as usize];
                    mem.read_bytes(a[1], &mut buf);
                    self.emit(&buf);
                    a[2] as i64
                } else {
                    -EBADF
                }
            }
            WRITEV => {
                let fd = a[0];
                if fd == 1 || fd == 2 {
                    let mut total = 0i64;
                    for i in 0..a[2].min(1024) {
                        let base = mem.read_u64(a[1] + i * 16);
                        let len = mem.read_u64(a[1] + i * 16 + 8).min(1 << 24);
                        let mut buf = vec![0u8; len as usize];
                        mem.read_bytes(base, &mut buf);
                        self.emit(&buf);
                        total += len as i64;
                    }
                    total
                } else {
                    -EBADF
                }
            }
            READ => {
                if a[0] == 0 {
                    let n = (a[2] as usize).min(self.stdin.len() - self.stdin_pos);
                    let chunk = self.stdin[self.stdin_pos..self.stdin_pos + n].to_vec();
                    mem.write_bytes(a[1], &chunk);
                    self.stdin_pos += n;
                    n as i64
                } else {
                    -EBADF
                }
            }
            READV => 0,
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
                mem.write_bytes(a[0], b"/\0");
                a[0] as i64
            }
            SET_TID_ADDRESS | GETPID | GETTID => 1000,
            GETPPID => 1,
            GETUID | GETEUID | GETGID | GETEGID => 1000,
            SET_ROBUST_LIST | RT_SIGACTION | RT_SIGPROCMASK | SCHED_YIELD | MPROTECT | MADVISE | FUTEX | TGKILL => 0,
            CLOCK_GETTIME => {
                // 1 instruction == 1 ns of notional time.
                mem.write_u64(a[1], instret / 1_000_000_000);
                mem.write_u64(a[1] + 8, instret % 1_000_000_000);
                0
            }
            GETTIMEOFDAY => {
                mem.write_u64(a[0], instret / 1_000_000_000);
                mem.write_u64(a[0] + 8, (instret / 1000) % 1_000_000);
                0
            }
            CLOCK_NANOSLEEP => 0,
            TIMES => instret as i64 / 10_000_000,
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
                let mut b = [0u8; 112];
                b[8..16].copy_from_slice(&(1u64 << 32).to_le_bytes());
                mem.write_bytes(a[0], &b);
                0
            }
            BRK => {
                if a[0] < self.brk_base || a[0] > self.brk_base + (1 << 34) {
                    self.brk as i64
                } else {
                    self.brk = a[0];
                    self.brk as i64
                }
            }
            MMAP => {
                let len = (a[1] + 0xfff) & !0xfff;
                let flags = a[3];
                const MAP_FIXED: u64 = 0x10;
                const MAP_ANON: u64 = 0x20;
                if flags & MAP_ANON == 0 {
                    -ENOMEM
                } else if flags & MAP_FIXED != 0 {
                    a[0] as i64
                } else if len == 0 {
                    -EINVAL
                } else {
                    let addr = self.mmap_top;
                    self.mmap_top += len + 0x1000;
                    // Fresh anonymous memory is zero; pages are allocated lazily
                    // by GuestMemory, but a re-used range must be cleared.
                    addr as i64
                }
            }
            MUNMAP => 0,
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
            _ => -ENOSYS,
        };
        SysOutcome::Ret(ret)
    }
}
