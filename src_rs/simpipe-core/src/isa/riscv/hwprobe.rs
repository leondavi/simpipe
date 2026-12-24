//! The Linux `riscv_hwprobe` system call (258): reports exactly the
//! extensions this frontend implements, so programs (and C libraries that
//! pick routines at load time) see the same machine the simulator runs.

use super::RiscvFrontend;

/// Syscall number of riscv_hwprobe.
pub const RISCV_HWPROBE: u64 = 258;

const EINVAL: i64 = 22;
const EFAULT: i64 = 14;

// Keys (Linux uapi asm/hwprobe.h).
const KEY_MVENDORID: i64 = 0;
const KEY_MARCHID: i64 = 1;
const KEY_MIMPID: i64 = 2;
const KEY_BASE_BEHAVIOR: i64 = 3;
const KEY_IMA_EXT_0: i64 = 4;
const KEY_CPUPERF_0: i64 = 5;
const KEY_ZICBOZ_BLOCK_SIZE: i64 = 6;
const KEY_HIGHEST_VIRT_ADDRESS: i64 = 7;
const KEY_TIME_CSR_FREQ: i64 = 8;
const KEY_MISALIGNED_SCALAR_PERF: i64 = 9;
const KEY_MISALIGNED_VECTOR_PERF: i64 = 10;
const KEY_ZICBOM_BLOCK_SIZE: i64 = 12;
const KEY_ZICBOP_BLOCK_SIZE: i64 = 15;
const KEY_IMA_EXT_1: i64 = 16;

const WHICH_CPUS: u64 = 1;

/// RISCV_HWPROBE_KEY_IMA_EXT_0 bits of the implemented extensions.
pub const IMA_EXT_0: u64 = {
    const FD: u64 = 1 << 0;
    const C: u64 = 1 << 1;
    const V: u64 = 1 << 2;
    const ZBA: u64 = 1 << 3;
    const ZBB: u64 = 1 << 4;
    const ZBS: u64 = 1 << 5;
    const ZICBOZ: u64 = 1 << 6;
    const ZBC: u64 = 1 << 7;
    const ZFH: u64 = 1 << 27;
    const ZFHMIN: u64 = 1 << 28;
    const ZVFH: u64 = 1 << 30;
    const ZVFHMIN: u64 = 1 << 31;
    const ZICOND: u64 = 1 << 35;
    const ZIHINTPAUSE: u64 = 1 << 36;
    const ZVE32X: u64 = 1 << 37;
    const ZVE32F: u64 = 1 << 38;
    const ZVE64X: u64 = 1 << 39;
    const ZVE64F: u64 = 1 << 40;
    const ZVE64D: u64 = 1 << 41;
    const ZCA: u64 = 1 << 43;
    const ZCB: u64 = 1 << 44;
    const ZCD: u64 = 1 << 45;
    const ZICNTR: u64 = 1 << 50;
    const ZICBOM: u64 = 1 << 55;
    const ZAAMO: u64 = 1 << 56;
    const ZALRSC: u64 = 1 << 57;
    const ZICBOP: u64 = 1 << 60;
    FD | C
        | V
        | ZBA
        | ZBB
        | ZBS
        | ZICBOZ
        | ZBC
        | ZFH
        | ZFHMIN
        | ZVFH
        | ZVFHMIN
        | ZICOND
        | ZIHINTPAUSE
        | ZVE32X
        | ZVE32F
        | ZVE64X
        | ZVE64F
        | ZVE64D
        | ZCA
        | ZCB
        | ZCD
        | ZICNTR
        | ZICBOM
        | ZAAMO
        | ZALRSC
        | ZICBOP
};

impl RiscvFrontend {
    /// Value of a hwprobe key, or None for keys this kernel does not know.
    fn hwprobe_value(&self, key: i64) -> Option<u64> {
        Some(match key {
            KEY_MVENDORID | KEY_MARCHID | KEY_MIMPID => 0,
            KEY_BASE_BEHAVIOR => 1, // RISCV_HWPROBE_BASE_BEHAVIOR_IMA
            KEY_IMA_EXT_0 => IMA_EXT_0,
            KEY_IMA_EXT_1 => 0,
            // Misaligned accesses execute like aligned ones (no trap, no penalty).
            KEY_CPUPERF_0 | KEY_MISALIGNED_SCALAR_PERF | KEY_MISALIGNED_VECTOR_PERF => 3,
            KEY_ZICBOZ_BLOCK_SIZE | KEY_ZICBOM_BLOCK_SIZE | KEY_ZICBOP_BLOCK_SIZE => self.cbo_bytes,
            KEY_HIGHEST_VIRT_ADDRESS => (1 << 47) - 1,
            // The time CSR counts nanoseconds of the guest's clock (simulated
            // time in timed runs, 1 ns per instruction when untimed).
            KEY_TIME_CSR_FREQ => 1_000_000_000,
            _ => return None,
        })
    }

    /// riscv_hwprobe(pairs, pair_count, cpusetsize, cpus, flags).
    pub(super) fn hwprobe(&mut self, a: [u64; 5]) -> i64 {
        let [pairs, count, setsize, cpus, flags] = a;
        if flags & !WHICH_CPUS != 0 {
            return -EINVAL;
        }
        if count > 0 && pairs == 0 {
            return -EFAULT;
        }
        let mut all_match = true;
        for k in 0..count {
            let p = pairs.wrapping_add(16 * k);
            let key = self.mem.read_u64(p) as i64;
            let val = self.hwprobe_value(key);
            if flags & WHICH_CPUS != 0 {
                // The pairs are requirements: the CPU qualifies if it has
                // every requested bit (bitmask keys) or value.
                let want = self.mem.read_u64(p + 8);
                let ok = match (key, val) {
                    (KEY_IMA_EXT_0 | KEY_IMA_EXT_1 | KEY_BASE_BEHAVIOR, Some(v)) => want & !v == 0,
                    (_, Some(v)) => want == v,
                    (_, None) => false,
                };
                all_match &= ok;
            } else {
                match val {
                    Some(v) => self.mem.write_u64(p + 8, v),
                    None => {
                        self.mem.write_u64(p, u64::MAX); // key = -1
                        self.mem.write_u64(p + 8, 0);
                    }
                }
            }
        }
        if flags & WHICH_CPUS != 0 && !all_match && cpus != 0 {
            // The single hart does not qualify: clear the CPU set.
            for b in 0..setsize {
                self.mem.write_u8(cpus + b, 0);
            }
        }
        0
    }
}
