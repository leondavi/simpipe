//! DRAM technology presets: JEDEC-style speed bins as DRAM configurations.
//!
//! Every preset gives its timings in clock cycles of the device's command
//! clock (`clock_ghz`, tCK = 1 / `clock_ghz`), the way the JEDEC standards
//! state them: a time `t` in nanoseconds becomes `ceil(t / tCK)` nCK, and a
//! parameter written `max(n nCK, t ns)` takes the larger of the two. The
//! model converts them to core cycles with the core clock
//! ([`DramConfig::at_clock`]).
//!
//! Loading a preset ([`DramConfig::apply_preset`]) replaces the device keys:
//! `clock_ghz`, every `t_*` timing, `banks`, `bank_groups`, `row_bytes`,
//! `bytes_per_cycle` and `channels` (one module, package or stack). The
//! controller keys (`mapping`, `interleave_bytes`, `write_queue`,
//! `scheduler`, `frfcfs_cap`, `page_policy`) are kept, and `overhead` and
//! `page_timeout` are rescaled to the new clock so that their time in
//! nanoseconds stays the same.
//!
//! The values follow the public structure of the standards (speed-bin
//! latencies, the `max(nCK, ns)` minimums, refresh timings by density);
//! where a standard leaves a value to the device or the controller (the
//! read-to-write turnaround, the HBM column latency) the comment says how it
//! was chosen.

use serde_json::Value;

use super::dram::DramConfig;
use crate::types::{SimError, SimResult};

/// Names accepted by `mem.dram.preset` (and the GPU's `dram.preset`).
/// `custom` keeps the keys as they are.
pub const DRAM_PRESET_NAMES: &[&str] = &["custom", "ddr4-3200", "ddr5-4800", "ddr5-6400", "lpddr5-6400", "hbm2e"];

/// The presets with a one-line description.
pub const DRAM_PRESETS: &[(&str, &str)] = &[
    ("custom", "The keys as written (the defaults: DDR4-3200 without bank groups, at a 3 GHz reference clock)"),
    ("ddr4-3200", "DDR4-3200AA 22-22-22, one 64-bit channel of x8 8 Gb devices, 4 bank groups x 4 banks"),
    ("ddr5-4800", "DDR5-4800B 40-39-39, one module: two 32-bit subchannels of x8 16 Gb devices, 8 x 4 banks"),
    ("ddr5-6400", "DDR5-6400B 52-52-52, one module: two 32-bit subchannels of x8 16 Gb devices, 8 x 4 banks"),
    ("lpddr5-6400", "LPDDR5-6400 bank-group mode, one 64-bit package: four 16-bit channels, 4 x 4 banks"),
    ("hbm2e", "HBM2E 3.2 Gb/s per pin, one stack in pseudo-channel mode: 16 pseudo-channels of 64 bits, 4 x 4 banks"),
];

/// The device keys of a preset, timings in nCK of `clock_ghz`.
struct Device {
    clock_ghz: f64,
    t_cas: u32,
    t_rcd: u32,
    t_rp: u32,
    t_ras: u32,
    t_rrd: u32,
    t_rrd_l: u32,
    t_faw: u32,
    t_ccd: u32,
    t_ccd_l: u32,
    t_wtr: u32,
    t_wtr_l: u32,
    t_rtw: u32,
    t_cwl: u32,
    t_wr: u32,
    t_rtp: u32,
    t_refi: u32,
    t_rfc: u32,
    banks: u32,
    bank_groups: u32,
    row_bytes: u32,
    bytes_per_cycle: f64,
    channels: u32,
}

fn device(name: &str) -> Option<Device> {
    Some(match name {
        // JESD79-4 speed bin DDR4-3200AA: tCK 0.625 ns, CL-tRCD-tRP 22-22-22
        // (13.75 ns), tRAS 32 ns. x8 devices (1 KB page): tRRD_S max(4 nCK,
        // 2.5 ns), tRRD_L max(4 nCK, 4.9 ns), tFAW max(20 nCK, 21 ns),
        // tCCD_L max(5 nCK, 5 ns), tWTR_S max(2 nCK, 2.5 ns), tWTR_L
        // max(4 nCK, 7.5 ns). tRTW = CL - CWL + BL/2 + 2 = 22 - 16 + 4 + 2.
        // CWL 16 nCK (the first CWL set), tWR 15 ns, tRTP max(4 nCK, 7.5 ns).
        // 8 Gb: tREFI 7.8 us, tRFC1 350 ns. Eight x8 devices make a 64-bit
        // channel with an 8 KB row; BL8 moves 64 bytes in 4 clocks.
        "ddr4-3200" => Device {
            clock_ghz: 1.6,
            t_cas: 22,
            t_rcd: 22,
            t_rp: 22,
            t_ras: 52,
            t_rrd: 4,
            t_rrd_l: 8,
            t_faw: 34,
            t_ccd: 4,
            t_ccd_l: 8,
            t_wtr: 4,
            t_wtr_l: 12,
            t_rtw: 12,
            t_cwl: 16,
            t_wr: 24,
            t_rtp: 12,
            t_refi: 12_480,
            t_rfc: 560,
            banks: 16,
            bank_groups: 4,
            row_bytes: 8192,
            bytes_per_cycle: 16.0,
            channels: 1,
        },
        // JESD79-5 speed bin DDR5-4800B: tCK 0.4167 ns, CL-tRCD-tRP 40-39-39
        // (16.67-16-16 ns), tRAS 32 ns. tRRD_S 8 nCK, tRRD_L max(8 nCK,
        // 5 ns), tFAW (x8) max(32 nCK, 13.333 ns), tCCD_S 8 nCK (BL16),
        // tCCD_L max(8 nCK, 5 ns), tWTR_S max(4 nCK, 2.5 ns), tWTR_L
        // max(16 nCK, 10 ns). tRTW = CL - CWL + BL/2 + 2 = 40 - 38 + 8 + 2.
        // CWL = CL - 2, tWR 30 ns, tRTP max(12 nCK, 7.5 ns).
        // 16 Gb: tREFI1 3.9 us, tRFC1 295 ns. Four x8 devices (1 KB page)
        // make a 32-bit subchannel with a 4 KB row; BL16 moves 64 bytes in
        // 8 clocks. A module has two subchannels.
        "ddr5-4800" => Device {
            clock_ghz: 2.4,
            t_cas: 40,
            t_rcd: 39,
            t_rp: 39,
            t_ras: 77,
            t_rrd: 8,
            t_rrd_l: 12,
            t_faw: 32,
            t_ccd: 8,
            t_ccd_l: 12,
            t_wtr: 6,
            t_wtr_l: 24,
            t_rtw: 12,
            t_cwl: 38,
            t_wr: 72,
            t_rtp: 18,
            t_refi: 9360,
            t_rfc: 708,
            banks: 32,
            bank_groups: 8,
            row_bytes: 4096,
            bytes_per_cycle: 8.0,
            channels: 2,
        },
        // JESD79-5 speed bin DDR5-6400B: tCK 0.3125 ns, CL-tRCD-tRP 52-52-52
        // (16.25 ns), tRAS 32 ns; the other minimums as for DDR5-4800 at
        // this clock (tRRD_L, tCCD_L 5 ns = 16 nCK; tFAW 10 ns = 32 nCK;
        // tWTR_S 2.5 ns = 8 nCK; tWTR_L 10 ns = 32 nCK). tRTW = 52 - 50 +
        // 8 + 2. CWL = CL - 2, tWR 30 ns, tRTP 7.5 ns.
        "ddr5-6400" => Device {
            clock_ghz: 3.2,
            t_cas: 52,
            t_rcd: 52,
            t_rp: 52,
            t_ras: 103,
            t_rrd: 8,
            t_rrd_l: 16,
            t_faw: 32,
            t_ccd: 8,
            t_ccd_l: 16,
            t_wtr: 8,
            t_wtr_l: 32,
            t_rtw: 12,
            t_cwl: 50,
            t_wr: 96,
            t_rtp: 24,
            t_refi: 12_480,
            t_rfc: 944,
            banks: 32,
            bank_groups: 8,
            row_bytes: 4096,
            bytes_per_cycle: 8.0,
            channels: 2,
        },
        // JESD209-5 LPDDR5-6400 in bank-group mode: CK 800 MHz (tCK
        // 1.25 ns, WCK:CK 4:1, 8 data transfers per CK). Read latency
        // 17 nCK, tRCD 18 ns, tRPpb 18 ns, tRAS 42 ns, tRRD 5 ns (no
        // bank-group split), tFAW 20 ns, tCCD_S 2 nCK and tCCD_L 4 nCK for
        // BL16, tWTR_S 6.25 ns, tWTR_L 12 ns; read-to-write about RL + BL/n
        // - WL + 2 = 17 + 2 - 9 + 2; write latency 9 nCK, tWR 34 ns, read
        // to precharge 7.5 ns. All-bank refresh: tREFIab 3.906 us,
        // tRFCab 280 ns. A 16-bit channel has a 2 KB row; BL16 moves 32
        // bytes in 2 clocks. A 64-bit package has four channels.
        "lpddr5-6400" => Device {
            clock_ghz: 0.8,
            t_cas: 17,
            t_rcd: 15,
            t_rp: 15,
            t_ras: 34,
            t_rrd: 4,
            t_rrd_l: 0,
            t_faw: 16,
            t_ccd: 2,
            t_ccd_l: 4,
            t_wtr: 5,
            t_wtr_l: 10,
            t_rtw: 12,
            t_cwl: 9,
            t_wr: 28,
            t_rtp: 6,
            t_refi: 3125,
            t_rfc: 224,
            banks: 16,
            bank_groups: 4,
            row_bytes: 2048,
            bytes_per_cycle: 16.0,
            channels: 4,
        },
        // JESD235-style HBM2E at 3.2 Gb/s per pin: CK 1.6 GHz (tCK
        // 0.625 ns, two transfers per clock). Column latency, tRCD and tRP
        // 14 ns, tRAS 33 ns, tRRD_S 4 nCK, tRRD_L 6 nCK, tFAW 20 ns,
        // tCCD_S 2 nCK and tCCD_L 4 nCK (BL4), tWTR_S 2.5 ns, tWTR_L
        // 7.5 ns; read-to-write about RL - WL + BL/2 + 2 with an 8 nCK write
        // latency; tWR 16 ns, read to precharge about 4 ns. 8 Gb dies:
        // tREFI 3.9 us, tRFC 350 ns. A 64-bit
        // pseudo-channel has a 1 KB row; BL4 moves 32 bytes in 2 clocks.
        // A stack of eight 128-bit channels has 16 pseudo-channels
        // (409.6 GB/s).
        "hbm2e" => Device {
            clock_ghz: 1.6,
            t_cas: 23,
            t_rcd: 23,
            t_rp: 23,
            t_ras: 53,
            t_rrd: 4,
            t_rrd_l: 6,
            t_faw: 32,
            t_ccd: 2,
            t_ccd_l: 4,
            t_wtr: 4,
            t_wtr_l: 12,
            t_rtw: 19,
            t_cwl: 8,
            t_wr: 26,
            t_rtp: 6,
            t_refi: 6240,
            t_rfc: 560,
            banks: 16,
            bank_groups: 4,
            row_bytes: 1024,
            bytes_per_cycle: 16.0,
            channels: 16,
        },
        _ => return None,
    })
}

fn unknown(name: &str) -> String {
    format!("unknown DRAM preset `{name}` (valid: {})", DRAM_PRESET_NAMES.join(", "))
}

impl DramConfig {
    /// A DRAM technology preset, with the controller keys of the default
    /// configuration rescaled to its clock.
    pub fn preset_named(name: &str) -> Option<DramConfig> {
        let mut c = DramConfig::default();
        c.apply_preset(name, c.clock_ghz).ok()?;
        Some(c)
    }

    /// Load DRAM preset `name` (see the module documentation for the keys
    /// it sets) and record it in `preset`. `core_ghz` is the core clock,
    /// used to rescale `overhead` and `page_timeout` when `clock_ghz` is 0
    /// (keys in core cycles). `custom` only sets the label.
    pub fn apply_preset(&mut self, name: &str, core_ghz: f64) -> Result<(), String> {
        if name == "custom" {
            self.preset = name.into();
            return Ok(());
        }
        let d = device(name).ok_or_else(|| unknown(name))?;
        let old = if self.clock_ghz > 0.0 { self.clock_ghz } else { core_ghz };
        if old > 0.0 && old.is_finite() {
            let k = d.clock_ghz / old;
            let scale = |n: u32| (n as f64 * k).round().clamp(0.0, u32::MAX as f64) as u32;
            self.overhead = scale(self.overhead);
            self.page_timeout = scale(self.page_timeout);
        }
        *self = DramConfig {
            preset: name.into(),
            clock_ghz: d.clock_ghz,
            t_cas: d.t_cas,
            t_rcd: d.t_rcd,
            t_rp: d.t_rp,
            t_ras: d.t_ras,
            t_rrd: d.t_rrd,
            t_rrd_l: d.t_rrd_l,
            t_faw: d.t_faw,
            t_ccd: d.t_ccd,
            t_ccd_l: d.t_ccd_l,
            t_wtr: d.t_wtr,
            t_wtr_l: d.t_wtr_l,
            t_rtw: d.t_rtw,
            t_cwl: d.t_cwl,
            t_wr: d.t_wr,
            t_rtp: d.t_rtp,
            t_refi: d.t_refi,
            t_rfc: d.t_rfc,
            banks: d.banks,
            bank_groups: d.bank_groups,
            row_bytes: d.row_bytes,
            bytes_per_cycle: d.bytes_per_cycle,
            channels: d.channels,
            ..self.clone()
        };
        Ok(())
    }
}

/// Load the preset named by the `preset` key of the DRAM object `node` (a
/// serialized [`DramConfig`]) into it. `core_ghz` as in
/// [`DramConfig::apply_preset`].
pub fn apply_preset_value(node: &mut Value, core_ghz: f64) -> SimResult<()> {
    let name = node.get("preset").and_then(Value::as_str).unwrap_or("custom").to_string();
    let mut d: DramConfig = serde_json::from_value(node.clone()).map_err(|e| SimError::Config(format!("dram: {e}")))?;
    d.apply_preset(&name, core_ghz).map_err(SimError::Config)?;
    *node = serde_json::to_value(&d).map_err(|e| SimError::Config(e.to_string()))?;
    Ok(())
}

/// After the dotted `path` was set in a configuration tree (CPU or GPU):
/// when it is a DRAM `preset` key (`mem.dram.preset`, `dram.preset`), load
/// that preset into the DRAM object. The core clock is the root's
/// `freq_ghz` (CPU) or `clock_ghz` (GPU).
pub fn after_set(root: &mut Value, path: &str) -> SimResult<()> {
    let Some(parent) = path.strip_suffix(".preset") else { return Ok(()) };
    if !(parent == "dram" || parent.ends_with(".dram")) {
        return Ok(());
    }
    let core = root.get("freq_ghz").or_else(|| root.get("clock_ghz")).and_then(Value::as_f64).unwrap_or(0.0);
    let pointer = format!("/{}", parent.replace('.', "/"));
    match root.pointer_mut(&pointer) {
        Some(node) if node.is_object() => apply_preset_value(node, core),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_listed_preset_exists_and_is_valid() {
        assert_eq!(DRAM_PRESETS.len(), DRAM_PRESET_NAMES.len());
        for (&n, &(m, _)) in DRAM_PRESET_NAMES.iter().zip(DRAM_PRESETS) {
            assert_eq!(n, m);
            let c = DramConfig::preset_named(n).unwrap();
            assert_eq!(c.preset, n);
            let mut errs = Vec::new();
            // Lines of 64 to 256 bytes (CPU and GPU caches), in DRAM cycles
            // and at every CPU and GPU clock in use.
            for line in [64, 128, 256] {
                crate::config::check_dram("mem.dram", &c, line, &mut errs);
                for ghz in [1.0, 1.4, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0] {
                    crate::config::check_dram_clock("mem.dram", &c, line, "freq_ghz", ghz, &mut errs);
                }
            }
            assert!(errs.is_empty(), "{n}: {errs:?}");
            if n != "custom" {
                // One burst moves at least 32 bytes in t_ccd clocks: the bus
                // keeps up with back-to-back columns of different groups.
                assert!(c.bytes_per_cycle * c.t_ccd as f64 >= 32.0, "{n}");
                assert!(c.t_ccd_l >= c.t_ccd && c.t_wtr_l >= c.t_wtr, "{n}");
                assert!(c.banks.is_multiple_of(c.bank_groups), "{n}");
            }
        }
        assert!(DramConfig::preset_named("ddr3").is_none());
        assert_eq!(DramConfig::preset_named("custom").unwrap(), DramConfig::default());
    }

    #[test]
    fn presets_keep_controller_time_in_nanoseconds() {
        // The default overhead is 30 cycles of 3 GHz (10 ns) and the page
        // timeout 480 (160 ns): at the DDR5-4800 clock (2.4 GHz) they are
        // 24 and 384 nCK.
        let c = DramConfig::preset_named("ddr5-4800").unwrap();
        assert_eq!((c.overhead, c.page_timeout), (24, 384));
        assert_eq!(c.write_queue, DramConfig::default().write_queue);
        // Keys in core cycles (clock_ghz = 0) are rescaled from the core clock.
        let mut legacy = DramConfig { clock_ghz: 0.0, overhead: 20, ..DramConfig::default() };
        legacy.apply_preset("ddr4-3200", 2.0).unwrap();
        assert_eq!(legacy.overhead, 16);
        assert!(legacy.apply_preset("sdram", 3.0).unwrap_err().contains("ddr5-4800"));
    }
}
