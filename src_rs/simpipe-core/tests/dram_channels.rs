//! Per-channel DRAM counters and the busy time booked ahead of a snapshot.

use simpipe_core::mem::{Dram, DramConfig};

#[test]
fn channel_counters_add_up_and_snapshots_leave_out_future_bookings() {
    let cfg = DramConfig { channels: 4, bytes_per_cycle: 8.0, t_refi: 0, ..Default::default() };
    let mut d = Dram::new(cfg.clone());
    // A burst of reads all requested at cycle 0, spread over the channels:
    // the bus is booked well past cycle 0.
    let mut last = 0;
    for i in 0..256u64 {
        last = last.max(d.access(i * 64, 64, false, 0));
    }
    for i in 0..32u64 {
        d.access((1 << 20) + i * 64, 64, true, 0);
    }
    d.drain_writes(0);
    let st = d.snapshot(0);
    assert_eq!(st.channel_busy_cycles.len(), 4);
    assert_eq!(st.channel_busy_cycles.iter().sum::<u64>(), st.bus_busy_cycles);
    assert_eq!(st.channel_reads.iter().sum::<u64>(), st.reads);
    assert_eq!(st.channel_writes.iter().sum::<u64>(), st.writes);
    assert!(st.channel_reads.iter().all(|&r| r > 0), "every channel served reads: {:?}", st.channel_reads);
    // At cycle 0 nothing has elapsed: every booked cycle is ahead.
    assert_eq!(st.channel_busy_ahead, st.channel_busy_cycles);
    // Long after the last transfer, everything has elapsed.
    let late = d.snapshot(last + 100_000);
    assert!(late.channel_busy_ahead.iter().all(|&a| a == 0), "{:?}", late.channel_busy_ahead);
    // In between, the elapsed part grows with time and never exceeds it.
    let mid = last / 2;
    let m = d.snapshot(mid);
    for (c, (&b, &a)) in m.channel_busy_cycles.iter().zip(&m.channel_busy_ahead).enumerate() {
        assert!(a <= b && b - a <= mid, "channel {c}: booked {b}, ahead {a} at cycle {mid}");
    }
    // A snapshot does not change the model.
    assert_eq!(d.stats.bus_busy_cycles, st.bus_busy_cycles);
}
