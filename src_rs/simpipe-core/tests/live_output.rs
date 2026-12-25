//! `Simulation::output_written` and `output_since`: a live view can follow
//! the program output in increments that add up to `output()`, also when
//! the simulator drops the middle of a long output.

use simpipe_core::config;
use simpipe_core::sim::{Program, Simulation};

#[test]
fn output_increments_add_up_to_the_whole_output() {
    // Prints "line\n" 200 times, then a two-byte UTF-8 character, one byte
    // per write, so an increment can end inside the character.
    let src = "
.data
msg: .ascii \"line\\n\"
mu: .byte 0xc2, 0xb5
.text
_start:
  li s0, 200
1:
  li a7, 64
  li a0, 1
  la a1, msg
  li a2, 5
  ecall
  addi s0, s0, -1
  bnez s0, 1b
  li a7, 64
  li a0, 1
  la a1, mu
  li a2, 1
  ecall
  li a7, 64
  li a0, 1
  la a1, mu
  addi a1, a1, 1
  li a2, 1
  ecall
  li a7, 93
  li a0, 0
  ecall
";
    let cfg = config::preset("ooo-small").unwrap();
    let mut sim = Simulation::new(cfg, &Program::RiscvAsm(src.into()), &["out".to_string()]).unwrap();
    let mut got: Vec<u8> = Vec::new();
    let mut pieces = 0;
    loop {
        let more = sim.step(97).unwrap();
        let (skip, inc) = sim.output_since(got.len() as u64, usize::MAX);
        assert_eq!(skip, 0);
        assert_eq!((got.len() + inc.len()) as u64, sim.output_written());
        if !inc.is_empty() {
            pieces += 1;
        }
        got.extend(inc);
        if !more {
            break;
        }
    }
    assert!(pieces > 10, "the output arrived in {pieces} pieces");
    assert_eq!(String::from_utf8(got).unwrap(), sim.output());
    assert!(sim.output().ends_with("line\n\u{b5}"));
    let end = sim.output_written();
    assert_eq!(sim.output_since(end, usize::MAX), (0, vec![]));
    assert_eq!(sim.output_since(u64::MAX, usize::MAX), (0, vec![]));
    // At most `max` bytes: the rest counts as skipped.
    let (skip, last) = sim.output_since(0, 3);
    assert_eq!((skip, last.as_slice()), (end - 3, &b"e\n\xc2\xb5"[1..]));
}

/// 26 MiB of output: the simulator keeps its first 8 MiB and at least its
/// last 8 MiB. A reader following the output sees every kept byte once,
/// at its position, and the size of the dropped middle.
#[test]
fn a_reader_follows_a_truncated_output() {
    // Fills 64 KiB with byte i = i % 251, then writes it 416 times (26 MiB).
    let src = "
.data
.align 3
buf: .space 65536
.text
_start:
  la t0, buf
  li t1, 0
  li t3, 251
  lui s4, 16
fill:
  remu t2, t1, t3
  add t4, t0, t1
  sb t2, 0(t4)
  addi t1, t1, 1
  blt t1, s4, fill
  li s0, 416
write:
  li a7, 64
  li a0, 1
  la a1, buf
  mv a2, s4
  ecall
  addi s0, s0, -1
  bnez s0, write
  li a7, 93
  li a0, 0
  ecall
";
    let expect = |pos: u64| (pos % 65536) % 251;
    let cfg = config::preset("ooo-small").unwrap();
    let mut sim = Simulation::new(cfg, &Program::RiscvAsm(src.into()), &["big".to_string()]).unwrap();
    let (mut pos, mut kept, mut gap) = (0u64, 0u64, 0u64);
    loop {
        let more = sim.step(50_000).unwrap();
        loop {
            let (skip, bytes) = sim.output_since(pos, usize::MAX);
            if skip == 0 && bytes.is_empty() {
                break;
            }
            gap += skip;
            pos += skip;
            for (k, b) in bytes.iter().enumerate() {
                assert_eq!(*b as u64, expect(pos + k as u64), "byte {}", pos + k as u64);
            }
            pos += bytes.len() as u64;
            kept += bytes.len() as u64;
        }
        if !more {
            break;
        }
    }
    let total = 26u64 << 20;
    assert_eq!(sim.output_written(), total);
    // A reader that kept up saw every byte, although most are no longer kept.
    assert_eq!((pos, kept, gap), (total, total, 0));
    assert!(sim.output().contains("bytes of program output omitted"));
    // A reader that starts now: the head, the size of the dropped middle,
    // then the tail, every byte at its position.
    let (mut pos, mut kept, mut gaps) = (0u64, 0u64, Vec::new());
    loop {
        let (skip, bytes) = sim.output_since(pos, usize::MAX);
        if skip == 0 && bytes.is_empty() {
            break;
        }
        if skip > 0 {
            gaps.push((pos, skip));
        }
        pos += skip;
        for (k, b) in bytes.iter().enumerate() {
            assert_eq!(*b as u64, expect(pos + k as u64), "byte {}", pos + k as u64);
        }
        pos += bytes.len() as u64;
        kept += bytes.len() as u64;
    }
    assert_eq!(pos, total);
    assert_eq!(gaps.len(), 1, "{gaps:?}");
    assert_eq!(gaps[0].0, 8 << 20, "the gap starts after the first 8 MiB");
    assert!(kept >= 16 << 20 && kept + gaps[0].1 == total, "{kept}");
}
