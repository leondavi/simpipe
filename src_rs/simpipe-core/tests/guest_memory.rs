//! Reading and writing guest memory from the host (`Simulation::read_mem`,
//! `Simulation::write_mem`), as the Python API and debuggers do.

use simpipe_core::config;
use simpipe_core::sim::{Program, Simulation};

/// Sums the `n` words at `data` into `sum` and exits with the sum (mod 256).
const SUM: &str = "
    .text
_start:
    la   t0, data
    la   t1, n
    lw   t1, 0(t1)
    li   a0, 0
loop:
    beqz t1, done
    lw   t2, 0(t0)
    add  a0, a0, t2
    addi t0, t0, 4
    addi t1, t1, -1
    j    loop
done:
    la   t3, sum
    sw   a0, 0(t3)
    li   a7, 93
    ecall

    .data
n:
    .word 4
data:
    .word 1, 2, 3, 4
sum:
    .word 0
";

fn sim(preset: &str) -> Simulation {
    Simulation::new(config::preset(preset).unwrap(), &Program::RiscvAsm(SUM.into()), &["sum".into()]).unwrap()
}

fn addr(s: &Simulation, name: &str) -> u64 {
    *s.symbols.iter().find(|(_, n)| n.as_str() == name).unwrap_or_else(|| panic!("no symbol {name}")).0
}

fn read_u32(s: &mut Simulation, a: u64) -> u32 {
    let mut b = [0u8; 4];
    s.read_mem(0, 0, a, &mut b).unwrap();
    u32::from_le_bytes(b)
}

#[test]
fn reads_see_the_initial_image_and_the_results() {
    for preset in ["inorder-scalar", "ooo-medium"] {
        let mut s = sim(preset);
        let (data, sum) = (addr(&s, "data"), addr(&s, "sum"));
        let mut words = [0u8; 16];
        s.read_mem(0, 0, data, &mut words).unwrap();
        let w: Vec<u32> = words.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(w, [1, 2, 3, 4], "{preset}");
        assert_eq!(read_u32(&mut s, sum), 0);
        let st = s.run().unwrap();
        assert_eq!(st.exit_code, Some(10), "{preset}");
        assert_eq!(read_u32(&mut s, sum), 10, "{preset}");
    }
}

#[test]
fn writes_before_the_run_change_what_the_program_computes() {
    let mut s = sim("ooo-medium");
    let (n, data) = (addr(&s, "n"), addr(&s, "data"));
    s.write_mem(0, 0, data, &[100u32, 20, 3, 0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    s.write_mem(0, 0, n, &3u32.to_le_bytes()).unwrap();
    let st = s.run().unwrap();
    assert_eq!(st.exit_code, Some(123));
}

#[test]
fn untouched_memory_reads_as_zero_and_writes_map_pages() {
    let mut s = sim("inorder-scalar");
    let far = 0x7000_0000_0000u64;
    assert_eq!(read_u32(&mut s, far), 0);
    s.write_mem(0, 0, far, &0xdead_beefu32.to_le_bytes()).unwrap();
    assert_eq!(read_u32(&mut s, far), 0xdead_beef);
    // A read across a page boundary.
    s.write_mem(0, 0, 0x1fff, &[1, 2]).unwrap();
    let mut b = [0u8; 2];
    s.read_mem(0, 0, 0x1fff, &mut b).unwrap();
    assert_eq!(b, [1, 2]);
}

#[test]
fn missing_cores_and_threads_are_errors() {
    let mut s = sim("inorder-scalar");
    let mut b = [0u8; 4];
    assert!(s.read_mem(1, 0, 0, &mut b).unwrap_err().to_string().contains("no core 1"));
    assert!(s.write_mem(0, 7, 0, &b).unwrap_err().to_string().contains("no hardware thread 7"));
}

#[test]
fn inspection_does_not_change_timing() {
    let base = sim("ooo-medium").run().unwrap();
    let mut s = sim("ooo-medium");
    let data = addr(&s, "data");
    let mut b = [0u8; 64];
    while s.step(7).unwrap() {
        s.read_mem(0, 0, data, &mut b).unwrap();
    }
    let st = s.run().unwrap();
    assert_eq!((st.cycles, st.insts), (base.cycles, base.insts));
}
