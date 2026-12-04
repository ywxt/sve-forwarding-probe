// Minimal reproduction: latency of SVE store-to-load forwarding st1b (one full vector) -> ld1b {z.d}
// (VL/8 bytes, zero-extended), with the loaded value feeding the next store's data, so each
// iteration is one serial forwarding hop. Variants differ only in how the st1b predicate is made.
// Cycle time is calibrated with a chain of dependent adds (1 cycle each on every modern core).
use std::arch::asm;
use std::time::Instant;

const N: u64 = 50_000_000;

fn calibrate_ns_per_cycle() -> f64 {
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t = Instant::now();
        unsafe {
            asm!("mov {i}, {n}", "2:",
                 ".rept 16", "add {x}, {x}, #1", ".endr",
                 "subs {i}, {i}, #1", "b.ne 2b",
                 n = in(reg) N / 4, i = out(reg) _, x = inout(reg) 0u64 => _, options(nostack));
        }
        // 16 dependent adds per iteration; the loop counter runs in parallel.
        best = best.min(t.elapsed().as_nanos() as f64 / (N / 4 * 16) as f64);
    }
    best
}

#[target_feature(enable = "sve")]
unsafe fn chain(variant: u32, buf: *mut u8, off: usize) -> u64 {
    let t = Instant::now();
    unsafe {
        macro_rules! run {
            ($($body:literal),*) => {
                asm!("ptrue p0.b", "ptrue p4.b", "ptrue p5.d", "mov z0.b, #1", "mov z1.b, #1", "mov {i}, {n}",
                     "2:", $($body,)* "subs {i}, {i}, #1", "b.ne 2b",
                     b = in(reg) buf, o = in(reg) off, n = in(reg) N, i = out(reg) _,
                     out("p0") _, out("p4") _, out("p5") _, out("z0") _, out("z1") _, options(nostack))
            };
        }
        match variant {
            // A: loop-invariant all-true predicate
            0 => run!("st1b {{ z0.b }}, p4, [{b}]", "ld1b {{ z1.d }}, p5/z, [{b}, {o}]", "mov z0.d, z1.d"),
            // B: `ptrue` re-executed right before every st1b
            1 => run!("ptrue p0.b", "st1b {{ z0.b }}, p0, [{b}]", "ld1b {{ z1.d }}, p5/z, [{b}, {o}]", "mov z0.d, z1.d"),
            // C: `ptrue` re-executed at the loop top, a few instructions before the st1b
            2 => run!("ptrue p0.b", "mov z0.d, z1.d", "st1b {{ z0.b }}, p0, [{b}]", "ld1b {{ z1.d }}, p5/z, [{b}, {o}]"),
            // D: unpredicated vector store
            3 => run!("str z0, [{b}]", "ld1b {{ z1.d }}, p5/z, [{b}, {o}]", "mov z0.d, z1.d"),
            // E: like B but `nop` instead of the `ptrue` (same code size and placement)
            4 => run!("nop", "st1b {{ z0.b }}, p0, [{b}]", "ld1b {{ z1.d }}, p5/z, [{b}, {o}]", "mov z0.d, z1.d"),
            _ => unreachable!(),
        }
    }
    t.elapsed().as_nanos() as u64
}

#[repr(C, align(64))]
struct Buf([u8; 512]);

fn main() {
    let ns_per_cycle = calibrate_ns_per_cycle();
    println!("calibrated: {:.4} ns/cycle ({:.2} GHz)", ns_per_cycle, 1.0 / ns_per_cycle);
    let mut b = Buf([0; 512]);
    let names = ["A ptrue hoisted", "B ptrue right before st1b", "C ptrue at loop top", "D unpredicated str z", "E nop instead of ptrue"];
    for &(base, label) in &[(0usize, "buf%64=0x00"), (16, "buf%64=0x10")] {
        for off in [0usize, 16] {
            for v in 0..5u32 {
                let mut best = u64::MAX;
                for _ in 0..3 {
                    best = best.min(unsafe { chain(v, b.0.as_mut_ptr().add(base), off) });
                }
                let ns = best as f64 / N as f64;
                println!("{label} load_off={off:2} {:28} {:6.3} ns/iter  {:6.2} cycles/iter", names[v as usize], ns, ns / ns_per_cycle);
            }
        }
    }
}
