// Minimal reproduction: SVE store-to-load forwarding stall in a chunked `retain` kernel.
//
// `retain_raw` below is a standalone copy of an experimental Rust std `retain` implementation
// (Apache-2.0 OR MIT, like rust-lang/rust). Each 64-element chunk runs "Phase A" (evaluate the
// predicate, store a bool mask with st1b) and then an inline-asm SVE kernel that reloads the mask
// (ld1b) and compacts the kept elements.
//
// MODE (env var) selects the Phase A implementation:
//   0        LLVM-generated Phase A (codegen depends on the caller's register pressure)
//   9        scalar retain, no SVE
//   5        hand-written Phase A, st1b predicate is loop-invariant (`ptrue` hoisted)
//   7        same as 5 plus one `ptrue p4.b` re-executed right before the st1b
//   100+k    same as 5 plus k `nop`s right before the st1b (0 <= k < 16), a code-placement control
// FORM (env var): INLINE = retain inlined into the libtest bench closure, otherwise called through
// a #[inline(never)] function.
#![feature(likely_unlikely, test)]
#![allow(unsafe_op_in_unsafe_fn)]
#![allow(unexpected_cfgs)]
extern crate test;
use core::{cmp, hint, mem, ptr};
use std::hint::black_box;

#[inline]
unsafe fn slot<T>(front: *mut T, front_len: usize, back: *mut T, index: usize) -> *mut T {
    if index < front_len { front.add(index) } else { back.add(index - front_len) }
}

#[inline]
pub unsafe fn retain_raw<const SINGLE_REGION: bool, const MODE: u32, T, F>(
    front: *mut T,
    front_len: usize,
    back: *mut T,
    total_len: &mut usize,
    mut f: F,
) where
    F: FnMut(&mut T) -> bool,
{
    let original_len = *total_len;
    if original_len == 0 {
        return;
    }
    let front_len = if SINGLE_REGION { original_len } else { front_len };

    if MODE != 9 {
        let long_enough = match mem::size_of::<T>() {
            1 => original_len >= sve::MIN_SVE_SIZE_1,
            2 => original_len >= sve::MIN_SVE_SIZE_2,
            4 => original_len >= sve::MIN_SVE_SIZE_4,
            8 => original_len >= sve::MIN_SVE_SIZE_8,
            _ => false,
        };
        if long_enough {
            return sve::chunked_retain::<SINGLE_REGION, MODE, _, _>(front, front_len, back, total_len, f);
        }
    }

    struct PanicGuard<'a, const SINGLE_REGION: bool, T> {
        front: *mut T,
        front_len: usize,
        back: *mut T,
        total_len: &'a mut usize,
        read: usize,
        write: usize,
        original_len: usize,
    }

    impl<const SINGLE_REGION: bool, T> Drop for PanicGuard<'_, SINGLE_REGION, T> {
        #[inline]
        #[cold]
        fn drop(&mut self) {
            let remaining = self.original_len - self.read;
            if SINGLE_REGION {
                unsafe { ptr::copy(self.front.add(self.read), self.front.add(self.write), remaining) };
            } else {
                for i in 0..remaining {
                    unsafe {
                        ptr::copy_nonoverlapping(
                            slot(self.front, self.front_len, self.back, self.read + i),
                            slot(self.front, self.front_len, self.back, self.write + i),
                            1,
                        )
                    };
                }
            }
            *self.total_len = self.write + remaining;
        }
    }

    #[inline]
    unsafe fn first_rejected<T, F>(base: *mut T, n: usize, f: &mut F) -> Option<usize>
    where
        F: FnMut(&mut T) -> bool,
    {
        for i in 0..n {
            if hint::unlikely(!f(unsafe { &mut *base.add(i) })) {
                return Some(i);
            }
        }
        None
    }

    #[inline]
    unsafe fn compact<const SINGLE_REGION: bool, T, F>(
        g: &mut PanicGuard<'_, SINGLE_REGION, T>,
        end: usize,
        src: *mut T,
        dst: *mut T,
        f: &mut F,
    ) where
        F: FnMut(&mut T) -> bool,
    {
        let src_start = g.read;
        let dst_start = g.write;
        while g.read < end {
            let cur = unsafe { &mut *src.add(g.read - src_start) };
            if !f(cur) {
                g.read += 1;
                unsafe { ptr::drop_in_place(cur) };
            } else {
                unsafe { ptr::copy_nonoverlapping(cur, dst.add(g.write - dst_start), 1) };
                g.write += 1;
                g.read += 1;
            }
        }
    }

    let back_len = original_len - front_len;
    let (read, rejected) = unsafe {
        if let Some(n) = first_rejected(front, front_len, &mut f) {
            (n, front.add(n))
        } else if let Some(n) = first_rejected(back, back_len, &mut f) {
            (front_len + n, back.add(n))
        } else {
            return;
        }
    };

    let mut g: PanicGuard<'_, SINGLE_REGION, T> =
        PanicGuard { front, back, front_len, total_len, read: read + 1, write: read, original_len };
    unsafe { ptr::drop_in_place(rejected) };

    if g.read < front_len {
        let (read, write) = (g.read, g.write);
        unsafe { compact(&mut g, front_len, front.add(read), front.add(write), &mut f) };
    }
    while g.write < front_len && g.read < original_len {
        let end = g.read + cmp::min(original_len - g.read, front_len - g.write);
        let (read, write) = (g.read, g.write);
        unsafe { compact(&mut g, end, back.add(read - front_len), front.add(write), &mut f) };
    }
    if g.read < original_len {
        let (read, write) = (g.read, g.write);
        unsafe {
            compact(&mut g, original_len, back.add(read - front_len), back.add(write - front_len), &mut f)
        };
    }
    *g.total_len = g.write;
    mem::forget(g);
}

mod sve {
    use core::{cmp, mem, ptr};

    use super::slot;

    pub const MIN_SVE_SIZE_1: usize = 32;
    pub const MIN_SVE_SIZE_2: usize = 32;
    pub const MIN_SVE_SIZE_4: usize = 64;
    pub const MIN_SVE_SIZE_8: usize = 64;

    const CHUNK_SIZE: usize = 64;

    struct PanicGuard<'a, const SINGLE_REGION: bool, T> {
        front: *mut T,
        front_len: usize,
        back: *mut T,
        total_len: &'a mut usize,
        read: usize,
        write: usize,
        decided: usize,
        mask: &'a mut [bool; CHUNK_SIZE],
        original_len: usize,
    }

    impl<const SINGLE_REGION: bool, T> Drop for PanicGuard<'_, SINGLE_REGION, T> {
        #[cold]
        fn drop(&mut self) {
            for i in 0..self.decided {
                if self.mask[i] {
                    let src = unsafe { slot(self.front, self.front_len, self.back, self.read + i) };
                    let dst_ptr = unsafe { slot(self.front, self.front_len, self.back, self.write) };
                    unsafe { ptr::copy(src, dst_ptr, 1) };
                    self.write += 1;
                }
            }
            let untouched_start = self.read + self.decided;
            let untouched_len = self.original_len - untouched_start;
            if SINGLE_REGION {
                unsafe { ptr::copy(self.front.add(untouched_start), self.front.add(self.write), untouched_len) };
            } else {
                for i in 0..untouched_len {
                    unsafe {
                        ptr::copy(
                            slot(self.front, self.front_len, self.back, untouched_start + i),
                            slot(self.front, self.front_len, self.back, self.write + i),
                            1,
                        )
                    };
                }
            }
            self.write += untouched_len;
            *self.total_len = self.write;
        }
    }

    #[inline]
    pub unsafe fn chunked_retain<const SINGLE_REGION: bool, const MODE: u32, T, F>(
        front: *mut T,
        front_len: usize,
        back: *mut T,
        total_len: &mut usize,
        mut f: F,
    ) where
        F: FnMut(&mut T) -> bool,
    {
        let original_len = *total_len;
        if original_len == 0 {
            return;
        }
        let front_len = if SINGLE_REGION { original_len } else { front_len };
        let mut g: PanicGuard<'_, SINGLE_REGION, T> = PanicGuard {
            front,
            back,
            front_len,
            total_len,
            read: 0,
            write: 0,
            decided: 0,
            mask: &mut [false; CHUNK_SIZE],
            original_len,
        };
        compact::<SINGLE_REGION, MODE, _, _>(&mut g, front_len, front, front, &mut f);
        while g.write < front_len && g.read < original_len {
            let end = g.read + cmp::min(original_len - g.read, front_len - g.write);
            let (read, write) = (g.read, g.write);
            compact::<SINGLE_REGION, MODE, _, _>(&mut g, end, back.add(read - front_len), front.add(write), &mut f);
        }
        if g.read < original_len {
            let (read, write) = (g.read, g.write);
            compact::<SINGLE_REGION, MODE, _, _>(
                &mut g,
                original_len,
                back.add(read - front_len),
                back.add(write - front_len),
                &mut f,
            );
        }
        *g.total_len = g.write;
        mem::forget(g);
    }

    #[inline]
    unsafe fn compact<const SINGLE_REGION: bool, const MODE: u32, T, F>(
        g: &mut PanicGuard<'_, SINGLE_REGION, T>,
        end: usize,
        mut src: *mut T,
        mut dst: *mut T,
        f: &mut F,
    ) where
        F: FnMut(&mut T) -> bool,
    {
        while g.read < end {
            let chunk_len = cmp::min(CHUNK_SIZE, end - g.read);
            g.decided = 0;
            if (MODE == 5 || MODE == 7 || (MODE >= 100 && MODE < 116))
                && mem::size_of::<T>() == 8
                && chunk_len == CHUNK_SIZE
            {
                // Hand-written Phase A for `x == 82` on 64 u64 (the bench predicate).
                crate::phase_a_asm::<MODE>(src as *const u64, g.mask.as_mut_ptr() as *mut u8);
                g.decided = chunk_len;
            } else {
            for i in 0..chunk_len {
                let cur = &mut *src.add(i);
                let keep = f(cur);
                if MODE == 1 {
                    ptr::write_volatile(&mut g.mask[i], keep);
                } else {
                    g.mask[i] = keep;
                }
                g.decided = i + 1;
                if !keep {
                    ptr::drop_in_place(cur);
                }
            }
            }
            if MODE == 2 {
                core::arch::asm!("dmb ish", options(nostack, preserves_flags));
            }
            let kept = match mem::size_of::<T>() {
                1 => compact8_kernel(src, dst, g.mask.as_ptr(), chunk_len),
                2 => compact16_kernel(src, dst, g.mask.as_ptr(), chunk_len),
                4 => compact32_kernel(src, dst, g.mask.as_ptr(), chunk_len),
                8 => compact64_kernel(src, dst, g.mask.as_ptr(), chunk_len),
                _ => unreachable!(),
            };
            g.write += kept;
            g.read += chunk_len;
            dst = dst.add(kept);
            src = src.add(chunk_len);
        }
    }

    macro_rules! sve_compact_kernel {
        ($name:ident, size = $size:literal, lane = $lane:literal, mem_lane = $mem_lane:literal, shift = $shift:literal, inc = $inc:literal) => {
            #[target_feature(enable = "sve")]
            #[inline]
            unsafe fn $name<T>(src: *const T, dst: *mut T, mask: *const bool, chunk_len: usize) -> usize {
                debug_assert_eq!(mem::size_of::<T>(), $size);
                let idx_in = 0usize;
                let mut idx_out = 0usize;
                unsafe {
                    core::arch::asm!(
                        concat!("whilelo p0.", $lane, ", xzr, {len}"),
                        "2:",
                        concat!("ld1b {{ z0.", $lane, " }}, p0/z, [{mask}, {idx_in}]"),
                        concat!("cmpne p1.", $lane, ", p0/z, z0.", $lane, ", #0"),
                        concat!("ld1", $mem_lane, " {{ z1.", $lane, " }}, p1/z, [{src}, {idx_in}", $shift, "]"),
                        concat!("compact z1.", $lane, ", p1, z1.", $lane),
                        concat!("cntp {kept}, p0, p1.", $lane),
                        concat!("whilelo p2.", $lane, ", xzr, {kept}"),
                        concat!("st1", $mem_lane, " {{ z1.", $lane, " }}, p2, [{dst}, {idx_out}", $shift, "]"),
                        concat!("add {idx_out}, {idx_out}, {kept}"),
                        concat!("inc", $inc, " {idx_in}"),
                        concat!("whilelo p0.", $lane, ", {idx_in}, {len}"),
                        "b.first 2b",
                        src = in(reg) src,
                        dst = in(reg) dst,
                        mask = in(reg) mask,
                        len = in(reg) chunk_len,
                        idx_in = inout(reg) idx_in => _,
                        idx_out = inout(reg) idx_out,
                        kept = out(reg) _,
                        out("p0") _, out("p1") _, out("p2") _, out("z0") _, out("z1") _,
                        options(nostack),
                    );
                }
                idx_out
            }
        };
    }
    sve_compact_kernel!(compact8_kernel, size = 1, lane = "s", mem_lane = "b", shift = "", inc = "w");
    sve_compact_kernel!(compact16_kernel, size = 2, lane = "s", mem_lane = "h", shift = ", lsl #1", inc = "w");
    sve_compact_kernel!(compact32_kernel, size = 4, lane = "s", mem_lane = "w", shift = ", lsl #2", inc = "w");
    sve_compact_kernel!(compact64_kernel, size = 8, lane = "d", mem_lane = "d", shift = ", lsl #3", inc = "d");
}


// Phase A in assembly, vector-length agnostic. Computes mask[i] = (src[i] == 82) for 64 u64.
// Per iteration: 8 vectors of u64 -> 8*VL/64 mask bytes. The instruction sequence mirrors what LLVM
// emits for the "fast" code shape; MODE 7 adds the in-loop `ptrue` LLVM emits in the "slow" shape.
macro_rules! phase_a_body {
    ($src:expr, $mask:expr; $($pre_store:literal),*) => {
        core::arch::asm!(
            "ptrue p3.d", "ptrue p4.b", "mov z3.d, #82", "mov {o}, xzr",
            "cntd {e}", "lsl {e}, {e}, #3",
            "2:",
            "ld1d {{ z6.d }}, p3/z, [{s}]",
            "ldr z0, [{s}, #6, mul vl]", "ldr z1, [{s}, #7, mul vl]", "ldr z4, [{s}, #4, mul vl]",
            "ldr z5, [{s}, #5, mul vl]", "ldr z7, [{s}, #2, mul vl]", "ldr z16, [{s}, #3, mul vl]",
            "ldr z17, [{s}, #1, mul vl]",
            "cmpeq p8.d, p3/z, z6.d, z3.d", "cmpeq p0.d, p3/z, z1.d, z3.d", "cmpeq p1.d, p3/z, z0.d, z3.d",
            "cmpeq p5.d, p3/z, z4.d, z3.d", "cmpeq p2.d, p3/z, z5.d, z3.d", "cmpeq p6.d, p3/z, z16.d, z3.d",
            "cmpeq p7.d, p3/z, z7.d, z3.d", "cmpeq p9.d, p3/z, z17.d, z3.d",
            "uzp1 p0.s, p1.s, p0.s", "uzp1 p1.s, p5.s, p2.s", "uzp1 p2.s, p7.s, p6.s", "uzp1 p5.s, p8.s, p9.s",
            "uzp1 p0.h, p1.h, p0.h", "uzp1 p1.h, p5.h, p2.h", "uzp1 p0.b, p1.b, p0.b",
            "mov z0.b, p0/z, #1",
            $($pre_store,)*
            "st1b {{ z0.b }}, p4, [{m}, {o}]",
            "add {o}, {o}, {e}", "addvl {s}, {s}, #8", "cmp {o}, #64", "b.lo 2b",
            s = inout(reg) $src => _, m = in(reg) $mask, o = out(reg) _, e = out(reg) _,
            out("p0") _, out("p1") _, out("p2") _, out("p3") _, out("p4") _, out("p5") _,
            out("p6") _, out("p7") _, out("p8") _, out("p9") _,
            out("z0") _, out("z1") _, out("z3") _, out("z4") _, out("z5") _, out("z6") _,
            out("z7") _, out("z16") _, out("z17") _,
            options(nostack),
        )
    };
}

#[target_feature(enable = "sve")]
#[inline]
pub unsafe fn phase_a_asm<const MODE: u32>(src: *const u64, mask: *mut u8) {
    unsafe {
        match MODE {
            7 => phase_a_body!(src, mask; "ptrue p4.b"),
            100 => phase_a_body!(src, mask;),
            101 => phase_a_body!(src, mask; "nop"),
            102 => phase_a_body!(src, mask; ".rept 2", "nop", ".endr"),
            103 => phase_a_body!(src, mask; ".rept 3", "nop", ".endr"),
            104 => phase_a_body!(src, mask; ".rept 4", "nop", ".endr"),
            105 => phase_a_body!(src, mask; ".rept 5", "nop", ".endr"),
            106 => phase_a_body!(src, mask; ".rept 6", "nop", ".endr"),
            107 => phase_a_body!(src, mask; ".rept 7", "nop", ".endr"),
            108 => phase_a_body!(src, mask; ".rept 8", "nop", ".endr"),
            109 => phase_a_body!(src, mask; ".rept 9", "nop", ".endr"),
            110 => phase_a_body!(src, mask; ".rept 10", "nop", ".endr"),
            111 => phase_a_body!(src, mask; ".rept 11", "nop", ".endr"),
            112 => phase_a_body!(src, mask; ".rept 12", "nop", ".endr"),
            113 => phase_a_body!(src, mask; ".rept 13", "nop", ".endr"),
            114 => phase_a_body!(src, mask; ".rept 14", "nop", ".endr"),
            115 => phase_a_body!(src, mask; ".rept 15", "nop", ".endr"),
            _ => phase_a_body!(src, mask;),
        }
    }
}

// ---- libtest driver: Vec<u64>-like buffer, every element kept (retain(|x| *x == 82)) ----
use test::Bencher;

thread_local! {
    static MODE_SEL: u32 = std::env::var("MODE").ok().map_or(0, |s| s.parse().unwrap());
}

macro_rules! dispatch {
    ($p:expr, $len:expr, $total:expr, $($m:literal)*) => {
        match MODE_SEL.with(|v| *v) {
            $( $m => unsafe { retain_raw::<true, $m, u64, _>($p, $len, $p, $total, |x| *x == 82) }, )*
            other => panic!("unknown MODE {other}"),
        }
    };
}

#[inline(always)]
fn do_retain(p: *mut u64, len: usize) {
    let mut total = len;
    // `--cfg mode0_only` builds a binary containing only the LLVM-generated Phase A, so its
    // disassembly is unambiguous and its code shape matches a plain `Vec::retain` call site.
    #[cfg(mode0_only)]
    unsafe { retain_raw::<true, 0, u64, _>(p, len, p, &mut total, |x| *x == 82) };
    #[cfg(not(mode0_only))]
    dispatch!(p, len, &mut total, 0 9 5 7 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115);
    black_box(total);
}

#[inline(never)]
fn framed(p: *mut u64, len: usize) {
    do_retain(p, len);
}

#[bench]
fn whole_u64(b: &mut Bencher) {
    let len: usize = std::env::var("LEN").ok().map_or(10000, |s| s.parse().unwrap());
    let inline = std::env::var("FORM").map_or(false, |f| f == "INLINE");
    // 64-byte aligned data so alignment is identical on every machine.
    let backing: &'static mut [u64] = Vec::leak(vec![82u64; len + 8]);
    let base = backing.as_mut_ptr();
    let p = unsafe { base.byte_add((64 - (base as usize & 63)) & 63) };
    b.iter(|| {
        if inline { do_retain(p, len) } else { framed(p, len) }
    });
}

#[cfg(test)]
mod check {
    use super::*;
    // Every MODE must produce the same result as the scalar retain.
    fn run<const M: u32>(v: &[u64]) -> Vec<u64> {
        let mut a = v.to_vec();
        let mut total = a.len();
        let p = a.as_mut_ptr();
        unsafe { retain_raw::<true, M, u64, _>(p, a.len(), p, &mut total, |x| *x == 82) };
        a.truncate(total);
        a
    }
    #[test]
    fn modes_match_scalar() {
        let mut x = 1u64;
        for len in [0usize, 1, 63, 64, 65, 127, 128, 129, 1000, 10000] {
            for density in [0u64, 1, 2, 4] {
                let v: Vec<u64> = (0..len)
                    .map(|_| { x = x.wrapping_mul(6364136223846793005).wrapping_add(1); if density == 0 || (x >> 33) % density != 0 { 82 } else { x >> 40 } })
                    .collect();
                let want = run::<9>(&v);
                assert_eq!(run::<0>(&v), want, "MODE 0 len={len}");
                assert_eq!(run::<5>(&v), want, "MODE 5 len={len}");
                assert_eq!(run::<7>(&v), want, "MODE 7 len={len}");
                assert_eq!(run::<112>(&v), want, "MODE 112 len={len}");
            }
        }
    }
}
