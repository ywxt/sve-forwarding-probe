use core::{cmp, hint, mem, ptr};

/// Returns a pointer to the slot at the given logical index.
///
/// # Safety
///
/// There are `front_len` slots in `front` and if `index >= front_len`,
/// there are `index - front_len + 1` slots in `back` at least.
#[inline]
unsafe fn slot<T>(front: *mut T, front_len: usize, back: *mut T, index: usize) -> *mut T {
    // SAFETY: Upheld by caller.
    unsafe { if index < front_len { front.add(index) } else { back.add(index - front_len) } }
}

/// Retains elements in two contiguous regions according to `f`.
///
/// The `*total_len` initialized elements are treated as one logical sequence:
/// the first `front_len` elements start at `front`, and the remaining elements
/// start at `back`.
///
/// Each element is passed to `f` in logical order. Elements for which `f`
/// returns `true` are compacted toward the beginning of the logical sequence,
/// preserving their relative order. Rejected elements are dropped.
///
/// On return, `*total_len` is updated to the number of retained elements.
///
/// On panic, retained and unchecked elements, including the element whose
/// predicate panicked, are compacted and `*total_len` is updated accordingly.
///
/// Uses the specialized `SINGLE_REGION` in `PanicGuard` to
/// eliminate unnecessary stack usage and move unchecked elements
/// with a single bulk copy for `Vec`.
///
/// # Safety
/// - `front_len` must equal `*total_len` if `SINGLE_REGION` is `true`.
/// - `front` must point to `front_len` initialized, valid instances of `T`.
/// - `back` must point to `*total_len - front_len` initialized, valid instances
///   of `T`.
/// - `front_len <= *total_len`.
/// - The two regions must not overlap.
/// - All elements in both regions must be exclusively accessible for the
///   duration of this call.
/// - `total_len` must not point into either region.
#[inline]
pub(crate) unsafe fn retain_raw<const SINGLE_REGION: bool, T, F>(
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

    // Make the length equality explicit so LLVM can eliminate the back region
    // paths in the single region specialization.
    let front_len = if SINGLE_REGION { original_len } else { front_len };

    #[cfg(all(target_arch = "aarch64", target_feature = "sve"))]
    {
        let long_enough = match mem::size_of::<T>() {
            1 => original_len >= sve::MIN_SVE_SIZE_1,
            2 => original_len >= sve::MIN_SVE_SIZE_2,
            4 => original_len >= sve::MIN_SVE_SIZE_4,
            8 => original_len >= sve::MIN_SVE_SIZE_8,
            _ => false,
        };
        if long_enough {
            // SAFETY: size_of::<T>() is 1, 2, 4 or 8, matching
            // the kernel lane widths.
            return unsafe {
                sve::chunked_retain::<SINGLE_REGION, _, _>(front, front_len, back, total_len, f)
            };
        }
    }

    // Physical layout:
    //
    // front: [ ......... front_len elements ......... ]
    // back:  [ .... original_len - front_len elements .... ]
    //
    // Logical layout:
    //
    // [Kept, Kept, Hole, Hole, Hole, Unchecked, Unchecked]
    //              ^write            ^read
    // |<--------------- original_len ------------------->|
    //
    // `front` contains logical indices `[0, front_len)`, and `back` contains
    // `[front_len, original_len)`. `read` and `write` are logical offsets and may
    // therefore refer to either physical region.
    //
    // Kept: Elements for which the predicate returned true.
    // Hole: Slots whose elements have been moved from or dropped.
    // Unchecked: Initialized elements that have not been visited yet.
    //
    // This drop guard will be invoked when predicate or `drop` of element panicked.
    // It shifts unchecked elements to cover holes and assigns the correct length to `*total_len`.
    // In cases when predicate and `drop` never panic, it will be optimized out.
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
                // SAFETY: `front_len == original_len` means that there is only a region
                // at `front`. `read` and `write` are offsets within `front` and remaining
                // elements haven't been touched. Ranges of `src` and `dst` can overlap when
                // `remaining > read - write`, so `ptr::copy_nonoverlapping` is avoided.
                unsafe {
                    ptr::copy(self.front.add(self.read), self.front.add(self.write), remaining)
                };
            } else {
                for i in 0..remaining {
                    // SAFETY: `write < read`, so the slots don't overlap.
                    // Trailing unchecked items must be valid since we never touch them.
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

    /// Returns the index of the first element rejected by `f`, or `None` if
    /// every element is retained.
    ///
    /// # Safety
    ///
    /// The `base` must have `n` initialized elements at least and
    /// the region must be exclusively accessible for the duration of this call.
    #[inline]
    unsafe fn first_rejected<T, F>(base: *mut T, n: usize, f: &mut F) -> Option<usize>
    where
        F: FnMut(&mut T) -> bool,
    {
        for i in 0..n {
            // SAFETY: `i < n`
            if hint::unlikely(!f(unsafe { &mut *base.add(i) })) {
                return Some(i);
            }
        }
        None
    }

    /// Processes elements from `g.read` up to `end`, advancing the guard's
    /// read and write indices.
    ///
    /// Each element is passed to `f` in order. Rejected elements are dropped;
    /// retained elements are moved into the next hole. On normal return,
    /// `g.read == end`.
    ///
    /// # Safety
    /// - `src` and `dst` must be the physical addresses of `g.read` and `g.write`.
    /// - `src` contains `end - g.read` elements at least and
    ///   `dst` contains `end - g.read` slots at least.
    /// - `end <= g.original_len`
    /// - `g.write < g.read`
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
            // SAFETY: `g.read < end` and `src` has `end - src_start` elements at least.
            let cur = unsafe { &mut *src.add(g.read - src_start) };
            if !f(cur) {
                // Advance `read` early to avoid double drop if `drop_in_place` panicked.
                g.read += 1;
                // SAFETY: We never touch this element again after dropped.
                unsafe { ptr::drop_in_place(cur) };
            } else {
                // SAFETY: `g.write < g.read < end`, so the slots don't overlap.
                // We use copy for move, and never touch the source element again.
                unsafe { ptr::copy_nonoverlapping(cur, dst.add(g.write - dst_start), 1) };

                g.write += 1;
                g.read += 1;
            }
        }
    }

    let back_len = original_len - front_len;

    // SAFETY: guaranteed by caller
    let (read, rejected) = unsafe {
        if let Some(n) = first_rejected(front, front_len, &mut f) {
            (n, front.add(n))
        } else if let Some(n) = first_rejected(back, back_len, &mut f) {
            (front_len + n, back.add(n))
        } else {
            // All elements are kept, return early.
            return;
        }
    };

    // Critical section starts here and at least one element is going to be removed.
    // Advance `g.read` early to avoid double drop if `drop_in_place` panicked.
    let mut g: PanicGuard<'_, SINGLE_REGION, T> =
        PanicGuard { front, back, front_len, total_len, read: read + 1, write: read, original_len };
    // SAFETY: `rejected` belongs to either `front` or `back` and is initialized.
    unsafe { ptr::drop_in_place(rejected) };

    // Retains the front.
    if g.read < front_len {
        let (read, write) = (g.read, g.write);
        // SAFETY: `front` has `front_len` elements; `write < read` and both is in the range of `front`.
        unsafe { compact(&mut g, front_len, front.add(read), front.add(write), &mut f) };
    }

    // Moves elements of back to front if there still are holes in front.
    while g.write < front_len && g.read < original_len {
        let end = g.read + cmp::min(original_len - g.read, front_len - g.write);
        let (read, write) = (g.read, g.write);
        // SAFETY: It accesses elements up to `end - g.read`,
        // which is the minimum of both accessible `front` and `back`.
        // The physical `read` has been at `back` now, so `read - front_len` isn't negative.
        unsafe { compact(&mut g, end, back.add(read - front_len), front.add(write), &mut f) };
    }

    // Retains the back.
    if g.read < original_len {
        let (read, write) = (g.read, g.write);
        // SAFETY: `back` remains `original_len - g.read` unread elements.
        unsafe {
            compact(
                &mut g,
                original_len,
                back.add(read - front_len),
                back.add(write - front_len),
                &mut f,
            )
        };
    }

    // We are leaving the critical section and no panic happened.
    // Commit the length change and forget the guard.
    *g.total_len = g.write;
    mem::forget(g);
}

#[cfg(all(target_arch = "aarch64", target_feature = "sve"))]
mod sve {
    use core::{cmp, mem, ptr};

    use super::slot;

    pub(super) const MIN_SVE_SIZE_1: usize = 32;
    pub(super) const MIN_SVE_SIZE_2: usize = 32;
    pub(super) const MIN_SVE_SIZE_4: usize = 64;
    pub(super) const MIN_SVE_SIZE_8: usize = 64;

    const CHUNK_SIZE: usize = 64;

    // Guard for the SVE retain path. On panic, this guard:
    /// 1. Scalar-compresses the already-decided prefix of the current chunk.
    /// 2. Copies the untouched tail forward.
    /// 3. Sets the Vec length.
    struct PanicGuard<'a, const SINGLE_REGION: bool, T> {
        front: *mut T,
        front_len: usize,
        back: *mut T,
        total_len: &'a mut usize,
        read: usize,
        write: usize,
        /// How many elements in the current chunk have been decided by the predicate.
        decided: usize,
        mask: &'a mut [bool; CHUNK_SIZE],
        original_len: usize,
    }

    impl<const SINGLE_REGION: bool, T> Drop for PanicGuard<'_, SINGLE_REGION, T> {
        #[cold]
        fn drop(&mut self) {
            // Scalar-compress the decided prefix: move kept elements to write position.
            for i in 0..self.decided {
                if self.mask[i] {
                    // SAFETY: read + i < original_len (in-bounds).
                    let src = unsafe { slot(self.front, self.front_len, self.back, self.read + i) };
                    // SAFETY: Continued from above.
                    let dst_ptr =
                        unsafe { slot(self.front, self.front_len, self.back, self.write) };
                    // SAFETY: src and dst_ptr < original_len
                    unsafe { ptr::copy(src, dst_ptr, 1) };
                    self.write+=1;
                }
            }

            let untouched_start = self.read + self.decided;
            let untouched_len = self.original_len - untouched_start;
            if SINGLE_REGION {
                // SAFETY: `front_len == original_len` means that there is only a region
                // at `front`. `read` and `write` are offsets within `front` and remaining
                // elements haven't been touched. Ranges of `src` and `dst` can overlap when
                // `remaining > read - write`, so `ptr::copy_nonoverlapping` is avoided.
                unsafe {
                    ptr::copy(self.front.add(untouched_start), self.front.add(self.write), untouched_len)
                };
            } else {
                for i in 0..untouched_len {
                    // SAFETY: `write < read`, so the slots don't overlap.
                    // Trailing unchecked items must be valid since we never touch them.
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

    pub(crate) unsafe fn chunked_retain<const SINGLE_REGION: bool, T, F>(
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

        // Make the length equality explicit so LLVM can eliminate the back region
        // paths in the single region specialization.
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

        unsafe { compact(&mut g, front_len, front, front, &mut f) };

        while g.write < front_len && g.read < original_len {
            let end = g.read + cmp::min(original_len - g.read, front_len - g.write);
            let (read, write) = (g.read, g.write);
            unsafe { compact(&mut g, end, back.add(read - front_len), front.add(write), &mut f) };
        }

        // Retains the back.
        if g.read < original_len {
            let (read, write) = (g.read, g.write);
            // SAFETY: `back` remains `original_len - g.read` unread elements.
            unsafe {
                compact(
                    &mut g,
                    original_len,
                    back.add(read - front_len),
                    back.add(write - front_len),
                    &mut f,
                )
            };
        }
        // We are leaving the critical section and no panic happened.
        // Commit the length change and forget the guard.
        *g.total_len = g.write;
        mem::forget(g);
    }

    #[inline]
    unsafe fn compact<const SINGLE_REGION: bool, T, F>(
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

            // Phase A: scalar predicate evaluation (exactly once, in order).
            for i in 0..chunk_len {
                // SAFETY: read + i < end
                let cur = unsafe { &mut *src.add(i) };
                g.mask[i] = f(cur);
                g.decided = i + 1;
                if !g.mask[i] {
                    // SAFETY: read + i < original_len, and after marking `mask` and `decided`,
                    // the guard can properly handles the case where drop_in_place panics.
                    unsafe { ptr::drop_in_place(cur) };
                }
            }

            // Phase B: SVE compress.
            let kept = match mem::size_of::<T>() {
                // SAFETY: write <= read and the dispatch guarantees size_of::<T>() matches
                // the kernel lane width.
                1 => unsafe { compact8_kernel(src, dst, g.mask.as_ptr(), chunk_len) },
                // SAFETY: Same as above.
                2 => unsafe { compact16_kernel(src, dst, g.mask.as_ptr(), chunk_len) },
                // SAFETY: Same as above.
                4 => unsafe { compact32_kernel(src, dst, g.mask.as_ptr(), chunk_len) },
                // SAFETY: Same as above.
                8 => unsafe { compact64_kernel(src, dst, g.mask.as_ptr(), chunk_len) },
                _ => unreachable!(),
            };

            g.write += kept;
            g.read += chunk_len;
            dst = unsafe { dst.add(kept) };
            src = unsafe { src.add(chunk_len) };
        }
    }

    macro_rules! sve_compact_kernel {
    (
        $name:ident,
        size = $size:literal,
        lane = $lane:literal,
        mem_lane = $mem_lane:literal,
        shift = $shift:literal,
        inc = $inc:literal
    ) => {
        /// SVE compress kernel: pack retained elements from `src` to `dst`
        /// according to `mask`. Returns the number of retained elements.
        ///
        /// # Safety
        ///
        /// - `src` is valid for `chunk_len` reads of `T`, `dst` for `chunk_len`
        ///   writes, `mask` for `chunk_len` bool reads.
        /// - `size_of::<T>()` equals this kernel's lane width in bytes.
        #[target_feature(enable = "sve")]
        #[inline]
        unsafe fn $name<T>(
            src: *const T,
            dst: *mut T,
            mask: *const bool,
            chunk_len: usize,
        ) -> usize {
            debug_assert_eq!(mem::size_of::<T>(), $size);

            let idx_in = 0usize;
            let mut idx_out = 0usize;
            // SVE intrinsics require treating the data as integers, which doesn't
            // correctly handle provenance and uninitialized padding.
            //
            // SAFETY: whilelo predicates every load/store to the remaining elements.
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
                    out("p0") _,
                    out("p1") _,
                    out("p2") _,
                    out("z0") _,
                    out("z1") _,
                    options(nostack),
                );
            }
            idx_out
        }
    };
}

    sve_compact_kernel!(
        compact8_kernel,
        size = 1,
        lane = "s",
        mem_lane = "b",
        shift = "",
        inc = "w"
    );

    sve_compact_kernel!(
        compact16_kernel,
        size = 2,
        lane = "s",
        mem_lane = "h",
        shift = ", lsl #1",
        inc = "w"
    );

    sve_compact_kernel!(
        compact32_kernel,
        size = 4,
        lane = "s",
        mem_lane = "w",
        shift = ", lsl #2",
        inc = "w"
    );

    sve_compact_kernel!(
        compact64_kernel,
        size = 8,
        lane = "d",
        mem_lane = "d",
        shift = ", lsl #3",
        inc = "d"
    );
}
