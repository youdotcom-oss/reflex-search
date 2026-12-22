//! KleidiAI's 8x12 BF16 kernel consumes the same eight-row activation tiles as `bfmmla`.

use super::{Packed, Task};

pub(super) const NRW: usize = 12;

unsafe extern "C" {
    fn kai_run_matmul_clamp_f32_bf16p8x4_bf16p12x4b_8x12_neon_mmla(
        m: usize,
        n: usize,
        k: usize,
        lhs: *const u16,
        rhs: *const u16,
        dst: *mut f32,
        row_bytes: usize,
        col_bytes: usize,
        min: f32,
        max: f32,
    );
}

/// # Safety
/// Requires BF16, eight-row padded activation tiles starting at `t.i0`, and exclusive
/// access to `t.rows` by `t.ncols` output elements starting at `c` with stride `ldc`.
pub(super) unsafe fn multiply(w: &Packed, t: Task, a: *const u16, c: *mut f32, ldc: usize) {
    let panel = w.layout.panel_len(w.k, NRW);
    let rhs = &w.data[t.p0 * panel..][..t.np * panel];
    // SAFETY: gemm_quads checks the CPU via layout selection, packs A in groups of four,
    // and splits C into disjoint tiles. Each RHS panel starts with 12 zero f32 biases.
    unsafe {
        kai_run_matmul_clamp_f32_bf16p8x4_bf16p12x4b_8x12_neon_mmla(
            t.rows,
            t.ncols,
            w.k,
            a,
            rhs.as_ptr(),
            c,
            ldc * 4,
            4,
            f32::NEG_INFINITY,
            f32::INFINITY,
        );
        w.scale_task(t, c, ldc, 1.0);
    }
}
