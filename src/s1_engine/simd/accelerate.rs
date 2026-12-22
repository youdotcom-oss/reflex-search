//! Optional Apple Silicon SGEMM for the ordinary NEON weight layout.

use super::Packed;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

pub(super) fn multiply(m: usize, a: &[f32], lda: usize, w: &Packed, c: &mut [f32], ldc: usize) {
    const ROW_MAJOR: i32 = 101;
    const NO_TRANS: i32 = 111;
    const TRANS: i32 = 112;
    let [rows, cols, inner, a_stride, c_stride] =
        [m, w.n, w.k, lda, ldc].map(|x| i32::try_from(x).expect("Accelerate LP64 dimension"));
    assert_eq!(w.codes.len(), w.n * w.k);
    thread_local! {
        static SCRATCH: std::cell::Cell<Vec<f32>> = const { std::cell::Cell::new(Vec::new()) };
    }
    let mut expanded = SCRATCH.take();
    expanded.resize(w.codes.len(), 0.0);
    for (dst, code) in expanded.iter_mut().zip(&w.codes) {
        *dst = f32::from(*code as i8);
    }
    // SAFETY: gemm_packed checked A and C bounds and strides. B contains n rows of k
    // signed codes in FP32. BLAS reads both inputs and writes only C's first n columns.
    unsafe {
        cblas_sgemm(
            ROW_MAJOR,
            NO_TRANS,
            TRANS,
            rows,
            cols,
            inner,
            1.0,
            a.as_ptr(),
            a_stride,
            expanded.as_ptr(),
            inner,
            0.0,
            c.as_mut_ptr(),
            c_stride,
        );
    }
    SCRATCH.set(expanded);
    for row in c.chunks_mut(ldc).take(m) {
        for (x, scale) in row.iter_mut().zip(&w.scales) {
            *x *= scale;
        }
    }
}
