//! Shared FP32 matrix operations and tiled attention on Apple Metal and Accelerate.
use crate::{Result, invalid};
use std::{
    cell::RefCell,
    ffi::{CStr, c_char},
    sync::OnceLock,
};
unsafe extern "C" {
    fn vDSP_vsmul(
        a: *const f32,
        stride_a: isize,
        b: *const f32,
        c: *mut f32,
        stride_c: isize,
        n: usize,
    );
    fn vDSP_vsadd(
        a: *const f32,
        stride_a: isize,
        b: *const f32,
        c: *mut f32,
        stride_c: isize,
        n: usize,
    );
    fn vDSP_vsdiv(
        a: *const f32,
        stride_a: isize,
        b: *const f32,
        c: *mut f32,
        stride_c: isize,
        n: usize,
    );
    fn vDSP_maxv(a: *const f32, stride: isize, c: *mut f32, n: usize);
    fn vDSP_sve(a: *const f32, stride: isize, c: *mut f32, n: usize);
    fn yue2_metal_available() -> i32;
    fn yue2_metal_name() -> *const c_char;
    fn yue2_metal_attention(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        rows: usize,
        keys: usize,
        heads: usize,
        kv: usize,
        dim: usize,
        causal: i64,
        scale: f32,
    ) -> i32;
    fn yue2_metal_gemm(
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        m: usize,
        n: usize,
        k: usize,
        transpose_b: i32,
        lda: usize,
        ldb: usize,
        ldc: usize,
        beta: f32,
    ) -> i32;
}
thread_local! {
    static ACTIVATION_SCRATCH: RefCell<(Vec<f32>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}
pub fn metal_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        std::env::var("YUE2_BACKEND").as_deref() != Ok("cpu")
            && unsafe { yue2_metal_available() != 0 }
    })
}
pub fn backend_name() -> String {
    if metal_available() {
        let name = unsafe { CStr::from_ptr(yue2_metal_name()) }.to_string_lossy();
        format!("Metal MPS ({name}) + Accelerate")
    } else {
        "Accelerate CPU".into()
    }
}
pub fn gpu_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    heads: usize,
    kv: usize,
    dim: usize,
    causal: Option<usize>,
) -> Option<Tensor> {
    if q.rows < 64 || !metal_available() || std::env::var("YUE2_ATTENTION").as_deref() == Ok("cpu")
    {
        return None;
    }
    assert!(heads > 0 && kv > 0 && heads.is_multiple_of(kv));
    if !dim.is_multiple_of(16) {
        return None;
    }
    assert_eq!(q.cols, heads * dim);
    assert_eq!((k.cols, v.rows, v.cols), (kv * dim, k.rows, k.cols));
    assert_eq!(q.data.len(), q.rows * q.cols);
    assert_eq!(k.data.len(), k.rows * k.cols);
    assert_eq!(v.data.len(), v.rows * v.cols);
    let mut out = Tensor::zeros(q.rows, q.cols);
    let ok = unsafe {
        yue2_metal_attention(
            q.data.as_ptr(),
            k.data.as_ptr(),
            v.data.as_ptr(),
            out.data.as_mut_ptr(),
            q.rows,
            k.rows,
            heads,
            kv,
            dim,
            causal.map_or(-1, |c| c as i64),
            (dim as f32).sqrt().recip(),
        )
    };
    (ok != 0).then_some(out)
}

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn vvexpf(out: *mut f32, input: *const f32, count: *const i32);
    fn vvsinf(out: *mut f32, input: *const f32, count: *const i32);
    fn cblas_sgemv(
        order: i32,
        trans: i32,
        m: i32,
        n: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        x: *const f32,
        inc_x: i32,
        beta: f32,
        y: *mut f32,
        inc_y: i32,
    );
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
#[derive(Clone, Debug)]
pub struct Tensor {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}
impl Tensor {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.; rows.checked_mul(cols).expect("Tensor size overflow")],
        }
    }
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self> {
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(invalid("Tensor shape mismatch"));
        }
        Ok(Self { rows, cols, data })
    }
    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }
    pub fn row_mut(&mut self, i: usize) -> &mut [f32] {
        &mut self.data[i * self.cols..(i + 1) * self.cols]
    }
    pub fn slice(&self, start: usize, end: usize) -> Self {
        assert!(start <= end && end <= self.rows);
        Self {
            rows: end - start,
            cols: self.cols,
            data: self.data[start * self.cols..end * self.cols].to_vec(),
        }
    }
    pub fn append(&mut self, other: &Self) {
        assert_eq!(self.cols, other.cols);
        self.data.extend_from_slice(&other.data);
        self.rows += other.rows;
    }
    pub fn rounded(mut self) -> Self {
        round_slice(&mut self.data);
        self
    }
    pub fn add(&mut self, other: &Self, bf16: bool) {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        for (a, b) in self.data.iter_mut().zip(&other.data) {
            *a += b;
            if bf16 {
                *a = round_bf16(*a);
            }
        }
    }
    pub fn finite(&self) -> bool {
        self.data.iter().all(|v| v.is_finite())
    }
}
#[inline]
pub fn round_bf16(v: f32) -> f32 {
    let b = v.to_bits();
    if b & 0x7fffffff > 0x7f800000 {
        return f32::from_bits((b & 0xffff0000) | 0x00400000);
    }
    f32::from_bits(b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff0000)
}
pub fn round_slice(v: &mut [f32]) {
    for x in v {
        *x = round_bf16(*x);
    }
}
pub fn silu(v: f32) -> f32 {
    v / (1. + (-v).exp())
}
pub fn silu_slice(values: &mut [f32], bf16: bool) {
    ACTIVATION_SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        let (input, exponential) = &mut *scratch;
        for chunk in values.chunks_mut(i32::MAX as usize) {
            input.resize(chunk.len(), 0.);
            exponential.resize(chunk.len(), 0.);
            for (dst, src) in input.iter_mut().zip(chunk.iter()) {
                *dst = -*src;
            }
            unsafe {
                vvexpf(
                    exponential.as_mut_ptr(),
                    input.as_ptr(),
                    &(chunk.len() as i32),
                );
            }
            for (value, e) in chunk.iter_mut().zip(exponential.iter()) {
                *value /= 1. + e;
                if bf16 {
                    *value = round_bf16(*value);
                }
            }
        }
    });
}
pub fn sin_slice(values: &mut [f32]) {
    for chunk in values.chunks_mut(i32::MAX as usize) {
        let input = chunk.to_vec();
        unsafe {
            vvsinf(chunk.as_mut_ptr(), input.as_ptr(), &(chunk.len() as i32));
        }
    }
}
pub fn exp_to(input: &[f32], output: &mut [f32]) {
    assert_eq!(input.len(), output.len());
    for (src, dst) in input
        .chunks(i32::MAX as usize)
        .zip(output.chunks_mut(i32::MAX as usize))
    {
        unsafe {
            vvexpf(dst.as_mut_ptr(), src.as_ptr(), &(src.len() as i32));
        }
    }
}
pub fn softmax_row(row: &mut [f32], scratch: &mut [f32], visible: usize, scale: f32) {
    assert!(visible > 0 && visible <= row.len() && visible <= scratch.len());
    row[visible..].fill(0.);
    let row = &mut row[..visible];
    let scratch = &mut scratch[..visible];
    let p = row.as_mut_ptr();
    let mut max = 0.;
    let mut sum = 0.;
    unsafe {
        vDSP_vsmul(p, 1, &scale, p, 1, visible);
        vDSP_maxv(p, 1, &mut max, visible);
        vDSP_vsadd(p, 1, &-max, p, 1, visible);
    }
    exp_to(row, scratch);
    unsafe {
        vDSP_sve(scratch.as_ptr(), 1, &mut sum, visible);
        vDSP_vsdiv(scratch.as_ptr(), 1, &sum, p, 1, visible);
    }
}
pub fn gemm(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    transpose_b: bool,
    lda: usize,
    ldb: usize,
    ldc: usize,
    beta: f32,
) {
    gemm_impl(a, b, c, m, n, k, transpose_b, lda, ldb, ldc, beta, true);
}
pub fn gemm_cpu(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    transpose_b: bool,
    lda: usize,
    ldb: usize,
    ldc: usize,
    beta: f32,
) {
    gemm_impl(a, b, c, m, n, k, transpose_b, lda, ldb, ldc, beta, false);
}
fn gemm_impl(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    transpose_b: bool,
    lda: usize,
    ldb: usize,
    ldc: usize,
    beta: f32,
    use_metal: bool,
) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(m <= i32::MAX as usize && n <= i32::MAX as usize && k <= i32::MAX as usize);
    assert!(k > 0);
    assert!(lda <= i32::MAX as usize && ldb <= i32::MAX as usize && ldc <= i32::MAX as usize);
    assert!(lda >= k && ldb >= if transpose_b { k } else { n } && ldc >= n);
    assert!(a.len() >= (m - 1) * lda + k);
    assert!(
        b.len()
            >= if transpose_b {
                (n - 1) * ldb + k
            } else {
                (k - 1) * ldb + n
            }
    );
    assert!(c.len() >= (m - 1) * ldc + n);
    if use_metal
        && m >= 32
        && m.saturating_mul(n).saturating_mul(k) >= 32_000_000
        && metal_available()
    {
        let ok = unsafe {
            yue2_metal_gemm(
                a.as_ptr(),
                b.as_ptr(),
                c.as_mut_ptr(),
                m,
                n,
                k,
                i32::from(transpose_b),
                lda,
                ldb,
                ldc,
                beta,
            )
        };
        if ok != 0 {
            return;
        }
    }
    if m == 1 {
        unsafe {
            cblas_sgemv(
                101,
                if transpose_b { 111 } else { 112 },
                if transpose_b { n } else { k } as i32,
                if transpose_b { k } else { n } as i32,
                1.,
                b.as_ptr(),
                ldb as i32,
                a.as_ptr(),
                1,
                beta,
                c.as_mut_ptr(),
                1,
            );
        }
        return;
    }
    unsafe {
        cblas_sgemm(
            101,
            111,
            if transpose_b { 112 } else { 111 },
            m as i32,
            n as i32,
            k as i32,
            1.,
            a.as_ptr(),
            lda as i32,
            b.as_ptr(),
            ldb as i32,
            beta,
            c.as_mut_ptr(),
            ldc as i32,
        );
    }
}
