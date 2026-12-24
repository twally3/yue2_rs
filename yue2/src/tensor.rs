//! Row-major FP32 compute with checkpoint-native BF16 rounding and Apple BLAS.
use crate::{Result, checkpoint::Weight, invalid};
#[cfg(test)]
mod attention_tests {
    use super::*;

    #[test]
    #[ignore = "requires macOS 15 and an Apple family 9 or newer GPU"]
    fn fused_acoustic_layer_matches_tiled_attention() {
        // Identity projections, two queries per KV head, a nonempty prefix
        // and an odd number of frames exercise both packing and unpacking.
        let (rows, prefix, hidden, dim) = (257, 37, 512, 128);
        let identity: Vec<f32> = (0..hidden * hidden)
            .map(|i| f32::from(i % (hidden + 1) == 0))
            .collect();
        let zero = vec![0f32; hidden * hidden];
        let weight = |data: &[f32], rows| GpuWeight {
            raw: data.as_ptr().cast(),
            mapping: crate::checkpoint::resource_id(),
            rows,
            cols: hidden,
            dtype: 1,
            rounded: 1,
        };
        let mut rng = crate::sampling::Generator::new(42);
        let input = rng.normal_tensor(rows, hidden).rounded();
        let key = rng.normal_tensor(prefix, 2 * dim).rounded();
        let value = rng.normal_tensor(prefix, 2 * dim).rounded();
        let ones = vec![1f32; rows * dim / 2];
        let layer = GpuLayer {
            weights: [
                weight(&identity, hidden),
                weight(&identity, 2 * dim),
                weight(&identity, 2 * dim),
                weight(&identity, hidden),
                weight(&zero, hidden),
                weight(&zero, hidden),
                weight(&zero, hidden),
            ],
            norms: [ones.as_ptr(); 4],
            key: key.data.as_ptr(),
            value: value.data.as_ptr(),
        };
        let cache = crate::checkpoint::resource_id();
        let run = |fused| {
            let mut out = Tensor::zeros(rows, hidden);
            let status = unsafe {
                yue2_metal_stack(
                    input.data.as_ptr(),
                    out.data.as_mut_ptr(),
                    &layer,
                    1,
                    rows,
                    hidden,
                    4,
                    2,
                    dim,
                    hidden,
                    prefix,
                    cache,
                    1e-6,
                    ones.as_ptr(),
                    zero.as_ptr(),
                    fused,
                )
            };
            assert_eq!(status, 1 + fused, "requested attention path did not run");
            out
        };
        let reference = run(0);
        let actual = run(1);
        release_gpu_cache(cache);
        let error: f32 = actual
            .data
            .iter()
            .zip(&reference.data)
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        let power: f32 = reference.data.iter().map(|v| v * v).sum();
        assert!(
            (error / power).sqrt() < 0.01,
            "relative squared error {}",
            error / power
        );
    }

    #[test]
    #[ignore = "requires a Metal device"]
    fn bf16_vector_matches_scalar_reduction() {
        assert!(metal_available());
        // Include a partial group of four output rows and a non-packed width.
        for cols in [129, 2048, 6144] {
            let rows = 7;
            let input: Vec<_> = (0..cols)
                .map(|i| round_bf16(((i * 23 % 97) as f32 - 48.) * 0.04))
                .collect();
            let weights: Vec<_> = (0..rows * cols)
                .map(|i| (round_bf16(((i * 17 % 101) as f32 - 50.) * 0.06).to_bits() >> 16) as u16)
                .collect();
            let mut actual = vec![0.; rows];
            let ok = unsafe {
                yue2_metal_vector(
                    input.as_ptr(),
                    weights.as_ptr().cast(),
                    crate::checkpoint::resource_id(),
                    0,
                    1,
                    1,
                    actual.as_mut_ptr(),
                    rows,
                    cols,
                )
            };
            assert_ne!(ok, 0);
            for (row, w) in weights.chunks_exact(cols).enumerate() {
                let mut sums = [0f32; 128];
                for (i, &bits) in w.iter().enumerate() {
                    sums[i % 128] += f32::from_bits((bits as u32) << 16) * input[i];
                }
                for span in [64, 32, 16, 8, 4, 2, 1] {
                    for i in 0..span {
                        sums[i] += sums[i + span];
                    }
                }
                assert_eq!(actual[row], sums[0], "row={row}, cols={cols}");
            }
        }
    }

    #[test]
    #[ignore = "requires a Metal device"]
    fn cached_attention_covers_long_context_and_append() {
        assert!(metal_available());
        let (heads, kv) = (4, 2);
        for dim in [64, 128, 256] {
            for keys in [1, 127, 255, 256, 511, 4096, 4097, 7169, 24576] {
                let cache = crate::checkpoint::resource_id();
                let mut key = Tensor::zeros(keys, kv * dim);
                let mut value = key.clone();
                for (i, (k, v)) in key.data.iter_mut().zip(&mut value.data).enumerate() {
                    *k = round_bf16(((i * 17 % 101) as f32 - 50.) * 0.06);
                    *v = round_bf16(((i * 31 % 137) as f32 - 68.) * 0.007);
                }
                let query = Tensor::from_vec(
                    1,
                    heads * dim,
                    (0..heads * dim)
                        .map(|i| round_bf16(((i * 23 % 97) as f32 - 48.) * 0.04))
                        .collect(),
                )
                .unwrap();
                for append in 0..=usize::from(keys < 24576) {
                    if append != 0 {
                        key.data
                            .extend((0..kv * dim).map(|i| round_bf16(i as f32 * 0.002 - 0.3)));
                        value
                            .data
                            .extend((0..kv * dim).map(|i| round_bf16(0.4 - i as f32 * 0.001)));
                        key.rows += 1;
                        value.rows += 1;
                    }
                    let actual =
                        gpu_cached_attention(&query, &key, &value, heads, kv, dim, cache, 0)
                            .expect("GPU attention must execute rather than skip the test");
                    for head in 0..heads {
                        let kh = head / (heads / kv);
                        let scale = (dim as f32).sqrt().recip() as f64;
                        let mut scores = Vec::with_capacity(key.rows);
                        for row in 0..key.rows {
                            let score: f64 = (0..dim)
                                .map(|d| {
                                    query.data[head * dim + d] as f64
                                        * key.data[row * key.cols + kh * dim + d] as f64
                                })
                                .sum();
                            scores.push(score * scale);
                        }
                        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        for score in &mut scores {
                            *score = (*score - max).exp();
                        }
                        let sum: f64 = scores.iter().sum();
                        for d in 0..dim {
                            let expected = round_bf16(
                                (scores
                                    .iter()
                                    .enumerate()
                                    .map(|(row, score)| {
                                        score * value.data[row * value.cols + kh * dim + d] as f64
                                    })
                                    .sum::<f64>()
                                    / sum) as f32,
                            );
                            let got = actual.data[head * dim + d];
                            assert!(
                                (got - expected).abs() <= 5e-5 + expected.abs() * 0.008,
                                "keys={}, dim={dim}, head={head}, d={d}: {got} vs {expected}",
                                key.rows
                            );
                        }
                    }
                }
                release_gpu_cache(cache);
            }
        }
    }
}
use std::{
    cell::RefCell,
    collections::HashMap,
    sync::{Arc, Mutex, OnceLock},
};
pub use yue_native::tensor::*;
unsafe extern "C" {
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
    fn yue2_metal_vector_default() -> i32;
    fn yue2_metal_vector(
        input: *const f32,
        raw: *const u8,
        mapping: usize,
        dtype: i32,
        rounded: i32,
        priority: i32,
        out: *mut f32,
        rows: usize,
        cols: usize,
    ) -> i32;
    fn yue2_physical_memory() -> u64;
    fn yue2_metal_clear_weights();
    fn yue2_metal_release_model();
    fn yue2_metal_release_cache(cache: usize);
    fn yue2_metal_linear(
        a: *const f32,
        weight: *const u8,
        mapping: usize,
        dtype: i32,
        round: i32,
        c: *mut f32,
        m: usize,
        n: usize,
        k: usize,
    ) -> i32;
    fn yue2_metal_ar_stack(
        input: *const f32,
        out: *mut f32,
        shadow: *mut f32,
        layers: *const GpuLayer,
        count: usize,
        hidden: usize,
        heads: usize,
        kv: usize,
        dim: usize,
        intermediate: usize,
        prefix: usize,
        capacity: usize,
        cache: usize,
        eps: f32,
        cos: *const f32,
        sin: *const f32,
    ) -> i32;
    fn yue2_metal_stack(
        x: *const f32,
        out: *mut f32,
        layers: *const GpuLayer,
        count: usize,
        rows: usize,
        hidden: usize,
        heads: usize,
        kv: usize,
        dim: usize,
        intermediate: usize,
        prefix: usize,
        cache: usize,
        eps: f32,
        cos: *const f32,
        sin: *const f32,
        allow_fused: i32,
    ) -> i32;
    fn yue2_metal_cached_attention(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        keys: usize,
        heads: usize,
        kv: usize,
        dim: usize,
        cache: usize,
        layer: usize,
    ) -> i32;
}
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GpuWeight {
    raw: *const u8,
    mapping: usize,
    rows: usize,
    cols: usize,
    dtype: i32,
    rounded: i32,
}
#[repr(C)]
pub(crate) struct GpuLayer {
    pub weights: [GpuWeight; 7],
    pub norms: [*const f32; 4],
    pub key: *const f32,
    pub value: *const f32,
}
pub(crate) fn gpu_stack(
    x: &Tensor,
    layers: &[GpuLayer],
    heads: usize,
    kv: usize,
    dim: usize,
    intermediate: usize,
    prefix: usize,
    cache: usize,
    eps: f32,
    cos: &Tensor,
    sin: &Tensor,
) -> Option<Tensor> {
    if x.rows < 64
        || !metal_available()
        || std::env::var("YUE2_NAR").as_deref() == Ok("cpu")
        || std::env::var("YUE2_ATTENTION").as_deref() == Ok("cpu")
        || !dim.is_multiple_of(32)
        || !x.cols.is_multiple_of(16)
        || !intermediate.is_multiple_of(16)
    {
        return None;
    }
    for width in [
        x.cols,
        heads.checked_mul(dim)?,
        kv.checked_mul(dim)?,
        intermediate,
    ] {
        if x.rows.checked_mul(width)? > u32::MAX as usize {
            return None;
        }
    }
    if prefix.checked_add(x.rows)? > i32::MAX as usize {
        return None;
    }
    let mut out = Tensor::zeros(x.rows, x.cols);
    let ok = unsafe {
        yue2_metal_stack(
            x.data.as_ptr(),
            out.data.as_mut_ptr(),
            layers.as_ptr(),
            layers.len(),
            x.rows,
            x.cols,
            heads,
            kv,
            dim,
            intermediate,
            prefix,
            cache,
            eps,
            cos.data.as_ptr(),
            sin.data.as_ptr(),
            i32::from(std::env::var("YUE2_ATTENTION").as_deref() != Ok("tiled")),
        )
    };
    (ok != 0).then_some(out)
}
pub(crate) fn gpu_ar_stack(
    x: &Tensor,
    layers: &[GpuLayer],
    heads: usize,
    kv: usize,
    dim: usize,
    intermediate: usize,
    prefix: usize,
    capacity: usize,
    cache: usize,
    eps: f32,
    cos: &Tensor,
    sin: &Tensor,
) -> Option<(Tensor, Vec<f32>)> {
    if x.rows != 1
        || prefix >= 24576
        || dim > 256
        || !dim.is_multiple_of(32)
        || !metal_available()
        || !vector_backend_enabled()
        || std::env::var("YUE2_ATTENTION").as_deref() == Ok("cpu")
    {
        return None;
    }
    let mut out = Tensor::zeros(1, x.cols);
    let mut shadow = vec![0.; layers.len() * 2 * kv * dim];
    let ok = unsafe {
        yue2_metal_ar_stack(
            x.data.as_ptr(),
            out.data.as_mut_ptr(),
            shadow.as_mut_ptr(),
            layers.as_ptr(),
            layers.len(),
            x.cols,
            heads,
            kv,
            dim,
            intermediate,
            prefix,
            capacity,
            cache,
            eps,
            cos.data.as_ptr(),
            sin.data.as_ptr(),
        )
    };
    (ok != 0).then_some((out, shadow))
}
type WeightKey = (usize, usize, usize, bool);
struct ConvertedWeight {
    // Retain the mapping so an address cannot be reused for a different file.
    _owner: Weight,
    values: Arc<Vec<f32>>,
}
struct WeightCache {
    values: HashMap<WeightKey, ConvertedWeight>,
    bytes: usize,
    budget: usize,
}
fn weight_cache() -> &'static Mutex<WeightCache> {
    static CACHE: OnceLock<Mutex<WeightCache>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let physical = unsafe { yue2_physical_memory() } as usize;
        let gib = 1usize << 30;
        let automatic = if physical < 12 * gib {
            physical / 4
        } else {
            physical.saturating_sub(2 * gib) / 2
        }
        .min(8 * gib);
        let budget = std::env::var("YUE2_CPU_CACHE_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .and_then(|v| v.checked_mul(1 << 20))
            .unwrap_or(automatic)
            .min(physical.saturating_mul(2) / 3);
        Mutex::new(WeightCache {
            values: HashMap::new(),
            bytes: 0,
            budget,
        })
    })
}
pub fn clear_weight_cache() {
    let mut cache = weight_cache().lock().unwrap_or_else(|e| e.into_inner());
    cache.values.clear();
    cache.bytes = 0;
}
pub fn clear_gpu_weight_cache() {
    if metal_available() {
        unsafe {
            yue2_metal_clear_weights();
        }
    }
}
pub(crate) fn release_gpu_model() {
    if metal_available() {
        unsafe {
            yue2_metal_release_model();
        }
    }
}
pub(crate) fn release_gpu_cache(cache: usize) {
    if metal_available() {
        unsafe { yue2_metal_release_cache(cache) }
    }
}
pub fn weight_cache_bytes() -> usize {
    weight_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .bytes
}
fn converted_weight(
    weight: &Weight,
    bf16: bool,
    begin: usize,
    end: usize,
) -> Option<Arc<Vec<f32>>> {
    let (map, offset, _) = weight.cache_identity();
    let count = end - begin;
    let width = if weight.dtype == crate::checkpoint::DType::F32 {
        4
    } else {
        2
    };
    let key = (map, offset + begin * width, count, bf16);
    let mut cache = weight_cache().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(value) = cache.values.get(&key) {
        return Some(value.values.clone());
    }
    let bytes = count.checked_mul(4)?;
    // Keep admitted matrices rather than cycling an LRU through every layer.
    if bytes > cache.budget.saturating_sub(cache.bytes) {
        return None;
    }
    let mut values = Vec::new();
    values.try_reserve_exact(count).ok()?;
    values.resize(count, 0.);
    weight.copy_range(begin, end, &mut values);
    if bf16 && weight.dtype != crate::checkpoint::DType::BF16 {
        round_slice(&mut values);
    }
    let values = Arc::new(values);
    cache.values.insert(
        key,
        ConvertedWeight {
            _owner: weight.clone(),
            values: values.clone(),
        },
    );
    cache.bytes += bytes;
    Some(values)
}
thread_local! {
    static WEIGHT_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}
fn vector_backend_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("YUE2_AR").as_deref() {
        Ok("metal") => true,
        Ok("cpu") => false,
        _ => unsafe { yue2_metal_vector_default() != 0 },
    })
}
pub(crate) fn gpu_cached_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    heads: usize,
    kv: usize,
    dim: usize,
    cache: usize,
    layer: usize,
) -> Option<Tensor> {
    if q.rows != 1
        || !(1..=24576).contains(&k.rows)
        || dim > 256
        || !metal_available()
        || !vector_backend_enabled()
        || std::env::var("YUE2_ATTENTION").as_deref() == Ok("cpu")
    {
        return None;
    }
    let mut out = Tensor::zeros(1, q.cols);
    let ok = unsafe {
        yue2_metal_cached_attention(
            q.data.as_ptr(),
            k.data.as_ptr(),
            v.data.as_ptr(),
            out.data.as_mut_ptr(),
            k.rows,
            heads,
            kv,
            dim,
            cache,
            layer,
        )
    };
    (ok != 0).then_some(out)
}
pub(crate) fn cached_linear_f32(
    input: &[f32],
    weight: &[f32],
    out: &mut [f32],
    rows: usize,
    outputs: usize,
    cols: usize,
    id: usize,
) {
    assert_eq!(input.len(), rows * cols);
    assert_eq!(weight.len(), outputs * cols);
    assert!(out.len() >= rows * outputs);
    if rows >= 32
        && rows.saturating_mul(outputs).saturating_mul(cols) >= 32_000_000
        && metal_available()
    {
        let ok = unsafe {
            yue2_metal_linear(
                input.as_ptr(),
                weight.as_ptr().cast(),
                id,
                1,
                0,
                out.as_mut_ptr(),
                rows,
                outputs,
                cols,
            )
        };
        if ok != 0 {
            return;
        }
    }
    gemm(
        input, weight, out, rows, outputs, cols, true, cols, cols, outputs, 0.,
    );
}
#[derive(Clone)]
pub struct Linear {
    pub weight: Weight,
    pub bias: Option<Vec<f32>>,
    pub bf16: bool,
    pub(crate) vector_backend: u8,
}
impl Linear {
    pub fn new(weight: Weight, bias: Option<Weight>, bf16: bool) -> Result<Self> {
        if weight.shape.len() != 2 {
            return Err(invalid("Expected matrix weight"));
        }
        if let Some(ref b) = bias {
            b.expect(&[weight.shape[0]], "linear bias")?;
        }
        Ok(Self {
            weight,
            bias: bias.map(|b| b.values()),
            bf16,
            vector_backend: 0,
        })
    }
    pub(crate) fn gpu_weight(&self) -> Option<GpuWeight> {
        if self.bias.is_some() || !self.bf16 {
            return None;
        }
        Some(GpuWeight {
            raw: self.weight.raw_bytes().as_ptr(),
            mapping: self.weight.cache_identity().0,
            rows: self.weight.shape[0],
            cols: self.weight.shape[1],
            dtype: match self.weight.dtype {
                crate::checkpoint::DType::BF16 => 0,
                crate::checkpoint::DType::F32 => 1,
                crate::checkpoint::DType::F16 => 2,
            },
            rounded: 1,
        })
    }
    pub(crate) fn clear_cached(&self) {
        let (map, offset, count) = self.weight.cache_identity();
        let width = if self.weight.dtype == crate::checkpoint::DType::F32 {
            4
        } else {
            2
        };
        let end = offset + count * width;
        let mut cache = weight_cache().lock().unwrap_or_else(|e| e.into_inner());
        let mut removed = 0;
        cache.values.retain(|key, value| {
            let keep = key.0 != map || key.1 < offset || key.1 >= end;
            if !keep {
                removed += value.values.len() * 4;
            }
            keep
        });
        cache.bytes -= removed;
    }
    pub fn apply(&self, x: &Tensor) -> Tensor {
        self.apply_range(x, 0, self.weight.shape[0])
    }
    pub fn apply_range(&self, x: &Tensor, begin: usize, end: usize) -> Tensor {
        assert!(begin < end && end <= self.weight.shape[0]);
        let out = end - begin;
        let input = self.weight.shape[1];
        assert!(
            out <= i32::MAX as usize && input <= i32::MAX as usize && x.rows <= i32::MAX as usize
        );
        assert_eq!(x.cols, input);
        assert_eq!(
            x.data.len(),
            x.rows.checked_mul(x.cols).expect("Tensor size overflow")
        );
        let mut y = Tensor::zeros(x.rows, out);
        if self.vector_backend != 0
            && x.rows == 1
            && out.saturating_mul(input) >= 1_000_000
            && metal_available()
        {
            if vector_backend_enabled() {
                let dtype = match self.weight.dtype {
                    crate::checkpoint::DType::BF16 => 0,
                    crate::checkpoint::DType::F32 => 1,
                    crate::checkpoint::DType::F16 => 2,
                };
                let width = if dtype == 1 { 4 } else { 2 };
                let raw = &self.weight.raw_bytes()[begin * input * width..end * input * width];
                let ok = unsafe {
                    yue2_metal_vector(
                        x.data.as_ptr(),
                        raw.as_ptr(),
                        self.weight.cache_identity().0,
                        dtype,
                        i32::from(self.bf16),
                        self.vector_backend as i32,
                        y.data.as_mut_ptr(),
                        out,
                        input,
                    )
                };
                if ok != 0 {
                    self.finish(&mut y, begin);
                    return y;
                }
            }
        }
        if x.rows >= 32
            && x.rows.saturating_mul(out).saturating_mul(input) >= 32_000_000
            && metal_available()
        {
            let dtype = match self.weight.dtype {
                crate::checkpoint::DType::BF16 => 0,
                crate::checkpoint::DType::F32 => 1,
                crate::checkpoint::DType::F16 => 2,
            };
            let width = if dtype == 1 { 4 } else { 2 };
            let raw = &self.weight.raw_bytes()[begin * input * width..end * input * width];
            let ok = unsafe {
                yue2_metal_linear(
                    x.data.as_ptr(),
                    raw.as_ptr(),
                    self.weight.cache_identity().0,
                    dtype,
                    i32::from(self.bf16),
                    y.data.as_mut_ptr(),
                    x.rows,
                    out,
                    input,
                )
            };
            if ok != 0 {
                self.finish(&mut y, begin);
                return y;
            }
        }
        let cached = if x.rows == 1 {
            converted_weight(&self.weight, self.bf16, begin * input, end * input)
        } else {
            None
        };
        if let Some(ref weight) = cached {
            unsafe {
                cblas_sgemv(
                    101,
                    111,
                    out as i32,
                    input as i32,
                    1.,
                    weight.as_ptr(),
                    input as i32,
                    x.data.as_ptr(),
                    1,
                    0.,
                    y.data.as_mut_ptr(),
                    1,
                );
            }
            self.finish(&mut y, begin);
            return y;
        }
        // Conversion panels bound RAM even for the 184704 x 2048 vocabulary.
        let panel = if x.rows >= 32 && metal_available() {
            1024
        } else {
            256
        };
        WEIGHT_SCRATCH.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            for start in (0..out).step_by(panel) {
                let end = (start + panel).min(out);
                scratch.resize((end - start) * input, 0.);
                self.weight.copy_range(
                    (begin + start) * input,
                    (begin + end) * input,
                    &mut scratch,
                );
                if self.bf16 && self.weight.dtype != crate::checkpoint::DType::BF16 {
                    round_slice(&mut scratch);
                }
                let w = &scratch[..];
                if x.rows == 1 {
                    unsafe {
                        cblas_sgemv(
                            101,
                            111,
                            (end - start) as i32,
                            input as i32,
                            1.,
                            w.as_ptr(),
                            input as i32,
                            x.data.as_ptr(),
                            1,
                            0.,
                            y.data[start..].as_mut_ptr(),
                            1,
                        );
                    }
                } else {
                    gemm(
                        &x.data,
                        w,
                        &mut y.data[start..],
                        x.rows,
                        end - start,
                        input,
                        true,
                        input,
                        input,
                        out,
                        0.,
                    );
                }
            }
        });
        self.finish(&mut y, begin);
        y
    }
    fn finish(&self, y: &mut Tensor, begin: usize) {
        let out = y.cols;
        for row in y.data.chunks_mut(out) {
            for (i, v) in row.iter_mut().enumerate() {
                if let Some(b) = &self.bias {
                    *v += if self.bf16 {
                        round_bf16(b[begin + i])
                    } else {
                        b[begin + i]
                    };
                }
                if self.bf16 {
                    *v = round_bf16(*v);
                }
            }
        }
    }
}
pub struct Norm {
    weight: Vec<f32>,
    eps: f32,
    pub bf16: bool,
}
impl Norm {
    pub fn new(weight: Weight, eps: f32, bf16: bool) -> Self {
        let mut values = weight.values();
        if bf16 {
            round_slice(&mut values);
        }
        Self {
            weight: values,
            eps,
            bf16,
        }
    }
    pub(crate) fn gpu_values(&self) -> *const f32 {
        self.weight.as_ptr()
    }
    pub fn apply(&self, x: &Tensor) -> Tensor {
        let mut y = x.clone();
        for row in y.data.chunks_mut(x.cols) {
            assert_eq!(row.len(), self.weight.len());
            let scale = (row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32 + self.eps)
                .sqrt()
                .recip();
            let scale = if self.bf16 { round_bf16(scale) } else { scale };
            for (v, w) in row.iter_mut().zip(&self.weight) {
                if self.bf16 {
                    *v = round_bf16(round_bf16(*v * scale) * *w);
                } else {
                    *v *= scale * w;
                }
            }
        }
        y
    }
    pub fn heads(&self, x: &mut Tensor, dim: usize) {
        for head in x.data.chunks_mut(dim) {
            let scale = (head.iter().map(|v| v * v).sum::<f32>() / dim as f32 + self.eps)
                .sqrt()
                .recip();
            let scale = if self.bf16 { round_bf16(scale) } else { scale };
            for (v, w) in head.iter_mut().zip(&self.weight) {
                *v = if self.bf16 {
                    round_bf16(round_bf16(*v * scale) * *w)
                } else {
                    *v * scale * w
                };
            }
        }
    }
}
