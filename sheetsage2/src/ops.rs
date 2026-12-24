//! FP32 operators. Frame-major matrices keep channels contiguous for Accelerate.
use std::borrow::Cow;
use yue_native::{
    Result,
    checkpoint::{DType, Weight, Weights},
    tensor::{Tensor, gemm, gemm_cpu, gpu_attention, softmax_row},
};

pub fn floats(w: &Weight) -> Cow<'_, [f32]> {
    if w.dtype == DType::F32 {
        // All bit patterns are valid floats. Safetensors uses little endian.
        let (prefix, values, suffix) = unsafe { w.raw_bytes().align_to::<f32>() };
        if cfg!(target_endian = "little") && prefix.is_empty() && suffix.is_empty() {
            return Cow::Borrowed(values);
        }
    }
    Cow::Owned(w.values())
}

pub struct Dense {
    pub weight: Weight,
    bias: Vec<f32>,
}
impl Dense {
    pub fn load(w: &Weights, name: &str, input: usize, output: usize) -> Result<Self> {
        Ok(Self {
            weight: w.checked(&format!("{name}.weight"), &[output, input])?,
            bias: w.checked(&format!("{name}.bias"), &[output])?.values(),
        })
    }
    pub fn apply(&self, x: &Tensor) -> Tensor {
        affine(x, &floats(&self.weight), &self.bias)
    }
    pub fn adapted(&self, x: &Tensor, adapter: &Weights, name: &str, scale: f32) -> Result<Tensor> {
        let a = adapter.checked(&format!("adapter.{name}.lora_A.weight"), &[64, 1024])?;
        let b = adapter.checked(&format!("adapter.{name}.lora_B.weight"), &[1024, 64])?;
        let mut merged = vec![0.; 1024 * 1024];
        gemm_cpu(
            &floats(&b),
            &floats(&a),
            &mut merged,
            1024,
            1024,
            64,
            false,
            64,
            1024,
            1024,
            0.,
        );
        for (delta, base) in merged.iter_mut().zip(floats(&self.weight).iter()) {
            *delta = *base + scale * *delta;
        }
        Ok(affine(x, &merged, &self.bias))
    }
}

pub fn affine(x: &Tensor, w: &[f32], bias: &[f32]) -> Tensor {
    let n = w.len() / x.cols;
    let mut out = Tensor::zeros(x.rows, n);
    gemm(
        &x.data,
        w,
        &mut out.data,
        x.rows,
        n,
        x.cols,
        true,
        x.cols,
        x.cols,
        n,
        0.,
    );
    if !bias.is_empty() {
        for row in out.data.chunks_exact_mut(n) {
            for (v, b) in row.iter_mut().zip(bias) {
                *v += b;
            }
        }
    }
    out
}

pub struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
    eps: f32,
}
impl Norm {
    pub fn load(w: &Weights, name: &str, n: usize, eps: f32) -> Result<Self> {
        Ok(Self {
            weight: w.checked(&format!("{name}.weight"), &[n])?.values(),
            bias: w.checked(&format!("{name}.bias"), &[n])?.values(),
            eps,
        })
    }
    pub fn apply(&self, x: &mut Tensor) {
        for row in x.data.chunks_exact_mut(x.cols) {
            let mean = row.iter().sum::<f32>() / x.cols as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / x.cols as f32;
            let scale = (var + self.eps).sqrt().recip();
            for ((v, w), b) in row.iter_mut().zip(&self.weight).zip(&self.bias) {
                *v = (*v - mean) * scale * w + b;
            }
        }
    }
}

unsafe extern "C" {
    fn erff(x: f32) -> f32;
}
pub fn gelu(x: &mut Tensor) {
    for v in &mut x.data {
        *v *= 0.5 * (1. + unsafe { erff(*v * std::f32::consts::FRAC_1_SQRT_2) });
    }
}

/// SDPA for 64-wide heads. Tile the CPU path to bound memory on full songs.
pub fn attend(q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> Tensor {
    let heads = q.cols / 64;
    let prefix = if causal { Some(k.rows - q.rows) } else { None };
    if let Some(out) = gpu_attention(q, k, v, heads, heads, 64, prefix) {
        return out;
    }
    let mut out = Tensor::zeros(q.rows, q.cols);
    let mut scratch = vec![0.; k.rows];
    let mut scores = vec![0.; q.rows.min(128) * k.rows];
    for base in (0..q.rows).step_by(128) {
        let rows = 128.min(q.rows - base);
        for offset in (0..q.cols).step_by(64) {
            let i = base * q.cols + offset;
            gemm_cpu(
                &q.data[i..],
                &k.data[offset..],
                &mut scores,
                rows,
                k.rows,
                64,
                true,
                q.cols,
                k.cols,
                k.rows,
                0.,
            );
            for (r, row) in scores.chunks_exact_mut(k.rows).take(rows).enumerate() {
                softmax_row(
                    row,
                    &mut scratch,
                    prefix.map_or(k.rows, |p| p + base + r + 1),
                    0.125,
                );
            }
            gemm_cpu(
                &scores,
                &v.data[offset..],
                &mut out.data[i..],
                rows,
                64,
                k.rows,
                false,
                k.rows,
                v.cols,
                q.cols,
                0.,
            );
        }
    }
    out
}
