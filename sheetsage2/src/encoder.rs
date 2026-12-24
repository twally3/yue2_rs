//! MERT-v2-FullSong with SheetSage2 attention adapters and learned layer mixing.
use crate::ops::{Dense, Norm, affine, attend, floats, gelu};
use std::ffi::c_void;
use yue_native::{
    Result,
    checkpoint::Weights,
    invalid,
    tensor::{Tensor, exp_to, gemm, softmax_row},
};

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn vDSP_DFT_zop_CreateSetup(
        previous: *mut c_void,
        length: usize,
        direction: i32,
    ) -> *mut c_void;
    fn vDSP_DFT_Execute(
        setup: *mut c_void,
        real: *const f32,
        imag: *const f32,
        re: *mut f32,
        im: *mut f32,
    );
    fn vDSP_DFT_DestroySetup(setup: *mut c_void);
}

pub struct Encoder {
    pub base: Weights,
    pub scale: Option<f32>,
}
impl Encoder {
    fn mel(&self, samples: &[f32]) -> Result<Tensor> {
        let load = |name: &str, shape: &[usize]| {
            self.base
                .checked(&format!("feature_extractor.{name}"), shape)
                .map(|w| w.values())
        };
        let window = load("spectrogram.window", &[2048])?;
        let bank = load("mel_scale.fb", &[1025, 128])?;
        let mean = load("mel_mean", &[128])?;
        let std = load("mel_std", &[128])?;
        let setup = unsafe { vDSP_DFT_zop_CreateSetup(std::ptr::null_mut(), 2048, 1) };
        if setup.is_null() {
            return Err(invalid("Cannot initialize vDSP FFT"));
        }
        let mut frame = [0f32; 2048];
        let zero = [0f32; 2048];
        let mut re = [0f32; 2048];
        let mut im = [0f32; 2048];
        // Centered, reflect-padded STFT, dropping the final center at len.
        let mut mel = Tensor::zeros(samples.len() / 240, 128);
        let mut power = Tensor::zeros(256, 1025);
        for start in (0..mel.rows).step_by(256) {
            let rows = 256.min(mel.rows - start);
            for t in 0..rows {
                for (j, v) in frame.iter_mut().enumerate() {
                    let i = ((start + t) * 240 + j).abs_diff(1024);
                    let i = if i >= samples.len() {
                        2 * samples.len() - 2 - i
                    } else {
                        i
                    };
                    *v = samples[i] * window[j];
                }
                unsafe {
                    vDSP_DFT_Execute(
                        setup,
                        frame.as_ptr(),
                        zero.as_ptr(),
                        re.as_mut_ptr(),
                        im.as_mut_ptr(),
                    )
                };
                for (j, v) in power.row_mut(t).iter_mut().enumerate() {
                    *v = re[j] * re[j] + im[j] * im[j];
                }
            }
            gemm(
                &power.data,
                &bank,
                &mut mel.data[start * 128..],
                rows,
                128,
                1025,
                false,
                1025,
                128,
                128,
                0.,
            );
        }
        unsafe { vDSP_DFT_DestroySetup(setup) };
        for row in mel.data.as_chunks_mut::<128>().0 {
            for (i, v) in row.iter_mut().enumerate() {
                *v = (10. * v.max(1e-10).log10() - mean[i]) / std[i].max(1e-5);
            }
        }
        Ok(mel)
    }

    fn depthwise(&self, x: &Tensor, name: &str, k: usize, bias: bool) -> Result<Tensor> {
        let c = x.cols;
        let w = self
            .base
            .checked(&format!("{name}.weight"), &[c, 1, k])?
            .values();
        let b = if bias {
            self.base.checked(&format!("{name}.bias"), &[c])?.values()
        } else {
            vec![0.; c]
        };
        let mut out = Tensor::zeros(x.rows, c);
        for row in out.data.chunks_exact_mut(c) {
            row.copy_from_slice(&b)
        }
        let mut tap = vec![0.; c];
        for j in 0..k {
            for (i, v) in tap.iter_mut().enumerate() {
                *v = w[i * k + j]
            }
            let src = j.saturating_sub(k / 2) * c;
            let dst = (k / 2).saturating_sub(j) * c;
            for (y, r) in out.data[dst..]
                .chunks_exact_mut(c)
                .zip(x.data[src..].chunks_exact(c))
            {
                for ((v, a), b) in y.iter_mut().zip(r).zip(&tap) {
                    *v += a * b;
                }
            }
        }
        Ok(out)
    }

    fn subsample(&self, mut x: Tensor) -> Result<Tensor> {
        let w = &self.base;
        for (index, (c, depth)) in [(128, 3), (512, 4), (1024, 5)].into_iter().enumerate() {
            let p = format!("subsampling_module.{index}");
            if index != 0 {
                let n = x.cols;
                Norm::load(w, &format!("{p}.resampling_layer.0"), n, 1e-6)?.apply(&mut x);
                // Fold stride-two pairs into channels and transpose the two kernel taps.
                let kernel = w
                    .checked(&format!("{p}.resampling_layer.2.weight"), &[c, n, 2])?
                    .values();
                let mut packed = vec![0.; kernel.len()];
                for (src, dst) in kernel
                    .chunks_exact(n * 2)
                    .zip(packed.chunks_exact_mut(n * 2))
                {
                    for i in 0..n {
                        dst[i] = src[2 * i];
                        dst[i + n] = src[2 * i + 1];
                    }
                }
                let b = w
                    .checked(&format!("{p}.resampling_layer.2.bias"), &[c])?
                    .values();
                x.cols *= 2;
                x.rows /= 2;
                x = affine(&x, &packed, &b);
            }
            for layer in 0..depth {
                let path = format!("{p}.convnext_layers.{layer}");
                let mut y = self.depthwise(&x, &format!("{path}.depthwise_block.1"), 7, true)?;
                let path = format!("{path}.pointwise_block");
                Norm::load(w, &format!("{path}.0"), c, 1e-6)?.apply(&mut y);
                y = Dense::load(w, &format!("{path}.1"), c, 4 * c)?.apply(&y);
                gelu(&mut y);
                let scale = w
                    .checked(&format!("{path}.3.weight"), &[1, 1, 4 * c])?
                    .values();
                let bias = w
                    .checked(&format!("{path}.3.bias"), &[1, 1, 4 * c])?
                    .values();
                response_norm(&mut y, &scale, &bias);
                x.add(
                    &Dense::load(w, &format!("{path}.4"), 4 * c, c)?.apply(&y),
                    false,
                );
            }
        }
        Ok(x)
    }

    fn ffn(&self, x: &mut Tensor, p: &str) -> Result<()> {
        let mut y = x.clone();
        Norm::load(&self.base, &format!("{p}_layer_norm"), 1024, 1e-5)?.apply(&mut y);
        y = Dense::load(&self.base, &format!("{p}.w_1"), 1024, 4096)?.apply(&y);
        gelu(&mut y);
        y = Dense::load(&self.base, &format!("{p}.w_2"), 4096, 1024)?.apply(&y);
        accumulate(x, &y, 0.5);
        Ok(())
    }

    fn attention(&self, x: &mut Tensor, p: &str, adapter: &Weights) -> Result<()> {
        let mut y = x.clone();
        Norm::load(&self.base, &format!("{p}.attn_layer_norm"), 1024, 1e-5)?.apply(&mut y);
        let project = |name: &str, z: &Tensor| {
            let path = format!("{p}.attn.{name}_proj");
            let dense = Dense::load(&self.base, &path, 1024, 1024)?;
            match self.scale {
                Some(scale) => dense.adapted(z, adapter, &path, scale),
                None => Ok(dense.apply(z)),
            }
        };
        let mut q = project("query", &y)?;
        let mut k = project("key", &y)?;
        let v = project("value", &y)?;
        rotary(&mut q, &mut k);
        x.add(&project("out", &attend(&q, &k, &v, false))?, false);
        Ok(())
    }

    fn conv(&self, x: &mut Tensor, p: &str) -> Result<()> {
        let w = &self.base;
        let mut y = x.clone();
        Norm::load(w, &format!("{p}.layer_norm"), 1024, 1e-5)?.apply(&mut y);
        let path = format!("{p}.conv_block");
        let a = w.checked(&format!("{path}.1.weight"), &[2048, 1024, 1])?;
        let z = affine(&y, &floats(&a), &[]);
        let mut gate = [0.; 1024];
        for (row, z) in y
            .data
            .as_chunks_mut::<1024>()
            .0
            .iter_mut()
            .zip(z.data.as_chunks::<2048>().0)
        {
            for (g, b) in gate.iter_mut().zip(&z[1024..]) {
                *g = -*b;
            }
            exp_to(&gate, row);
            for (v, a) in row.iter_mut().zip(z) {
                *v = a / (1. + *v);
            }
        }
        drop(z);
        y = self.depthwise(&y, &format!("{path}.3"), 31, false)?;
        Norm::load(w, &format!("{path}.4.1"), 1024, 1e-5)?.apply(&mut y);
        gelu(&mut y);
        let b = w.checked(&format!("{path}.6.weight"), &[1024, 1024, 1])?;
        x.add(&affine(&y, &floats(&b), &[]), false);
        Ok(())
    }

    pub fn encode(
        &self,
        adapter: &Weights,
        samples: &[f32],
        capture: &mut crate::features::Capture,
    ) -> Result<Tensor> {
        let mut coeff = adapter.checked("layer_weight", &[25])?.values();
        softmax_row(&mut coeff, &mut [0.; 25], 25, 1.);
        let mut x = self.subsample(self.mel(samples)?)?;
        capture.layer(&x);
        let mut mixed = Tensor::zeros(x.rows, x.cols);
        accumulate(&mut mixed, &x, coeff[0]);
        for (i, &weight) in coeff[1..].iter().enumerate() {
            let p = format!("layers.{i}");
            self.ffn(&mut x, &format!("{p}.ffn1"))?;
            self.attention(&mut x, &p, adapter)?;
            self.conv(&mut x, &format!("{p}.conv_module"))?;
            self.ffn(&mut x, &format!("{p}.ffn2"))?;
            Norm::load(&self.base, &format!("{p}.final_layer_norm"), 1024, 1e-5)?.apply(&mut x);
            capture.layer(&x);
            accumulate(&mut mixed, &x, weight);
        }
        let memory = Dense::load(adapter, "encoder_projection", 1024, 512)?.apply(&mixed);
        if !memory.finite() {
            return Err(invalid("Non-finite encoder output"));
        }
        capture.audio(&x, &mixed, &memory)?;
        Ok(memory)
    }
}

fn accumulate(x: &mut Tensor, y: &Tensor, weight: f32) {
    for (v, a) in x.data.iter_mut().zip(&y.data) {
        *v += weight * a;
    }
}
fn response_norm(x: &mut Tensor, scale: &[f32], bias: &[f32]) {
    let mut magnitude = vec![0f32; x.cols];
    for row in x.data.chunks_exact(x.cols) {
        for (m, v) in magnitude.iter_mut().zip(row) {
            *m += v * v;
        }
    }
    for v in &mut magnitude {
        *v = v.sqrt();
    }
    let mean = magnitude.iter().sum::<f32>() / x.cols as f32 + 1e-6;
    for (v, s) in magnitude.iter_mut().zip(scale) {
        *v = 1. + *v / mean * s;
    }
    for row in x.data.chunks_exact_mut(x.cols) {
        for ((v, m), b) in row.iter_mut().zip(&magnitude).zip(bias) {
            *v = *v * m + b;
        }
    }
}

fn rotary(q: &mut Tensor, k: &mut Tensor) {
    let freq: [f32; 32] = std::array::from_fn(|j| 10000f32.powf(j as f32 / 32.).recip());
    for t in 0..q.rows {
        let angles = freq.map(|f| (t as f32 * f).sin_cos());
        for row in [q.row_mut(t), k.row_mut(t)] {
            for head in row.as_chunks_mut::<64>().0 {
                for (i, (s, c)) in angles.iter().enumerate() {
                    let (a, b) = (head[i], head[i + 32]);
                    head[i] = a * c - b * s;
                    head[i + 32] = a * s + b * c;
                }
            }
        }
    }
}
