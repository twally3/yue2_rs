//! Incremental BART decoder. Cross-attention keys/values are fixed per window.
use crate::{
    ops::{Dense, Norm, affine, attend, floats, gelu},
    tokens::{EOS, Grammar, METER, TIME, VOCAB},
};
use yue_native::{
    Result,
    checkpoint::{Weight, Weights},
    invalid,
    tensor::Tensor,
};

pub const LIMIT: usize = 5120;
struct Attention {
    query: Dense,
    key: Dense,
    value: Dense,
    out: Dense,
    norm: Norm,
    k: Tensor,
    v: Tensor,
}
impl Attention {
    fn load(w: &Weights, p: &str, memory: Option<&Tensor>) -> Result<Self> {
        let proj = |s: &str| Dense::load(w, &format!("{p}.{s}_proj"), 512, 512);
        let key = proj("k")?;
        let value = proj("v")?;
        let cache = |proj: &Dense| memory.map_or_else(|| Tensor::zeros(0, 512), |x| proj.apply(x));
        Ok(Self {
            query: proj("q")?,
            out: proj("out")?,
            k: cache(&key),
            v: cache(&value),
            key,
            value,
            norm: Norm::load(w, &format!("{p}_layer_norm"), 512, 1e-5)?,
        })
    }
    fn apply(&mut self, x: &mut Tensor, causal: bool) {
        if causal {
            self.k.append(&self.key.apply(x));
            self.v.append(&self.value.apply(x));
        }
        let y = attend(&self.query.apply(x), &self.k, &self.v, causal);
        x.add(&self.out.apply(&y), false);
        self.norm.apply(x);
    }
}
struct Layer {
    self_attn: Attention,
    cross: Attention,
    fc1: Dense,
    fc2: Dense,
    norm: Norm,
}
impl Layer {
    fn load(w: &Weights, i: usize, memory: &Tensor) -> Result<Self> {
        let p = format!("decoder.layers.{i}");
        Ok(Self {
            self_attn: Attention::load(w, &format!("{p}.self_attn"), None)?,
            cross: Attention::load(w, &format!("{p}.encoder_attn"), Some(memory))?,
            fc1: Dense::load(w, &format!("{p}.fc1"), 512, 2048)?,
            fc2: Dense::load(w, &format!("{p}.fc2"), 2048, 512)?,
            norm: Norm::load(w, &format!("{p}.final_layer_norm"), 512, 1e-5)?,
        })
    }
    fn apply(&mut self, x: &mut Tensor) {
        self.self_attn.apply(x, true);
        self.cross.apply(x, false);
        let mut y = self.fc1.apply(x);
        gelu(&mut y);
        x.add(&self.fc2.apply(&y), false);
        self.norm.apply(x);
    }
}

struct Decoder {
    layers: Vec<Layer>,
    tokens: Weight,
    positions: Weight,
    norm: Norm,
    offset: usize,
}
impl Decoder {
    fn new(w: &Weights, memory: &Tensor) -> Result<Self> {
        Ok(Self {
            tokens: w.checked("token_embedding.weight", &[VOCAB, 512])?,
            positions: w.checked("decoder.embed_positions.weight", &[LIMIT + 2, 512])?,
            norm: Norm::load(w, "decoder.layernorm_embedding", 512, 1e-5)?,
            layers: (0..6)
                .map(|i| Layer::load(w, i, memory))
                .collect::<Result<_>>()?,
            offset: 0,
        })
    }

    fn forward(&mut self, ids: &[usize], capture: &mut crate::features::Capture) -> Tensor {
        let mut x = Tensor::zeros(ids.len(), 512);
        let tokens = floats(&self.tokens);
        let positions = floats(&self.positions);
        for (i, &id) in ids.iter().enumerate() {
            let pos = (self.offset + i + 2) * 512;
            for (j, v) in x.row_mut(i).iter_mut().enumerate() {
                *v = tokens[id * 512 + j] + positions[pos + j];
            }
        }
        self.offset += ids.len();
        self.norm.apply(&mut x);
        for layer in &mut self.layers {
            layer.apply(&mut x);
        }
        capture.hidden(&x);
        affine(&x.slice(ids.len() - 1, ids.len()), &tokens, &[])
    }
}

pub fn generate(
    w: &Weights,
    memory: &Tensor,
    mut ids: Vec<usize>,
    stop: Option<f64>,
    capture: &mut crate::features::Capture,
) -> Result<Vec<usize>> {
    let mut grammar = Grammar::default();
    for &id in ids.iter().skip_while(|&&t| t != 3).skip(1) {
        grammar.update(id);
    }
    let mut decoder = Decoder::new(w, memory)?;
    while ids.len() < LIMIT {
        let logits = decoder.forward(&ids[decoder.offset..], capture);
        capture.prediction(ids.len(), &logits.data, &grammar)?;
        let mut best = f32::NEG_INFINITY;
        let mut next = 0;
        for (id, &value) in logits.data.iter().enumerate() {
            if value > best && grammar.allowed(id) {
                best = value;
                next = id;
            }
        }
        if !best.is_finite() {
            return Err(invalid("No finite permitted decoder logit"));
        }
        ids.push(next);
        if next == EOS {
            break;
        }
        if (TIME..METER).contains(&next) && stop.is_some_and(|s| (next - TIME) as f64 / 100. >= s) {
            break;
        }
        grammar.update(next);
    }
    if ids.last() != Some(&EOS) && capture.needs_final_state() {
        decoder.forward(&ids[decoder.offset..], capture);
    }
    if ids.last() != Some(&EOS) {
        ids.push(EOS);
    }
    Ok(ids)
}
