//! Optional per-window safetensors. Stream predictions in batches of 32 rows.
use crate::{
    Window,
    tokens::{Grammar, VOCAB},
};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};
use yue_native::{
    Result,
    json::{self, Value, object},
    tensor::Tensor,
};

#[derive(Default, Clone, Copy, Debug)]
pub struct FeatureOptions {
    pub embeddings: bool,
    pub all_layers: bool,
    pub logits: bool,
    pub scores: bool,
}

enum Data<'a> {
    Float(&'a [f32]),
    Times(&'a [f64]),
    Ids(&'a [i64]),
    Mask(&'a [u8]),
}
struct Field<'a> {
    name: String,
    shape: Vec<usize>,
    data: Data<'a>,
}
impl<'a> Field<'a> {
    fn hidden(name: &str, x: &'a Tensor) -> Self {
        Self {
            name: name.into(),
            shape: vec![1, x.rows, x.cols],
            data: Data::Float(&x.data),
        }
    }
}
impl Data<'_> {
    fn bytes(&self) -> (&'static str, &[u8]) {
        // macOS targets are little-endian. Only primitive slices without padding.
        fn bytes<T>(v: &[T]) -> &[u8] {
            unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) }
        }
        match self {
            Self::Float(v) => ("F32", bytes(v)),
            Self::Times(v) => ("F64", bytes(v)),
            Self::Ids(v) => ("I64", bytes(v)),
            Self::Mask(v) => ("BOOL", v),
        }
    }
}
fn write_file(path: &Path, fields: &[Field<'_>]) -> Result<()> {
    let mut offset = 0;
    let header = object(fields.iter().map(|field| {
        let (dtype, bytes) = field.data.bytes();
        let start = offset;
        offset += bytes.len();
        (
            field.name.clone(),
            object([
                ("dtype", dtype.into()),
                ("shape", json::ids(&field.shape)),
                ("data_offsets", json::ids(&[start, offset])),
            ]),
        )
    }));
    let mut header = json::stringify(&header);
    while !header.len().is_multiple_of(8) {
        header.push(' ');
    }
    let mut writer = BufWriter::new(File::create(path)?);
    writer.write_all(&(header.len() as u64).to_le_bytes())?;
    writer.write_all(header.as_bytes())?;
    for f in fields {
        writer.write_all(f.data.bytes().1)?;
    }
    writer.flush()?;
    Ok(())
}

#[derive(Default)]
pub(crate) struct Capture {
    opts: FeatureOptions,
    dir: PathBuf,
    files: Vec<Value>,
    start: f64,
    end: f64,
    states: Vec<Tensor>,
    positions: Vec<i64>,
    logits: Vec<f32>,
    scores: Vec<f32>,
    decoder: Vec<f32>,
}
impl Capture {
    pub fn new(
        root: &Path,
        index: usize,
        start: f64,
        end: f64,
        opts: FeatureOptions,
    ) -> Result<Self> {
        let dir = root.join(format!("tensors/window-{index:04}"));
        if opts.embeddings || opts.all_layers || opts.logits || opts.scores {
            fs::create_dir_all(&dir)?;
        }
        Ok(Self {
            opts,
            dir,
            start,
            end,
            ..Default::default()
        })
    }
    pub fn layer(&mut self, x: &Tensor) {
        if self.opts.all_layers {
            self.states.push(x.clone());
        }
    }
    pub fn audio(&mut self, x: &Tensor, mixed: &Tensor, memory: &Tensor) -> Result<()> {
        if !self.opts.embeddings && !self.opts.all_layers {
            return Ok(());
        }
        let times: Vec<_> = (0..x.rows).map(|i| self.start + i as f64 / 25.).collect();
        let mask: Vec<_> = times.iter().map(|&t| u8::from(t < self.end)).collect();
        let mut fields = vec![
            Field::hidden("encoder_last_hidden_state", memory),
            Field::hidden("mixed_hidden_state", mixed),
            Field::hidden("backbone_last_hidden_state", x),
            Field {
                name: "frame_times".into(),
                shape: vec![x.rows],
                data: Data::Times(&times),
            },
            Field {
                name: "feature_attention_mask".into(),
                shape: vec![1, x.rows],
                data: Data::Mask(&mask),
            },
        ];
        if let Some((input, layers)) = self.states.split_first() {
            fields.push(Field::hidden("input_hidden_state", input));
            for (i, layer) in layers.iter().enumerate() {
                fields.push(Field::hidden(&format!("backbone_hidden_states.{i}"), layer));
            }
        }
        write_file(&self.dir.join("audio.safetensors"), &fields)?;
        self.states.clear();
        self.files.push("audio.safetensors".into());
        Ok(())
    }
    pub fn needs_final_state(&self) -> bool {
        self.opts.embeddings
    }
    pub fn hidden(&mut self, x: &Tensor) {
        if self.opts.embeddings {
            self.decoder.extend_from_slice(&x.data);
        }
    }
    pub fn prediction(&mut self, pos: usize, values: &[f32], grammar: &Grammar) -> Result<()> {
        if !self.opts.scores && !self.opts.logits {
            return Ok(());
        }
        self.positions.push(pos as i64);
        if self.opts.logits {
            self.logits.extend_from_slice(values);
        }
        if self.opts.scores {
            self.scores.extend(values.iter().enumerate().map(|(i, &v)| {
                if grammar.allowed(i) {
                    v
                } else {
                    f32::NEG_INFINITY
                }
            }));
        }
        if self.positions.len() == 32 {
            self.flush()?;
        }
        Ok(())
    }
    fn flush(&mut self) -> Result<()> {
        let Some(first) = self.positions.first() else {
            return Ok(());
        };
        let name = format!("tokens-{first:04}.safetensors");
        let n = self.positions.len();
        let mut fields = vec![Field {
            name: "token_position".into(),
            shape: vec![n],
            data: Data::Ids(&self.positions),
        }];
        for (label, v) in [("logits", &self.logits), ("scores", &self.scores)] {
            if !v.is_empty() {
                fields.push(Field {
                    name: label.into(),
                    shape: vec![n, VOCAB],
                    data: Data::Float(v),
                });
            }
        }
        write_file(&self.dir.join(&name), &fields)?;
        self.files.push(name.into());
        self.positions.clear();
        self.logits.clear();
        self.scores.clear();
        Ok(())
    }
    pub fn finish(mut self, w: &Window) -> Result<()> {
        self.flush()?;
        for (i, data) in self.decoder.chunks(64 * 512).enumerate() {
            let n = data.len() / 512;
            let start = i * 64;
            let ids: Vec<_> = w.tokens[start..start + n]
                .iter()
                .map(|&t| t as i64)
                .collect();
            let pos: Vec<_> = (start as i64..(start + n) as i64).collect();
            let name = format!("decoder-{start:04}.safetensors");
            write_file(
                &self.dir.join(&name),
                &[
                    Field {
                        name: "decoder_hidden_state".into(),
                        shape: vec![1, n, 512],
                        data: Data::Float(data),
                    },
                    Field {
                        name: "input_token_ids".into(),
                        shape: vec![1, n],
                        data: Data::Ids(&ids),
                    },
                    Field {
                        name: "token_positions".into(),
                        shape: vec![n],
                        data: Data::Ids(&pos),
                    },
                ],
            )?;
            self.files.push(name.into());
        }
        if !self.files.is_empty() {
            json::write(self.dir.join("index.json"),&object([
                ("start",self.start.into()),("end",self.end.into()),("accept_start",w.accept_start.into()),
                ("accept_end",w.accept_end.into()),("frame_rate",25usize.into()),("files",Value::Array(self.files)),
                ("token_position_convention","Logits predict token_position. Decoder states correspond to input_token_ids.".into())
            ]))?;
        }
        Ok(())
    }
}
