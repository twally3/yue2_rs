//! Native SheetSage2 transcription on macOS.
mod decoder;
mod encoder;
mod events;
mod export;
mod features;
mod notation;
mod ops;
mod spelling;
mod tokens;

pub use events::{Event, Note};
pub use features::FeatureOptions;
use std::path::{Path, PathBuf};
pub use tokens::{DEFAULT_PROMPTS, PROMPTS};
pub use yue_native::{Error, Result};
use yue_native::{
    audio,
    checkpoint::{Weights, resolve_model_with_options, sha256_file},
    invalid, json,
    tensor::Tensor,
};

pub const RATE: usize = 24000;
pub const MODEL: &str = "m-a-p/SheetSage2";
pub const REVISION: &str = "fc5537d158e6045d5f45b3410c831fce638ca4c1";
pub const WINDOW: usize = 300 * RATE;

#[derive(Clone, Debug)]
pub struct ModelOptions {
    pub local_files_only: bool,
    pub model: PathBuf,
    pub revision: Option<String>,
    pub base_model: Option<PathBuf>,
}
impl Default for ModelOptions {
    fn default() -> Self {
        Self {
            local_files_only: false,
            model: MODEL.into(),
            revision: None,
            base_model: None,
        }
    }
}
pub struct SheetSage2 {
    encoder: encoder::Encoder,
    weights: Weights,
}
impl SheetSage2 {
    /// Load a local or Hub checkpoint. The released adapter pins its MERT parent.
    pub fn load(options: &ModelOptions) -> Result<Self> {
        let revision = options
            .revision
            .as_deref()
            .or_else(|| (options.model == Path::new(MODEL)).then_some(REVISION));
        let dir = resolve_model_with_options(&options.model, revision, options.local_files_only)?;
        let cfg = json::read(dir.join("config.json"))?;
        if cfg.get("model_type")?.string()? != "sheetsage2"
            || cfg.get("tokenizer_schema_version")?.string()? != "v1"
            || cfg.get("time_hz")?.usize()? != 100
            || cfg.get("num_attention_heads")?.usize()? != 8
            || cfg.get("hidden_size")?.usize()? != 512
            || cfg.get("intermediate_size")?.usize()? != 2048
            || cfg.get("tokenizer_fingerprint")?.string()? != "5ba3325af0344c7f"
            || cfg.get("vocab_size")?.usize()? != tokens::VOCAB
            || cfg.get("lora_rank")?.usize()? != 64
            || cfg.get("input_audio_length")?.f64()? != 300.
            || cfg.get("sampling_rate")?.usize()? != RATE
            || cfg.get("decoder_layers")?.usize()? != 6
            || cfg.get("max_output_seq_len")?.usize()? != decoder::LIMIT
        {
            return Err(invalid(
                "Expected the released SheetSage2 v1 adapter configuration",
            ));
        }
        let backbone = cfg.get("backbone_config")?;
        for (name, expected) in [
            ("num_hidden_layers", 24),
            ("num_attention_heads", 16),
            ("hidden_size", 1024),
            ("intermediate_size", 4096),
            ("sampling_rate", RATE),
            ("hop_length", 240),
            ("n_fft", 2048),
            ("win_length", 2048),
            ("num_mel_bins", 128),
            ("conv_depthwise_kernel_size", 31),
            ("rotary_embedding_base", 10000),
        ] {
            if backbone.get(name)?.f64()? != expected as f64 {
                return Err(invalid(format!("Unsupported MERT {name}")));
            }
        }
        if backbone.get("subsampling_channels")? != &json::ids(&[128, 512, 1024])
            || backbone.get("subsampling_depths")? != &json::ids(&[3, 4, 5])
            || backbone.get("layer_norm_eps")?.f64()? != 1e-5
            || backbone.get("subsampling_layer_norm_eps")?.f64()? != 1e-6
        {
            return Err(invalid(
                "Unsupported MERT subsampling or normalization configuration",
            ));
        }
        if options.model == Path::new(MODEL)
            && revision == Some(REVISION)
            && sha256_file(dir.join("model.safetensors"))?
                != "b235f68091a5f5b644000f2b5acb57d1e70432aca2b34ab1b9cf27236e1f4274"
        {
            return Err(invalid("SheetSage2 adapter checksum mismatch"));
        }
        let weights = Weights::open(&dir)?;
        let encoder = match cfg.get("weights_format")?.string()? {
            "merged" => {
                if options.base_model.is_some() {
                    return Err(invalid("Merged model already contains its encoder"));
                }
                encoder::Encoder {
                    base: weights.submodule("encoder."),
                    scale: None,
                }
            }
            "adapter" => {
                let base = options
                    .base_model
                    .as_deref()
                    .unwrap_or(Path::new("m-a-p/MERT-v2-FullSong"));
                let path = resolve_model_with_options(
                    base,
                    Some(cfg.get("base_model_revision")?.string()?),
                    options.local_files_only,
                )?;
                if sha256_file(path.join("model.safetensors"))?
                    != cfg.get("base_model_sha256")?.string()?
                {
                    return Err(invalid(
                        "MERT parent digest does not match SheetSage2 configuration",
                    ));
                }
                let scale = cfg.get("lora_alpha")?.f64()? as f32 / 64.;
                encoder::Encoder {
                    base: Weights::open(path)?,
                    scale: Some(scale),
                }
            }
            _ => return Err(invalid("Expected adapter or merged SheetSage2 weights")),
        };
        Ok(Self { weights, encoder })
    }

    /// Predict a single window's symbolic sequence, including prompts and EOS.
    pub fn generate(&self, samples: &[f32], prompts: &[String]) -> Result<Vec<usize>> {
        let ids = tokens::prompt_ids(prompts)?;
        let memory = self.encode(samples)?;
        decoder::generate(
            &self.weights,
            &memory,
            ids,
            Some(samples.len() as f64 / RATE as f64),
            &mut features::Capture::default(),
        )
    }

    /// One 24 kHz mono window, right padded as in the training frontend.
    pub fn encode(&self, samples: &[f32]) -> Result<Tensor> {
        self.encode_window(samples, &mut features::Capture::default())
    }
    fn encode_window(&self, samples: &[f32], capture: &mut features::Capture) -> Result<Tensor> {
        validate(samples)?;
        if samples.len() > WINDOW {
            return Err(invalid("Encoder accepts at most 300 seconds per window"));
        }
        let mut padded = vec![0.; WINDOW];
        padded[..samples.len()].copy_from_slice(samples);
        self.encoder.encode(&self.weights, &padded, capture)
    }
}
fn validate(samples: &[f32]) -> Result<()> {
    if samples.len() < 1025 || !samples.iter().all(|s| s.is_finite()) {
        return Err(invalid(
            "Expected at least 1025 finite mono samples at 24 kHz",
        ));
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct Options {
    pub melody_only: bool,
    pub prompts: Vec<String>,
    pub max_seconds: Option<f64>,
    pub overlap: f64,
    pub lookahead: f64,
    pub paper: bool,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            melody_only: false,
            prompts: DEFAULT_PROMPTS.map(String::from).into(),
            max_seconds: None,
            overlap: 200.,
            lookahead: 100.,
            paper: false,
        }
    }
}
impl Options {
    pub fn validate(&self) -> Result<()> {
        self.limit()?;
        tokens::prompt_ids(&self.prompts)?;
        window_plan(1025, self)?;
        Ok(())
    }
    pub fn paper() -> Self {
        Self {
            paper: true,
            overlap: 100.,
            lookahead: 0.,
            ..Self::default()
        }
    }
    fn limit(&self) -> Result<Option<usize>> {
        if self.max_seconds.is_some_and(|s| !s.is_finite() || s <= 0.) {
            return Err(invalid("max-seconds must be finite and positive"));
        }
        Ok(self
            .max_seconds
            .map(|s| (s * RATE as f64).round_ties_even() as usize))
    }
}

#[derive(Debug)]
pub struct Window {
    pub start: f64,
    pub accept_start: f64,
    pub accept_end: f64,
    pub prefix_tokens: usize,
    pub tokens: Vec<usize>,
    pub events: usize,
    pub accepted_events: usize,
}

pub struct Transcription {
    pub audio: String,
    pub elapsed_seconds: f64,
    pub playback: json::Value,
    pub duration_seconds: f64,
    pub events: Vec<Event>,
    pub windows: Vec<Window>,
    pub warnings: Vec<String>,
    pub abc: Option<String>,
    pub abc_error: Option<String>,
    pub melody_only: bool,
    pub prompts: Vec<String>,
    pub labs: std::collections::BTreeMap<String, String>,
    pub midis: std::collections::BTreeMap<String, Vec<u8>>,
    pub abc_measures: usize,
    pub options: Options,
    pub model: PathBuf,
    pub base_model: PathBuf,
}

impl SheetSage2 {
    pub fn transcribe(&self, path: impl AsRef<Path>, options: &Options) -> Result<Transcription> {
        self.analyze_file(path.as_ref(), options, None)
    }
    /// Accept normalized mono samples at 24 kHz, with no file I/O.
    pub fn transcribe_pcm(&self, samples: &[f32], options: &Options) -> Result<Transcription> {
        self.analyze(samples, options, None)
    }

    /// Write standard outputs and stream optional features into a fresh directory.
    pub fn transcribe_to(
        &self,
        path: impl AsRef<Path>,
        options: &Options,
        output: impl AsRef<Path>,
        features: FeatureOptions,
    ) -> Result<Transcription> {
        let output = output.as_ref();
        let result = self.analyze_file(path.as_ref(), options, Some((output, features)))?;
        result.write_outputs(output)?;
        Ok(result)
    }
    fn analyze_file(
        &self,
        path: &Path,
        options: &Options,
        output: Option<(&Path, FeatureOptions)>,
    ) -> Result<Transcription> {
        options.validate()?;
        let samples = audio::read_mono(path, RATE as u32, options.limit()?)?;
        validate(&samples)?;
        if let Some((dir, _)) = output {
            export::create_output(dir)?;
        }
        let mut result = self.analyze(&samples, options, output)?;
        result.audio = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        Ok(result)
    }
    fn analyze(
        &self,
        samples: &[f32],
        options: &Options,
        output: Option<(&Path, FeatureOptions)>,
    ) -> Result<Transcription> {
        let started = std::time::Instant::now();
        let samples = &samples[..options.limit()?.unwrap_or(samples.len()).min(samples.len())];
        validate(samples)?;
        let prompt = tokens::prompt_ids(&options.prompts)?;
        let duration = samples.len() as f64 / RATE as f64;
        let mut events = vec![];
        let mut warnings = vec![];
        let mut windows = vec![];
        for (offset, from, to, last) in window_plan(samples.len(), options)? {
            let start = offset as f64 / RATE as f64;
            let mut ids = prompt.clone();
            let base = events::prefix(&mut ids, &events, start, from);
            if options.paper && ids.len() >= decoder::LIMIT - 16 {
                warnings.push("Overlap prefix exceeded context".into());
                ids = prompt.clone();
            } else if !options.paper && ids.len() >= decoder::LIMIT - 128 {
                return Err(invalid("Overlap prefix fills context. Reduce --overlap"));
            }
            let prefix_tokens = if ids.len() == prompt.len() {
                0
            } else {
                ids.len()
            };
            let mut capture = if let Some((root, opts)) = output {
                features::Capture::new(
                    root,
                    windows.len(),
                    start,
                    duration.min(start + 300.),
                    opts,
                )?
            } else {
                features::Capture::default()
            };
            let memory = self.encode_window(
                &samples[offset..samples.len().min(offset + WINDOW)],
                &mut capture,
            )?;
            let stop = (!options.paper).then_some(if last {
                duration - start
            } else {
                300. - options.lookahead
            });
            let tokens = decoder::generate(&self.weights, &memory, ids, stop, &mut capture)?;
            if tokens.len() > decoder::LIMIT {
                warnings.push(format!(
                    "Window {} reached the token limit",
                    windows.len() + 1
                ));
            }
            let decoded = events::decode(&tokens, windows.len(), base, &mut warnings)?;
            let count = decoded.len();
            let accepted = events::stitch(decoded, start, from, to, duration);
            windows.push(Window {
                start,
                accept_start: from,
                accept_end: to,
                prefix_tokens,
                tokens,
                events: count,
                accepted_events: accepted.len(),
            });
            capture.finish(windows.last().unwrap())?;
            events.extend(accepted);
        }
        if options.paper {
            events.sort_by(|a, b| {
                a.time
                    .total_cmp(&b.time)
                    .then(a.window.cmp(&b.window))
                    .then(a.source_subbeat.cmp(&b.source_subbeat))
            });
        } else {
            events.sort_by(|a, b| a.time.total_cmp(&b.time).then(a.subbeat.cmp(&b.subbeat)));
        }
        let mut result = Transcription {
            audio: "audio".into(),
            elapsed_seconds: 0.,
            playback: json::Value::Null,
            duration_seconds: duration,
            events,
            windows,
            warnings,
            abc: None,
            abc_error: None,
            melody_only: options.melody_only,
            prompts: prompt[1..prompt.len() - 1]
                .iter()
                .map(|id| PROMPTS[id - 4].to_owned())
                .collect(),
            labs: Default::default(),
            midis: Default::default(),
            abc_measures: 0,
            options: options.clone(),
            model: self.weights.directory.clone(),
            base_model: self.encoder.base.directory.clone(),
        };
        result.export();
        result.elapsed_seconds = started.elapsed().as_secs_f64();
        Ok(result)
    }
}

fn window_plan(samples: usize, options: &Options) -> Result<Vec<(usize, f64, f64, bool)>> {
    let (overlap, lookahead) = (options.overlap, options.lookahead);
    if !(0. <= lookahead && lookahead <= overlap && overlap < 300.)
        || (options.paper && (overlap, lookahead) != (100., 0.))
    {
        return Err(invalid(
            "Require 0 <= lookahead <= overlap < 300. Paper uses 100 and 0",
        ));
    }
    let hop = WINDOW - (overlap * RATE as f64).round_ties_even() as usize;
    if hop == 0 {
        return Err(invalid("Overlap leaves no samples for the next window"));
    }
    let mut start = 0;
    let mut from = 0.;
    let mut plan = vec![];
    loop {
        let last = start + WINDOW >= samples;
        let to = if last {
            samples as f64 / RATE as f64
        } else {
            start as f64 / RATE as f64 + 300. - lookahead
        };
        plan.push((start, from, to, last));
        if last {
            return Ok(plan);
        }
        from = to;
        start = (start + hop).min(samples - WINDOW);
    }
}
#[cfg(test)]
mod tests;
