use sheetsage2::{ModelOptions, Options, Result, SheetSage2};
use std::{collections::BTreeMap, path::PathBuf};
use yue_native::{invalid, tensor::backend_name};

const HELP: &str = "SheetSage2 · native macOS transcription

Usage: sheetsage2 AUDIO [OPTIONS]
  --output DIR            Fresh output directory (default output)
  --model PATH_OR_ID      Adapter (default m-a-p/SheetSage2)
  --revision COMMIT       Pin the adapter revision
  --base-model PATH_OR_ID MERT-v2-FullSong parent (pinned by adapter)
  --melody-only           Keep both melodies and omit chords from score and playback
  --preset default|paper  Windowing and generation policy
  --max-seconds SECONDS   Explicit input crop
  --overlap SECONDS       Window overlap (default 200)
  --lookahead SECONDS     Context after accepted events (default 100)
  --prompts NAME ...      Select tasks including timestamp
                          downbeat_meter structure key chord_full|chord_majmin
                          melody_full|melody_vocal
  --local-files-only      Require cached or local model files
  --export-embeddings     Save audio and decoder states
  --all-layers            Save all MERT layer outputs
  --export-logits         Save raw predictions
  --export-scores         Save grammar-masked predictions
  --help                  Show this help";

fn run() -> Result<()> {
    let mut args = std::env::args().skip(1).peekable();
    let mut input = None;
    let mut flags = BTreeMap::new();
    let mut prompts = vec![];
    while let Some(arg) = args.next() {
        let value = match arg.as_str() {
            "--help" | "-h" => {
                println!("{HELP}");
                return Ok(());
            }
            "--melody-only"
            | "--local-files-only"
            | "--export-embeddings"
            | "--all-layers"
            | "--export-logits"
            | "--export-scores" => String::new(),
            "--prompts" => {
                while args.peek().is_some_and(|s| !s.starts_with("--")) {
                    prompts.push(args.next().unwrap());
                }
                if prompts.is_empty() {
                    return Err(invalid("Missing prompt names"));
                }
                String::new()
            }
            "--output" | "--model" | "--revision" | "--base-model" | "--max-seconds"
            | "--overlap" | "--lookahead" | "--preset" => args
                .next()
                .filter(|v| !v.starts_with("--"))
                .ok_or_else(|| invalid(format!("Missing value for {arg}")))?,
            _ if !arg.starts_with('-') && input.is_none() => {
                input = Some(PathBuf::from(arg));
                continue;
            }
            _ => return Err(invalid(format!("Unexpected argument {arg}"))),
        };
        if flags.insert(arg.clone(), value).is_some() {
            return Err(invalid(format!("Duplicate {arg}")));
        }
    }
    let path = input.ok_or_else(|| invalid(HELP))?;
    if !path.is_file() {
        return Err(invalid(format!("Missing audio file {}", path.display())));
    }
    let output = flags
        .get("--output")
        .map_or_else(|| PathBuf::from("output"), PathBuf::from);
    if output.exists() {
        return Err(invalid("Choose a fresh output directory"));
    }
    let mut options = match flags
        .get("--preset")
        .map(String::as_str)
        .unwrap_or("default")
    {
        "default" => Options::default(),
        "paper" => Options::paper(),
        _ => return Err(invalid("Expected default or paper")),
    };
    options.melody_only = flags.contains_key("--melody-only");
    if !prompts.is_empty() {
        options.prompts = prompts;
    }
    if let Some(s) = flags.get("--overlap") {
        options.overlap = s.parse()?;
    }
    if let Some(s) = flags.get("--lookahead") {
        options.lookahead = s.parse()?;
    }
    if let Some(s) = flags.get("--max-seconds") {
        options.max_seconds = Some(s.parse()?);
    }
    options.validate()?;
    let mut model = ModelOptions::default();
    if let Some(id) = flags.get("--model") {
        model.model = id.into();
    }
    model.revision = flags.remove("--revision");
    model.base_model = flags.get("--base-model").map(PathBuf::from);
    model.local_files_only = flags.contains_key("--local-files-only");
    eprintln!("SheetSage2 FP32 · {}", backend_name());
    let capture = sheetsage2::FeatureOptions {
        embeddings: flags.contains_key("--export-embeddings"),
        all_layers: flags.contains_key("--all-layers"),
        logits: flags.contains_key("--export-logits"),
        scores: flags.contains_key("--export-scores"),
    };
    let result = SheetSage2::load(&model)?.transcribe_to(path, &options, &output, capture)?;
    for warning in &result.warnings {
        eprintln!("Warning: {warning}")
    }
    println!(
        "Saved {} events in {}",
        result.events.len(),
        output.display()
    );
    if let Some(error) = result.abc_error {
        if options.melody_only {
            return Err(invalid(format!("Melody-only ABC unavailable: {error}")));
        }
        eprintln!("ABC unavailable: {error}");
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("SheetSage2: {e}");
        std::process::exit(1)
    }
}
