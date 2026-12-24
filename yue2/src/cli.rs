use crate::{
    Result, audio, invalid, json,
    pipeline::{ArtifactDirectory, Pipeline, SymbolicPlan},
    protocol::{Cot, SongRequest},
};
use std::{collections::BTreeMap, path::PathBuf};
pub fn run(default_command: &str) -> Result<i32> {
    let mut args = std::env::args().skip(1).peekable();
    let command = if args.peek().is_some_and(|s| !s.starts_with('-')) {
        args.next().unwrap()
    } else {
        default_command.into()
    };
    let mut flags = BTreeMap::new();
    while let Some(arg) = args.next() {
        if arg == "--help" || arg == "-h" {
            println!(
                "YuE2 native macOS inference\n\nUsage: yue2_rs [generate|plan|decode] --output PATH [OPTIONS]\n\n  --request FILE          JSON song request (default yue2/examples/song.json)\n  --abc-file FILE         External ABC score\n  --cover-audio FILE      Transcribe audio before plan or generate (default melody)\n  --sheetsage-model ID    SheetSage2 adapter path or Hub ID\n  --sheetsage-revision ID Pin the adapter revision\n  --mert-model ID         MERT-v2-FullSong path or Hub ID\n  --cot full|melody|off    Symbolic planning mode\n  --model PATH_OR_ID      YuE2-3B checkpoint (default m-a-p/YuE2-3B)\n  --vae PATH_OR_ID        Stereo VAE checkpoint (default m-a-p/YuE2-Vae)\n  --revision COMMIT       Pin the transformer revision\n  --vae-revision COMMIT   Pin the VAE revision\n  --seed INTEGER          Request-local seed\n  --config FILE           Native generation configuration overrides\n  --ode-steps N           Acoustic midpoint steps (overrides config, default 32)\n  --plan DIRECTORY        Restore an exact saved plan for generation\n  --latent FILE           FP32 latent.npy for decode\n  --vae-core-frames N      Decoder tile size (default 512)\n\nRun cargo run --release --example generate -- --output outputs/create"
            );
            return Ok(0);
        }
        if ![
            "--output",
            "--request",
            "--abc-file",
            "--cover-audio",
            "--sheetsage-model",
            "--sheetsage-revision",
            "--mert-model",
            "--cot",
            "--model",
            "--vae",
            "--seed",
            "--config",
            "--ode-steps",
            "--plan",
            "--latent",
            "--vae-core-frames",
            "--revision",
            "--vae-revision",
        ]
        .contains(&arg.as_str())
        {
            return Err(invalid(format!("Unknown option {arg}")));
        }
        let value = args
            .next()
            .ok_or_else(|| invalid(format!("Missing value for {arg}")))?;
        if flags.insert(arg, value).is_some() {
            return Err(invalid("Duplicate command-line option"));
        }
    }
    let cover = flags.get("--cover-audio");
    if let Some(source) = cover {
        if !matches!(command.as_str(), "plan" | "generate")
            || ["--abc-file", "--plan", "--latent"]
                .iter()
                .any(|&k| flags.contains_key(k))
        {
            return Err(invalid(
                "--cover-audio requires plan or generate without --abc-file, --plan or --latent",
            ));
        }
        if !std::path::Path::new(source).is_file() {
            return Err(invalid(format!("Missing source audio {source}")));
        }
    } else if ["--sheetsage-model", "--sheetsage-revision", "--mert-model"]
        .iter()
        .any(|&k| flags.contains_key(k))
    {
        return Err(invalid("Transcription model options require --cover-audio"));
    }
    let ode_steps = flags
        .get("--ode-steps")
        .map(|value| value.parse::<std::num::NonZeroUsize>())
        .transpose()
        .map_err(|_| invalid("--ode-steps must be a positive integer"))?;
    if ode_steps.is_some() && command != "generate" {
        return Err(invalid("--ode-steps applies only to generate"));
    }
    let output = PathBuf::from(
        flags
            .get("--output")
            .ok_or_else(|| invalid("--output is required"))?,
    );
    if output.exists() {
        return Err(invalid("Choose a fresh output directory"));
    }
    let model = flags.get("--model").map_or("m-a-p/YuE2-3B", String::as_str);
    let vae = flags.get("--vae").map_or("m-a-p/YuE2-Vae", String::as_str);
    let core_frames = flags
        .get("--vae-core-frames")
        .map_or(Ok(512), |s| s.parse::<usize>())?;
    if core_frames == 0 {
        return Err(invalid("Decoder tile size must be positive"));
    }
    if command == "decode" {
        let latent = flags
            .get("--latent")
            .ok_or_else(|| invalid("decode requires --latent"))?;
        let vae_path = crate::checkpoint::resolve_model(
            std::path::Path::new(vae),
            flags.get("--vae-revision").map(String::as_str),
        )?;
        crate::pipeline::verify_weights(&vae_path)?;
        eprintln!("Matrix backend: {}", crate::tensor::backend_name());
        let decoder = crate::vae::Vae::open(vae_path, true)?;
        let mut audio = decoder.decode_tiled(&audio::load_tensor(latent)?, core_frames, 16)?;
        for v in &mut audio.data {
            *v = v.clamp(-1., 1.);
        }
        audio::save_flac(&output, &audio, decoder.sample_rate)?;
        println!("{}", output.display());
        return Ok(0);
    }
    let input = if let Some(path) = flags.get("--request") {
        json::read(path)?
    } else {
        json::parse(include_str!("../examples/song.json"))?
    };
    let mut request = SongRequest::from_json(&input)?;
    if let Some(abc) = flags.get("--abc-file") {
        request.abc = Some(std::fs::read_to_string(abc)?);
    }
    if let Some(cot) = flags.get("--cot") {
        request.cot = Cot::parse(cot)?;
    }
    if let Some(seed) = flags.get("--seed") {
        request.seed = seed.parse()?;
    }
    request.validate()?;
    let generation_config = flags
        .get("--config")
        .map(|path| crate::protocol::GenerationConfig::from_json(&json::read(path)?))
        .transpose()?;
    let cover_dir = if let Some(source) = cover {
        if request.abc.is_some() {
            return Err(invalid("A cover source conflicts with request ABC"));
        }
        if !flags.contains_key("--cot")
            && (!flags.contains_key("--request") || input.optional("cot").is_none())
        {
            request.cot = Cot::Melody;
        }
        if request.cot == Cot::Off {
            return Err(invalid("--cover-audio requires cot=melody or full"));
        }
        let mut model = sheetsage2::ModelOptions::default();
        if let Some(id) = flags.get("--sheetsage-model") {
            model.model = id.into();
        }
        model.revision = flags.get("--sheetsage-revision").cloned();
        model.base_model = flags.get("--mert-model").map(PathBuf::from);
        let options = sheetsage2::Options {
            melody_only: request.cot == Cot::Melody,
            ..Default::default()
        };
        eprintln!("Transcribing {source} with SheetSage2");
        let result = sheetsage2::SheetSage2::load(&model)?.transcribe(source, &options)?;
        let directory = ArtifactDirectory::create(&output)?;
        let dir = output.join("transcription");
        result.save(&dir)?;
        for warning in &result.warnings {
            eprintln!("SheetSage2: {warning}");
        }
        eprintln!("Transcription saved in {}", dir.display());
        request = request.with_transcription(&result)?;
        Some(directory)
    } else {
        None
    };
    let mut pipe = Pipeline::from_pretrained_revision(
        model,
        vae,
        flags.get("--revision").map(String::as_str),
        flags.get("--vae-revision").map(String::as_str),
    )?;
    if let Some(config) = generation_config {
        pipe.generation_config = config;
    }
    if let Some(steps) = ode_steps {
        pipe.generation_config.ode_steps = steps.get();
    }
    pipe.vae_core_frames = core_frames;
    match command.as_str() {
        "plan" => {
            let plan = pipe.plan(request, None)?;
            plan.save(&output)?;
            println!("{}", output.display());
            Ok(i32::from(plan.truncated))
        }
        "generate" => {
            if let Some(saved) = flags.get("--plan") {
                if ["--abc-file", "--request", "--cot", "--seed"]
                    .iter()
                    .any(|&k| flags.contains_key(k))
                {
                    return Err(invalid(
                        "Exact --plan reuse cannot override its request; pass edited ABC using --abc-file",
                    ));
                }
                let plan = SymbolicPlan::load(saved)?;
                let result = pipe.render_plan(plan, std::time::Instant::now())?;
                result.save_artifacts(&output)?;
                println!("{}", output.join("audio.flac").display());
                return Ok(i32::from(result.truncated()));
            }
            let song = pipe.generate(request)?;
            match cover_dir {
                Some(directory) => song.write_artifacts(directory)?,
                None => song.save_artifacts(&output)?,
            }
            println!(
                "{}",
                json::stringify(&json::object([
                    (
                        "audio",
                        output
                            .join("audio.flac")
                            .to_string_lossy()
                            .into_owned()
                            .into()
                    ),
                    (
                        "truncated",
                        json::object([
                            ("abc", song.semantic.plan.truncated.into()),
                            ("semantic", song.semantic.truncated.into())
                        ])
                    )
                ]))
            );
            Ok(i32::from(song.truncated()))
        }
        _ => Err(invalid("Command must be generate, plan or decode")),
    }
}
