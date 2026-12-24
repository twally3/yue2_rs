//! Direct audio covers, including the handoff from transcription to generation.
use std::{fs, path::Path, process::Command};
use yue2_rs::{Result, audio, json, pipeline::SymbolicPlan, tensor::Tensor};

#[test]
fn rejects_conflicting_cover_sources_and_modes() {
    let source = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/song.json");
    for (args, expected) in [
        (
            vec!["plan", "--cover-audio", source, "--abc-file", source],
            "without --abc-file",
        ),
        (
            vec!["generate", "--cover-audio", source, "--plan", source],
            "without --abc-file",
        ),
        (
            vec!["plan", "--cover-audio", source, "--cot", "off"],
            "requires cot=melody or full",
        ),
        (
            vec!["decode", "--cover-audio", source],
            "requires plan or generate",
        ),
        (
            vec!["plan", "--mert-model", "./missing"],
            "require --cover-audio",
        ),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_yue2_rs"))
            .args(args)
            .args([
                "--output",
                "unused",
                "--model",
                "./missing",
                "--vae",
                "./missing",
            ])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
        let message = String::from_utf8_lossy(&output.stderr);
        assert!(message.contains(expected), "{message}");
    }
}

#[test]
#[ignore = "requires the four cached models, Metal and Core Audio"]
fn direct_cover_saves_both_stages() -> Result<()> {
    // Use local paths so an integration test never downloads missing weights.
    let cache = Path::new(env!("CARGO_MANIFEST_DIR")).join("../models");
    let adapter = cache.join("m-a-p--SheetSage2").join(sheetsage2::REVISION);
    let metadata = json::read(adapter.join("config.json"))?;
    let mert = cache
        .join("m-a-p--MERT-v2-FullSong")
        .join(metadata.get("base_model_revision")?.string()?);
    let cached_main = |name: &str| -> Result<_> {
        let dir = cache.join(name);
        Ok(dir.join(fs::read_to_string(dir.join("refs/main"))?.trim()))
    };
    let mut command = Command::new(env!("CARGO_BIN_EXE_yue2_rs"));
    command
        .args(["generate", "--sheetsage-model"])
        .arg(adapter)
        .arg("--mert-model")
        .arg(mert)
        .arg("--model")
        .arg(cached_main("m-a-p--YuE2-3B")?)
        .arg("--vae")
        .arg(cached_main("m-a-p--YuE2-Vae")?);

    let root = std::env::temp_dir().join(format!("yue2-cover-{}", std::process::id()));
    fs::create_dir(&root)?;
    let source = root.join("silence.flac");
    let config = root.join("config.json");
    let output = root.join("output");
    audio::save_flac(&source, &Tensor::zeros(24000, 1), 24000)?;
    // One frame exercises the real decoder and artifact writer without a full render.
    fs::write(
        &config,
        r#"{"semantic":{"min_tokens":1,"max_tokens":1},"ode_steps":1}"#,
    )?;
    command
        .arg("--cover-audio")
        .arg(source)
        .arg("--config")
        .arg(config)
        .arg("--output")
        .arg(&output);
    let run = command.output()?;
    // Exit 1 means intentional token truncation. Save errors return 2.
    assert_eq!(
        run.status.code(),
        Some(1),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let score = fs::read_to_string(output.join("transcription/score.abc"))?;
    assert!(!score.trim().is_empty());
    assert_eq!(SymbolicPlan::load(&output)?.abc, Some(score));
    let result = json::read(output.join("result.json"))?;
    for name in [
        "audio.flac",
        "semantic.npy",
        "latent.npy",
        "request.json",
        "config.json",
    ] {
        let digest = result
            .get("artifacts")?
            .get(name)?
            .get("sha256")?
            .string()?;
        assert_eq!(audio::sha256_file(output.join(name))?, digest);
    }
    let retry = command.output()?;
    assert_eq!(retry.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&retry.stderr).contains("fresh output directory"));
    fs::remove_dir_all(root)?;
    Ok(())
}
