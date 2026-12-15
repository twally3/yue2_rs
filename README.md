# YuE2 in Rust

Native inference for the YuE2-3B AR–NAR Mixture-of-Transformers and YuE2 Oobleck VAE on macOS 11 or later, Intel and Apple Silicon. There are no Cargo dependencies. Large matrix operations use Apple's Metal Performance Shaders when a supported GPU is available, with Accelerate for CPU execution. The frozen tokenizer uses macOS ICU, checkpoint integrity uses CommonCrypto, and FLAC export uses CoreAudio. The small Objective-C bridge to Metal is compiled with the system Clang compiler.

The implementation reads the original BF16/FP32 safetensors checkpoints directly. It preserves the native prompt protocol, Unicode NFC/BPE tokenizer, grouped-query attention and RoPE, separate AR/NAR attention and MLP paths, request-local sampling and CFG, full-song acoustic noise and original chunk boundaries, 32-step midpoint flow matching, and FP32 VAE decoding with exact-core halo cropping. On Metal, an Apple MPSGraph keeps the decoder's convolutions, SnakeBeta activations and residuals on the GPU, transferring only each tile's final audio. The VAE encoder is also available.

Run from the repository root:

```sh
cargo run --release --example generate -- --output outputs/create
cargo run --release --example generate -- --abc-file examples/melody.abc --cot melody --output outputs/melody
cargo run --release --example generate -- --abc-file examples/score.abc --cot full --output outputs/harmony-original
cargo run --release --example generate -- --abc-file examples/score-jazz.abc --cot full --output outputs/harmony-edited
```

These are the four generation examples from the source repository, with the original input files. They retain `audio.flac` (lossless PCM24), `score.abc`, exact planner and semantic token arrays, `latent.npy`, configuration, timings, and checkpoint identities. Existing output directories are refused and truncation produces a nonzero exit status. WAV float output is available through `audio::save_wav`.

Checkpoints download through macOS's `/usr/bin/curl` on first use, then reuse that commit offline. Supply local directories with `--model` and `--vae`, or select Hub commits with `--revision` and `--vae-revision`. The current local checkpoint cache contains YuE2-3B `c044757a011169583f363168348ae380946efff8` and YuE2-Vae `152733a19ad43aa67e367f9b5503ef8075bb5126`. Checkpoint weights and generated outputs are excluded from Git. Building requires Rust and Apple's Command Line Tools.

Export a composition before rendering, or reuse the exact saved token IDs:

```sh
cargo run --release --example plan -- --output outputs/plan
cargo run --release -- generate --plan outputs/plan --output outputs/from-plan
# Edit a copy of outputs/plan/score.abc, then render it:
cargo run --release --example generate -- --abc-file edited.abc --cot full --output outputs/edited
```

The library exposes `Pipeline::plan`, `generate_semantic`, `synthesize`, `decode`, and `generate`. The staged API example is:

```sh
cargo run --release --example staged -- outputs/staged
```

Decode cached latents with either released VAE:

```sh
cargo run --release -- decode --latent outputs/create/latent.npy --output outputs/redecoded.flac
cargo run --release -- decode --latent outputs/create/latent.npy --vae m-a-p/YuE2-Vae-legacy --output outputs/benchmark-decoder.flac
```

Sampling and ODE overrides use `--config` with the source repository's `yue2_generation_config.json` format. The defaults retain the native generation budgets; no context or token budget is silently shortened. The default VAE tile is 512 latent frames with 16-frame halos; use `--vae-core-frames` to change its memory footprint. Metal keeps acoustic and eligible autoregressive transformer intermediates on the GPU, batches cached layers and grouped-query attention, and converts uploaded BF16 weights on the device. Single-token decoding uses cached BF16 GPU matrix-vector kernels when the device has sufficient memory, with cached Accelerate execution as a fallback. The model retains BF16 rounding and the VAE remains FP32. Weight caches are bounded by available system and GPU memory; immutable acoustic context, growing autoregressive context, and temporary buffers are reused.

Set `YUE2_BACKEND=cpu` to force CPU execution, or `YUE2_AR=cpu` to use Accelerate for single-token decoding while retaining GPU acceleration elsewhere. `YUE2_AR=metal` forces an attempt at GPU token decoding. `YUE2_CPU_CACHE_MB` and `YUE2_GPU_CACHE_MB` override weight-cache budgets within memory limits; zero disables that weight cache. `YUE2_NAR=cpu` selects the eager acoustic layer path, and `YUE2_ATTENTION=cpu` selects CPU attention. Seeds select request-local RNG streams; floating-point kernels can still change sampled output across runs, architectures and implementations.

The VAE graph cache is bounded to four tile shapes per decoder and releases with the VAE. FP32 weights, exact convolution padding and natural output lengths remain unchanged. CPU execution retains the matrix-based decoder.

Single-token Metal attention runs from the first token and splits the full visible context into parallel groups of up to 256 keys. A second pass combines the results using a global softmax when more than one group is needed. The context limit remains 24,576 tokens. Growing autoregressive KV caches use a separate budget of at most 3 GiB, further bounded by physical and recommended GPU memory. The caches reserve request capacity when it fits and release when their Rust cache drops.

On Macs with at least 24 GiB of unified memory, the default GPU cache for converted matrices can use up to 6 GiB. This lets the 5.25 GiB of acoustic transformer weights stay resident across the 64 evaluations in a default render. Use `YUE2_GPU_CACHE_MB` to trade speed for a smaller cache. This setting also limits the separate cache for single-token weights.

### Acoustic synthesis speed

`generate` uses 32 midpoint steps by default. For faster previews, use `--ode-steps 16` or `--ode-steps 24`. This overrides only the step count in `--config`. Each step runs the acoustic transformer twice. Fewer steps leave the score and semantic sampling settings unchanged and may affect audio quality.

```sh
cargo run --release -- generate --ode-steps 16 --output outputs/preview
cargo run --release -- generate --plan outputs/preview --output outputs/final
```

The second command reuses the preview's score and runs semantic generation again. For an exact comparison on identical semantic tokens, call `Pipeline::synthesize` with the same `SemanticResult` after changing `generation_config.ode_steps`.

For complete songs that fit in one acoustic chunk, `generate` reuses the conditional KV cache from semantic generation. Staged synthesis, truncated generations and multi-chunk songs rebuild the acoustic context from the supplied tokens. On macOS 15 or later with Apple GPU family 9 or newer, eligible acoustic layers use BF16 scaled dot product attention via MPSGraph. Set `YUE2_ATTENTION=tiled` to select the original tiled Metal attention. The two paths can produce slightly different latents.

To compare performance, run the same request with `--release`, the same checkpoints and a fresh output directory for each run. Check `result.json` for stage timings, token counts and audio duration. The reported `e2e_seconds` covers generation through VAE decoding and excludes checkpoint verification and file export. Run `cargo test --release -- --include-ignored` on a Mac supporting fused attention to check all GPU kernels. On older Metal devices add `--skip fused_acoustic_layer`.

The [YuE2 Music for Rust skill](.agents/skills/yue2-music-rs/SKILL.md) guides an LLM through native generation, score editing, instrumental voice transfer, ABC covers and local listening comparisons. It runs from the repository root and calls the release binary directly, so `cargo build --release` is required. Its CPU-only score helpers are a separate example target: build them with `cargo build --release --example music_tools` and run `cargo run --release --example music_tools -- --help` for score inspection, comparison, chord removal, instrumental conversion and listening bundles. The skill treats the helper as optional and skips those steps when it is not built. The skill and helpers need no Python or additional Cargo dependencies. To make the skill discoverable in Codex, copy or symlink `.agents/skills/yue2-music-rs` into your local skills directory and keep the Rust checkout available.

Scope is the YuE2 model, its generation examples and the native music skill. The separate SheetSage2 and MERT transcription models, evaluation model inference, and CUDA serving backends are outside this port; an externally transcribed ABC score can be rendered by the native generator.

Code retains the source repository's Apache 2.0 license and the VAE component notices in `THIRD_PARTY_NOTICES.md` and `licenses/`. Checkpoint weights retain their upstream model license.
