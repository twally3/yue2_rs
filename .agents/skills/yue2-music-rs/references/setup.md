# Native macOS setup

Everything runs from the `yue2_rs` checkout root. The generator is
`./target/release/yue2_rs` and the score helper is
`./target/release/examples/music_tools`. The workspace build also produces
`./target/release/sheetsage2` for standalone transcription. YuE2 links SheetSage2
directly, so `--cover-audio` works without the standalone binary or the helper.

```sh
test -x ./target/release/yue2_rs || { echo "generator missing"; false; }
test -x ./target/release/sheetsage2 || echo "standalone transcription CLI missing"
test -x ./target/release/examples/music_tools || echo "helper not built"
./target/release/yue2_rs --help
```

If the generator is missing, stop and ask the user to build it
(`cargo build --release`) or to move to the checkout root. Do not search for
another checkout, clone one, or reach for a globally installed binary. If only the
helper is missing, generation still works; skip the helper steps and offer
`cargo build --release --example music_tools`. The build needs Rust and Apple's
Command Line Tools and is macOS only: it compiles Metal shaders and links
Foundation, Metal and MetalPerformanceShaders. `music_tools` is an example target,
so `cargo install` does not place it anywhere; the built path above is the
supported way to call it.

## Workspace

The CLI keeps its checkpoint cache in `models/` under the current working directory
and resolves relative `--request`, `--cover-audio`, `--abc-file`, `--plan`, `--latent` and `--output`
paths the same way, so working from the checkout root is what keeps downloads and
renders in one place. `target/`, `models/` and `outputs/` are gitignored; keep the
`work/` request and edit files out of commits.

The default inference backend is Metal/MPS plus Accelerate. MPSGraph decodes the
FP32 VAE on the GPU. `YUE2_BACKEND=cpu` is the diagnostic CPU fallback. The skill
helpers parse scores and package recordings without loading weights or using a GPU.
No PyTorch, Transformers, Python environment or CUDA is needed.

## Checkpoints

| Model | Use |
| --- | --- |
| `m-a-p/SheetSage2` | Audio transcription adapter |
| `m-a-p/MERT-v2-FullSong` | Audio encoder selected by the adapter |
| `m-a-p/YuE2-3B` | Score planning, semantic generation and acoustic synthesis |
| `m-a-p/YuE2-Vae` | Default listening decoder |
| `m-a-p/YuE2-Vae-legacy` | Separate decoder for reproducing upstream evaluation protocols |

The CLI downloads a missing snapshot using system `curl`, records its revision
under `models/`, and reuses it offline. Pin Hub commits with `--revision` and
`--vae-revision`. To ensure a run needs no network, supply complete existing local
snapshot directories with `--model` and `--vae`; the Rust CLI has no `--offline` flag.

The recordings' `result.json` contains checkpoint file hashes, and `config.json`
records generation settings and backend. Keep these with the audio. Checkpoints
and generated outputs are ignored by Git. Do not copy a model into a listening bundle.

## Audio covers

On first use, SheetSage2 fetches missing transcription weights (about 2.8 GB
combined). It verifies the pinned default adapter by SHA-256 and checks the MERT
weights against the adapter configuration. MERT loads automatically.

- With `yue2_rs --cover-audio`, select transcription checkpoints with
  `--sheetsage-model`, `--sheetsage-revision` and `--mert-model`. For offline
  use, supply local directories for all required models.
- With `sheetsage2`, use `--model`, `--revision` and `--base-model` respectively.
  Add `--local-files-only` to require cached or local files.

See [covers.md](covers.md) for transcription, review and rendering.
