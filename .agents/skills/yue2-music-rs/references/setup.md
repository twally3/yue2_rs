# Native macOS setup

Everything runs from the `yue2_rs` checkout root. The generator is
`./target/release/yue2_rs` and the score helper is
`./target/release/examples/music_tools`. The generator is required; the helper is
optional. Check both before using either:

```sh
test -x ./target/release/yue2_rs || { echo "generator missing"; false; }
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
and resolves relative `--request`, `--abc-file`, `--plan`, `--latent` and `--output`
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

The native port does not implement SheetSage2 or MERT transcription/feature extraction.
Their Python dependencies and NVIDIA setup instructions are not part of this port.
See [covers.md](covers.md) for exchanging an externally prepared score.
