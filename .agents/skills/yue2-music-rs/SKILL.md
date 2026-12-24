---
name: yue2-music-rs
description: Generate songs and instrumentals with the native macOS Rust YuE2 port, cover recordings with SheetSage2, edit ABC scores, and build local listening comparisons. Use for YuE2 music creation, style or lyric changes, reharmonization, melody preservation, and instrumental voice transfer.
---

# YuE2 Music for Rust

Turn the user's musical request into playable audio and a retained composition.
Use the native `yue2_rs` runtime on macOS; generation and all bundled helpers
require neither Python nor additional Cargo dependencies.

Assume the current working directory is the root of the `yue2_rs` checkout. Every
command below runs from there, and the CLI resolves its `models/` checkpoint cache
and its relative `--request`, `--cover-audio`, `--abc-file`, `--plan`, `--latent` and `--output`
paths against the current directory. Verify the release binary before anything else:

```sh
test -x ./target/release/yue2_rs \
  || { echo "no ./target/release/yue2_rs in $PWD"; false; }
```

If that check fails, **stop**. Report that the release binary is missing, name the
build command (`cargo build --release`), and wait for the user to build it or to
point you at the checkout root. Do not start a build unprompted, never search for a
checkout elsewhere, clone one, or substitute a globally installed binary. The
`./target/release/yue2_rs` path is the only supported generator.

The score helper is a separate example target and is *not* guaranteed to be built.
Probe for it before using it anywhere:

```sh
test -x ./target/release/examples/music_tools \
  || echo "music_tools not built; skip helper steps"
```

If it is absent, carry on with generation through `./target/release/yue2_rs`, and
omit helper-based inspection, comparison, chord stripping, instrumental voice transfer and
listening bundles. Say plainly which steps were skipped for want of the helper, and
never report a skipped check as passed. Offer `cargo build --release --example
music_tools` and let the user decide. Read [setup.md](references/setup.md) for
building and model selection.

Run from the checkout root for the whole session, keeping `work/` for requests and
edits and `outputs/` for renders, with a fresh output directory per run. If
`references/` or `assets/` are missing beside this file, the skill install is
incomplete: copy the whole skill directory that contains this `SKILL.md`, not just
the file on its own.

## Choose a workflow

| Request | Workflow |
| --- | --- |
| Song with editable melody and harmony | Generate with `cot: "full"` |
| Melody plan with free accompaniment | Use `cot: "melody"`; remove chords from supplied ABC |
| Song without an editable score | Use `cot: "off"` |
| Instrumental music | Follow [instrumental.md](references/instrumental.md): YuE2 plans, then transfer Vocal to Ins |
| ABC melody cover | Inspect native ABC, strip chords, render with `cot: "melody"` |
| Reharmonize or change style, lyrics, tempo or structure | Retain a baseline, edit a copy, submit it as new ABC/text |
| Compare recordings | Build a local listening bundle with `music_tools listen` |
| Cover an audio recording | Follow [covers.md](references/covers.md) to review SheetSage2 ABC or use `--cover-audio` directly |

For a recording, use SheetSage2 to extract the score. Choose melody for a new
arrangement or full to retain transcribed chords. Supply the target style and
lyrics separately. For text-only requests, YuE2 writes the initial score unless
the user explicitly asks the agent to compose it.

Keep generation sequential on this Mac and retain original
outputs before editing. Use default BF16 inference and FP32 VAE decoding, and pass
`--ode-steps 16` on every `generate` run: 16 is the default for this skill, the
runtime's own default is 32, and the step count changes acoustic detail only, never
the score, the semantic sampling or the song's length. When the user asks for the
highest-quality final render, say that 32 steps is available and re-render. Never
shorten a context or token budget to hide a resource failure. Never pass
`--ode-steps` to `plan` or `decode`; the CLI rejects it outside `generate`.

## Generate, retain and edit

Adapt [assets/prompt.json](assets/prompt.json). Put genre, instruments, vocal character,
language and intended tempo in `style`; put section tags and singable words in `lyrics`.
Keep implementation instructions out of the lyrics. Save the actual request in the
workspace and pass its path explicitly:

```sh
./target/release/yue2_rs generate --request work/prompt.json --ode-steps 16 \
  --output outputs/song
./target/release/yue2_rs plan --request work/prompt.json --output outputs/plan
./target/release/yue2_rs generate --plan outputs/plan --ode-steps 16 \
  --output outputs/from-plan
```

Use the local model directories or recorded revisions when repeating a run. Inspect
`result.json` and its `truncated` flags, `request.json`, `score.abc`, and the recording.
Keep the token arrays and `latent.npy`. A completed process and a playable file do
not establish musical quality. A nonzero generation exit status signals truncation
or an error; retain available evidence and report it.

Read [generation.md](references/generation.md) for request fields, overrides,
saved-plan semantics, all-mode comparisons and cached decoding. Read
[abc-editing.md](references/abc-editing.md) before changing a score.

Define the requested invariants: exact sounding pitch/onset/duration, pitch alone,
contour, or permitted melodic adaptation. Keep passages and voices explicit.
Use [assets/edit-brief.md](assets/edit-brief.md) when it helps record those choices.
Check the complete edited score and connect it to the generation command. The first
two lines need the `music_tools` helper; the last one does not:

```sh
./target/release/examples/music_tools inspect edits/jazz.abc --output edits/check.json
./target/release/examples/music_tools compare outputs/song/score.abc edits/jazz.abc \
  --voices Vocal --output edits/melody-check.json
./target/release/yue2_rs generate --request edits/jazz.json --cot full --ode-steps 16 \
  --abc-file edits/jazz.abc --output outputs/jazz
```

Without the helper you cannot validate the edited score. Say so, keep the generation
run honest about the unverified edit, and never assert that the score checked out.

Add `--allow-tempo-change` when tempo is intentionally changed. A comparison failure
may be expected for authorized rhythmic edits; explain the actual differences.
Compare renders only at a matching step count, so keep `--ode-steps 16` on both
sides or neither. Preserve the source, edited score, request and edit manifest.
Changed style, lyrics or ABC require regeneration; redecoding old latents cannot
implement those edits.

## Deliver audio and evidence

A listening bundle needs the optional `music_tools` helper:

```sh
./target/release/examples/music_tools listen outputs/song outputs/jazz \
  --output outputs/comparison
```

If that helper is not built, deliver the renders themselves with their absolute
paths and skip the bundle, stating that no bundle was produced.

The helper creates a local `index.html` with audio, the exact prompts, score and
metadata, and a hashed `manifest.json`. Read [listening.md](references/listening.md)
for its integrity checks and delivery limits. Link or embed the actual local audio
using absolute paths in the assistant's response. Include the full prompt/lyrics,
the acoustic step count behind each recording (`config.json` records the
`ode_steps` actually used), and requested edit checks. Distinguish score validation
from listening; do not claim to have heard a recording or verified vocal removal
without that evidence.

This skill adapts the upstream YuE2 music skill under [Apache 2.0](LICENSE).
The instrumental conversion workflow retains its [MIT notice](licenses/instrumental-MIT.txt).
Model weights retain their own licenses.
