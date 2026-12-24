# Cover a recording with SheetSage2

Use the user's recording or an authorized local file. Replace `source.wav` below
with its actual path. The checkout includes no source recording. Preserve the
original and choose a fresh output directory for each command.

Prefer the two-stage workflow when the user wants to review, correct or reuse the
score. Use the direct workflow for a one-pass cover. Both use SheetSage2 to
transcribe music and YuE2 to render the resulting ABC in the target style.
The score carries no guarantee of matching the singer, timbre or exact timing.

| Goal | Standalone SheetSage2 | YuE2 |
| --- | --- | --- |
| Change style and let YuE2 arrange the accompaniment | `--melody-only` keeps both Vocal and Ins melodies and omits chord symbols | `--cot melody` |
| Keep the transcribed harmony too | Omit `--melody-only` | `--cot full` |

## Transcribe, review and render

Check for `./target/release/sheetsage2` before standalone transcription.
See [setup.md](setup.md) for the workspace build and automatic model downloads.
If only the generator is available, use the direct `plan` option below to get
a score for review.

```sh
./target/release/sheetsage2 "source.wav" --melody-only --output outputs/cover-score
```

Check the exit status, `warnings` and `abc_error` in `outputs/cover-score/result.json`.
Require a nonempty `score.abc` even on exit code zero. If reconstruction failed,
retain `events.json` and report the error. Never silently substitute a fresh
YuE2 composition.

Review both melody voices, meter, key, pickups, repeats and section order against
the source. Keep the raw transcription. Make any corrections in a copy following
[abc-editing.md](abc-editing.md) and pass that copy to `--abc-file`.

Create `work/cover.json` from [the request template](../assets/prompt.json).
Replace the example style and lyrics, set the desired `cot` and seed, and leave
`abc` absent. SheetSage2 does not infer lyrics. For vocals, use the user's
supplied words or ask for them if missing. Align section tags, phrasing and
syllables to the score. For a lead transferred to instruments, follow
[instrumental.md](instrumental.md) before rendering.

```sh
./target/release/yue2_rs generate --request work/cover.json --cot melody \
  --abc-file outputs/cover-score/score.abc --ode-steps 16 --output outputs/cover
```

## Direct cover or plan

Use the same request preparation. For a direct render, YuE2 runs transcription
first and saves the intermediate files under `outputs/direct-cover/transcription/`.

```sh
./target/release/yue2_rs generate --request work/cover.json --cot melody \
  --cover-audio "source.wav" --ode-steps 16 --output outputs/direct-cover
```

For a review before synthesis, run the first command below. Check
`outputs/cover-plan/transcription/` as above and verify that planning succeeded.
Run the second command only for an unchanged plan. For edits, supply the revised
score via `--abc-file` with a fresh request instead.

```sh
./target/release/yue2_rs plan --request work/cover.json --cot melody \
  --cover-audio "source.wav" --output outputs/cover-plan
./target/release/yue2_rs generate --plan outputs/cover-plan --ode-steps 16 \
  --output outputs/from-cover-plan
```

Pass `--cot` explicitly. It overrides the request's `cot`, which is `full` in the
template. With neither set, audio covers default to `melody`. Keep `--cover-audio`
separate from inline ABC, `--abc-file`, `--plan`, `--latent` and `--cot off`.

After rendering, check the transcription warnings, the render's `result.json`
for truncation, and the saved `score.abc` against the intended score. Deliver
`audio.flac`, the request and score, and flag any unresolved transcription issues.

## Start from existing ABC

Skip transcription for a supplied native score. For melody-only covers,
`--cot melody` alone leaves any supplied chord symbols in place. If needed, use
the optional `music_tools` helper to remove them before rendering.

```sh
./target/release/examples/music_tools inspect work/reference.abc --output work/source-check.json
./target/release/examples/music_tools strip-chords work/reference.abc work/melody.abc
./target/release/yue2_rs generate --request work/cover.json --cot melody \
  --ode-steps 16 --abc-file work/melody.abc --output outputs/abc-cover
```

Chord removal keeps both melodies by default. Select `--keep-voice Vocal` or `Ins`
only when the task calls for dropping the other part. Without the helper, use an
already chord-free score for melody mode. To retain harmony, pass the original
chord-annotated score with `--cot full`.
