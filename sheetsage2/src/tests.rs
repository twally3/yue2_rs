use super::*;
use tokens::*;

#[test]
fn frozen_vocabulary_and_prompt_order() {
    assert_eq!(
        (
            SHIFT, TIME, METER, POSITION, STRUCTURE, KEY, CHORD, PITCH, DURATION, VOCAB
        ),
        (
            260, 517, 30517, 30709, 30965, 30988, 31037, 31398, 31654, 31678
        )
    );
    let prompts = ["melody_full", "timestamp", "timestamp", "<|structure|>"].map(String::from);
    assert_eq!(prompt_ids(&prompts).unwrap(), [1, 4, 6, 11, 3]);
    assert!(prompt_ids(&["timestamp", "chord_full", "chord_majmin"].map(String::from)).is_err());
    assert!(prompt_ids(&["key".to_owned()]).is_err());
}

#[test]
fn grammar_enforces_shift_limits_field_order_and_optional_duration() {
    let mut state = Grammar::default();
    for _ in 0..4 {
        assert!(state.allowed(SHIFT));
        state.update(SHIFT);
    }
    assert!(!state.allowed(SHIFT) && !state.allowed(EOS));
    state.update(TIME);
    assert!(!state.allowed(TIME) && state.allowed(METER));
    state.update(METER);
    assert!(!state.allowed(KEY) && state.allowed(POSITION));
    state.update(POSITION);
    assert!(!state.allowed(METER) && state.allowed(STRUCTURE));
    state.update(KEY);
    assert!(state.allowed(CHORD) && !state.allowed(MAJMIN));
    state.update(PITCH);
    assert!(
        state.allowed(PITCH)
            && state.allowed(DURATION)
            && state.allowed(SHIFT)
            && state.allowed(EOS)
    );
    state.update(DURATION);
    assert!(!state.allowed(KEY) && !state.allowed(DURATION));
}

#[test]
fn window_boundaries_and_paper_policy() {
    let opts = Options::default();
    assert_eq!(
        window_plan(300 * RATE, &opts).unwrap(),
        [(0, 0., 300., true)]
    );
    assert_eq!(
        window_plan(425 * RATE, &opts).unwrap(),
        [
            (0, 0., 200., false),
            (100 * RATE, 200., 300., false),
            (125 * RATE, 300., 425., true)
        ]
    );
    assert_eq!(
        window_plan(425 * RATE, &Options::paper()).unwrap(),
        [(0, 0., 300., false), (125 * RATE, 300., 425., true)]
    );
    assert!(
        Options {
            lookahead: 201.,
            ..opts.clone()
        }
        .validate()
        .is_err()
    );
    assert!(
        Options {
            max_seconds: Some(f64::NAN),
            ..opts
        }
        .validate()
        .is_err()
    );
    assert!(validate(&[0.; 1024]).is_err());
    assert!(validate(&[f32::INFINITY; 1025]).is_err());
}

#[test]
fn overlap_rebases_timestamps_and_carries_context() {
    let prefix = vec![1, 4, 5, 6, 7, 9, 11, 3];
    let mut ids = prefix.clone();
    ids.extend([
        SHIFT,
        TIME,
        METER + 20,
        POSITION,
        STRUCTURE + 1,
        KEY,
        CHORD,
        SHIFT + 4,
        TIME + 50,
        POSITION + 2,
        SHIFT + 2,
        PITCH + 128 + 60,
        DURATION + 1,
        SHIFT + 2,
        TIME + 100,
        POSITION + 4,
        EOS,
    ]);
    let mut warnings = vec![];
    let decoded = events::decode(&ids, 0, 0, &mut warnings).unwrap();
    let accepted = events::stitch(decoded, 0., 0., 1., 2.);
    assert_eq!(accepted.len(), 3);
    let note = &accepted[2].notes[0];
    assert_eq!(
        (note.track, note.pitch, accepted[2].time, note.end_time),
        (1, 60, 0.75, 1.)
    );
    let mut next = prefix;
    assert_eq!(events::prefix(&mut next, &accepted, 0.25, 1.), 4);
    assert_eq!(
        next[8..],
        [
            SHIFT,
            TIME + 25,
            METER + 20,
            POSITION + 2,
            STRUCTURE + 1,
            KEY,
            CHORD,
            SHIFT + 2,
            PITCH + 128 + 60,
            DURATION + 1
        ]
    );
    next.extend([SHIFT + 2, TIME + 75, POSITION + 4, EOS]);
    let later = events::stitch(
        events::decode(&next, 1, 4, &mut warnings).unwrap(),
        0.25,
        1.,
        2.,
        2.,
    );
    assert_eq!(later.len(), 1);
    assert_eq!((later[0].subbeat, later[0].time), (8, 1.));
    assert!(warnings.is_empty());
}

#[test]
fn melody_export_omits_chord_boundaries_and_retains_both_voices() {
    use export::{Interval, TimedNote};
    use notation::{Beat, Score};
    let beats = (0..4)
        .map(|i| Beat {
            time: i as f64 / 2.,
            id: i + 1,
            n: 4,
            d: 4,
        })
        .collect();
    let notes = [TimedNote {
        track: 1,
        pitch: 60,
        start: 0.,
        end: 2.,
    }];
    let keys = [Interval {
        start: 0.,
        end: 2.,
        value: 0,
    }];
    let chords = [Interval {
        start: 0.,
        end: 1.,
        value: spelling::chord(4, Some(0)),
    }];
    let mut score = Score {
        beats,
        notes: &notes,
        keys: &keys,
        chords: &chords,
        sections: &[],
        duration: 2.,
    };
    let (full, n) = score.abc(&mut vec![]).unwrap();
    assert_eq!(n.len(), 1);
    assert!(full.ends_with("V: Vocal\n\"C\"z8z8|\nV: Ins\nC16|\n"));
    score.chords = &[];
    let (melody, _) = score.abc(&mut vec![]).unwrap();
    assert!(melody.ends_with("V: Vocal\nZ|\nV: Ins\nC16|\n"));
    score.keys = &[];
    assert!(score.abc(&mut vec![]).is_err());
}

#[test]
fn spelling_uses_local_key_and_bar_accidentals() {
    assert_eq!(spelling::key_name(1, true), "Db");
    assert_eq!(spelling::key_name(15, false), "D#:minor");
    assert_eq!(spelling::chord(44, Some(7)).lab, "Bb:maj");
    assert_eq!(spelling::chord(10, Some(7)).abc, "D/F#");
    for key in 0..24 {
        for id in 1..361 {
            assert!(!spelling::chord(id, Some(key)).abc.is_empty());
        }
    }
    let mut state = [None; 7];
    assert_eq!(spelling::note(65, 7, &mut state), "=F");
    assert_eq!(spelling::note(77, 7, &mut state), "f");
    assert_eq!(spelling::note(66, 7, &mut state), "^F");
}

#[test]
fn attention_cache_prefix_matches_causal_batch() {
    let mut q = Tensor::zeros(4, 128);
    for (i, v) in q.data.iter_mut().enumerate() {
        *v = (i % 17) as f32 * 0.1;
    }
    let batch = ops::attend(&q, &q, &q, true);
    for i in 0..4 {
        let kv = q.slice(0, i + 1);
        let out = ops::attend(&q.slice(i, i + 1), &kv, &kv, true);
        for (v, w) in out.data.iter().zip(batch.row(i)) {
            assert!((v - w).abs() < 1e-5);
        }
    }
}

fn cached_model() -> Result<SheetSage2> {
    let cache = Path::new(env!("CARGO_MANIFEST_DIR")).join("../models");
    SheetSage2::load(&ModelOptions {
        model: cache.join("m-a-p--SheetSage2").join(REVISION),
        base_model: Some(
            cache.join("m-a-p--MERT-v2-FullSong/ef3b0e441d17b9f6ecd3b031d8d6d2d8f25fc683"),
        ),
        local_files_only: true,
        revision: None,
    })
}

#[test]
#[ignore = "requires pinned model cache and release build"]
fn python_reference_silence() -> Result<()> {
    // Greedy IDs from the upstream FP32 decoder on one second of zero PCM.
    let model = cached_model()?;
    let result = model.transcribe_pcm(&vec![0.; RATE], &Options::default())?;
    assert_eq!(
        result.windows[0].tokens,
        [
            1, 4, 5, 6, 7, 9, 11, 3, 260, 517, 30537, 30709, 30968, 30988, 31037, 264, 565, 30711,
            264, 613, 30713, 264, 661, 2
        ]
    );
    assert_eq!(result.events.len(), 3);
    assert!(result.events.iter().all(|e| e.notes.is_empty()));
    Ok(())
}

#[test]
#[ignore = "requires pinned model cache and release build"]
fn two_window_inference() -> Result<()> {
    let model = cached_model()?;
    let result = model.transcribe_pcm(&vec![0.; RATE * 325], &Options::default())?;
    assert_eq!(result.windows.len(), 2);
    assert!(result.windows[1].prefix_tokens > 0);
    assert!(result.events.iter().any(|e| e.window == 1));
    assert!(result.events.iter().all(|e| if e.window == 0 {
        e.time < 200.
    } else {
        e.time >= 200. - 1e-4
    }));
    Ok(())
}
