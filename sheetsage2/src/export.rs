use crate::{
    Event, Transcription,
    notation::{self, Score},
    spelling,
};
use std::{fmt::Write, fs, path::Path};
use yue_native::{
    Result, invalid,
    json::{self, Value, object},
};

#[derive(Clone, Copy)]
pub struct TimedNote {
    pub start: f64,
    pub end: f64,
    pub pitch: usize,
    pub track: usize,
}
pub struct Interval<T> {
    pub start: f64,
    pub end: f64,
    pub value: T,
}
fn intervals<T>(
    events: &[Event],
    duration: f64,
    field: impl Fn(&Event) -> Option<T>,
) -> Vec<Interval<T>> {
    let mut rows = vec![];
    let mut end = duration;
    for e in events.iter().rev() {
        if let Some(value) = field(e) {
            if end > e.time {
                rows.push(Interval {
                    start: e.time,
                    end,
                    value,
                });
            }
            end = e.time;
        }
    }
    rows.reverse();
    rows
}
fn lab<T>(rows: &[Interval<T>], label: impl Fn(&T) -> String) -> String {
    let mut text = String::new();
    for r in rows {
        writeln!(text, "{}\t{}\t{}", r.start, r.end, label(&r.value)).unwrap();
    }
    text
}
fn strings(values: &[String]) -> Value {
    Value::Array(values.iter().cloned().map(Value::from).collect())
}
fn rhythm(e: &Event) -> Value {
    let mut rhythm = std::collections::BTreeMap::new();
    if let Some((n, d)) = e.meter {
        rhythm.insert("meter".into(), json::ids(&[n, d]));
    }
    if let Some(p) = e.eighth {
        rhythm.insert("eighth_position".into(), p.into());
    }
    Value::Object(rhythm)
}
fn fields(e: &Event) -> Value {
    let mut values = std::collections::BTreeMap::new();
    if let Some(t) = e.timestamp {
        values.insert("timestamp".into(), t.into());
    }
    if e.eighth.is_some() || e.meter.is_some() {
        values.insert("rhythm".into(), rhythm(e));
    }
    if let Some(s) = e.structure {
        values.insert("structure".into(), s.into());
    }
    if let Some(k) = e.key {
        values.insert("key".into(), spelling::key_name(k, false).into());
    }
    if let Some(c) = e.chord {
        values.insert("chord".into(), spelling::chord(c, None).lab.into());
    }
    if !e.notes.is_empty() {
        values.insert(
            "melody".into(),
            Value::Array(
                e.notes
                    .iter()
                    .map(|n| {
                        object([
                            (
                                "duration_bin",
                                crate::tokens::LENGTHS
                                    .iter()
                                    .position(|&s| s == n.duration_steps)
                                    .unwrap_or(0)
                                    .into(),
                            ),
                            ("duration_steps", n.duration_steps.into()),
                            ("pitch", n.pitch.into()),
                            ("track", n.track.into()),
                            ("end_time", n.end_time.into()),
                        ])
                    })
                    .collect(),
            ),
        );
    }
    Value::Object(values)
}

pub fn create_output(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(path)?;
    Ok(())
}
impl Transcription {
    fn lab(&mut self, name: &str) -> &mut String {
        self.labs.entry(name.to_owned()).or_default()
    }

    pub(crate) fn export(&mut self) {
        let events = &self.events;
        let duration = self.duration_seconds;
        let keys = intervals(events, duration, |e| e.key);
        let sections = intervals(events, duration, |e| e.structure);
        let chords: Vec<_> = intervals(events, duration, |e| e.chord)
            .into_iter()
            .map(|r| {
                let mid = (r.start + r.end) / 2.;
                let key = keys
                    .iter()
                    .find(|k| k.end >= mid)
                    .or(keys.last())
                    .map(|k| k.value);
                Interval {
                    start: r.start,
                    end: r.end,
                    value: spelling::chord(r.value, key),
                }
            })
            .collect();
        let mut notes = vec![];
        let mut rhythms = String::new();
        let mut beat_meter = String::new();
        for e in events {
            if e.timestamp.is_some() || e.eighth.is_some() {
                if self.options.paper {
                    let stamp = e.timestamp.map(|t| format!("{t:.6}")).unwrap_or_default();
                    let pos = e.eighth.map(|p| p.to_string()).unwrap_or_default();
                    let meter = e.meter.map(|(n, d)| format!("{n}/{d}")).unwrap_or_default();
                    writeln!(beat_meter, "{:.6}\t{stamp}\t{pos}\t{meter}", e.time).unwrap();
                }
                writeln!(rhythms, "{}\t{}", e.time, json::stringify(&rhythm(e))).unwrap();
            }
            for n in &e.notes {
                notes.push(TimedNote {
                    start: e.time,
                    end: n.end_time,
                    pitch: n.pitch,
                    track: n.track,
                });
            }
        }
        let beats = notation::beats(events);
        if self.options.paper {
            self.labs.insert("beat_meter".into(), beat_meter);
        }
        self.labs.insert("rhythm_events".into(), rhythms);
        self.labs
            .insert("key".into(), lab(&keys, |&v| spelling::key_name(v, false)));
        self.labs
            .insert("structure".into(), lab(&sections, |v| v.to_string()));
        self.labs
            .insert("chord".into(), lab(&chords, |v| v.lab.clone()));
        if !self.options.paper {
            notes.sort_by(|a, b| {
                a.start
                    .total_cmp(&b.start)
                    .then(a.end.total_cmp(&b.end))
                    .then(a.pitch.cmp(&b.pitch))
                    .then(a.track.cmp(&b.track))
            });
        }
        for name in [
            "melody_full",
            "melody_vocal",
            "melody_instrumental",
            "beat",
            "downbeat",
        ] {
            self.lab(name);
        }
        for n in &notes {
            let row = if self.options.paper {
                format!("{:.6}\t{:.6}\t{}", n.start, n.end, n.pitch)
            } else {
                format!("{}\t{}\t{}", n.start, n.end, n.pitch)
            };
            writeln!(self.lab("melody_full"), "{row}\t{}", n.track).unwrap();
            writeln!(
                self.lab(["melody_vocal", "melody_instrumental"][n.track]),
                "{row}"
            )
            .unwrap();
        }
        let mut downbeats = vec![];
        let score_chords = if self.melody_only { &[][..] } else { &chords };
        let result = beats.and_then(|beats| {
            for b in &beats {
                writeln!(self.lab("beat"), "{}\t{}\t{}\t{}", b.time, b.id, b.n, b.d).unwrap();
                if b.id == 1 {
                    writeln!(self.lab("downbeat"), "{}", b.time).unwrap();
                }
            }
            let mut score = Score {
                beats,
                duration,
                notes: &notes,
                keys: &keys,
                sections: &sections,
                chords: score_chords,
            };
            let abc = score.abc(&mut self.warnings)?;
            downbeats = score
                .beats
                .iter()
                .filter(|b| b.id == 1)
                .map(|b| b.time)
                .collect();
            Ok(abc)
        });
        let mut measures = vec![];
        match result {
            Ok((abc, map)) => {
                self.abc = Some(abc);
                self.abc_measures = map.len();
                measures = map;
            }
            Err(err) => self.abc_error = Some(err.to_string()),
        }
        self.midis
            .insert("melody".into(), midi(&notes, &[0, 1], self.options.paper));
        self.midis.insert(
            "melody_vocal".into(),
            midi(&notes, &[0], self.options.paper),
        );
        self.midis.insert(
            "melody_instrumental".into(),
            midi(&notes, &[1], self.options.paper),
        );
        for c in score_chords {
            let mut start = c.start;
            for end in downbeats
                .iter()
                .copied()
                .filter(|&b| b > c.start && b < c.end)
                .chain([c.end])
            {
                for &pitch in &c.value.pitches {
                    notes.push(TimedNote {
                        start,
                        end,
                        pitch,
                        track: 2,
                    });
                }
                start = end;
            }
        }
        self.playback = playback(&notes, measures, duration, self.options.paper);
        self.midis
            .insert("chords".into(), midi(&notes, &[2], self.options.paper));
        self.midis.insert(
            "transcription".into(),
            midi(&notes, &[0, 1, 2], self.options.paper),
        );
    }

    /// Returns a score only if reconstruction succeeded. Raw events survive ABC errors.
    pub fn score(&self) -> Result<&str> {
        self.abc
            .as_deref()
            .filter(|v| !v.trim().is_empty())
            .ok_or_else(|| invalid(self.abc_error.as_deref().unwrap_or("No ABC produced")))
    }
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        create_output(path)?;
        self.write_outputs(path)
    }
    pub(crate) fn write_outputs(&self, path: &Path) -> Result<()> {
        for (name, text) in &self.labs {
            fs::write(path.join(format!("{name}.lab")), text)?;
        }
        for (name, bytes) in &self.midis {
            fs::write(path.join(format!("{name}.mid")), bytes)?;
        }
        let mut tsv = "time\tglobal_subbeat\tfields\n".to_owned();
        let events = self
            .events
            .iter()
            .map(|e| {
                let values = fields(e);
                writeln!(
                    tsv,
                    "{}\t{}\t{}",
                    e.time,
                    e.subbeat,
                    json::stringify(&values)
                )
                .unwrap();
                object([
                    ("time", e.time.into()),
                    ("window_index", e.window.into()),
                    ("subbeat", e.source_subbeat.into()),
                    ("global_subbeat", e.subbeat.into()),
                    ("source_subbeat", e.source_subbeat.into()),
                    ("window_start", self.windows[e.window].start.into()),
                    ("tokens_by_field", crate::tokens::by_field(&e.tokens)),
                    ("values", values),
                ])
            })
            .collect();
        fs::write(path.join("events.tsv"), tsv)?;
        json::write(path.join("playback.json"), &self.playback)?;
        json::write(
            path.join("events.json"),
            &object([
                ("schema_version", "v1".into()),
                ("prompts", strings(&self.prompts)),
                ("events", Value::Array(events)),
                ("has_eos", true.into()),
            ]),
        )?;
        let windows = |raw: bool| {
            Value::Array(
                self.windows
                    .iter()
                    .enumerate()
                    .map(|(i, w)| {
                        object([
                            ("window_index", i.into()),
                            ("start", w.start.into()),
                            ("end", (w.start + 300.).min(self.duration_seconds).into()),
                            ("accept_start", w.accept_start.into()),
                            ("accept_end", w.accept_end.into()),
                            ("prefix_end", w.accept_start.into()),
                            (
                                "generation_stop",
                                if i + 1 < self.windows.len() {
                                    (300. - self.options.lookahead).into()
                                } else {
                                    Value::Null
                                },
                            ),
                            ("prefix_tokens", w.prefix_tokens.into()),
                            (
                                "tokens",
                                if raw {
                                    json::ids(&w.tokens)
                                } else {
                                    w.tokens.len().into()
                                },
                            ),
                            ("events", w.events.into()),
                            ("accepted_events", w.accepted_events.into()),
                        ])
                    })
                    .collect(),
            )
        };
        json::write(path.join("tokens.json"), &windows(true))?;
        let mut text = String::new();
        for (i, w) in self.windows.iter().enumerate() {
            writeln!(text,"# window_index={i} start={:.6} end={:.6} prefix_end={:.6} accept=[{:.6},{:.6}) prefix_tokens={} tokens={}",w.start,(w.start+300.).min(self.duration_seconds),w.accept_start,w.accept_start,w.accept_end,w.prefix_tokens,w.tokens.len()).unwrap();
            for (j, &token) in w.tokens.iter().enumerate() {
                writeln!(text, "{j}\t{token}\t{}", crate::tokens::describe(token)).unwrap();
            }
            text.push('\n');
        }
        fs::write(path.join("tokens.txt"), text)?;
        let count = |v: usize| {
            self.events
                .iter()
                .flat_map(|e| &e.notes)
                .filter(|n| n.track == v)
                .count()
        };
        json::write(
            path.join("result.json"),
            &object([
                ("audio", self.audio.clone().into()),
                ("elapsed_seconds", self.elapsed_seconds.into()),
                ("model", self.model.display().to_string().into()),
                ("base_model", self.base_model.display().to_string().into()),
                ("duration_seconds", self.duration_seconds.into()),
                ("prompts", strings(&self.prompts)),
                ("melody_only", self.melody_only.into()),
                ("window_seconds", 300usize.into()),
                ("overlap_seconds", self.options.overlap.into()),
                ("lookahead_seconds", self.options.lookahead.into()),
                (
                    "preset",
                    if self.options.paper {
                        "paper"
                    } else {
                        "default"
                    }
                    .into(),
                ),
                ("dtype", "fp32".into()),
                ("events", self.events.len().into()),
                ("windows", windows(false)),
                ("warnings", strings(&self.warnings)),
                ("melody_notes", (count(0) + count(1)).into()),
                ("vocal_notes", count(0).into()),
                ("instrumental_notes", count(1).into()),
                ("abc_measures", self.abc_measures.into()),
                (
                    "abc_error",
                    self.abc_error.clone().map_or(Value::Null, Value::from),
                ),
            ]),
        )?;
        if let Some(abc) = &self.abc {
            fs::write(path.join("score.abc"), abc)?;
        }
        Ok(())
    }
}

fn playback(notes: &[TimedNote], measures: Vec<Value>, duration: f64, paper: bool) -> Value {
    let hz = if paper { 440. } else { 1920. };
    let mut tracks = vec![];
    for (track, label) in ["Vocal", "Ins", "Chords"].iter().enumerate() {
        let mut events = vec![];
        for n in notes.iter().filter(|n| n.track == track) {
            let start = (n.start * hz).round_ties_even();
            let end = (n.end * hz).round_ties_even().max(start + 1.);
            events.push(object([
                ("pitch", n.pitch.into()),
                ("start", (start / hz).into()),
                ("end", (end / hz).into()),
                ("velocity", if track == 2 { 48usize } else { 100 }.into()),
            ]));
        }
        if !events.is_empty() {
            tracks.push(object([
                ("name", (*label).into()),
                ("program", 0usize.into()),
                ("notes", Value::Array(events)),
            ]));
        }
    }
    object([
        ("version", 1usize.into()),
        ("duration", duration.into()),
        ("midi", "transcription.mid".into()),
        ("tracks", Value::Array(tracks)),
        ("measures", Value::Array(measures)),
        ("warnings", Value::Array(vec![])),
    ])
}

// Standard MIDI file, format 1. Preserve predicted seconds at 120 BPM.
fn midi(notes: &[TimedNote], tracks: &[usize], paper: bool) -> Vec<u8> {
    fn vlq(out: &mut Vec<u8>, mut value: u32) {
        let mut bytes = [0; 5];
        let mut i = 4;
        bytes[i] = (value & 127) as u8;
        while value >= 128 {
            value >>= 7;
            i -= 1;
            bytes[i] = 128 | (value & 127) as u8;
        }
        out.extend(&bytes[i..]);
    }
    fn track(out: &mut Vec<u8>, mut data: Vec<u8>) {
        data.extend([1, 255, 47, 0]);
        out.extend(b"MTrk");
        out.extend((data.len() as u32).to_be_bytes());
        out.extend(data);
    }
    let resolution: u16 = if paper { 220 } else { 960 };
    let ticks = |s: f64| (s * 2. * resolution as f64).round_ties_even() as u32;
    let mut out = b"MThd\0\0\0\x06\0\x01".to_vec();
    out.extend((tracks.len() as u16 + 1).to_be_bytes());
    out.extend(resolution.to_be_bytes());
    track(&mut out, vec![0, 255, 81, 3, 7, 161, 32]);
    for &v in tracks {
        let name = ["Vocal", "Ins", "Chords"][v];
        let mut data = vec![0, 255, 3, name.len() as u8];
        data.extend(name.as_bytes());
        let mut events = vec![];
        for n in notes.iter().filter(|n| n.track == v) {
            let a = ticks(n.start);
            let b = ticks(n.end).max(a + 1);
            events.push((a, if v == 2 { 48 } else { 100 }, n.pitch as u8));
            events.push((b, 0, n.pitch as u8));
        }
        events.sort_unstable();
        let mut last = 0;
        for (t, velocity, pitch) in events {
            vlq(&mut data, t - last);
            data.extend([0x90 + v as u8, pitch, velocity]);
            last = t;
        }
        track(&mut out, data);
    }
    out
}
