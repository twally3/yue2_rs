//! Rebuild the two-voice ABC on a four-subbeat grid per denominator beat.
use crate::{
    Event,
    events::median,
    export::{Interval, TimedNote},
    spelling::{self, Chord},
};
use std::fmt::Write;
use yue_native::{
    Result, invalid,
    json::{Value, object},
};

#[derive(Clone, Copy)]
pub struct Beat {
    pub time: f64,
    pub id: usize,
    pub n: usize,
    pub d: usize,
}
pub fn beats(events: &[Event]) -> Result<Vec<Beat>> {
    let mut beats = vec![];
    let mut meter = None;
    for e in events {
        meter = e.meter.or(meter);
        if let (Some((n, d)), Some(pos)) = (meter, e.eighth) {
            if pos * d % 8 != 0 || pos * d / 8 >= n {
                return Err(invalid(format!("Position {pos} off {n}/{d} grid")));
            }
            beats.push(Beat {
                time: e.time,
                id: pos * d / 8 + 1,
                n,
                d,
            });
        }
    }
    Ok(beats)
}
#[derive(Clone)]
struct Bar {
    start: usize,
    end: usize,
    den: usize,
    meter: (usize, usize),
    leading: bool,
    labels: Vec<String>,
}
fn bars(beats: &mut Vec<Beat>, duration: f64, warnings: &mut Vec<String>) -> Result<Vec<Bar>> {
    if beats.len() < 2 {
        return Err(invalid("ABC requires at least two beats"));
    }
    if beats.windows(2).any(|b| b[1].time <= b[0].time) {
        return Err(invalid("Beat times must increase"));
    }
    let period = median(
        beats[beats.len().saturating_sub(9)..]
            .windows(2)
            .map(|b| b[1].time - b[0].time)
            .collect(),
    );
    let mut b = *beats.last().unwrap();
    while b.time < duration - 1e-6 {
        b.time += period;
        b.id = b.id % b.n + 1;
        beats.push(b);
    }
    let mut boundaries: Vec<_> = beats
        .iter()
        .enumerate()
        .filter_map(|(i, b)| (b.id == 1).then_some(i))
        .collect();
    if boundaries.is_empty() {
        return Err(invalid("No downbeat"));
    }
    if boundaries[0] > 0 {
        boundaries.insert(0, 0)
    }
    let last = beats.len() - 1;
    if boundaries.last() != Some(&last) {
        boundaries.push(last)
    }
    let mut bars = vec![];
    for pair in boundaries.windows(2) {
        let (a, z) = (pair[0], pair[1]);
        let span = &beats[a..z];
        if span.windows(2).any(|w| w[0].id + 1 != w[1].id) {
            return Err(invalid(format!(
                "Non-consecutive beats in measure {}",
                bars.len()
            )));
        }
        let den = span
            .iter()
            .rev()
            .max_by_key(|b| span.iter().filter(|v| v.d == b.d).count())
            .unwrap()
            .d;
        let n = if z == last
            && beats[z].id != 1
            && span[0].n >= span.len()
            && span.iter().all(|b| b.n == span[0].n && b.d == den)
        {
            span[0].n
        } else {
            span.len()
        };
        if n != span.len() || span.iter().any(|b| b.n != n || b.d != den) {
            warnings.push(format!(
                "Measure {} uses {n}/{den} for {} decoded beats",
                bars.len(),
                span.len()
            ));
        }
        bars.push(Bar {
            start: a * 4,
            end: z * 4,
            den,
            meter: (n, den),
            leading: false,
            labels: vec![],
        });
    }
    if bars.len() > 1 {
        let (a, b) = (bars[0].meter, bars[1].meter);
        if a.0 * b.1 < b.0 * a.1 {
            bars[0].meter = b;
            bars[0].leading = true;
            warnings.push("Padded the pickup with a leading rest".into());
        }
    }
    Ok(bars)
}

struct Grid {
    keys: Vec<usize>,
    chords: Vec<String>,
    voices: [Vec<Option<(usize, usize)>>; 2],
    unit: usize,
}
fn durations(out: &mut String, symbol: &str, mut length: usize, tie: bool) {
    for chunk in [48, 32, 24, 16, 12, 8, 6, 4, 3, 2, 1] {
        while length >= chunk {
            length -= chunk;
            out.push_str(symbol);
            if chunk > 1 {
                write!(out, "{chunk}").unwrap();
            }
            if symbol != "z" && (length != 0 || tie) {
                out.push('-');
            }
        }
    }
}
impl Grid {
    fn bar(&self, bar: &Bar, voice: usize) -> String {
        let mut out = String::new();
        let notes = &self.voices[voice];
        let step = self.unit / (4 * bar.den);
        let padding = bar.meter.0 * self.unit / bar.meter.1 - (bar.end - bar.start) * step;
        let mut tail = if bar.leading { 0 } else { padding };
        let mut acc = [None; 7];
        let mut i = bar.start;
        while i < bar.end {
            let key = self.keys[i];
            let note = notes[i];
            let mut j = i + 1;
            while j < bar.end
                && notes[j] == note
                && self.keys[j] == key
                && (voice == 1 || self.chords[j] == self.chords[i])
            {
                j += 1
            }
            let mut len = (j - i) * step;
            let chord = voice == 0
                && (i == bar.start || self.chords[i - 1] != self.chords[i])
                && !self.chords[i].is_empty();
            if bar.leading && i == bar.start {
                if !chord && note.is_none() {
                    len += padding
                } else {
                    durations(&mut out, "z", padding, false)
                }
            }
            if i > bar.start && self.keys[i - 1] != key {
                write!(out, "[K:{}]", spelling::key_name(key, true)).unwrap();
                acc = [None; 7];
            }
            if chord {
                write!(out, "\"{}\"", self.chords[i]).unwrap();
            }
            if let Some((pitch, _)) = note {
                durations(
                    &mut out,
                    &spelling::note(pitch, key, &mut acc),
                    len,
                    notes.get(j) == Some(&note),
                );
            } else {
                if j == bar.end {
                    len += tail;
                    tail = 0
                }
                durations(&mut out, "z", len, false);
            }
            i = j;
        }
        durations(&mut out, "z", tail, false);
        out
    }

    fn render(&self, bars: &[Bar], tempo: usize) -> String {
        let (n, d) = bars[0].meter;
        let mut out = format!(
            "X:1\nT:\nM:{n}/{d}\nL:1/{}\nQ:1/4={tempo}\nV: Vocal clef=treble name=\"Vocal Melody\" snm=\"Vocal\"\nV: Ins clef=treble name=\"Ins Melody\" snm=\"Inst.\"\nK:{}\n",
            self.unit,
            spelling::key_name(self.keys[0], true)
        );
        let changed = |i: usize| i > 0 && self.keys[i] != self.keys[i - 1];
        let mut i = 0;
        while i < bars.len() {
            let bar = &bars[i];
            let mut j = i + 1;
            while j < bars.len()
                && j < i + 4
                && bars[j].labels.is_empty()
                && bar.meter == bars[j].meter
                && !changed(bars[j].start)
            {
                j += 1
            }
            for label in &bar.labels {
                writeln!(out, "% {label}").unwrap();
            }
            for (v, name) in ["Vocal", "Ins"].iter().enumerate() {
                writeln!(out, "V: {name}").unwrap();
                if i > 0 && bar.meter != bars[i - 1].meter {
                    writeln!(out, "M:{}/{}", bar.meter.0, bar.meter.1).unwrap();
                }
                if changed(bar.start) {
                    writeln!(out, "K:{}", spelling::key_name(self.keys[bar.start], true)).unwrap();
                }
                let mut rests = 0;
                let flush = |text: &mut String, count: &mut usize| {
                    if *count > 0 {
                        text.push('Z');
                        if *count > 1 {
                            write!(text, "{}", *count).unwrap();
                        }
                        text.push('|');
                        *count = 0;
                    }
                };
                for b in &bars[i..j] {
                    let text = self.bar(b, v);
                    if text.bytes().all(|c| c == b'z' || c.is_ascii_digit()) {
                        rests += 1;
                    } else {
                        flush(&mut out, &mut rests);
                        out.push_str(&text);
                        out.push('|');
                    }
                }
                flush(&mut out, &mut rests);
                out.push('\n');
            }
            i = j;
        }
        out
    }
}

pub struct Score<'a> {
    pub beats: Vec<Beat>,
    pub duration: f64,
    pub notes: &'a [TimedNote],
    pub keys: &'a [Interval<usize>],
    pub chords: &'a [Interval<Chord>],
    pub sections: &'a [Interval<&'static str>],
}
impl Score<'_> {
    pub fn abc(&mut self, warnings: &mut Vec<String>) -> Result<(String, Vec<Value>)> {
        let mut bars = bars(&mut self.beats, self.duration, warnings)?;
        let mut times = vec![];
        let mut quarters = 0.;
        let mut unit = 1;
        for b in &bars {
            unit = unit.max(4 * b.den);
            quarters += (b.end - b.start) as f64 / b.den as f64;
            for pair in self.beats[b.start / 4..=b.end / 4].windows(2) {
                for i in 0..4 {
                    times.push(pair[0].time + (pair[1].time - pair[0].time) * i as f64 / 4.);
                }
            }
        }
        let len = times.len();
        times.push(self.beats.last().unwrap().time);
        let tempo = (quarters * 60. / (times[len] - times[0])).round_ties_even() as usize;
        let bounds: Vec<_> = times.windows(2).map(|w| (w[0] + w[1]) * 0.5).collect();
        let quantize = |t: f64| bounds.partition_point(|&v| v < t);
        let range = |start: f64, end: f64| -> Result<_> {
            let (a, b) = (quantize(start), quantize(end));
            if b <= a {
                return Err(invalid(format!(
                    "Interval {start:.6}–{end:.6} is shorter than the ABC grid"
                )));
            }
            Ok(a..b)
        };
        let key = self
            .keys
            .iter()
            .find(|k| k.end > times[0])
            .ok_or_else(|| invalid("No key decoded for ABC"))?
            .value;
        let mut grid = Grid {
            unit,
            keys: vec![key; len],
            chords: vec![String::new(); len],
            voices: std::array::from_fn(|_| vec![None; len]),
        };
        for k in self.keys.iter().filter(|r| r.end > times[0]) {
            grid.keys[range(k.start, k.end)?].fill(k.value);
        }
        for c in self.chords.iter().filter(|r| r.end > times[0]) {
            grid.chords[range(c.start, c.end)?].fill(c.value.abc.clone());
        }
        let mut last = "";
        for s in self.sections.iter().filter(|r| r.end > times[0]) {
            let i = quantize(s.start);
            if s.value != last
                && let Some(b) = bars.iter_mut().find(|b| i < b.end)
            {
                b.labels.push(s.value.to_owned());
                last = s.value;
            }
        }
        for (v, voice) in grid.voices.iter_mut().enumerate() {
            let mut notes: Vec<_> = self.notes.iter().filter(|n| n.track == v).collect();
            notes.sort_by(|a, b| {
                a.start
                    .total_cmp(&b.start)
                    .then(a.pitch.cmp(&b.pitch))
                    .then(a.end.total_cmp(&b.end))
            });
            for (i, n) in notes.iter().enumerate() {
                let mut end = n.end;
                if let Some(next) = notes.get(i + 1)
                    && end > next.start + 1e-6
                {
                    end = next.start;
                    warnings.push(format!(
                        "Clipped overlapping track {v} note at {:.3} for notation",
                        n.start
                    ));
                }
                if end <= n.start + 1e-6 {
                    continue;
                }
                let tick = |s: f64| (s * 1920.).round_ties_even() / 1920.;
                voice[range(tick(n.start), tick(end))?].fill(Some((n.pitch, i)));
            }
        }
        let mut position = 0.;
        let measures = bars
            .iter()
            .enumerate()
            .map(|(index, b)| {
                let length = b.meter.0 as f64 / b.meter.1 as f64;
                let rest = length - (b.end - b.start) as f64 / (4 * b.den) as f64;
                let start = position;
                position += length;
                object([
                    ("index", index.into()),
                    ("start", times[b.start].into()),
                    ("end", times[b.end].min(self.duration).into()),
                    ("score_start", start.into()),
                    ("score_end", position.into()),
                    ("leading_rest", if b.leading { rest } else { 0. }.into()),
                    ("trailing_rest", if b.leading { 0. } else { rest }.into()),
                ])
            })
            .collect();
        Ok((grid.render(&bars, tempo), measures))
    }
}
