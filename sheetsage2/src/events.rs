use crate::tokens::*;
use std::collections::BTreeMap;
use yue_native::{Result, invalid};

#[derive(Clone, Debug)]
pub struct Note {
    pub pitch: usize,
    pub track: usize,
    pub duration_steps: usize,
    pub end_time: f64,
}
#[derive(Clone, Debug, Default)]
pub struct Event {
    pub time: f64,
    pub subbeat: usize,
    pub window: usize,
    pub source_subbeat: usize,
    pub timestamp: Option<f64>,
    pub meter: Option<(usize, usize)>,
    pub eighth: Option<usize>,
    pub structure: Option<&'static str>,
    pub key: Option<usize>,
    pub chord: Option<usize>,
    pub notes: Vec<Note>,
    pub tokens: Vec<usize>,
}

pub fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    (values[values.len() / 2] + values[(values.len() - 1) / 2]) * 0.5
}

fn time_map(events: &[Event]) -> impl Fn(usize) -> f64 + use<> {
    let anchors: Vec<_> = events
        .iter()
        .filter_map(|e| Some((e.source_subbeat, e.timestamp?)))
        .collect::<BTreeMap<_, _>>()
        .into_iter()
        .collect();
    let slope = if anchors.len() >= 2 {
        median(
            anchors
                .windows(2)
                .map(|w| (w[1].1 - w[0].1) / (w[1].0 - w[0].0) as f64)
                .collect(),
        )
    } else {
        0.125
    };
    let slope = if slope > 0. { slope } else { 0.125 };
    move |t| {
        let i = anchors.partition_point(|&(step, _)| step < t);
        let time = match (anchors.get(i.wrapping_sub(1)), anchors.get(i)) {
            (Some(&(a, x)), Some(&(b, y))) => x + (y - x) * (t - a) as f64 / (b - a) as f64,
            (Some(&(a, x)), None) | (None, Some(&(a, x))) => x + slope * (t as f64 - a as f64),
            _ => slope * t as f64,
        };
        time.clamp(0., 300.)
    }
}

pub fn decode(
    ids: &[usize],
    window: usize,
    base: usize,
    warnings: &mut Vec<String>,
) -> Result<Vec<Event>> {
    let out = ids
        .iter()
        .position(|&id| id == 3)
        .ok_or_else(|| invalid("Missing output marker"))?;
    let prompts = &ids[..out];
    let mut i = out + 1;
    let mut step = 0;
    let mut events = Vec::new();
    while i < ids.len() && ids[i] != EOS {
        if !(SHIFT..TIME).contains(&ids[i]) {
            return Err(invalid("Expected subbeat shift"));
        }
        while i < ids.len() && (SHIFT..TIME).contains(&ids[i]) {
            step += ids[i] - SHIFT;
            i += 1;
        }
        let start = i;
        let mut e = Event {
            window,
            subbeat: base + step,
            source_subbeat: step,
            ..Event::default()
        };
        while i < ids.len() && ids[i] != EOS && !(SHIFT..TIME).contains(&ids[i]) {
            let t = ids[i];
            match t {
                TIME..METER => e.timestamp = Some((t - TIME) as f64 / 100.),
                METER..POSITION => e.meter = Some(((t - METER) / 6 + 1, 1 << ((t - METER) % 6))),
                POSITION..STRUCTURE => e.eighth = Some(t - POSITION),
                STRUCTURE..KEY => e.structure = Some(SECTIONS[t - STRUCTURE]),
                KEY..MAJMIN => e.key = Some(t - KEY),
                CHORD..PITCH => e.chord = Some(t - CHORD),
                PITCH..DURATION => e.notes.push(Note {
                    pitch: (t - PITCH) % 128,
                    track: (t - PITCH) / 128,
                    duration_steps: 1,
                    end_time: 0.,
                }),
                DURATION..VOCAB => {
                    e.notes
                        .last_mut()
                        .ok_or_else(|| invalid("Duration without pitch"))?
                        .duration_steps = LENGTHS[t - DURATION]
                }
                _ => return Err(invalid(format!("Invalid event token {t}"))),
            }
            i += 1;
        }
        if start == i {
            warnings.push(format!(
                "Window {} empty event at subbeat {step}",
                window + 1
            ));
            continue;
        }
        if e.meter.is_some() && e.eighth.is_none() {
            return Err(invalid("Meter without eighth position"));
        }
        if (e.eighth.is_some() && !prompts.contains(&5))
            || (e.structure.is_some() && !prompts.contains(&6))
            || (e.key.is_some() && !prompts.contains(&7))
            || (e.chord.is_some() && !prompts.contains(&8) && !prompts.contains(&9))
            || (!e.notes.is_empty() && !prompts.contains(&10) && !prompts.contains(&11))
        {
            warnings.push(format!(
                "Window {} decoded an unrequested field at {step}",
                window + 1
            ));
        }
        e.tokens = ids[start..i].to_vec();
        events.push(e);
    }
    Ok(events)
}

pub fn stitch(
    mut decoded: Vec<Event>,
    start: f64,
    from: f64,
    to: f64,
    duration: f64,
) -> Vec<Event> {
    let lookup = time_map(&decoded);
    decoded.retain_mut(|e| {
        let time = start + lookup(e.source_subbeat);
        if time < from - 1e-4 || time >= to - 1e-4 {
            return false;
        }
        e.time = time;
        if e.timestamp.is_some() {
            e.timestamp = Some(time)
        }
        for note in &mut e.notes {
            note.end_time = (start + lookup(e.source_subbeat + note.duration_steps))
                .max(time + 0.04)
                .min(duration);
        }
        true
    });
    decoded
}

pub fn prefix(ids: &mut Vec<usize>, events: &[Event], start: f64, end: f64) -> usize {
    let mut source: Vec<_> = events
        .iter()
        .filter(|e| e.time >= start - 1e-4 && e.time < end - 1e-4)
        .collect();
    source.sort_by(|a, b| a.subbeat.cmp(&b.subbeat).then(a.time.total_cmp(&b.time)));
    let Some(index) = source
        .iter()
        .position(|e| e.timestamp.is_some() || e.eighth.is_some())
    else {
        return 0;
    };
    let first = source[index];
    let mut previous = first.subbeat;
    for (i, e) in source[index..].iter().enumerate() {
        let mut delta = e.subbeat - previous;
        while delta > 256 {
            ids.push(SHIFT + 256);
            delta -= 256
        }
        ids.push(SHIFT + delta);
        previous = e.subbeat;
        let mut payload = e.tokens.clone();
        if e.timestamp.is_some() {
            payload[0] = TIME
                + ((e.time - start) * 100.)
                    .round_ties_even()
                    .clamp(0., 29999.) as usize;
        }
        if i == 0 {
            for range in [METER..POSITION, STRUCTURE..KEY, KEY..MAJMIN, CHORD..PITCH] {
                if (range.start == METER && e.eighth.is_none())
                    || payload.iter().any(|t| range.contains(t))
                {
                    continue;
                }
                if let Some(&t) = events
                    .iter()
                    .rev()
                    .filter(|v| v.time <= first.time + 1e-6)
                    .flat_map(|v| &v.tokens)
                    .find(|t| range.contains(t))
                {
                    let pos = payload.iter().position(|&v| v > t).unwrap_or(payload.len());
                    payload.insert(pos, t);
                }
            }
        }
        ids.extend(payload);
    }
    first.subbeat
}
