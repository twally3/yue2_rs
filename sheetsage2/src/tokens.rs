//! Frozen v1 prompt vocabulary and incremental event grammar.
use yue_native::{Result, invalid};

pub const EOS: usize = 2;
pub const SHIFT: usize = 260;
pub const TIME: usize = SHIFT + 257;
pub const METER: usize = TIME + 30000;
pub const POSITION: usize = METER + 32 * 6;
pub const STRUCTURE: usize = POSITION + 256;
pub const KEY: usize = STRUCTURE + 23;
pub const MAJMIN: usize = KEY + 24;
pub const CHORD: usize = MAJMIN + 25;
pub const PITCH: usize = CHORD + 361;
pub const DURATION: usize = PITCH + 256;
pub const VOCAB: usize = DURATION + 24;
pub const LENGTHS: [usize; 24] = [
    1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048,
    3072, 4096,
];
pub const SECTIONS: [&str; 23] = [
    "silence",
    "intro",
    "outro",
    "verse",
    "chorus",
    "bridge",
    "pre-chorus",
    "post-chorus",
    "interlude",
    "fade-out",
    "loop",
    "rap",
    "preshot",
    "irregular",
    "instrumental",
    "intro and verse",
    "pre-chorus and chorus",
    "verse and pre-chorus",
    "solo",
    "theme",
    "development",
    "variation",
    "pre-outro",
];
pub const PROMPTS: [&str; 8] = [
    "timestamp",
    "downbeat_meter",
    "structure",
    "key",
    "chord_majmin",
    "chord_full",
    "melody_vocal",
    "melody_full",
];
pub const DEFAULT_PROMPTS: [&str; 6] = [
    "timestamp",
    "downbeat_meter",
    "structure",
    "key",
    "chord_full",
    "melody_full",
];

pub fn prompt_ids(prompts: &[String]) -> Result<Vec<usize>> {
    let mut ids = vec![1];
    for name in prompts {
        let name = name.trim().trim_start_matches("<|").trim_end_matches("|>");
        ids.push(
            4 + PROMPTS
                .iter()
                .position(|&s| s == name)
                .ok_or_else(|| invalid(format!("Unknown prompt {name}")))?,
        );
    }
    ids.sort_unstable();
    ids.dedup();
    if !ids.contains(&4) {
        return Err(invalid("Timed transcription requires timestamp"));
    }
    if ids.windows(2).any(|p| p == [8, 9] || p == [10, 11]) {
        return Err(invalid("Select only one chord and one melody prompt"));
    }
    ids.push(3);
    Ok(ids)
}

#[derive(Default)]
pub struct Grammar {
    shifts: usize,
    last: Option<usize>,
}
impl Grammar {
    pub fn allowed(&self, id: usize) -> bool {
        if id == EOS {
            return self.last.is_some();
        }
        if (SHIFT..TIME).contains(&id) {
            return self.shifts < 4;
        }
        let last = self.last.unwrap_or(0);
        if (METER..POSITION).contains(&last) {
            return (POSITION..STRUCTURE).contains(&id);
        }
        if (PITCH..DURATION).contains(&last) {
            return (PITCH..VOCAB).contains(&id);
        }
        match id {
            TIME..METER => last < TIME,
            METER..STRUCTURE => last < METER,
            STRUCTURE..KEY => last < STRUCTURE,
            KEY..MAJMIN => last < KEY,
            CHORD..PITCH => last < CHORD,
            PITCH..DURATION => true,
            _ => false,
        }
    }
    pub fn update(&mut self, id: usize) {
        if (SHIFT..TIME).contains(&id) {
            self.shifts += 1;
            self.last = None;
        } else {
            self.shifts = 0;
            self.last = Some(id);
        }
    }
}

pub fn describe(id: usize) -> String {
    match id {
        1 => "<|sos|>".into(),
        2 => "<|eos|>".into(),
        3 => "<|out|>".into(),
        4..=11 => format!("<|{}|>", PROMPTS[id - 4]),
        SHIFT..TIME => format!("<subbeat_shift_{}>", id - SHIFT),
        TIME..METER => format!("<time_{:.2}s>", (id - TIME) as f64 / 100.),
        METER..POSITION => format!(
            "<meter_{}/{}>",
            (id - METER) / 6 + 1,
            1 << ((id - METER) % 6)
        ),
        POSITION..STRUCTURE => format!("<eighth_pos_{}>", id - POSITION),
        STRUCTURE..KEY => format!("<structure_{}>", SECTIONS[id - STRUCTURE]),
        KEY..MAJMIN => format!("<key_{}>", crate::spelling::key_name(id - KEY, false)),
        CHORD..PITCH => format!(
            "<chord_full_{}>",
            crate::spelling::chord(id - CHORD, None).lab
        ),
        PITCH..DURATION => format!(
            "<pitch_{}_track_{}>",
            (id - PITCH) % 128,
            (id - PITCH) / 128
        ),
        DURATION..VOCAB => format!("<duration_{}>", id - DURATION),
        _ => format!("<unknown_{id}>"),
    }
}

pub fn by_field(ids: &[usize]) -> yue_native::json::Value {
    use yue_native::json;
    let mut fields = std::collections::BTreeMap::<&str, Vec<usize>>::new();
    for &t in ids {
        let field = match t {
            TIME..METER => "timestamp",
            METER..STRUCTURE => "rhythm",
            STRUCTURE..KEY => "structure",
            KEY..MAJMIN => "key",
            CHORD..PITCH => "chord",
            PITCH..VOCAB => "melody",
            _ => continue,
        };
        fields.entry(field).or_default().push(t);
    }
    json::object(fields.iter().map(|(&k, v)| (k, json::ids(v))))
}
