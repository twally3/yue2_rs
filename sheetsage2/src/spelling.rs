//! v1 chord order, inversions and local key spelling on the circle of fifths.
pub fn signature(key: usize) -> i32 {
    let major = (key % 12 + if key >= 12 { 3 } else { 0 }) % 12;
    (major as i32 * 7 + 5) % 12 - 5
}
fn spelling(fifths: i32) -> (char, i32) {
    let index = fifths + 1;
    (
        b"FCGDAEB"[index.rem_euclid(7) as usize] as char,
        index.div_euclid(7),
    )
}
fn name(fifths: i32) -> String {
    let (letter, acc) = spelling(fifths);
    format!(
        "{letter}{}",
        if acc < 0 { "b" } else { "#" }.repeat(acc.unsigned_abs() as usize)
    )
}
pub fn key_name(key: usize, abc: bool) -> String {
    let minor = key >= 12;
    let tonic = name(signature(key) + if minor { 3 } else { 0 });
    let suffix = match (abc, minor) {
        (true, true) => "m",
        (true, false) => "",
        (false, true) => ":minor",
        _ => ":major",
    };
    tonic + suffix
}
pub fn note(pitch: usize, key: usize, state: &mut [Option<i32>; 7]) -> String {
    let fifths = signature(key);
    let lower = fifths - 2;
    let (mut letter, acc) = spelling(lower + (pitch as i32 * 7 - lower).rem_euclid(12));
    let index = letter as usize - 'A' as usize;
    let initial = if fifths > 0 { "FCGDAEB" } else { "BEADGCF" };
    let default = if initial[..fifths.unsigned_abs() as usize].contains(letter) {
        fifths.signum()
    } else {
        0
    };
    let mut text = String::new();
    if state[index].unwrap_or(default) != acc {
        text.push_str(["__", "_", "=", "^", "^^"][(acc + 2) as usize]);
        state[index] = Some(acc);
    }
    let octave = (pitch as i32 - 60 - acc).div_euclid(12);
    if octave > 0 {
        letter = letter.to_ascii_lowercase()
    }
    text.push(letter);
    if octave < 0 {
        text.push_str(&",".repeat((-octave) as usize))
    }
    if octave > 1 {
        text.push_str(&"'".repeat((octave - 1) as usize))
    }
    text
}

struct Quality {
    lab: &'static str,
    abc: &'static str,
    tones: &'static [i32],
    inversions: &'static [(&'static str, i32)],
}
const MAJOR: &[(&str, i32)] = &[("/2", 2), ("/3", 4), ("/5", 1)];
const MINOR: &[(&str, i32)] = &[("/2", 2), ("/b3", -3), ("/5", 1)];
const MAJ7: &[(&str, i32)] = &[("/3", 4), ("/5", 1), ("/7", 5)];
const MIN7: &[(&str, i32)] = &[("/b3", -3), ("/5", 1), ("/b7", -2)];
const DOM7: &[(&str, i32)] = &[("/3", 4), ("/5", 1), ("/b7", -2)];
const fn quality(
    lab: &'static str,
    abc: &'static str,
    tones: &'static [i32],
    inversions: &'static [(&'static str, i32)],
) -> Quality {
    Quality {
        lab,
        abc,
        tones,
        inversions,
    }
}
const QUALITIES: [Quality; 15] = [
    quality("maj", "", &[0, 4, 1], MAJOR),
    quality("min", "m", &[0, -3, 1], MINOR),
    quality("dim", "dim", &[0, -3, -6], &[]),
    quality("aug", "aug", &[0, 4, 8], &[]),
    quality("maj7", "maj7", &[0, 4, 1, 5], MAJ7),
    quality("min7", "m7", &[0, -3, 1, -2], MIN7),
    quality("7", "7", &[0, 4, 1, -2], DOM7),
    quality("hdim7", "m7b5", &[0, -3, -6, -2], &[]),
    quality("dim7", "dim7", &[0, -3, -6, -9], &[]),
    quality("minmaj7", "m(maj7)", &[0, -3, 1, 5], &[]),
    quality("sus2", "sus2", &[0, 2, 1], &[]),
    quality("sus4", "sus4", &[0, -1, 1], &[]),
    quality("sus4(b7)", "7sus4", &[0, -1, 1, -2], &[]),
    quality("maj6", "6", &[0, 4, 1, 3], &[]),
    quality("min6", "m6", &[0, -3, 1, 3], &[]),
];

#[derive(Clone, Debug, Default)]
pub struct Chord {
    pub lab: String,
    pub abc: String,
    pub pitches: Vec<usize>,
}
pub fn chord(id: usize, key: Option<usize>) -> Chord {
    if id == 0 {
        return Chord {
            lab: "N".into(),
            ..Chord::default()
        };
    }
    let mut i = id - 1;
    for q in &QUALITIES {
        let width = q.inversions.len() + 1;
        if i >= width * 12 {
            i -= width * 12;
            continue;
        }
        let root = (i / width) as i32;
        let inv = q.inversions.get(i % width);
        let mut f = (root * 7 + 1) % 12 - 1;
        if let Some(key) = key {
            let center = signature(key) + 2;
            let cost = |p: i32| ((p - center).abs() - 3).max(0);
            // Evaluate all seven possible root letters. Count the root twice.
            f = [0, 2, 4, -1, 1, 3, 5]
                .map(|pos| pos + 7 * ((root - pos * 7 + 6).rem_euclid(12) - 6))
                .into_iter()
                .min_by_key(|&p| cost(p) + q.tones.iter().map(|&t| cost(p + t)).sum::<i32>())
                .unwrap();
        }
        let mut abc = name(f) + q.abc;
        let mut lab = format!("{}:{}", name(f), q.lab);
        if let Some(&(suffix, offset)) = inv {
            lab.push_str(suffix);
            abc.push('/');
            abc.push_str(&name(f + offset));
        }
        let mut pitches = vec![36 + (root + inv.map_or(0, |i| i.1) * 7).rem_euclid(12) as usize];
        for &tone in q.tones {
            pitches.push(48 + root as usize + (tone * 7).rem_euclid(12) as usize)
        }
        return Chord { lab, abc, pitches };
    }
    unreachable!("Chord ID outside v1 vocabulary")
}
