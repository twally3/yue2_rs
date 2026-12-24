//! Native artifacts: NumPy arrays, float WAV, and CoreAudio 24-bit FLAC.
pub use crate::checkpoint::sha256_file;
use crate::{Result, invalid, tensor::Tensor};
use std::{
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
};
pub use yue_native::audio::save_flac;

fn npy_header(writer: &mut impl Write, descr: &str, shape: &[usize]) -> Result<()> {
    let dimensions = shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let shape = if shape.len() == 1 {
        format!("({dimensions},)")
    } else {
        format!("({dimensions})")
    };
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    let padding = (64 - (10 + header.len() + 1) % 64) % 64;
    header.push_str(&" ".repeat(padding));
    header.push('\n');
    writer.write_all(b"\x93NUMPY\x01\x00")?;
    writer.write_all(&(header.len() as u16).to_le_bytes())?;
    writer.write_all(header.as_bytes())?;
    Ok(())
}
pub fn save_ids(path: impl AsRef<Path>, ids: &[usize]) -> Result<()> {
    let mut f = BufWriter::new(File::create(path)?);
    npy_header(&mut f, "<i4", &[ids.len()])?;
    for &id in ids {
        f.write_all(&i32::try_from(id)?.to_le_bytes())?;
    }
    f.flush()?;
    Ok(())
}
pub fn save_tensor(path: impl AsRef<Path>, x: &Tensor) -> Result<()> {
    let mut f = BufWriter::new(File::create(path)?);
    npy_header(&mut f, "<f4", &[x.rows, x.cols])?;
    for v in &x.data {
        f.write_all(&v.to_le_bytes())?;
    }
    f.flush()?;
    Ok(())
}
pub fn load_ids(path: impl AsRef<Path>) -> Result<Vec<usize>> {
    let mut f = BufReader::new(File::open(path)?);
    let mut magic = [0; 8];
    f.read_exact(&mut magic)?;
    if &magic != b"\x93NUMPY\x01\x00" {
        return Err(invalid("Expected NumPy v1.0 token array"));
    }
    let mut length = [0; 2];
    f.read_exact(&mut length)?;
    let mut header = vec![0; u16::from_le_bytes(length) as usize];
    f.read_exact(&mut header)?;
    let header = String::from_utf8(header)?;
    if !header.contains("'<i4'") || !header.contains("'fortran_order': False") {
        return Err(invalid("Expected little-endian INT32 token array"));
    }
    let a = header
        .find('(')
        .ok_or_else(|| invalid("Missing NumPy shape"))?;
    let b = header[a..]
        .find(')')
        .ok_or_else(|| invalid("Invalid NumPy shape"))?
        + a;
    let shape: Vec<usize> = header[a + 1..b]
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse())
        .collect::<std::result::Result<_, _>>()?;
    if shape.len() != 1 {
        return Err(invalid("Expected a 1D token array"));
    }
    let mut ids = Vec::with_capacity(shape[0]);
    for _ in 0..shape[0] {
        let mut bytes = [0; 4];
        f.read_exact(&mut bytes)?;
        ids.push(usize::try_from(i32::from_le_bytes(bytes))?);
    }
    if f.read(&mut [0; 1])? != 0 {
        return Err(invalid("Trailing token array data"));
    }
    Ok(ids)
}
pub fn load_tensor(path: impl AsRef<Path>) -> Result<Tensor> {
    let mut f = BufReader::new(File::open(path)?);
    let mut magic = [0; 8];
    f.read_exact(&mut magic)?;
    if &magic != b"\x93NUMPY\x01\x00" {
        return Err(invalid("Expected NumPy v1.0 array"));
    }
    let mut len = [0; 2];
    f.read_exact(&mut len)?;
    let mut header = vec![0; u16::from_le_bytes(len) as usize];
    f.read_exact(&mut header)?;
    let header = String::from_utf8(header)?;
    if !header.contains("'<f4'") || !header.contains("'fortran_order': False") {
        return Err(invalid("Expected little-endian FP32 row-major NumPy array"));
    }
    let a = header
        .find('(')
        .ok_or_else(|| invalid("Missing NumPy shape"))?;
    let b = header[a..]
        .find(')')
        .ok_or_else(|| invalid("Invalid NumPy shape"))?
        + a;
    let shape: Vec<usize> = header[a + 1..b]
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse())
        .collect::<std::result::Result<_, _>>()?;
    if shape.len() != 2 {
        return Err(invalid("Expected a 2D latent array"));
    }
    let n = shape[0]
        .checked_mul(shape[1])
        .ok_or_else(|| invalid("NumPy size overflow"))?;
    let bytes = n
        .checked_mul(4)
        .ok_or_else(|| invalid("NumPy bytes overflow"))?;
    let mut data = vec![0; bytes];
    f.read_exact(&mut data)?;
    if f.read(&mut [0; 1])? != 0 {
        return Err(invalid("Trailing NumPy data"));
    }
    Tensor::from_vec(
        shape[0],
        shape[1],
        data.chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
    )
}
pub fn save_wav(path: impl AsRef<Path>, audio: &Tensor, sample_rate: usize) -> Result<()> {
    let bytes = audio
        .data
        .len()
        .checked_mul(4)
        .ok_or_else(|| invalid("WAV size overflow"))?;
    let size = u32::try_from(bytes)?;
    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(b"RIFF")?;
    f.write_all(&(size + 48).to_le_bytes())?;
    f.write_all(b"WAVEfmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&3u16.to_le_bytes())?;
    f.write_all(&(audio.cols as u16).to_le_bytes())?;
    f.write_all(&(sample_rate as u32).to_le_bytes())?;
    f.write_all(&((sample_rate * audio.cols * 4) as u32).to_le_bytes())?;
    f.write_all(&((audio.cols * 4) as u16).to_le_bytes())?;
    f.write_all(&32u16.to_le_bytes())?;
    f.write_all(b"fact")?;
    f.write_all(&4u32.to_le_bytes())?;
    f.write_all(&(audio.rows as u32).to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&size.to_le_bytes())?;
    for &v in &audio.data {
        f.write_all(&v.to_le_bytes())?;
    }
    f.flush()?;
    Ok(())
}
