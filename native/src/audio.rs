use crate::{Result, invalid, tensor::Tensor};
use std::{ffi::c_void, os::unix::ffi::OsStrExt, path::Path};
#[repr(C)]
struct StreamDescription {
    rate: f64,
    format: u32,
    flags: u32,
    bytes_per_packet: u32,
    frames_per_packet: u32,
    bytes_per_frame: u32,
    channels: u32,
    bits: u32,
    reserved: u32,
}
#[repr(C)]
struct AudioBuffer {
    channels: u32,
    bytes: u32,
    data: *mut c_void,
}
#[repr(C)]
struct AudioBufferList {
    count: u32,
    buffer: AudioBuffer,
}
#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFURLCreateFromFileSystemRepresentation(
        allocator: *const c_void,
        bytes: *const u8,
        len: isize,
        is_directory: u8,
    ) -> *const c_void;
    fn CFRelease(value: *const c_void);
}
#[link(name = "AudioToolbox", kind = "framework")]
unsafe extern "C" {
    fn AudioFormatGetProperty(
        property: u32,
        specifier_size: u32,
        specifier: *const c_void,
        data_size: *mut u32,
        data: *mut c_void,
    ) -> i32;
    fn ExtAudioFileCreateWithURL(
        url: *const c_void,
        file_type: u32,
        format: *const StreamDescription,
        layout: *const c_void,
        flags: u32,
        file: *mut *mut c_void,
    ) -> i32;
    fn ExtAudioFileSetProperty(
        file: *mut c_void,
        property: u32,
        size: u32,
        data: *const c_void,
    ) -> i32;
    fn ExtAudioFileOpenURL(url: *const c_void, file: *mut *mut c_void) -> i32;
    fn ExtAudioFileRead(file: *mut c_void, frames: *mut u32, buffers: *mut AudioBufferList) -> i32;
    fn ExtAudioFileWrite(file: *mut c_void, frames: u32, buffers: *const AudioBufferList) -> i32;
    fn ExtAudioFileDispose(file: *mut c_void) -> i32;
}
fn fourcc(v: &[u8; 4]) -> u32 {
    u32::from_be_bytes(*v)
}
fn audio_status(status: i32, operation: &str) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(invalid(format!(
            "CoreAudio {operation} failed ({status}); the macOS audio codec service must be available"
        )))
    }
}
pub fn save_flac(path: impl AsRef<Path>, audio: &Tensor, sample_rate: usize) -> Result<()> {
    if audio.rows == 0
        || audio.cols == 0
        || audio.cols > 8
        || sample_rate == 0
        || sample_rate > 0xfffff
        || !audio.finite()
        || audio.rows.checked_mul(audio.cols) != Some(audio.data.len())
    {
        return Err(invalid("Invalid FLAC audio shape"));
    }
    let path = std::path::absolute(path)?;
    let name = path.as_os_str().as_bytes();
    let url = unsafe {
        CFURLCreateFromFileSystemRepresentation(
            std::ptr::null(),
            name.as_ptr(),
            name.len() as isize,
            0,
        )
    };
    if url.is_null() {
        return Err(invalid("Unable to create CoreAudio file URL"));
    }
    let mut output = StreamDescription {
        rate: sample_rate as f64,
        format: fourcc(b"flac"),
        flags: 3,
        bytes_per_packet: 0,
        frames_per_packet: 0,
        bytes_per_frame: 0,
        channels: audio.cols as u32,
        bits: 24,
        reserved: 0,
    };
    let mut size = std::mem::size_of::<StreamDescription>() as u32;
    let status = unsafe {
        AudioFormatGetProperty(
            fourcc(b"fmti"),
            0,
            std::ptr::null(),
            &mut size,
            (&mut output as *mut StreamDescription).cast(),
        )
    };
    if status != 0 {
        unsafe {
            CFRelease(url);
        }
        return audio_status(status, "FLAC format");
    }
    let mut file = std::ptr::null_mut();
    let status = unsafe {
        ExtAudioFileCreateWithURL(
            url,
            fourcc(b"flac"),
            &output,
            std::ptr::null(),
            1,
            &mut file,
        )
    };
    unsafe {
        CFRelease(url);
    }
    audio_status(status, "file creation")?;
    let client = StreamDescription {
        rate: sample_rate as f64,
        format: fourcc(b"lpcm"),
        flags: 9,
        bytes_per_packet: audio.cols as u32 * 4,
        frames_per_packet: 1,
        bytes_per_frame: audio.cols as u32 * 4,
        channels: audio.cols as u32,
        bits: 32,
        reserved: 0,
    };
    let result = (|| -> Result<()> {
        audio_status(
            unsafe {
                ExtAudioFileSetProperty(
                    file,
                    fourcc(b"cfmt"),
                    std::mem::size_of::<StreamDescription>() as u32,
                    (&client as *const StreamDescription).cast(),
                )
            },
            "client format",
        )?;
        for start in (0..audio.rows).step_by(65536) {
            let count = (audio.rows - start).min(65536);
            let buffers = AudioBufferList {
                count: 1,
                buffer: AudioBuffer {
                    channels: audio.cols as u32,
                    bytes: (count * audio.cols * 4) as u32,
                    data: audio.data[start * audio.cols..].as_ptr() as *mut c_void,
                },
            };
            audio_status(
                unsafe { ExtAudioFileWrite(file, count as u32, &buffers) },
                "FLAC encode",
            )?;
        }
        Ok(())
    })();
    let closed = unsafe { ExtAudioFileDispose(file) };
    result?;
    audio_status(closed, "file close")
}

/// Core Audio decodes and converts to interleaved mono floating point PCM.
pub fn read_mono(path: &Path, rate: u32, limit: Option<usize>) -> Result<Vec<f32>> {
    let path = path.canonicalize()?;
    let name = path.as_os_str().as_bytes();
    let url = unsafe {
        CFURLCreateFromFileSystemRepresentation(
            std::ptr::null(),
            name.as_ptr(),
            name.len() as isize,
            0,
        )
    };
    if url.is_null() {
        return Err(invalid("Invalid audio URL"));
    }
    let mut file = std::ptr::null_mut();
    let status = unsafe { ExtAudioFileOpenURL(url, &mut file) };
    unsafe { CFRelease(url) };
    audio_status(status, "open input")?;
    let result = (|| {
        let client = StreamDescription {
            rate: rate as f64,
            format: fourcc(b"lpcm"),
            flags: 9,
            bytes_per_packet: 4,
            frames_per_packet: 1,
            bytes_per_frame: 4,
            channels: 1,
            bits: 32,
            reserved: 0,
        };
        audio_status(
            unsafe {
                ExtAudioFileSetProperty(
                    file,
                    fourcc(b"cfmt"),
                    size_of::<StreamDescription>() as u32,
                    (&client as *const StreamDescription).cast(),
                )
            },
            "mono conversion",
        )?;
        let mut samples = Vec::new();
        let mut block = vec![0f32; 65536];
        let limit = limit.unwrap_or(usize::MAX);
        while samples.len() < limit {
            let mut count = (limit - samples.len()).min(block.len()) as u32;
            let mut list = AudioBufferList {
                count: 1,
                buffer: AudioBuffer {
                    channels: 1,
                    bytes: count * 4,
                    data: block.as_mut_ptr().cast(),
                },
            };
            audio_status(
                unsafe { ExtAudioFileRead(file, &mut count, &mut list) },
                "decode",
            )?;
            if count == 0 {
                break;
            }
            samples.extend_from_slice(&block[..count as usize]);
        }
        Ok(samples)
    })();
    unsafe { ExtAudioFileDispose(file) };
    result
}
