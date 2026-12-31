use crate::gpu::{Gpu, GpuBuffer};
use ash::vk;
use static_init::dynamic;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

struct Batch {
    gpu: &'static Gpu,
    captures: Vec<Capture>,
}

struct Queue {
    pending: std::sync::Mutex<std::collections::VecDeque<Batch>>,
    ready: std::sync::Condvar,
    worker: std::sync::Once,
}

static QUEUE: Queue = Queue {
    pending: std::sync::Mutex::new(std::collections::VecDeque::new()),
    ready: std::sync::Condvar::new(),
    worker: std::sync::Once::new(),
};

/// One attachment of one pass, named while the pass is recorded and read back
/// once the submission that wrote it completes.
pub(crate) struct Capture {
    pub buffer: GpuBuffer,
    pub name: String,
    /// `ROSEMARY_PHOTO`: what it is of a picture, which is not written as it is.
    pub photo: Option<crate::photo::Shot>,
}

// SAFETY: the mapping a `GpuBuffer` holds is valid on any thread, and a
// capture is only ever read after completion, by the capture-output worker.
unsafe impl Send for Capture {}

/// What `begin_render_pass` saw, kept on the encoder until the pass ends.
pub(crate) struct Target {
    pub image: vk::Image,
    pub aspect: vk::ImageAspectFlags,
    pub level: u32,
    pub slice: u32,
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
    pub samples: vk::SampleCountFlags,
    /// `c0`, `r0`, `d`: which attachment of the pass this is.
    pub role: String,
}

/// A texture a captured pass binds for reading, by the image it sees into.
pub(crate) struct Read {
    /// The encoder's stage table, as `crate::encoder` numbers them.
    pub stage: usize,
    pub index: usize,
    pub image: vk::Image,
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
}

/// Constant data a captured pass binds: `setBytes:` copies, and a window of
/// a bound buffer's CPU-visible contents from its offset. Read back as
/// records of `passNNNN-constants.bin`; see [`write_constants`].
pub(crate) struct Constants {
    pub stage: usize,
    pub index: usize,
    /// The `MTLBuffer` it came from, or zero for `setBytes:`.
    pub buffer: u64,
    pub offset: u64,
    pub bytes: Vec<u8>,
}

/// The most of a bound buffer one record keeps, Metal's `setBytes:` limit.
pub(crate) const CONSTANTS_WINDOW: u64 = 4096;

#[inline(always)]
fn directory() -> Option<&'static std::path::Path> {
    #[dynamic]
    static DIRECTORY: Option<std::path::PathBuf> =
        std::env::var_os("ROSEMARY_PASS_OUT").map(std::path::PathBuf::from);

    DIRECTORY.as_deref()
}

/// Whether `ROSEMARY_PASS_OUT` is set at all.
pub(crate) fn enabled() -> bool {
    directory().is_some()
}

/// Whether this pass should be captured, and the serial number to name it by.
///
/// The trigger file is removed as soon as it is seen, so one `touch` captures
/// one burst however long the run continues.
pub(crate) fn claim() -> Option<u64> {
    static REMAINING: std::sync::Mutex<u64> = std::sync::Mutex::new(0);
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    let directory = directory()?;
    let mut remaining = REMAINING.lock().unwrap_or_else(|error| error.into_inner());
    if *remaining == 0 {
        let trigger = directory.join("go");
        if !trigger.exists() {
            return None;
        }
        let _ = std::fs::remove_file(&trigger);
        *remaining = std::env::var("ROSEMARY_PASS_OUT_COUNT")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(64);
    }
    *remaining -= 1;
    NOTING.store(*remaining > 0, Ordering::Relaxed);
    Some(SERIAL.fetch_add(1, Ordering::Relaxed))
}

/// Whether a burst of passes is being captured.
static NOTING: AtomicBool = AtomicBool::new(false);

/// Append what else the program does while passes are captured to `passes.log`,
/// in the order it is recorded.
pub(crate) fn note(what: impl FnOnce() -> String) {
    if NOTING.load(Ordering::Relaxed) {
        append(&format!("  {:.6} {}\n", darwin::mach::media_time(), what()));
    }
}

fn append(line: &str) {
    use std::io::Write;
    let Some(directory) = directory() else {
        return;
    };
    let _ = std::fs::create_dir_all(directory);
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(directory.join("passes.log"))
    {
        let _ = file.write_all(line.as_bytes());
    }
}

/// Bytes one texel of `format` occupies, for the formats a pass renders into.
fn texel_bytes(format: vk::Format) -> Option<u32> {
    Some(match format {
        vk::Format::R8_UNORM => 1,
        vk::Format::R16_SFLOAT | vk::Format::R16_UNORM | vk::Format::R8G8_UNORM => 2,
        vk::Format::R16G16_SFLOAT
        | vk::Format::R16G16_UNORM
        | vk::Format::R8G8B8A8_UNORM
        | vk::Format::R8G8B8A8_SRGB
        | vk::Format::B8G8R8A8_UNORM
        | vk::Format::B8G8R8A8_SRGB
        | vk::Format::A2B10G10R10_UNORM_PACK32
        | vk::Format::B10G11R11_UFLOAT_PACK32
        | vk::Format::D32_SFLOAT
        | vk::Format::R32_SFLOAT
        | vk::Format::R32_SINT
        | vk::Format::R32_UINT => 4,
        vk::Format::R16G16B16A16_SFLOAT | vk::Format::R32G32_SFLOAT => 8,
        vk::Format::R32G32B32A32_SFLOAT => 16,
        _ => return None,
    })
}

/// Record the copy of one attachment into a fresh host buffer.
pub(crate) fn record(
    gpu: &'static Gpu,
    command_buffer: vk::CommandBuffer,
    pass: u64,
    when: &str,
    target: &Target,
) -> Option<Capture> {
    if target.samples != vk::SampleCountFlags::TYPE_1 {
        return None;
    }
    let bytes = texel_bytes(target.format)?;
    let length = u64::from(bytes) * u64::from(target.width) * u64::from(target.height);
    let buffer = gpu.create_buffer(length).ok()?;
    let copy = vk::BufferImageCopy::default()
        .buffer_offset(0)
        .buffer_row_length(target.width)
        .buffer_image_height(target.height)
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: target.aspect,
            mip_level: target.level,
            base_array_layer: target.slice,
            layer_count: 1,
        })
        .image_extent(vk::Extent3D {
            width: target.width,
            height: target.height,
            depth: 1,
        });
    // SAFETY: recording into this command buffer, outside a render pass; every
    // image this runtime makes stays in GENERAL.
    unsafe {
        gpu.device.cmd_copy_image_to_buffer(
            command_buffer,
            target.image,
            vk::ImageLayout::GENERAL,
            buffer.buffer,
            &[copy],
        )
    };
    Some(Capture {
        buffer,
        name: format!(
            "pass{pass:04}-{when}-{}-img{:x}-{}x{}-{:?}.raw",
            target.role,
            ash::vk::Handle::as_raw(target.image),
            target.width,
            target.height,
            target.format
        ),
        photo: None,
    })
}

/// Append one line naming a captured pass's attachments and the textures it
/// read to `passes.log`, so which pass samples which can be followed by the
/// image ids the capture files carry.
pub(crate) fn log_pass(pass: u64, targets: &[Target], reads: &[Read], stage_names: &[&str]) {
    let mut line = format!("pass{pass:04}");
    for target in targets {
        line += &format!(
            " {}=img{:x}:{}x{}:{:?}",
            target.role,
            ash::vk::Handle::as_raw(target.image),
            target.width,
            target.height,
            target.format
        );
    }
    line += " reads";
    for read in reads {
        let stage = stage_names.get(read.stage).copied().unwrap_or("?");
        line += &format!(
            " {stage}{}=img{:x}:{}x{}:{:?}",
            read.index,
            ash::vk::Handle::as_raw(read.image),
            read.width,
            read.height,
            read.format
        );
    }
    line.push('\n');
    append(&line);
}

/// Write a captured pass's constants, in the order they were bound, as
/// little-endian records: stage `u8`, a zero `u8`, index `u16`, length `u32`,
/// buffer `u64`, offset `u64`, then the bytes.
pub(crate) fn write_constants(pass: u64, constants: &[Constants]) {
    let Some(directory) = directory() else {
        return;
    };
    if constants.is_empty() {
        return;
    }
    let mut out = Vec::new();
    for record in constants {
        out.push(record.stage as u8);
        out.push(0);
        out.extend_from_slice(&(record.index as u16).to_le_bytes());
        out.extend_from_slice(&(record.bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&record.buffer.to_le_bytes());
        out.extend_from_slice(&record.offset.to_le_bytes());
        out.extend_from_slice(&record.bytes);
    }
    let _ = std::fs::create_dir_all(directory);
    let _ = std::fs::write(directory.join(format!("pass{pass:04}-constants.bin")), out);
}

/// Hand completed capture buffers to the filesystem worker. Retirement must
/// not wait behind large diagnostic writes, but the batch keeps every mapped
/// buffer alive until the worker has consumed it.
pub(crate) fn finish(gpu: &'static Gpu, captures: Vec<Capture>, completed: bool) {
    if captures.is_empty() {
        return;
    }
    if !completed {
        for capture in captures {
            gpu.destroy_buffer(capture.buffer);
        }
        return;
    }
    QUEUE.worker.call_once(|| {
        std::thread::Builder::new()
            .name("metal:capture".to_string())
            .spawn(|| {
                crate::enter_darwin_thread();
                worker()
            })
            .expect("a thread for Metal capture output");
    });
    let mut pending = QUEUE.pending.lock().expect("capture output queue");
    pending.push_back(Batch { gpu, captures });
    QUEUE.ready.notify_one();
}

fn worker() {
    loop {
        let batch = {
            let mut pending = QUEUE.pending.lock().expect("capture output queue");
            loop {
                if let Some(batch) = pending.pop_front() {
                    break batch;
                }
                pending = QUEUE.ready.wait(pending).expect("capture output queue");
            }
        };
        write(batch);
    }
}

fn write(batch: Batch) {
    let Batch { gpu, captures } = batch;
    if let Some(directory) = directory() {
        let _ = std::fs::create_dir_all(directory);
    }
    for capture in captures {
        // SAFETY: called only for a completed copy into this mapping.
        let pixels = || unsafe {
            std::slice::from_raw_parts(capture.buffer.contents, capture.buffer.length as usize)
        };
        if let Some(shot) = &capture.photo {
            crate::photo::develop(shot, pixels);
        } else if let Some(directory) = directory() {
            let _ = std::fs::write(directory.join(&capture.name), pixels());
        }
        gpu.destroy_buffer(capture.buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_completed_copies_reach_the_directory() {
        let path = std::env::temp_dir().join(format!("rosemary-captures-{}", std::process::id()));
        if !sdl3::isolated::run_here_with_env(&[("ROSEMARY_PASS_OUT", path.to_str().unwrap())]) {
            let _ = std::fs::remove_dir_all(path);
            return;
        }
        let Some(gpu) = crate::compute_pass::testing::gpu() else {
            return;
        };
        let capture = |name: &str| Capture {
            buffer: gpu.create_buffer(4).unwrap(),
            name: name.into(),
            photo: None,
        };
        finish(gpu, vec![capture("failed")], false);
        let copied = capture("copied");
        // SAFETY: the buffer is mapped and nothing else has it.
        unsafe { copied.buffer.contents.write_bytes(42, 4) };
        finish(gpu, vec![copied], true);
        let directory = directory().unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while std::fs::read(directory.join("copied")).ok().as_deref() != Some(&[42; 4]) {
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(!directory.join("failed").exists());
    }
}
