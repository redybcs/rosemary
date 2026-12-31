//! [`control::clip`]: every picture shown, small, in one file, to look at how a game moves in
//! slow motion. A screen recorder misses most of them where they go straight to the
//! display.
//!
//! Each is eight bytes of `CLOCK_MONOTONIC` nanoseconds and then [`SIZE`] texels of red,
//! green, blue and one that is nothing. Writing them slows the game down by some.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use ash::vk;

use crate::compute_pass::{barrier, initialize, texture};
use crate::gpu::{self, Gpu, GpuBuffer, GpuImage};

const SIZE: (u32, u32) = (800, 450);
/// Some six gigabytes of them go into a file.
const MOST: usize = 4000;
/// No display shows more, and a game may make many more.
const SOONEST_NANOS: i64 = 1_900_000;

fn open(path: &Path) -> std::io::Result<File> {
    // A pipe that nobody reads must not hold up the game.
    let wait = libc::O_NONBLOCK;
    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(true);
    options.custom_flags(wait).open(path)
}

struct Clip {
    commands: vk::CommandBuffer,
    fence: vk::Fence,
    small: GpuImage,
    buffer: GpuBuffer,
    path: PathBuf,
    file: File,
    fresh: bool,
    left: usize,
    last: i64,
}

// SAFETY: the handles are the device's, and only used under `CLIP`'s lock.
unsafe impl Send for Clip {}

impl Clip {
    fn new(gpu: &Gpu, path: PathBuf) -> Result<Self, String> {
        let (width, height) = SIZE;
        let small = texture(gpu, vk::Format::R8G8B8A8_UNORM, width, height)?;
        let buffer = gpu.create_staging_buffer(u64::from(width * height * 4))?;
        let file = open(&path).map_err(|error| error.to_string())?;
        let pool = vk::CommandPoolCreateInfo::default()
            .queue_family_index(gpu.queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let fail = |error: vk::Result| format!("{error:?}");
        // SAFETY: well-formed create infos on this live device; all is kept for good.
        let (commands, fence) = unsafe {
            let pool = gpu.device.create_command_pool(&pool, None).map_err(fail)?;
            let allocate = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .command_buffer_count(1);
            let commands = gpu.device.allocate_command_buffers(&allocate);
            let fence = vk::FenceCreateInfo::default();
            let fence = gpu.device.create_fence(&fence, None).map_err(fail)?;
            (commands.map_err(fail)?[0], fence)
        };
        Ok(Self {
            commands,
            fence,
            small,
            buffer,
            path,
            file,
            fresh: true,
            left: MOST,
            last: 0,
        })
    }

    /// With another file, if it is to be another.
    fn go_on(&mut self, path: &PathBuf) -> Result<(), String> {
        if self.path != *path {
            self.file = open(path).map_err(|error| error.to_string())?;
            (self.path, self.left) = (path.clone(), MOST);
        }
        Ok(())
    }

    fn take(&mut self, gpu: &Gpu, from: vk::Image, size: (u32, u32)) -> Result<(), String> {
        let at = crate::motion_log::now();
        if self.left == 0 || at - self.last < SOONEST_NANOS {
            return Ok(());
        }
        (self.left, self.last) = (self.left - 1, at);
        let (device, cb, general) = (&gpu.device, self.commands, vk::ImageLayout::GENERAL);
        let fail = |error: vk::Result| format!("{error:?}");
        let layers = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1);
        let whole = |(width, height): (u32, u32)| {
            let end = vk::Offset3D {
                x: width as i32,
                y: height as i32,
                z: 1,
            };
            [vk::Offset3D::default(), end]
        };
        let blit = [vk::ImageBlit::default()
            .src_subresource(layers)
            .src_offsets(whole(size))
            .dst_subresource(layers)
            .dst_offsets(whole(SIZE))];
        let copy = [vk::BufferImageCopy::default()
            .image_subresource(layers)
            .image_extent(vk::Extent3D {
                width: SIZE.0,
                height: SIZE.1,
                depth: 1,
            })];
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: live images in the general layout, a buffer with room for the small one,
        // and commands and a fence that nothing uses since the last was waited for.
        unsafe {
            device.reset_fences(&[self.fence]).map_err(fail)?;
            device.begin_command_buffer(cb, &begin).map_err(fail)?;
            if std::mem::take(&mut self.fresh) {
                initialize(device, cb, &[&self.small]);
            }
            barrier(device, cb);
            let (small, linear) = (self.small.image, vk::Filter::LINEAR);
            device.cmd_blit_image(cb, from, general, small, general, &blit, linear);
            barrier(device, cb);
            device.cmd_copy_image_to_buffer(cb, small, general, self.buffer.buffer, &copy);
            barrier(device, cb);
            device.end_command_buffer(cb).map_err(fail)?;
        }
        // Not as other work is submitted: that would end the drawing again of a frame.
        if !gpu.submit_again_in_two(&[cb], &[], self.fence, || true, || None) {
            return Err("the device is lost".into());
        }
        gpu.wait(self.fence)?;
        // SAFETY: the work is done, and the buffer mapped for this much.
        let texels = unsafe {
            std::slice::from_raw_parts(self.buffer.contents, (SIZE.0 * SIZE.1 * 4) as usize)
        };
        let written = self.file.write_all(&at.to_ne_bytes());
        let written = written.and_then(|()| self.file.write_all(texels));
        written.map_err(|error| error.to_string())
    }
}

/// `from`, of this `size`, has just been shown or is about to be.
pub(crate) fn shown(gpu: &Gpu, from: vk::Image, size: (u32, u32)) {
    static CLIP: Mutex<Option<Clip>> = Mutex::new(None);
    /// It could not be written to.
    static FAILED: Mutex<Option<PathBuf>> = Mutex::new(None);
    let Some(path) = control::clip::path() else {
        return;
    };
    let mut failed = FAILED.lock().unwrap_or_else(|e| e.into_inner());
    if failed.as_ref() == Some(&path) {
        return;
    }
    let mut clip = CLIP.lock().unwrap_or_else(|e| e.into_inner());
    let taken = match clip.as_mut() {
        Some(clip) => clip.go_on(&path),
        None => Clip::new(gpu, path.clone()).map(|made| *clip = Some(made)),
    };
    let taken = taken.and_then(|()| match clip.as_mut() {
        Some(clip) => clip.take(gpu, from, size),
        None => Ok(()),
    });
    if let Err(reason) = taken {
        gpu::report(format!("No clip in {}: {reason}", path.display()));
        *failed = Some(path);
    }
}
