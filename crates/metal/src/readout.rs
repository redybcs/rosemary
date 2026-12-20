//! Copies of presented frames for the clients of [`control`].
//!
//! The copy is queued ahead of the frame's presentation and finished on a
//! thread of its own, so a frame nobody asked for costs nothing and one
//! somebody did never holds presentation up.

use std::sync::mpsc::{self, Sender};
use std::sync::{Mutex, OnceLock};

use ash::vk;
use control::frames::{self, Capture, Placement};
use objc::object::Id;

use crate::gpu::{Gpu, GpuBuffer, GpuImage, Guard};

const BYTES_PER_PIXEL: u64 = 4;

/// How a drawable's pixels become BGRA bytes.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Layout {
    Bgra,
    Rgba,
    /// Ten bits a channel with blue, or red, in the lowest.
    Bgr10,
    Rgb10,
}

fn layout(format: vk::Format) -> Option<Layout> {
    Some(match format {
        vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => Layout::Bgra,
        vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB => Layout::Rgba,
        vk::Format::A2R10G10B10_UNORM_PACK32 => Layout::Bgr10,
        vk::Format::A2B10G10R10_UNORM_PACK32 => Layout::Rgb10,
        _ => return None,
    })
}

fn convert(layout: Layout, from: &[u8], to: &mut [u8]) {
    if layout == Layout::Bgra {
        to.copy_from_slice(from);
        return;
    }
    for (from, to) in from
        .as_chunks::<4>()
        .0
        .iter()
        .zip(to.as_chunks_mut::<4>().0)
    {
        let ten = |shift: u32| (u32::from_le_bytes(*from) >> (shift + 2)) as u8;
        *to = match layout {
            Layout::Bgra => *from,
            Layout::Rgba => [from[2], from[1], from[0], from[3]],
            Layout::Bgr10 => [ten(0), ten(10), ten(20), u8::MAX],
            Layout::Rgb10 => [ten(20), ten(10), ten(0), u8::MAX],
        };
    }
}

/// The commands and memory of one copy, kept for the next.
struct Copier {
    gpu: &'static Gpu,
    pool: vk::CommandPool,
    commands: vk::CommandBuffer,
    fence: vk::Fence,
    buffer: Option<GpuBuffer>,
}

/// A submitted copy.
struct Job {
    copier: Copier,
    capture: Capture,
    layout: Layout,
    length: usize,
    /// Retained, so the image outlives the copy.
    texture: usize,
}

/// The copier between jobs: [`frames`] hands out one capture at a time.
static IDLE: Mutex<Option<Copier>> = Mutex::new(None);

/// Report a frame about to be presented, whose rendering is on the queue.
pub(crate) fn presented(
    gpu: &'static Gpu,
    texture: Id,
    image: &GpuImage,
    frame: &appkit::view::Frame,
) {
    if !appkit::window::is_main_content(frame.window) {
        return;
    }
    let Some(window) = sdl3::video::presentation_window(frame.window) else {
        return;
    };
    let placement = Placement {
        window: window.id,
        width: image.width,
        height: image.height,
        x: frame.x,
        y: frame.y,
        drawn_width: frame.width,
        drawn_height: frame.height,
        window_pixels: window.pixel_size,
        window_points: window.logical_size,
    };
    let camera = crate::latewarp::take_camera(image.image);
    let Some(capture) = frames::presented(placement, camera) else {
        return;
    };
    let Some(layout) = layout(image.format) else {
        capture.fail(&format!(
            "frames are {:?}, which is not supported",
            image.format
        ));
        return;
    };
    let idle = IDLE.lock().unwrap_or_else(|e| e.into_inner()).take();
    let copier = match idle.filter(|copier| std::ptr::eq(copier.gpu, gpu)) {
        Some(copier) => Ok(copier),
        None => Copier::new(gpu),
    };
    let submitted = copier.and_then(|mut copier| {
        copier.submit(image)?;
        Ok(copier)
    });
    match submitted {
        Ok(copier) => {
            let job = Job {
                copier,
                capture,
                layout,
                length: (u64::from(image.width) * u64::from(image.height) * BYTES_PER_PIXEL)
                    as usize,
                texture: objc::arc::retain(texture) as usize,
            };
            finisher().send(job).expect("the thread runs for good");
        }
        Err(reason) => capture.fail(&reason),
    }
}

/// The thread that waits for copies and hands them over.
fn finisher() -> &'static Sender<Job> {
    static THREAD: OnceLock<Sender<Job>> = OnceLock::new();
    THREAD.get_or_init(|| {
        let (send, receive) = mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("metal:readout".to_string())
            .spawn(move || {
                // The last reference to a texture may go here.
                crate::enter_darwin_thread();
                for job in receive {
                    job.finish();
                }
            })
            .expect("a thread for frame readout");
        send
    })
}

impl Job {
    fn finish(self) {
        if let Err(reason) = self.copier.gpu.wait(self.copier.fence) {
            // The device may still use all of it: kept, never reused.
            self.capture.fail(&reason);
            std::mem::forget(self.copier);
            return;
        }
        objc::arc::release(self.texture as Id);
        let contents = self.copier.buffer.as_ref().map(|buffer| buffer.contents);
        if let Some(contents) = contents {
            // SAFETY: the device is done writing this mapping, which is at
            // least `length` bytes.
            let pixels = unsafe { std::slice::from_raw_parts(contents, self.length) };
            // Put back before the capture ends, which lets the next begin.
            let Job {
                copier,
                capture,
                layout,
                ..
            } = self;
            capture.fill_then(
                |to| convert(layout, pixels, to),
                || *IDLE.lock().unwrap_or_else(|e| e.into_inner()) = Some(copier),
            );
        }
    }
}

impl Copier {
    fn new(gpu: &'static Gpu) -> Result<Self, String> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(gpu.queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: a well-formed create info on this live device.
        let pool = unsafe { gpu.device.create_command_pool(&pool_info, None) }
            .map_err(|error| format!("vkCreateCommandPool failed with {error:?}"))?;
        let pool = Guard::new(pool, |pool| {
            // SAFETY: nothing from it was submitted.
            unsafe { gpu.device.destroy_command_pool(pool, None) };
        });
        let allocate = vk::CommandBufferAllocateInfo::default()
            .command_pool(*pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: the pool just made.
        let commands = unsafe { gpu.device.allocate_command_buffers(&allocate) }
            .map_err(|error| format!("vkAllocateCommandBuffers failed with {error:?}"))?[0];
        // SAFETY: a well-formed create info on this live device.
        let fence = unsafe {
            gpu.device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }
        .map_err(|error| format!("vkCreateFence failed with {error:?}"))?;
        Ok(Self {
            gpu,
            pool: pool.take(),
            commands,
            fence,
            buffer: None,
        })
    }

    /// Queue a copy of `image` behind what renders it and ahead of whatever
    /// is submitted next.
    fn submit(&mut self, image: &GpuImage) -> Result<(), String> {
        let gpu = self.gpu;
        let length = u64::from(image.width) * u64::from(image.height) * BYTES_PER_PIXEL;
        if self
            .buffer
            .as_ref()
            .is_none_or(|buffer| buffer.length < length)
        {
            if let Some(old) = self.buffer.take() {
                gpu.destroy_buffer(old);
            }
            self.buffer = Some(gpu.create_staging_buffer(length)?);
        }
        let target = self.buffer.as_ref().expect("made above").buffer;
        let whole = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let barrier = |from: vk::AccessFlags, to: vk::AccessFlags| {
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_access_mask(from)
                .dst_access_mask(to)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image.image)
                .subresource_range(whole)
        };
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: image.width,
                height: image.height,
                depth: 1,
            });
        let readable = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(target)
            .size(vk::WHOLE_SIZE);
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the copier is idle, so its pool is; a drawable's image is
        // in GENERAL from creation, and the job keeps it alive.
        unsafe {
            gpu.device
                .reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())
                .and_then(|()| gpu.device.begin_command_buffer(self.commands, &begin))
                .map_err(|error| format!("recording a frame copy failed with {error:?}"))?;
            gpu.device.cmd_pipeline_barrier(
                self.commands,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    vk::AccessFlags::MEMORY_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                )],
            );
            gpu.device.cmd_copy_image_to_buffer(
                self.commands,
                image.image,
                vk::ImageLayout::GENERAL,
                target,
                &[region],
            );
            // The drawable may be back with the guest before this has run, so
            // whatever draws into it next waits for the read.
            gpu.device.cmd_pipeline_barrier(
                self.commands,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[],
                &[readable],
                &[barrier(
                    vk::AccessFlags::TRANSFER_READ,
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                )],
            );
            gpu.device
                .end_command_buffer(self.commands)
                .map_err(|error| format!("recording a frame copy failed with {error:?}"))?;
        }
        gpu.submit(self.commands, self.fence)
    }
}

impl Drop for Copier {
    /// Only an idle copier is dropped: one a failed wait leaves uncertain is
    /// forgotten instead.
    fn drop(&mut self) {
        // SAFETY: as above.
        unsafe {
            self.gpu.device.destroy_fence(self.fence, None);
            self.gpu.device.destroy_command_pool(self.pool, None);
        }
        if let Some(buffer) = self.buffer.take() {
            self.gpu.destroy_buffer(buffer);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_layout_comes_out_as_bgra() {
        let converted = |layout, pixel: [u8; 4]| {
            let mut out = [0; 4];
            convert(layout, &pixel, &mut out);
            out
        };
        // Red full, green half, blue none.
        assert_eq!(converted(Layout::Bgra, [0, 128, 255, 7]), [0, 128, 255, 7]);
        assert_eq!(converted(Layout::Rgba, [255, 128, 0, 7]), [0, 128, 255, 7]);
        let rgb10 = 1023u32 | 512 << 10;
        assert_eq!(
            converted(Layout::Rgb10, rgb10.to_le_bytes()),
            [0, 128, 255, 255]
        );
        let bgr10 = 1023u32 << 20 | 512 << 10;
        assert_eq!(
            converted(Layout::Bgr10, bgr10.to_le_bytes()),
            [0, 128, 255, 255]
        );
    }
}
