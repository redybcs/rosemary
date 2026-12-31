//! `ROSEMARY_STEREO`, experimental: a frame for each eye, side by side in one picture, as 3D
//! displays, and what shows a desktop in a headset, take it.
//!
//! What [`crate::redraw`] draws again it draws twice then: as either eye sees it, a little
//! beside the camera and turned so that both see the same in the middle some way off. What
//! is nearer than that stands out of the picture, and the HUD is as far away as it.
//!
//! FIXME (ACCURACY): what the program left out as out of its own view is missing at the
//! edges, and lights and shadows are as they were worked out for the one camera.

use ash::vk;
use static_init::dynamic;

use crate::compute_pass::{barrier, initialize, texture};
use crate::gpu::{Gpu, GpuImage};
use crate::latewarp::Camera;

/// Studs between the eyes.
#[dynamic]
static APART: Option<f32> = std::env::var("ROSEMARY_STEREO")
    .ok()
    .and_then(|value| apart(&value));

fn apart(value: &str) -> Option<f32> {
    let apart = value.trim().parse::<f32>().ok()?;
    (0.01..=5.0).contains(&apart).then_some(apart)
}

/// Both eyes see the same this many times as far off as they are apart, about thirteen studs
/// for eyes a fifth of one apart.
const MEETS: f32 = 65.0;

/// The camera of one of both eyes: left, then right.
pub(crate) fn eye(camera: &Camera, which: usize) -> Camera {
    match *APART {
        Some(apart) => beside(camera, [-0.5, 0.5][which] * apart, MEETS * apart),
        None => *camera,
    }
}

/// `camera` so far to its right, turned towards what is `off` before the middle.
fn beside(camera: &Camera, right: f32, off: f32) -> Camera {
    let mut eye = *camera;
    for (at, along) in eye.position.iter_mut().zip(camera.right) {
        *at += along * right;
    }
    let (sin, cos) = (right / off).atan().sin_cos();
    for i in 0..3 {
        // About its own up, or what is level for both would not stay so.
        eye.right[i] = camera.right[i] * cos - camera.back[i] * sin;
        eye.back[i] = camera.back[i] * cos + camera.right[i] * sin;
    }
    eye
}

/// Puts what was drawn for either eye into its half of the picture.
pub(crate) struct Eyes {
    gpu: &'static Gpu,
    /// Both, until the last is there.
    both: std::mem::ManuallyDrop<GpuImage>,
    pool: vk::CommandPool,
    /// To run after the frame's commands, for each eye.
    pub(crate) put: [vk::CommandBuffer; 2],
}

// SAFETY: the handles are the device's, and used by whoever has the frame.
unsafe impl Send for Eyes {}

/// If two are to be drawn: for a frame in `image`, of this format and size.
pub(crate) fn eyes(
    gpu: &'static Gpu,
    image: vk::Image,
    format: vk::Format,
    size: (u32, u32),
) -> Option<Eyes> {
    (*APART)?;
    Eyes::new(gpu, image, format, size)
        .inspect_err(|reason| crate::gpu::report_once(format!("Stereo off: {reason}")))
        .ok()
}

impl Eyes {
    fn new(
        gpu: &'static Gpu,
        image: vk::Image,
        format: vk::Format,
        (width, height): (u32, u32),
    ) -> Result<Self, String> {
        let device = &gpu.device;
        let both = crate::gpu::Guard::new(texture(gpu, format, width, height)?, |image| {
            gpu.destroy_image(image)
        });
        let fail = |error: vk::Result| format!("{error:?}");
        let pool = vk::CommandPoolCreateInfo::default().queue_family_index(gpu.queue_family);
        // SAFETY: well-formed infos on this live device, and images of this size that stay
        // in the general layout.
        unsafe {
            let pool = crate::gpu::Guard::new(
                device.create_command_pool(&pool, None).map_err(fail)?,
                |pool| device.destroy_command_pool(pool, None),
            );
            let allocate = vk::CommandBufferAllocateInfo::default()
                .command_pool(*pool)
                .command_buffer_count(2);
            let put = device.allocate_command_buffers(&allocate).map_err(fail)?;
            let made = Self {
                gpu,
                both: std::mem::ManuallyDrop::new(both.take()),
                pool: pool.take(),
                put: [put[0], put[1]],
            };
            let layers = vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(1);
            let box_of = |left: u32, right: u32| {
                [(left, 0, 0), (right, height, 1)].map(|(x, y, z)| vk::Offset3D {
                    x: x as i32,
                    y: y as i32,
                    z,
                })
            };
            let general = vk::ImageLayout::GENERAL;
            for (which, &cb) in made.put.iter().enumerate() {
                // Each runs many times, one after the other.
                let begin = vk::CommandBufferBeginInfo::default();
                device.begin_command_buffer(cb, &begin).map_err(fail)?;
                if which == 0 {
                    initialize(device, cb, &[&made.both]);
                }
                barrier(device, cb);
                // The first showing, or a redraw cut short, may have only the left eye.
                let halves = [box_of(0, width / 2), box_of(width / 2, width)];
                let squeezed = halves.map(|half| {
                    vk::ImageBlit::default()
                        .src_subresource(layers)
                        .src_offsets(box_of(0, width))
                        .dst_subresource(layers)
                        .dst_offsets(half)
                });
                let (to, linear) = (made.both.image, vk::Filter::LINEAR);
                device.cmd_blit_image(cb, image, general, to, general, &squeezed[which..], linear);
                barrier(device, cb);
                let whole = [vk::ImageCopy::default()
                    .src_subresource(layers)
                    .dst_subresource(layers)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })];
                device.cmd_copy_image(cb, to, general, image, general, &whole);
                barrier(device, cb);
                device.end_command_buffer(cb).map_err(fail)?;
            }
            Ok(made)
        }
    }
}

impl Drop for Eyes {
    fn drop(&mut self) {
        // SAFETY: whoever has the frame waited for all that ran, and this is the last use.
        unsafe {
            self.gpu.device.destroy_command_pool(self.pool, None);
            self.gpu
                .destroy_image(std::mem::ManuallyDrop::take(&mut self.both));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute_pass::testing::{TestScene, gpu};

    #[test]
    fn both_eyes_see_the_same_where_they_meet() {
        assert_eq!(apart("0.2"), Some(0.2));
        for not in ["0", "-1", "9", "wide", "nan", ""] {
            assert_eq!(apart(not), None, "{not}");
        }
        let (sin, cos) = 0.7f32.sin_cos();
        let camera = Camera {
            right: [cos, 0.0, -sin],
            up: [0.0, 1.0, 0.0],
            back: [sin, 0.0, cos],
            position: [3.0, 5.0, -2.0],
            fx: 1.0,
            fy: 1.6,
            near: 0.1,
        };
        let across = |eye: &Camera, off: f32| {
            let at: [f32; 3] = std::array::from_fn(|i| {
                camera.position[i] - camera.back[i] * off - eye.position[i]
            });
            let along = |axis: [f32; 3]| (0..3).map(|i| at[i] * axis[i]).sum::<f32>();
            along(eye.right) / -along(eye.back)
        };
        let [left, right] = [-0.1, 0.1].map(|by| beside(&camera, by, 13.0));
        let apart = |off: f32| across(&left, off) - across(&right, off);
        assert!(apart(13.0).abs() < 1e-5, "{}", apart(13.0));
        // What is nearer is further right for the left eye, and what is behind further left.
        assert!(apart(5.0) > 0.01 && apart(200.0) < -0.01);
    }

    #[test]
    fn each_eye_has_its_half_however_often_it_is_drawn() {
        if !sdl3::isolated::run_here() {
            return;
        }
        let Some(gpu) = gpu() else {
            return;
        };
        const SIZE: (u32, u32) = (64, 32);
        let scene = TestScene::new(gpu, SIZE.0, SIZE.1);
        let flat = |color: [f32; 4]| vec![color; (SIZE.0 * SIZE.1) as usize];
        let depths = vec![0.0; (SIZE.0 * SIZE.1) as usize];
        let (red, blue) = ([1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]);
        let mut eyes = None;
        let mut whole = None;
        let mut split = flat(red);
        for line in split.chunks_mut(SIZE.0 as usize) {
            line[SIZE.0 as usize / 2..].fill(blue);
        }
        scene.run(&split, &depths, |_, scene| {
            let size = (scene.width, scene.height);
            eyes = Some(Eyes::new(gpu, scene.color, scene.color_format, size).unwrap());
            whole = Some(scene);
        });
        let (eyes, whole) = (eyes.unwrap(), whole.unwrap());
        // SAFETY: a fence of this device's, never given back.
        let fence = unsafe {
            gpu.device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        };
        let fence = fence.unwrap();
        assert!(gpu.submit_again_in_two(&[eyes.put[0]], &[], fence, || true, || None));
        gpu.wait(fence).unwrap();
        for (i, pixel) in scene.read_for_test().iter().enumerate() {
            let x = i as u32 % (SIZE.0 / 2);
            assert_eq!(*pixel, if x < SIZE.0 / 4 { red } else { blue });
        }
        for _ in 0..2 {
            for (color, put) in [red, blue].into_iter().zip(eyes.put) {
                gpu.one_shot(|device, cb| {
                    let clear = vk::ClearColorValue { float32: color };
                    let (general, all) =
                        (vk::ImageLayout::GENERAL, [crate::compute_pass::WHOLE_COLOR]);
                    barrier(device, cb);
                    // SAFETY: a live image in that layout.
                    unsafe { device.cmd_clear_color_image(cb, whole.color, general, &clear, &all) };
                    barrier(device, cb);
                })
                .unwrap();
                assert!(gpu.submit_again_in_two(&[put], &[], fence, || true, || None));
                gpu.wait(fence).unwrap();
            }
        }
        let picture = scene.read_for_test();
        for (i, pixel) in picture.iter().enumerate() {
            let x = i as u32 % SIZE.0;
            let expected = if x < SIZE.0 / 2 { red } else { blue };
            assert_eq!(*pixel, expected, "at {x}");
        }
    }
}
