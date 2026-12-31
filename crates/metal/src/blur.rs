//! `ROSEMARY_MOTION_BLUR`: what moves fast by itself is drawn out along its way, and nothing
//! else is: not what the camera turns past, what it follows, or what is held before it.
//!
//! How far each pixel moved is told as for [`crate::dlss`], from the camera and from the
//! bodies [`crate::redraw`] finds.
//!
//! FIXME (ACCURACY): this is a deliberate change to what the program drew.

use std::sync::Mutex;
use std::time::Instant;

use ash::vk;
use static_init::dynamic;

use crate::compute_pass::{Binding, ComputePass, initialize};
use crate::dlss::{Moving, Recorded, Told, note_recorded, told_later};
use crate::encoder::CommandBuffer;
use crate::gpu::{self, Gpu};
use crate::latewarp::{Camera, Scene};
use crate::redraw::Mover;
use crate::shade::{Onto, draw_over, over_all};

mod data {
    include!(concat!(env!("OUT_DIR"), "/blur_frag.rs"));
}

/// How long it is seen for, up to one for a 48th of a second.
#[dynamic]
static STRENGTH: f32 = crate::shade::strength("ROSEMARY_MOTION_BLUR");

pub(crate) fn on() -> bool {
    *STRENGTH > 0.0
}

/// The shader's: see `blur.frag`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    size: [u32; 2],
    strength: f32,
}

struct Blur {
    gpu: &'static Gpu,
    format: vk::Format,
    moving: Moving,
    /// For each of its pictures as the newest.
    bound: [ComputePass<Params>; 2],
    draw: [vk::Pipeline; 2],
    /// The camera of the frame before, and when that was.
    before: Option<(Camera, Instant)>,
    fresh: bool,
}

// SAFETY: the handles are the device's, and only used under `BLUR`'s lock.
unsafe impl Send for Blur {}

impl Blur {
    fn new(gpu: &'static Gpu, scene: &Scene) -> Result<Self, String> {
        if !gpu.dynamic_rendering {
            return Err("the device has no dynamic rendering".into());
        }
        let moving = Moving::new(gpu, (scene.width, scene.height))?;
        let bound = |newest: usize| {
            let since = &moving.since[0];
            let bindings = [
                Binding::Texture(moving.pictures[newest].view),
                Binding::Texture(since.motion.view),
                Binding::Texture(moving.depth_image.view),
                Binding::Buffer(&since.moved),
            ];
            ComputePass::new(gpu, &[], &bindings)
        };
        let bound = [bound(0)?, bound(1)?];
        let draw = |bound: &ComputePass<Params>| {
            let shader = (data::BLUR_FRAG, "blur.frag");
            let layout = bound.shared().0;
            over_all(gpu, layout, scene.color_format, shader, Onto::Replace)
        };
        let draw = [draw(&bound[0])?, draw(&bound[1])?];
        Ok(Self {
            gpu,
            format: scene.color_format,
            moving,
            bound,
            draw,
            before: None,
            fresh: true,
        })
    }

    fn destroy(self) {
        // A resize, never a frame.
        self.gpu.wait_queue_idle();
        self.moving.destroy(self.gpu);
        for pipeline in self.draw {
            // SAFETY: nothing uses it any more.
            unsafe { self.gpu.device.destroy_pipeline(pipeline, None) };
        }
    }

    /// Record it for `scene`, seen by `camera` at `now`, outside any render pass.
    fn record(
        &mut self,
        cb: vk::CommandBuffer,
        scene: Scene,
        (camera, now): (Camera, Instant),
        movers: &[Mover],
        strength: f32,
    ) -> Result<Recorded, String> {
        let once = std::mem::take(&mut self.fresh);
        if once {
            initialize(&self.gpu.device, cb, &self.moving.images());
        }
        let before = self.before.replace((camera, now));
        let before = before.filter(|(before, _)| !camera.cut_from(before));
        let (was, seconds) = before.map_or((camera, 0.0), |(was, then)| {
            (was, now.saturating_duration_since(then).as_secs_f32())
        });
        let movers = if before.is_some() { movers } else { &[] };
        let later = told_later(self.gpu, once)?;
        let cameras = (&camera, &was, seconds);
        self.moving
            .record(self.gpu, cb, &scene, cameras, movers, later.as_ref());
        let params = Params {
            size: [scene.width, scene.height],
            strength,
        };
        let newest = self.moving.newest;
        self.bound[newest].push(cb, params);
        let bound = self.bound[newest].shared();
        draw_over(&self.gpu.device, cb, scene, self.draw[newest], bound, None);
        Ok(Recorded {
            told: later.map(|buffer| Told {
                buffer,
                was: before.map(|(was, _)| was),
                movers: movers.to_vec(),
            }),
            once,
        })
    }
}

/// `None` once it failed.
static BLUR: Mutex<Option<Option<Blur>>> = Mutex::new(None);

/// Blur what moved in `scene`, all of whose 3D is drawn.
pub(crate) fn record(command: &mut CommandBuffer, scene: Scene, camera: Camera) {
    let movers = command.movers(&camera);
    let mut blur = BLUR.lock().unwrap_or_else(|e| e.into_inner());
    let (gpu, size) = (command.gpu, (scene.width, scene.height));
    let other = |made: &Blur| (made.moving.size, made.format) != (size, scene.color_format);
    if let Some(Some(old)) = blur.take_if(|made| made.as_ref().is_some_and(other)) {
        old.destroy();
    }
    let made = blur.get_or_insert_with(|| {
        Blur::new(gpu, &scene)
            .inspect_err(|reason| gpu::report(format!("Motion blur off: {reason}")))
            .ok()
    });
    let Some(running) = made else {
        return;
    };
    let now = (camera, Instant::now());
    match running.record(command.command_buffer, scene, now, &movers, *STRENGTH) {
        Ok(recorded) => {
            note_recorded(recorded);
            command.note_dlss();
        }
        Err(reason) => {
            gpu::report(format!("Motion blur off: {reason}"));
            // Work already submitted may still use what it holds.
            std::mem::forget(made.take());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute_pass::testing::{TestScene, gpu};
    use std::time::Duration;

    /// A white square goes right before a grey wall, by itself, with the camera, or not.
    #[test]
    fn only_what_moves_by_itself_is_drawn_out() {
        if !sdl3::isolated::run_here() {
            return;
        }
        let Some(gpu) = gpu() else {
            return;
        };
        const SIZE: u32 = 256;
        const AWAY: f32 = 10.0;
        const STEP: u32 = 16;
        // The picture is twenty studs across there.
        let studs = |pixels: u32| pixels as f32 * 20.0 / SIZE as f32;
        let camera = |x: f32| Camera {
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            back: [0.0, 0.0, 1.0],
            position: [x, 0.0, 0.0],
            fx: 1.0,
            fy: 1.0,
            near: 0.1,
        };
        let place = |x: f32| [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -AWAY];
        let square =
            |x: u32, y: u32, at: u32| (at..at + 24).contains(&x) && (116..140).contains(&y);
        let all = |at: u32| (0..SIZE * SIZE).map(move |i| square(i % SIZE, i / SIZE, at));
        let middle = |at: u32| studs(at + 12) - 10.0;
        // How far it went in the picture, and the camera in the world.
        let run = |step: u32, along: f32, seconds: f32| {
            let scene = TestScene::new(gpu, SIZE, SIZE);
            // Kept until the work is done.
            let mut blur = None;
            let began = Instant::now();
            let mut picture = Vec::new();
            for time in 0..2u32 {
                let at = 100 + step * time;
                let moved = along * time as f32;
                let mover = Mover {
                    now: place(middle(at) + moved),
                    was: place(middle(100)),
                };
                let when = began + Duration::from_secs_f32(seconds) * time;
                let colors = all(at).map(|is| if is { 0.9 } else { 0.3 });
                let colors: Vec<_> = colors.map(|v| [v, v, v, 1.0]).collect();
                let depths = all(at).map(|is| 0.1 / if is { AWAY } else { 200.0 });
                let depths: Vec<_> = depths.collect();
                picture = scene.run(&colors, &depths, |cb, scene| {
                    let blur = blur.get_or_insert_with(|| Blur::new(gpu, &scene).unwrap());
                    let movers = &[mover][..time as usize];
                    let seen = (camera(moved), when);
                    blur.record(cb, scene, seen, movers, 1.0).unwrap();
                });
            }
            let row = (0..SIZE).map(|x| picture[(128 * SIZE + x) as usize][0]);
            row.collect::<Vec<_>>()
        };
        let between = |row: &[f32]| row.iter().filter(|v| (0.35..0.85).contains(*v)).count();
        // Open for a 48th of a second, of which that step takes as long.
        let row = run(STEP, 0.0, 1.0 / 48.0);
        let slower = between(&run(STEP, 0.0, 1.0 / 24.0));
        eprintln!(
            "drawn out by {}, at half the speed by {slower}",
            between(&row)
        );
        assert!((10..=22).contains(&between(&row)), "{row:?}");
        assert!((row[128] - 0.9).abs() < 0.02, "its middle: {}", row[128]);
        let away = row[..90].iter().chain(&row[160..]);
        assert!(away.into_iter().all(|v| (v - 0.3).abs() < 0.01));
        assert!((4..=12).contains(&slower), "{slower}");
        // One the camera follows is as it was.
        assert_eq!(between(&run(0, studs(STEP), 1.0 / 48.0)), 0);
    }
}
