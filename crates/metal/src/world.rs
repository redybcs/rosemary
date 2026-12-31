//! `ROSEMARY_WORLD_SCALE`: draw a 3D scene smaller than the picture and enlarge it, before
//! what goes over it, as see-through things and the HUD, is drawn at the size it is.
//!
//! Only the pass that begins a frame is, and all it leaves is enlarged as it ends, its depth
//! too, so that nothing after it is any the wiser. The enlarging is FidelityFX Super
//! Resolution 1's, or DLSS with `ROSEMARY_DLSS`.
//!
//! FIXME (ACCURACY): this is a deliberate change to what the program drew, for the one shape
//! of renderer [`crate::latewarp`] knows. Stencil stays as small as it was drawn.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use ash::vk;
use static_init::dynamic;

use crate::compute_pass::{self, Binding, ComputePass, barrier};
use crate::gpu::{self, Gpu, GpuImage};
use crate::latewarp::{Camera, Scene};
use crate::shade::{Onto, draw_over, over_all};

mod data {
    include!(concat!(env!("OUT_DIR"), "/enlarge_frag.rs"));
}

#[dynamic]
static SCALE: Option<f32> = match std::env::var("ROSEMARY_WORLD_SCALE") {
    Ok(value) => scale(&value),
    Err(_) => crate::potato::on().then_some(LEAST),
};

/// How much of the picture's width and height, if less than all.
fn scale(value: &str) -> Option<f32> {
    let scale = value.trim().parse::<f32>().ok()?;
    (scale.is_finite() && scale < 1.0).then(|| scale.max(LEAST))
}

const LEAST: f32 = 0.5;

/// Set once a scene looks things up by where in the window they are.
static REFUSED: AtomicBool = AtomicBool::new(false);

pub(crate) fn on() -> bool {
    by() < 1.0
}

/// How much of its width and height a scene is drawn at now.
pub(crate) fn by() -> f32 {
    match REFUSED.load(Ordering::Relaxed) {
        true => 1.0,
        false => SCALE.unwrap_or(1.0).min(crate::quality::size()),
    }
}

/// Roblox lays the shade its own finest quality levels work out over a scene by window
/// position, which is another place in a smaller one.
pub(crate) fn refuse() {
    if !REFUSED.swap(true, Ordering::Relaxed) {
        gpu::report(
            "World scale off: this graphics quality has the program's own ambient occlusion",
        );
    }
}

/// How large to draw a scene that is to be `size`.
pub(crate) fn drawn((width, height): (u32, u32)) -> (u32, u32) {
    let by = by();
    let of = |size: u32| ((size as f32 * by).round() as u32).max(1);
    (of(width), of(height))
}

/// By how much finer a texture is to be read, for as much to be seen of it: in levels.
pub(crate) fn finer() -> f32 {
    SCALE.map_or(0.0, f32::log2)
}

/// The shader's: see `enlarge.frag`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    from: [u32; 2],
    to: [u32; 2],
}

struct Enlarge {
    gpu: &'static Gpu,
    small: (u32, u32),
    /// Of the scenes this is for.
    size: (u32, u32),
    formats: (vk::Format, vk::Format),
    /// The scene's, kept for its view to be of what it was.
    depth_texture: usize,
    depth_view: vk::ImageView,
    /// What was drawn, for the shader to read while it draws over that.
    color: GpuImage,
    depth: GpuImage,
    depth_read: vk::ImageView,
    bound: ComputePass<Params>,
    both: vk::Pipeline,
    only_depth: vk::Pipeline,
    fresh: bool,
}

// SAFETY: the handles are the device's, and only used under `ENLARGE`'s lock.
unsafe impl Send for Enlarge {}

impl Enlarge {
    fn new(gpu: &'static Gpu, scene: Scene, small: (u32, u32)) -> Result<Self, String> {
        if !gpu.dynamic_rendering {
            return Err("the device has no dynamic rendering".into());
        }
        let color = compute_pass::texture(gpu, scene.color_format, small.0, small.1)?;
        let depth = compute_pass::texture(gpu, scene.depth_format, small.0, small.1)?;
        let depth_read = compute_pass::depth_view(gpu, depth.image, depth.format)?;
        let depth_view = compute_pass::depth_view(gpu, scene.depth, scene.depth_format)?;
        let bindings = [Binding::Texture(color.view), Binding::Texture(depth_read)];
        let bound = ComputePass::new(gpu, &[], &bindings)?;
        let made = |onto: Onto| {
            let shader = (data::ENLARGE_FRAG, "enlarge.frag");
            over_all(gpu, bound.shared().0, scene.color_format, shader, onto)
        };
        let both = made(Onto::WithDepth(scene.depth_format))?;
        let only_depth = made(Onto::OnlyDepth(scene.depth_format))?;
        if scene.depth_texture != 0 {
            objc::arc::retain(scene.depth_texture as objc::object::Id);
        }
        Ok(Self {
            gpu,
            small,
            size: (scene.width, scene.height),
            formats: (scene.color_format, scene.depth_format),
            depth_texture: scene.depth_texture,
            depth_view,
            color,
            depth,
            depth_read,
            bound,
            both,
            only_depth,
            fresh: true,
        })
    }

    fn fits(&self, scene: &Scene, small: (u32, u32)) -> bool {
        self.small == small
            && self.size == (scene.width, scene.height)
            && self.formats == (scene.color_format, scene.depth_format)
            && self.depth_texture == scene.depth_texture
    }

    fn destroy(self) {
        // A resize, never a frame.
        self.gpu.wait_queue_idle();
        // SAFETY: nothing uses them any more.
        unsafe {
            for pipeline in [self.both, self.only_depth] {
                self.gpu.device.destroy_pipeline(pipeline, None);
            }
            for view in [self.depth_view, self.depth_read] {
                self.gpu.device.destroy_image_view(view, None);
            }
        }
        self.gpu.destroy_image(self.color);
        self.gpu.destroy_image(self.depth);
        if self.depth_texture != 0 {
            objc::arc::release(self.depth_texture as objc::object::Id);
        }
    }

    /// Enlarge what was drawn of `scene`, outside any render pass: only its depth if its
    /// picture `is_done`, which reads that before this is recorded.
    fn record(&mut self, cb: vk::CommandBuffer, scene: Scene, is_done: impl FnOnce() -> bool) {
        let device = &self.gpu.device;
        if std::mem::take(&mut self.fresh) {
            compute_pass::initialize(device, cb, &[&self.color, &self.depth]);
        }
        barrier(device, cb);
        let copy = |from: vk::Image, to: &GpuImage, aspect: vk::ImageAspectFlags| {
            let layers = vk::ImageSubresourceLayers::default()
                .aspect_mask(aspect)
                .layer_count(1);
            let region = [vk::ImageCopy::default()
                .src_subresource(layers)
                .dst_subresource(layers)
                .extent(vk::Extent3D {
                    width: self.small.0,
                    height: self.small.1,
                    depth: 1,
                })];
            let general = vk::ImageLayout::GENERAL;
            // SAFETY: live images of one format, at least this large, outside a pass.
            unsafe { device.cmd_copy_image(cb, from, general, to.image, general, &region) };
        };
        copy(scene.color, &self.color, vk::ImageAspectFlags::COLOR);
        copy(scene.depth, &self.depth, vk::ImageAspectFlags::DEPTH);
        barrier(device, cb);
        let pipeline = match is_done() {
            true => self.only_depth,
            false => self.both,
        };
        let params = Params {
            from: self.small.into(),
            to: self.size.into(),
        };
        self.bound.push(cb, params);
        let bound = self.bound.shared();
        draw_over(device, cb, scene, pipeline, bound, Some(self.depth_view));
    }
}

/// `None` once it failed.
static ENLARGE: Mutex<Option<Option<Enlarge>>> = Mutex::new(None);

/// Enlarge `scene`, whose pass has just ended on `cb`, from the `small` part of it that was
/// drawn as `camera` saw it, with the `movers` in it for DLSS.
pub(crate) fn enlarge(
    gpu: &'static Gpu,
    cb: vk::CommandBuffer,
    scene: Scene,
    small: (u32, u32),
    camera: Camera,
    movers: &[crate::redraw::Mover],
) {
    let mut enlarge = ENLARGE.lock().unwrap_or_else(|e| e.into_inner());
    let other = |made: &mut Option<Enlarge>| made.as_ref().is_some_and(|m| !m.fits(&scene, small));
    if let Some(Some(old)) = enlarge.take_if(other) {
        old.destroy();
    }
    let made = enlarge.get_or_insert_with(|| {
        Enlarge::new(gpu, scene, small)
            .inspect_err(|reason| {
                REFUSED.store(true, Ordering::Relaxed);
                gpu::report(format!("World scale off: {reason}"));
            })
            .ok()
    });
    if let Some(enlarge) = made {
        enlarge.record(cb, scene, || {
            crate::dlss::requested() && crate::dlss::record(gpu, cb, &scene, small, camera, movers)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute_pass::testing::{TestScene, gpu};

    #[test]
    fn only_a_smaller_world_counts() {
        assert_eq!(scale("0.67"), Some(0.67));
        assert_eq!(scale("0.1"), Some(LEAST));
        for not in ["1", "1.5", "nan", "", "0,7"] {
            assert_eq!(scale(not), None, "{not}");
        }
    }

    /// A slanted edge between a near surface and one far off, drawn at two thirds.
    #[test]
    fn a_small_scene_fills_the_picture_with_its_depth() {
        if !sdl3::isolated::run_here() {
            return;
        }
        let Some(gpu) = gpu() else {
            return;
        };
        let (width, height) = (300u32, 180u32);
        let small = (200u32, 120u32);
        let near = |x: f32, y: f32| x * 0.2 + 40.0 < y;
        let texels = || (0..height).flat_map(|y| (0..width).map(move |x| (x, y)));
        // What lies outside the small part is what no one must see.
        let of = |x: u32, y: u32| {
            let at = [x, y].map(|at| (at as f32 + 0.5) * 1.5);
            (x < small.0 && y < small.1).then(|| near(at[0], at[1]))
        };
        let colors: Vec<_> = texels()
            .map(|(x, y)| match of(x, y) {
                Some(true) => [0.8, 0.2, 0.2, 1.0],
                Some(false) => [0.2, 0.2, 0.8, 1.0],
                None => [0.0, 1.0, 0.0, 1.0],
            })
            .collect();
        let depths: Vec<_> = texels()
            .map(|(x, y)| of(x, y).map_or(1.0, |near| if near { 0.02 } else { 0.001 }))
            .collect();
        let scene = TestScene::new(gpu, width, height);
        // Kept until the work is done.
        let mut enlarge = None;
        let (picture, depth) = scene.run_with_depth(&colors, &depths, |cb, scene| {
            let enlarge = enlarge.insert(Enlarge::new(gpu, scene, small).unwrap());
            enlarge.record(cb, scene, || false);
        });
        let mut blurred = 0;
        for (at, (x, y)) in texels().enumerate() {
            let [red, green, blue, _] = picture[at];
            assert!((green - 0.2).abs() < 0.01, "green {green} at {x} {y}");
            let edge = (y as f32 + 0.5) - ((x as f32 + 0.5) * 0.2 + 40.0);
            if edge.abs() < 2.5 {
                blurred += usize::from((0.25..0.75).contains(&red));
                continue;
            }
            let (is_red, is_near) = (red > blue, depth[at] > 0.01);
            assert_eq!((is_red, is_near), (edge > 0.0, edge > 0.0), "at {x} {y}");
            assert!((red - if edge > 0.0 { 0.8 } else { 0.2 }).abs() < 0.02);
        }
        // An edge is as sharp as one drawn at this size: not two pixels wide.
        assert!(blurred < 2 * width as usize, "{blurred}");
    }
}
