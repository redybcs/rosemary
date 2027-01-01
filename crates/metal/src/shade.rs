//! `ROSEMARY_CORNER_SHADOWS`, `ROSEMARY_LAMP_SHADOWS`, `ROSEMARY_SUN_SHADOWS`,
//! `ROSEMARY_SHINE`, `ROSEMARY_LAMP_GLOW` and `ROSEMARY_SMOOTH_EDGES`: what a program left
//! out of its scene.
//!
//! A game turned down to spare the processor leaves the device idle. How the
//! surfaces of a scene close in on one another can be told from its depth alone,
//! once the pass that begins it is done; what is drawn over it later stays as it is.
//! Roblox leaves the lamps of a scene without shadows then, but tells its shaders where
//! each is all the same, so what stands before one can be looked for as well, how they
//! would gleam on what is uneven, and how the air about them would glow. Its depth also
//! tells the edges of things from what is drawn on them, and so which to smooth.
//!
//! `ROSEMARY_OVERDRIVE`: where rays can be cast, by how much light surfaces give one
//! another, instead of darkening corners; with all lamps' and the sun's shadows by rays.

use std::sync::Mutex;

use ash::vk;
use static_init::dynamic;

use crate::compute_pass::{self, Binding, ComputePass, WHOLE_COLOR, barrier, image};
use crate::gpu::{self, Gpu, GpuBuffer, GpuImage};
use crate::latewarp::{Camera, Scene};
use crate::quality::Cut;

mod data {
    include!(concat!(env!("OUT_DIR"), "/shade.rs"));
}
mod lamps {
    include!(concat!(env!("OUT_DIR"), "/lamps.rs"));
}
mod lamps_rays {
    include!(concat!(env!("OUT_DIR"), "/lamps_rays.rs"));
}
mod paths {
    include!(concat!(env!("OUT_DIR"), "/paths.rs"));
}
mod bounce {
    include!(concat!(env!("OUT_DIR"), "/bounce.rs"));
}
mod bounce_frag {
    include!(concat!(env!("OUT_DIR"), "/bounce_frag.rs"));
}
mod mirror {
    include!(concat!(env!("OUT_DIR"), "/mirror.rs"));
}
mod mirror_frag {
    include!(concat!(env!("OUT_DIR"), "/mirror_frag.rs"));
}
mod vertex {
    include!(concat!(env!("OUT_DIR"), "/shade_vert.rs"));
}
mod shine {
    include!(concat!(env!("OUT_DIR"), "/shine_frag.rs"));
}
mod water {
    include!(concat!(env!("OUT_DIR"), "/water_frag.rs"));
}
mod smooth {
    include!(concat!(env!("OUT_DIR"), "/smooth_frag.rs"));
}
mod fragment {
    include!(concat!(env!("OUT_DIR"), "/shade_frag.rs"));
}

/// How strong, up to one; nothing by default.
pub(crate) fn strength(name: &str) -> f32 {
    std::env::var(name)
        .ok()
        .filter(|_| !crate::potato::on())
        .and_then(|value| value.trim().parse::<f32>().ok())
        .filter(|strength| strength.is_finite())
        .map_or(0.0, |strength| strength.clamp(0.0, 1.0))
}

#[dynamic]
static CORNERS: f32 = strength("ROSEMARY_CORNER_SHADOWS");
#[dynamic]
static LAMPS: f32 = strength("ROSEMARY_LAMP_SHADOWS").max(*OVERDRIVE);
#[dynamic]
static SUN: f32 = strength("ROSEMARY_SUN_SHADOWS").max(*OVERDRIVE);
#[dynamic]
static OVERDRIVE: f32 = match *PATHS {
    0 => strength("ROSEMARY_OVERDRIVE"),
    _ => 1.0,
};
/// From how many surfaces a path of light goes on to the next, `ROSEMARY_PATH_TRACING`.
#[dynamic]
static PATHS: u32 = std::env::var("ROSEMARY_PATH_TRACING")
    .ok()
    .filter(|_| !crate::potato::on())
    .and_then(|value| value.trim().parse().ok())
    .map_or(0, |paths: u32| paths.min(8));
#[dynamic]
static SHINE: f32 = strength("ROSEMARY_SHINE");
#[dynamic]
static GLOW: f32 = strength("ROSEMARY_LAMP_GLOW");
#[dynamic]
static SMOOTH: f32 = strength("ROSEMARY_SMOOTH_EDGES");

pub(crate) fn on() -> bool {
    *CORNERS > 0.0 || *SMOOTH > 0.0 || wants_lamps()
}

pub(crate) fn wants_lamps() -> bool {
    *LAMPS > 0.0 || *SUN > 0.0 || *SHINE > 0.0 || *GLOW > 0.0
}

pub(crate) fn wants_corners() -> bool {
    *CORNERS > 0.0
}

/// Whether surfaces are to light one another, which only rays can tell.
pub(crate) fn wants_bounce() -> bool {
    *OVERDRIVE > 0.0
}

/// Whether anything stands between a lamp or the sun and what they light.
pub(crate) fn wants_shadows() -> bool {
    *LAMPS > 0.0 || *SUN > 0.0
}

/// How much of a frame's constants `lamps.comp` reads, and how much of its lamps: 819 of
/// eighty bytes.
pub(crate) const GLOBALS_BYTES: u64 = 992;
pub(crate) const LAMPS_BYTES: u64 = 819 * 80;

/// Where a draw found what lights it.
#[derive(Clone, Copy)]
pub(crate) struct Lit {
    /// A buffer and an offset into it.
    pub(crate) globals: (vk::Buffer, u64),
    /// The light of each four studs.
    pub(crate) light: objc::object::Id,
    pub(crate) lamps: Option<Lamps>,
}

#[derive(Clone, Copy)]
pub(crate) struct Lamps {
    pub(crate) list: (vk::Buffer, u64),
    /// Which reach where, and those in order.
    pub(crate) textures: [objc::object::Id; 2],
}

impl Lit {
    fn textures(&self) -> [objc::object::Id; 3] {
        let [parts, list] = self
            .lamps
            .map_or([std::ptr::null_mut(); 2], |lamps| lamps.textures);
        [parts, list, self.light]
    }
}

/// The shaders': see `lamp.glsl`.
#[repr(C)]
#[derive(Clone, Copy)]
struct LampParams {
    /// Of lamps' shadows, the sun's, shine and glow.
    strength: [f32; 4],
    size: [u32; 2],
    bounce: f32,
    stage: u32,
}

/// What evens out the light surfaces give one another, found by [`Lighting`].
struct Bounce {
    pass: ComputePass<LampParams>,
    draw: vk::Pipeline,
    bounced: GpuImage,
    even: [GpuImage; 2],
    /// A frame ago: that light, how far away it was, and the constants.
    before: GpuImage,
    before_away: GpuImage,
    past: GpuBuffer,
}

/// The constants, and how many frames there were.
const PAST_BYTES: u64 = GLOBALS_BYTES + 16;
/// The parts of `bounce.comp`.
const BOUNCE_STAGES: u32 = 4;

impl Bounce {
    /// Of what surfaces give one another, or with a `gloss` of what is seen in them.
    fn new(
        gpu: &Gpu,
        shade: &Shade,
        frame: &GpuBuffer,
        went: &GpuImage,
        gloss: Option<&GpuBuffer>,
    ) -> Result<Self, String> {
        let (width, height) = shade.size;
        let half = (width.div_ceil(2), height.div_ceil(2));
        let light = || image(gpu, vk::Format::R16G16B16A16_SFLOAT, half.0, half.1);
        let (bounced, even, before) = (light()?, [light()?, light()?], light()?);
        let before_away = image(gpu, vk::Format::R32_SFLOAT, half.0, half.1)?;
        let past = gpu.create_private_buffer(PAST_BYTES, gpu::Fill::Zero)?;
        let bindings = [
            Binding::Texture(bounced.view),
            Binding::Image(&even[0]),
            Binding::Image(&even[1]),
            Binding::Image(&before),
            Binding::Image(&before_away),
            Binding::Buffer(frame),
            Binding::Buffer(&past),
            Binding::Texture(shade.before.view),
            Binding::Texture(shade.depth),
            Binding::Texture(even[0].view),
            Binding::Texture(even[1].view),
            // The same for both, though only one of them reads it.
            Binding::Buffer(gloss.unwrap_or(frame)),
            Binding::Texture(went.view),
        ];
        let (even_out, shader) = match gloss {
            Some(_) => (mirror::MIRROR, (mirror_frag::MIRROR_FRAG, "mirror.frag")),
            None => (bounce::BOUNCE, (bounce_frag::BOUNCE_FRAG, "bounce.frag")),
        };
        let pass = ComputePass::new(gpu, even_out, &bindings)?;
        let draw = over_all(gpu, pass.shared().0, shade.format, shader, Onto::Replace)?;
        Ok(Self {
            pass,
            draw,
            bounced,
            even,
            before,
            before_away,
            past,
        })
    }

    /// Once nothing uses it any more.
    fn destroy(self, gpu: &Gpu) {
        let [a, b] = self.even;
        for image in [self.bounced, a, b, self.before, self.before_away] {
            gpu.destroy_image(image);
        }
        gpu.destroy_buffer(self.past);
        // SAFETY: nothing uses it any more.
        unsafe { gpu.device.destroy_pipeline(self.draw, None) };
    }
}

/// One path per pixel. NGX reads these when the last scene pass has ended.
pub(crate) struct Guides {
    pub(crate) noisy: GpuImage,
    pub(crate) normals: GpuImage,
    pub(crate) diffuse: GpuImage,
    pub(crate) specular: GpuImage,
    pub(crate) responsive: GpuImage,
    pub(crate) went: vk::ImageView,
    /// A new set of views needs new motion descriptors, even at the same size.
    pub(crate) id: u32,
    frame: u32,
    scene: vk::Image,
}

impl Guides {
    fn new(gpu: &Gpu, (w, h): (u32, u32), went: vk::ImageView) -> Result<Self, String> {
        use std::sync::atomic::{AtomicU32, Ordering};
        static NEXT: AtomicU32 = AtomicU32::new(1);
        Ok(Self {
            noisy: image(gpu, vk::Format::R16G16B16A16_SFLOAT, w, h)?,
            normals: image(gpu, vk::Format::R16G16B16A16_SFLOAT, w, h)?,
            diffuse: image(gpu, vk::Format::R8G8B8A8_UNORM, w, h)?,
            specular: image(gpu, vk::Format::R8G8B8A8_UNORM, w, h)?,
            responsive: image(gpu, vk::Format::R16_SFLOAT, w, h)?,
            went,
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            frame: 0,
            scene: vk::Image::null(),
        })
    }
}

struct Lighting {
    gpu: &'static Gpu,
    pass: ComputePass<LampParams>,
    /// Kept while the pass reads them.
    textures: [usize; 3],
    /// The constants, and the lamps after them.
    frame: GpuBuffer,
    brightest: GpuImage,
    glow: GpuImage,
    facing: GpuImage,
    /// Where each part was a frame ago.
    went: GpuImage,
    none: [GpuImage; 2],
    shine: vk::Pipeline,
    /// Where rays are cast: the light surfaces give one another, and what is seen in them.
    bounce: Option<[Bounce; 2]>,
    guides: Option<Guides>,
    /// And there too, what is seen in water.
    water: Option<vk::Pipeline>,
    paths: u32,
}

impl Lighting {
    fn new(
        gpu: &'static Gpu,
        shade: &Shade,
        textures: [objc::object::Id; 3],
        [parts, list, light]: [Option<vk::ImageView>; 3],
        reconstruct: bool,
    ) -> Result<Self, String> {
        let frame =
            gpu.create_private_buffer(GLOBALS_BYTES + LAMPS_BYTES, gpu::Fill::Overwritten)?;
        let (width, height) = shade.size;
        let half = (width.div_ceil(2), height.div_ceil(2));
        let brightest = image(gpu, vk::Format::R32_UINT, half.0, half.1)?;
        let glow = image(gpu, vk::Format::R16G16B16A16_SFLOAT, half.0, half.1)?;
        let facing = image(gpu, vk::Format::R16G16B16A16_SFLOAT, half.0, half.1)?;
        // What says that no lamp reaches anywhere, where a scene has none.
        let none = compute_pass::texture(gpu, vk::Format::R32_SINT, 1, 1)?;
        let nowhere = cube(gpu, vk::Format::R32_SINT)?;
        let bindings = [
            Binding::Texture(shade.small.view),
            Binding::Image(&shade.open),
            Binding::Texture(parts.unwrap_or(nowhere.view)),
            Binding::Texture(list.unwrap_or(none.view)),
            Binding::Texture(light.ok_or("no light")?),
            Binding::Buffer(&frame),
            Binding::Image(&brightest),
            Binding::Image(&glow),
            Binding::Texture(shade.before.view),
            Binding::Texture(shade.depth),
            Binding::Image(&facing),
        ];
        let gloss = crate::gloss::buffer(gpu).filter(|_| shade.rays.is_some());
        let gloss = gloss.map(crate::gloss::bound);
        let size = if reconstruct { shade.size } else { half };
        let went = image(gpu, vk::Format::R32G32B32A32_SFLOAT, size.0, size.1)?;
        let guides = (reconstruct && gloss.is_some())
            .then(|| Guides::new(gpu, size, went.view))
            .transpose()?;
        let bounce = match gloss.as_ref().filter(|_| !reconstruct) {
            Some(gloss) => Some([
                Bounce::new(gpu, shade, &frame, &went, None)?,
                Bounce::new(gpu, shade, &frame, &went, Some(gloss))?,
            ]),
            None => None,
        };
        let pass = match shade.rays.zip(gloss.as_ref()) {
            Some((rays, gloss)) => {
                let [was, before, now] = gpu::moved::kept(gpu, gpu::rays::CORNERS_BYTES)?;
                let mut bindings = Vec::from(bindings);
                bindings.push(Binding::Rays(rays));
                let shader: &[u8] = if let Some(g) = &guides {
                    bindings.extend([
                        Binding::Image(&g.noisy),
                        Binding::Image(&g.diffuse),
                        Binding::Buffer(gloss),
                        Binding::Image(&g.normals),
                    ]);
                    paths::PATHS
                } else {
                    let [bounce, mirror] = bounce.as_ref().expect("light by rays");
                    bindings.extend([
                        Binding::Image(&bounce.bounced),
                        Binding::Buffer(&bounce.past),
                        Binding::Buffer(gloss),
                        Binding::Image(&mirror.bounced),
                    ]);
                    lamps_rays::LAMPS_RAYS
                };
                bindings.extend([
                    Binding::Image(&went),
                    Binding::Buffer(was),
                    Binding::Buffer(before),
                    Binding::Buffer(now),
                ]);
                if let Some(g) = &guides {
                    bindings.push(Binding::Image(&g.specular));
                }
                ComputePass::new(gpu, shader, &bindings)?
            }
            None => ComputePass::new(gpu, lamps::LAMPS, &bindings)?,
        };
        let shader = (shine::SHINE_FRAG, "shine.frag");
        let over = |shader| over_all(gpu, pass.shared().0, shade.format, shader, Onto::Replace);
        let shine = over(shader)?;
        let water = gloss
            .is_some()
            .then(|| over((water::WATER_FRAG, "water.frag")))
            .transpose()?;
        for texture in textures {
            objc::arc::retain(texture);
        }
        Ok(Self {
            gpu,
            pass,
            textures: textures.map(|texture| texture as usize),
            frame,
            brightest,
            glow,
            facing,
            went,
            none: [none, nowhere],
            shine,
            bounce,
            guides,
            water,
            paths: *PATHS,
        })
    }

    /// Once nothing uses it any more.
    fn destroy(self) {
        for bounce in self.bounce.into_iter().flatten() {
            bounce.destroy(self.gpu);
        }
        if let Some(g) = self.guides {
            for image in [g.noisy, g.normals, g.diffuse, g.specular, g.responsive] {
                self.gpu.destroy_image(image);
            }
        }
        self.gpu.destroy_buffer(self.frame);
        for image in [self.brightest, self.glow, self.facing, self.went]
            .into_iter()
            .chain(self.none)
        {
            self.gpu.destroy_image(image);
        }
        // SAFETY: nothing uses it any more.
        unsafe {
            for pipeline in self.water.into_iter().chain([self.shine]) {
                self.gpu.device.destroy_pipeline(pipeline, None);
            }
        }
        for texture in self.textures {
            objc::arc::release(texture as objc::object::Id);
        }
    }

    fn record(
        &mut self,
        cb: vk::CommandBuffer,
        lit: &Lit,
        scene: Scene,
        strength: [f32; 4],
        bounce: f32,
    ) {
        let device = &self.gpu.device;
        // create_image puts these in GENERAL once. A replay must keep the history.
        let (layout, zero) = (vk::ImageLayout::GENERAL, vk::ClearColorValue::default());
        for image in &self.none {
            // SAFETY: live images of one texel, outside a render pass.
            unsafe { device.cmd_clear_color_image(cb, image.image, layout, &zero, &[WHOLE_COLOR]) };
        }
        let copy = |(from, at): (vk::Buffer, u64), to: u64, size: u64| {
            let region = vk::BufferCopy::default()
                .src_offset(at)
                .dst_offset(to)
                .size(size);
            // SAFETY: both hold this much there, outside a render pass.
            unsafe { device.cmd_copy_buffer(cb, from, self.frame.buffer, &[region]) };
        };
        copy(lit.globals, 0, GLOBALS_BYTES);
        match lit.lamps {
            Some(lamps) => copy(lamps.list, GLOBALS_BYTES, LAMPS_BYTES),
            // SAFETY: as above.
            None => unsafe {
                device.cmd_fill_buffer(cb, self.frame.buffer, GLOBALS_BYTES, LAMPS_BYTES, 0)
            },
        }
        barrier(device, cb);
        let (width, height) = (scene.width, scene.height);
        let mut params = LampParams {
            strength,
            size: [width, height],
            bounce,
            stage: self.paths,
        };
        let half = (width.div_ceil(2), height.div_ceil(2));
        if let Some(g) = &mut self.guides {
            g.scene = scene.color;
            params.stage |= g.frame << 9;
            g.frame = (g.frame + 1) & 1023;
            self.pass.dispatch(cb, params, width, height);
            barrier(device, cb);
            compute_pass::copy_color(device, cb, g.noisy.image, scene.color, width, height);
            barrier(device, cb);
            return;
        }
        self.pass.dispatch(cb, params, half.0, half.1);
        barrier(device, cb);
        for evens in self.bounce.iter().flatten().filter(|_| bounce > 0.0) {
            for stage in 0..BOUNCE_STAGES {
                params.stage = stage;
                evens.pass.dispatch(cb, params, half.0, half.1);
                barrier(device, cb);
            }
        }
    }

    /// Draw `scene` in the light its surfaces give one another, or with what is seen in
    /// them, once that is copied.
    fn draw_bounce(&self, cb: vk::CommandBuffer, scene: Scene, bounce: f32, which: usize) {
        let Some(evens) = self.bounce.as_ref().map(|both| &both[which]) else {
            return;
        };
        let params = LampParams {
            strength: [0.0; 4],
            size: [scene.width, scene.height],
            bounce,
            stage: 0,
        };
        evens.pass.push(cb, params);
        let device = &self.gpu.device;
        draw_over(device, cb, scene, evens.draw, evens.pass.shared(), None);
    }

    /// Draw what is seen in the water of `scene` over it, `now` in milliseconds, once that
    /// is copied.
    fn draw_water(&self, cb: vk::CommandBuffer, scene: Scene, bounce: f32, now: u32) {
        let Some(water) = self.water else {
            return;
        };
        let params = LampParams {
            strength: [0.0; 4],
            size: [scene.width, scene.height],
            bounce,
            stage: now,
        };
        self.pass.push(cb, params);
        let device = &self.gpu.device;
        draw_over(device, cb, scene, water, self.pass.shared(), None);
    }

    /// Draw what is brighter over `scene`, once that is darkened and copied.
    fn shine(&self, cb: vk::CommandBuffer, scene: Scene, strength: [f32; 4]) {
        let device = &self.gpu.device;
        let size = (scene.width, scene.height);
        let params = LampParams {
            strength,
            size: [size.0, size.1],
            bounce: 0.0,
            stage: 0,
        };
        self.pass.push(cb, params);
        draw_over(device, cb, scene, self.shine, self.pass.shared(), None);
    }
}

/// One texel, in three dimensions.
fn cube(gpu: &Gpu, format: vk::Format) -> Result<GpuImage, String> {
    gpu.create_image(&gpu::ImageDescription {
        image_type: vk::ImageType::TYPE_3D,
        view_type: vk::ImageViewType::TYPE_3D,
        format,
        width: 1,
        height: 1,
        depth: 1,
        levels: 1,
        layers: 1,
        samples: 1,
        usage: gpu::USAGE_SHADER_READ,
        cube: false,
        components: vk::ComponentMapping::default(),
    })
}

/// Draw one triangle over all of `scene`, and its `depth` if any, with `pipeline`, whose
/// constants were pushed.
pub(crate) fn draw_over(
    device: &ash::Device,
    cb: vk::CommandBuffer,
    scene: Scene,
    pipeline: vk::Pipeline,
    (layout, set): (vk::PipelineLayout, vk::DescriptorSet),
    depth: Option<vk::ImageView>,
) {
    let (width, height) = (scene.width, scene.height);
    let area = vk::Rect2D::default().extent(vk::Extent2D { width, height });
    let colors = [vk::RenderingAttachmentInfo::default()
        .image_view(scene.color_view)
        .image_layout(vk::ImageLayout::GENERAL)
        .load_op(vk::AttachmentLoadOp::LOAD)
        .store_op(vk::AttachmentStoreOp::STORE)];
    let depth = depth.map(|view| {
        vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)
    });
    let mut rendering = vk::RenderingInfo::default()
        .render_area(area)
        .layer_count(1)
        .color_attachments(&colors);
    if let Some(depth) = &depth {
        rendering = rendering.depth_attachment(depth);
    }
    let viewport = vk::Viewport {
        width: width as f32,
        height: height as f32,
        max_depth: 1.0,
        ..Default::default()
    };
    let graphics = vk::PipelineBindPoint::GRAPHICS;
    // SAFETY: the scene's pass has ended, and its image is live; the pipeline was
    // made for its format and over this layout.
    unsafe {
        device.cmd_begin_rendering(cb, &rendering);
        device.cmd_bind_pipeline(cb, graphics, pipeline);
        device.cmd_bind_descriptor_sets(cb, graphics, layout, 0, &[set], &[]);
        device.cmd_set_viewport(cb, 0, &[viewport]);
        device.cmd_set_scissor(cb, 0, &[area]);
        device.cmd_draw(cb, 3, 1, 0, 0);
        device.cmd_end_rendering(cb);
    }
    barrier(device, cb);
}

/// The shaders': see `shade.comp`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    lens: [f32; 4],
    size: [u32; 2],
    stage: u32,
}

struct Shade {
    gpu: &'static Gpu,
    size: (u32, u32),
    /// The scene's depth: the texture, kept for its view to be of what it was, and that.
    depth_texture: usize,
    depth: vk::ImageView,
    small: GpuImage,
    open: GpuImage,
    even: GpuImage,
    /// The scene, for shaders to read while they draw over that.
    before: GpuImage,
    find: ComputePass<Params>,
    /// Darkens a scene of this format.
    darken: vk::Pipeline,
    smooth: vk::Pipeline,
    format: vk::Format,
    /// What stands in the light, where rays are cast to tell.
    rays: Option<vk::AccelerationStructureKHR>,
    /// How much of the light surfaces give one another is added, where rays are cast.
    bounce: f32,
    /// Whether the light of the scene there is now was followed by rays.
    followed: bool,
    lighting: Option<Lighting>,
    /// What that could not be made for: it is not tried again for every frame.
    refused: Option<LitBy>,
}

// SAFETY: the handles are the device's, and only used under `SHADE`'s lock.
unsafe impl Send for Shade {}

/// The textures of a scene's light, what stands in it, and whether it is reconstructed.
type LitBy = ([usize; 3], Option<vk::AccelerationStructureKHR>, bool);

/// What was replaced, and in how many scenes from now it goes: commands that use it may be
/// recorded and not submitted yet.
struct Gone {
    scenes: u32,
    shade: Option<Shade>,
    lighting: Option<Lighting>,
}

// SAFETY: as for `Shade`, under the lock of `GONE`.
unsafe impl Send for Gone {}

static GONE: Mutex<Vec<Gone>> = Mutex::new(Vec::new());

/// Let go of what is through, as another scene is recorded.
fn let_go(gpu: &Gpu) {
    let mut gone = GONE.lock().unwrap_or_else(|e| e.into_inner());
    for old in gone.iter_mut() {
        old.scenes -= 1;
    }
    for old in gone.extract_if(.., |old| old.scenes == 0) {
        // Something was replaced, never a frame.
        gpu.wait_queue_idle();
        if let Some(shade) = old.shade {
            shade.destroy();
        }
        if let Some(lighting) = old.lighting {
            lighting.destroy();
        }
    }
}

fn goes(shade: Option<Shade>, lighting: Option<Lighting>) {
    let mut gone = GONE.lock().unwrap_or_else(|e| e.into_inner());
    gone.push(Gone {
        scenes: 8,
        shade,
        lighting,
    });
}

impl Shade {
    fn new(gpu: &'static Gpu, scene: Scene) -> Result<Self, String> {
        let (width, height) = (scene.width, scene.height);
        if !gpu.dynamic_rendering {
            return Err("the device has no dynamic rendering".into());
        }
        if !scene.samples_depth {
            return Err("the scene's depth is not to be read".into());
        }
        let half = (width.div_ceil(2), height.div_ceil(2));
        let format_open = vk::Format::R16G16B16A16_SFLOAT;
        let open = image(gpu, format_open, half.0, half.1)?;
        let even = image(gpu, format_open, half.0, half.1)?;
        let small = image(gpu, vk::Format::R32_SFLOAT, half.0, half.1)?;
        let before = compute_pass::texture(gpu, scene.color_format, width, height)?;
        let depth = compute_pass::depth_view(gpu, scene.depth, scene.depth_format)?;
        let bindings = [
            Binding::Texture(depth),
            Binding::Image(&open),
            Binding::Image(&even),
            Binding::Image(&small),
            Binding::Texture(before.view),
            Binding::Texture(small.view),
            Binding::Texture(open.view),
            Binding::Texture(even.view),
        ];
        let find = ComputePass::new(gpu, data::SHADE, &bindings)?;
        let shader = (fragment::SHADE_FRAG, "shade.frag");
        let darken = over_all(
            gpu,
            find.shared().0,
            scene.color_format,
            shader,
            Onto::Multiply,
        )?;
        let shader = (smooth::SMOOTH_FRAG, "smooth.frag");
        let smooth = over_all(
            gpu,
            find.shared().0,
            scene.color_format,
            shader,
            Onto::Replace,
        )?;
        if scene.depth_texture != 0 {
            objc::arc::retain(scene.depth_texture as objc::object::Id);
        }
        Ok(Self {
            gpu,
            size: (width, height),
            depth_texture: scene.depth_texture,
            depth,
            small,
            open,
            even,
            before,
            find,
            darken,
            smooth,
            format: scene.color_format,
            rays: None,
            bounce: *OVERDRIVE,
            followed: false,
            lighting: None,
            refused: None,
        })
    }

    fn destroy(self) {
        if let Some(lamps) = self.lighting {
            lamps.destroy();
        }
        for image in [self.small, self.open, self.even, self.before] {
            self.gpu.destroy_image(image);
        }
        // SAFETY: nothing uses them any more.
        unsafe {
            self.gpu.device.destroy_pipeline(self.darken, None);
            self.gpu.device.destroy_pipeline(self.smooth, None);
            self.gpu.device.destroy_image_view(self.depth, None);
        }
        if self.depth_texture != 0 {
            objc::arc::release(self.depth_texture as objc::object::Id);
        }
    }

    /// Record the shading of `scene`, seen by `camera`, outside any render pass.
    fn record(
        &mut self,
        cb: vk::CommandBuffer,
        scene: Scene,
        camera: &Camera,
        corners: f32,
        strength: [f32; 4],
        lit: Option<Lit>,
        smooth: f32,
    ) {
        let device = &self.gpu.device;
        let (width, height) = self.size;
        let bounce = match self.rays.is_some() && lit.is_some() {
            true => self.bounce,
            false => 0.0,
        };
        self.followed = bounce > 0.0;
        // Corners are dark by themselves where all light is followed.
        let corners = if bounce > 0.0 { 0.0 } else { corners };
        let mut params = Params {
            lens: [camera.fx, camera.fy, camera.near, corners],
            size: [width, height],
            stage: 0,
        };
        barrier(device, cb);
        if bounce > 0.0 {
            self.copy(cb, scene);
        }
        let reconstruct =
            bounce > 0.0 && self.lighting.as_ref().is_some_and(|l| l.guides.is_some());
        let shades = !reconstruct && (corners > 0.0 || lit.is_some());
        let find = |params| {
            self.find
                .dispatch(cb, params, width.div_ceil(2), height.div_ceil(2));
            barrier(device, cb);
        };
        // Shine still needs the small depth, even when all lighting is at full size.
        if shades || reconstruct && strength[2..].iter().any(|s| *s > 0.0) {
            find(params);
        }
        if shades {
            params.stage = 1;
            find(params);
        }
        if let Some((lamps, lit)) = self.lighting.as_mut().zip(lit) {
            lamps.record(cb, &lit, scene, strength, bounce);
        }
        if shades {
            params.stage = 2;
            find(params);
            draw_over(device, cb, scene, self.darken, self.find.shared(), None);
            if let Some(lamps) = self.lighting.as_ref().filter(|_| bounce > 0.0) {
                for which in 0..2 {
                    self.copy(cb, scene);
                    lamps.draw_bounce(cb, scene, bounce, which);
                }
            }
        }
        // With no lamps, nothing gleams or glows.
        if let Some(lamps) = self
            .lighting
            .as_ref()
            .filter(|_| lit.is_some_and(|lit| lit.lamps.is_some()))
            && strength[2..].iter().any(|strength| *strength > 0.0)
        {
            self.copy(cb, scene);
            lamps.shine(cb, scene, strength);
        }
        if smooth > 0.0 {
            self.copy(cb, scene);
            params.lens[3] = smooth;
            self.find.push(cb, params);
            draw_over(device, cb, scene, self.smooth, self.find.shared(), None);
        }
    }

    /// What `scene` has come to so far, for what draws over it next to read.
    fn copy(&self, cb: vk::CommandBuffer, scene: Scene) {
        let device = &self.gpu.device;
        let general = vk::ImageLayout::GENERAL;
        let layers = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1);
        let region = [vk::ImageCopy::default()
            .src_subresource(layers)
            .dst_subresource(layers)
            .extent(vk::Extent3D {
                width: scene.width,
                height: scene.height,
                depth: 1,
            })];
        let to = self.before.image;
        // SAFETY: live images of this size and format, outside a render pass.
        unsafe { device.cmd_copy_image(cb, scene.color, general, to, general, &region) };
        barrier(device, cb);
    }
}

/// What a pipeline that draws over all of a picture does with what its shader says.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Onto {
    Replace,
    Multiply,
    /// Replaces the depth, which is of this format, as well.
    WithDepth(vk::Format),
    /// Replaces nothing but that.
    OnlyDepth(vk::Format),
}

/// A pipeline that draws over all of a picture of `format` by a shader.
pub(crate) fn over_all(
    gpu: &Gpu,
    layout: vk::PipelineLayout,
    format: vk::Format,
    (fragment, name): (&[u8], &str),
    onto: Onto,
) -> Result<vk::Pipeline, String> {
    let module = |spirv: &[u8], name: &str| {
        let words =
            ash::util::read_spv(&mut std::io::Cursor::new(spirv)).map_err(|e| e.to_string())?;
        gpu.create_shader_module(&words, name)
    };
    let modules = [
        module(vertex::SHADE_VERT, "shade.vert")?,
        module(fragment, name)?,
    ];
    let stages = [
        (vk::ShaderStageFlags::VERTEX, modules[0]),
        (vk::ShaderStageFlags::FRAGMENT, modules[1]),
    ]
    .map(|(stage, module)| {
        vk::PipelineShaderStageCreateInfo::default()
            .stage(stage)
            .module(module)
            .name(c"main")
    });
    let formats = [format];
    let mut rendering =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
    let depth = match onto {
        Onto::WithDepth(depth) | Onto::OnlyDepth(depth) => {
            rendering = rendering.depth_attachment_format(depth);
            true
        }
        _ => false,
    };
    let depth = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(depth)
        .depth_write_enable(depth)
        .depth_compare_op(vk::CompareOp::ALWAYS);
    let vertices = vk::PipelineVertexInputStateCreateInfo::default();
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
    let samples = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blends = [vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(onto == Onto::Multiply)
        .src_color_blend_factor(vk::BlendFactor::DST_COLOR)
        .dst_color_blend_factor(vk::BlendFactor::ZERO)
        .color_write_mask(match onto {
            Onto::OnlyDepth(_) => vk::ColorComponentFlags::empty(),
            // All of it is new.
            Onto::WithDepth(_) => vk::ColorComponentFlags::RGBA,
            _ => {
                vk::ColorComponentFlags::R | vk::ColorComponentFlags::G | vk::ColorComponentFlags::B
            }
        })];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
    let states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertices)
        .input_assembly_state(&assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&samples)
        .depth_stencil_state(&depth)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(layout)
        .push_next(&mut rendering);
    // SAFETY: every borrowed structure lives across the call, and the modules are
    // needed no more after it.
    unsafe {
        let made = gpu
            .device
            .create_graphics_pipelines(gpu.pipeline_cache(), &[info], None);
        for module in modules {
            gpu.device.destroy_shader_module(module, None);
        }
        made.map(|pipelines| pipelines[0])
            .map_err(|(_, error)| format!("{name}: {error:?}"))
    }
}

/// At high graphics qualities Roblox draws the depth of a scene first, for its own ambient
/// occlusion, and lights it in the next pass over that.
struct Unlit {
    on: (vk::Image, vk::Image),
    /// Whether scenes turned out to be lit so late. It is known from the second on.
    late: bool,
    /// What rays are to meet of it, until it is lit.
    owed: Option<Option<gpu::rays::Caught>>,
}

static UNLIT: Mutex<Option<Unlit>> = Mutex::new(None);

/// A pass that begins a frame has ended: what rays are to meet, or `None` if another pass
/// is to light it first, and be shaded.
pub(crate) fn owe_until_lit(
    scene: &Scene,
    lit: bool,
    caught: Option<gpu::rays::Caught>,
) -> Option<Option<gpu::rays::Caught>> {
    let mut unlit = UNLIT.lock().unwrap_or_else(|e| e.into_inner());
    if lit {
        return Some(caught);
    }
    let on = (scene.color, scene.depth);
    // One still owed was never lit.
    let late = unlit
        .take()
        .is_some_and(|last| last.late && last.owed.is_none());
    let (owed, now) = match late {
        true => (Some(caught), None),
        false => (None, Some(caught)),
    };
    *unlit = Some(Unlit { on, late, owed });
    now
}

/// A pass of a scene that has light has ended.
pub(crate) fn is_lit(scene: &Scene, begins: bool) {
    let mut unlit = UNLIT.lock().unwrap_or_else(|e| e.into_inner());
    let on = (scene.color, scene.depth);
    if let Some(last) = unlit.as_mut().filter(|last| last.on == on) {
        last.late |= !begins;
    }
}

/// What is owed to a pass that goes on from one without light.
pub(crate) fn owed(scene: &Scene, begins: bool) -> Option<Option<gpu::rays::Caught>> {
    let mut unlit = UNLIT.lock().unwrap_or_else(|e| e.into_inner());
    let on = (scene.color, scene.depth);
    let last = unlit.as_mut()?;
    (last.on == on && !begins).then(|| last.owed.take())?
}

/// `None` once it failed.
static SHADE: Mutex<Option<Option<Shade>>> = Mutex::new(None);

/// Shade `scene`, whose pass has just ended on `cb`.
/// `lit` is by which lamps, if any of its draws was, and `rays` what stands in their light.
pub(crate) fn record(
    gpu: &'static Gpu,
    cb: vk::CommandBuffer,
    scene: Scene,
    camera: &Camera,
    lit: Option<Lit>,
    rays: Option<vk::AccelerationStructureKHR>,
) {
    if !scene.one_sample {
        return gpu::report_once("Shading and smooth edges off: the scene is multisampled");
    }
    let_go(gpu);
    let mut shade = SHADE.lock().unwrap_or_else(|e| e.into_inner());
    let other = |made: &Shade| {
        (made.size, made.format, made.depth_texture)
            != (
                (scene.width, scene.height),
                scene.color_format,
                scene.depth_texture,
            )
    };
    if let Some(Some(old)) = shade.take_if(|shade| shade.as_ref().is_some_and(other)) {
        goes(Some(old), None);
    }
    let made = shade.get_or_insert_with(|| {
        Shade::new(gpu, scene)
            .inspect_err(|reason| {
                gpu::report_once(format!("Shading and smooth edges off: {reason}"))
            })
            .ok()
    });
    if let Some(shade) = made {
        let kept = |strength: f32, cut| match crate::quality::without(cut) {
            true => 0.0,
            false => strength,
        };
        shade.bounce = kept(*OVERDRIVE, Cut::Bounce);
        if let Some(lit) = &lit {
            let reconstruct = *PATHS > 0
                && shade.bounce > 0.0
                && rays.is_some()
                && crate::dlss::can_reconstruct(gpu);
            let textures = lit.textures();
            // Without lamps for a while, it says so by there being none in the list.
            let same = |made: &Lighting| {
                let of = textures.map(|texture| texture as usize);
                made.guides.is_some() == reconstruct
                    && (made.textures == of || lit.lamps.is_none() && made.textures[2] == of[2])
            };
            let same = shade.lighting.as_ref().is_some_and(same) && shade.rays == rays;
            shade.rays = rays;
            let by = (textures.map(|texture| texture as usize), rays, reconstruct);
            if !same && shade.refused != Some(by) {
                if let Some(old) = shade.lighting.take() {
                    goes(None, Some(old));
                }
                // SAFETY: textures of this crate's, which the command buffer keeps for now.
                let views = textures.map(|texture| unsafe {
                    (!texture.is_null()).then(|| {
                        crate::object::body_ref::<crate::resource::Texture>(texture)
                            .image
                            .view
                    })
                });
                shade.lighting = Lighting::new(gpu, shade, textures, views, reconstruct)
                    .inspect_err(|reason| {
                        gpu::report_once(format!("Lamps, sun, shine and glow off: {reason}"))
                    })
                    .ok();
                shade.refused = shade.lighting.is_none().then_some(by);
            }
        }
        let shadows = [*LAMPS, *SUN].map(|strength| kept(strength, Cut::Shadows));
        let strength = [shadows[0], shadows[1], *SHINE, *GLOW];
        // Nor is there anything to find but what the sun does not reach.
        let lit = lit.filter(|lit| lit.lamps.is_some() || strength[1] > 0.0);
        let strength = match lit {
            Some(Lit { lamps: None, .. }) => [0.0, strength[1], 0.0, 0.0],
            _ => strength,
        };
        let corners = kept(*CORNERS, Cut::Corners);
        shade.record(cb, scene, camera, corners, strength, lit, *SMOOTH);
    }
}

/// Keep the guides live through NGX evaluation, once for the picture they describe.
pub(crate) fn with_guides<T>(
    scene: &Scene,
    small: (u32, u32),
    use_them: impl FnOnce(Option<&Guides>) -> T,
) -> T {
    if *PATHS == 0 {
        return use_them(None);
    }
    let mut shade = SHADE.lock().unwrap_or_else(|e| e.into_inner());
    let guides = shade
        .as_mut()
        .and_then(Option::as_mut)
        .filter(|s| s.followed && s.size == small && s.depth_texture == scene.depth_texture)
        .and_then(|s| s.lighting.as_mut()?.guides.as_mut())
        .filter(|g| g.scene == scene.color);
    if let Some(g) = guides {
        g.scene = vk::Image::null();
        use_them(Some(g))
    } else {
        drop(shade);
        use_them(None)
    }
}

/// Have the water of `scene`, which was just drawn, reflect what is about it.
pub(crate) fn reflect_in_water(cb: vk::CommandBuffer, scene: Scene) {
    static BEGAN: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let mut shade = SHADE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(Some(shade)) = shade.as_mut() else {
        return;
    };
    let same = (shade.size, shade.format, shade.depth_texture)
        == (
            (scene.width, scene.height),
            scene.color_format,
            scene.depth_texture,
        );
    if shade.followed
        && same
        && let Some(lighting) = &shade.lighting
    {
        let began = BEGAN.get_or_init(std::time::Instant::now);
        // The waves begin anew each hour.
        let now = (began.elapsed().as_millis() % 3_600_000) as u32;
        barrier(&shade.gpu.device, cb);
        shade.copy(cb, scene);
        lighting.draw_water(cb, scene, shade.bounce, now);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A striped wall whose top is a little aslant, before the sky.
    #[test]
    fn a_scene_whose_depth_is_drawn_first_is_shaded_once_it_is_lit() {
        use ash::vk::Handle;
        let scene = |color: u64| Scene {
            color: vk::Image::from_raw(color),
            color_view: vk::ImageView::null(),
            color_format: vk::Format::A2B10G10R10_UNORM_PACK32,
            depth: vk::Image::from_raw(9),
            depth_format: vk::Format::D32_SFLOAT,
            depth_texture: 0,
            samples_depth: true,
            one_sample: true,
            width: 1,
            height: 1,
            jitter: [0.0; 2],
        };
        let (here, elsewhere) = (scene(1), scene(2));
        let shaded = |lit| super::owe_until_lit(&here, lit, None).is_some();
        // The first is not known to be lit later, and one that has light never waits.
        assert!(shaded(false));
        assert!(super::owed(&here, false).is_none());
        super::is_lit(&here, false);
        assert!(shaded(true));
        // From then on it waits, for a pass over the same, and only one.
        assert!(!shaded(false));
        assert!(super::owed(&elsewhere, false).is_none() && super::owed(&here, true).is_none());
        assert!(super::owed(&here, false).is_some());
        assert!(super::owed(&here, false).is_none());
        // Where nothing came to light it, the next is shaded at once.
        assert!(!shaded(false));
        assert!(shaded(false));
    }

    #[test]
    fn an_edge_is_smooth_and_what_is_drawn_on_a_surface_as_it_was() {
        if !sdl3::isolated::run_here() {
            return;
        }
        let Some(gpu) = crate::compute_pass::testing::gpu() else {
            return;
        };
        let (width, height) = (320u32, 200u32);
        let top = |x: f32| 60.3 + x * 0.13;
        let places = || (0..height).flat_map(|y| (0..width).map(move |x| (x, y)));
        let on_wall = |(x, y): (u32, u32)| y as f32 + 0.5 > top(x as f32 + 0.5);
        // It recedes, as a flat surface does.
        let depths: Vec<_> = places()
            .map(|at| {
                if on_wall(at) {
                    0.01 + at.0 as f32 * 2e-5
                } else {
                    0.0
                }
            })
            .collect();
        let colors: Vec<_> = places()
            .map(|at| match at {
                at if !on_wall(at) => 0.8,
                // Stairs of its own, that nobody asked to have smoothed.
                (x, y) if y > 130 && (y + x / 7) % 16 < 8 => 0.6,
                _ => 0.2,
            })
            .map(|bright| [bright, bright, bright, 1.0])
            .collect();
        let camera = Camera {
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            back: [0.0, 0.0, 1.0],
            position: [0.0; 3],
            fx: 0.8,
            fy: 1.28,
            near: 0.1,
        };
        let scene = crate::compute_pass::testing::TestScene::new(gpu, width, height);
        // Kept until the work is done.
        let mut shade = None;
        let picture = scene.run(&colors, &depths, |cb, scene| {
            let shade = shade.insert(Shade::new(gpu, scene).unwrap());
            shade.record(cb, scene, &camera, 0.0, [0.0; 4], None, 1.0);
        });
        // How far each is, along the edge, from showing as much of the wall as it covers.
        let error = |of: &[[f32; 4]]| -> f32 {
            (20..width - 20)
                .flat_map(|x| (50..110).map(move |y| (x, y)))
                .map(|(x, y)| {
                    let wall = (y as f32 + 1.0 - top(x as f32 + 0.5)).clamp(0.0, 1.0);
                    (of[(y * width + x) as usize][0] - (0.8 - 0.6 * wall)).abs()
                })
                .sum()
        };
        let (was, is) = (error(&colors), error(&picture));
        eprintln!("off by {was} before, {is} after");
        assert!(is < was * 0.25, "{is} of {was}");
        let drawn = (115 * width) as usize;
        for (now, before) in picture[drawn..].iter().zip(&colors[drawn..]) {
            assert!((now[0] - before[0]).abs() < 1e-3);
        }
    }

    /// A floor that meets a wall, seen from above it, and past both the sky.
    #[test]
    fn only_where_surfaces_meet_is_darker() {
        if !sdl3::isolated::run_here() {
            return;
        }
        let Some(gpu) = crate::compute_pass::testing::gpu() else {
            return;
        };
        let (width, height) = (640u32, 360u32);
        let camera = Camera {
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            back: [0.0, 0.0, 1.0],
            position: [0.0, 5.0, 0.0],
            fx: 0.8,
            fy: 0.8 * width as f32 / height as f32,
            near: 0.1,
        };
        const WALL: f32 = 30.0;
        // The floor is five below; the wall ends five above.
        let away = |y: u32| {
            let up = (1.0 - (y as f32 + 0.5) / height as f32 * 2.0) / camera.fy;
            match up {
                up if up * WALL > 5.0 => None,
                up if up * WALL > -5.0 => Some(WALL),
                up => Some(-5.0 / up),
            }
        };
        let rows = || (0..height).flat_map(|y| (0..width).map(move |_| y));
        let depths: Vec<_> = rows()
            .map(|y| away(y).map_or(0.0, |away| camera.near / away))
            .collect();
        let colors = vec![[0.5, 0.5, 0.5, 1.0]; depths.len()];
        let scene = crate::compute_pass::testing::TestScene::new(gpu, width, height);
        // Kept until the work is done.
        let mut shade = None;
        let picture = scene.run(&colors, &depths, |cb, scene| {
            let shade = shade.insert(Shade::new(gpu, scene).unwrap());
            shade.record(cb, scene, &camera, 1.0, [0.0; 4], None, 0.0);
        });
        let at = |y: u32| picture[(y * width + width / 2) as usize][0];
        let corner = (0..height)
            .find(|y| away(*y).is_some_and(|a| a < WALL))
            .unwrap();
        eprintln!(
            "sky {} wall {} corner {} floor {}",
            at(2),
            at(height / 2),
            at(corner),
            at(height - 20)
        );
        assert_eq!(at(2), 0.5);
        assert!(at(height / 2) > 0.495 && at(height - 20) > 0.49);
        assert!((0.2..0.46).contains(&at(corner)), "{}", at(corner));
    }

    /// Hair a little before a face that fills the picture: it was all but black.
    #[test]
    fn hair_close_up_does_not_blacken_a_face() {
        if !sdl3::isolated::run_here() {
            return;
        }
        let Some(gpu) = crate::compute_pass::testing::gpu() else {
            return;
        };
        let (width, height) = (640u32, 360u32);
        let camera = Camera {
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            back: [0.0, 0.0, 1.0],
            position: [0.0; 3],
            fx: 0.8,
            fy: 0.8 * width as f32 / height as f32,
            near: 0.1,
        };
        // Strands of twelve pixels, forty apart.
        let hair = |x: u32| x % 40 < 12;
        let depths: Vec<_> = (0..width * height)
            .map(|i| camera.near / if hair(i % width) { 2.0 } else { 2.2 })
            .collect();
        let colors = vec![[0.5, 0.5, 0.5, 1.0]; depths.len()];
        let scene = crate::compute_pass::testing::TestScene::new(gpu, width, height);
        // Kept until the work is done.
        let mut shade = None;
        let picture = scene.run(&colors, &depths, |cb, scene| {
            let shade = shade.insert(Shade::new(gpu, scene).unwrap());
            shade.record(cb, scene, &camera, 1.0, [0.0; 4], None, 0.0);
        });
        let row = &picture[(height / 2 * width) as usize..][..width as usize];
        let face = (80..560).filter(|x| !hair(*x)).map(|x| row[x as usize][0]);
        let (darkest, sum) = face
            .clone()
            .fold((1.0f32, 0.0), |(least, sum), at| (least.min(at), sum + at));
        let mean = sum / face.count() as f32;
        eprintln!("a face behind hair: {mean} of 0.5, {darkest} at least");
        assert!(darkest > 0.2 && mean > 0.35, "{mean} {darkest}");
        assert!(mean < 0.49, "it is shaded: {mean}");
    }

    /// A floor with a post on it, and a lamp to the left of that.
    #[test]
    fn behind_a_post_a_lamp_without_a_shadow_has_one() {
        if sdl3::isolated::run_here()
            && let Some(gpu) = crate::compute_pass::testing::gpu()
        {
            post_scene(gpu, (640, 360), false);
        }
    }

    #[test]
    fn reconstructed_paths_converge_and_a_post_leaves_no_trail() {
        if std::env::var("ROSEMARY_TEST_DLSS").as_deref() != Ok("1")
            || !sdl3::isolated::run_here_with_env(&[("ROSEMARY_PATH_TRACING", "3")])
        {
            return;
        }
        let gpu = crate::compute_pass::testing::gpu().unwrap();
        if crate::dlss::can_reconstruct(gpu) {
            assert!(gpu.casts_rays());
            post_scene(gpu, (320, 180), true);
        }
    }

    fn post_scene(gpu: &'static Gpu, (width, height): (u32, u32), compare: bool) {
        let camera = Camera {
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            back: [0.0, 0.0, 1.0],
            position: [0.0, 5.0, 0.0],
            fx: 0.8,
            fy: 0.8 * width as f32 / height as f32,
            near: 0.1,
        };
        const POST: f32 = 10.0;
        let depth_at = |beside: f32| {
            (0..width * height)
                .map(|i| {
                    let ndc = |at: u32, of: u32| (at as f32 + 0.5) / of as f32 * 2.0 - 1.0;
                    let across = ndc(i % width, width) / camera.fx;
                    let up = -ndc(i / width, height) / camera.fy;
                    let on_post = (across * POST - beside).abs() < 1.0
                        && (0.0..3.0).contains(&(5.0 + up * POST));
                    match up {
                        _ if on_post => camera.near / POST,
                        up if up < 0.0 => camera.near * up / -5.0,
                        _ => 0.0,
                    }
                })
                .collect::<Vec<_>>()
        };
        let depths = depth_at(0.0);
        let floor = |x: f32, away: f32| {
            let across = (x / away * camera.fx + 1.0) / 2.0 * width as f32;
            let down = (5.0 / away * camera.fy + 1.0) / 2.0 * height as f32;
            (down as u32 * width + across as u32) as usize
        };
        let texture = |view_type, image_type, format, depth| {
            gpu.create_image(&crate::gpu::ImageDescription {
                image_type,
                view_type,
                format,
                width: 1,
                height: 1,
                depth,
                levels: 1,
                layers: 1,
                samples: 1,
                usage: gpu::USAGE_SHADER_READ,
                cube: false,
                components: vk::ComponentMapping::default(),
            })
            .unwrap()
        };
        let (cube, flat) = (vk::ImageViewType::TYPE_3D, vk::ImageViewType::TYPE_2D);
        let textures = [
            texture(cube, vk::ImageType::TYPE_3D, vk::Format::R32_SINT, 16),
            texture(flat, vk::ImageType::TYPE_2D, vk::Format::R16_SINT, 1),
            texture(cube, vk::ImageType::TYPE_3D, vk::Format::R8G8_UNORM, 2),
        ];
        let lamps = gpu.create_buffer(GLOBALS_BYTES + LAMPS_BYTES).unwrap();
        // How rough the floor is, or whether it is water.
        let polished = std::cell::Cell::new(1.0f32);
        let wet = std::cell::Cell::new(false);
        // How much light, of each colour, comes from all sides.
        let sky = std::cell::Cell::new([0.02f32; 3]);
        let colour = std::cell::Cell::new([1.0f32; 3]);
        // The post, so far to the right.
        let post_at = |beside: f32| {
            let rows = camera.rows();
            let corner = |at: [f32; 3]| {
                let at = [at[0], at[1], at[2], 1.0];
                let [x, y, away] =
                    rows.map(|row| row.iter().zip(at).map(|(a, b)| a * b).sum::<f32>());
                [x, y, camera.near, away]
            };
            let square = |[a, b, c, d]: [[f32; 3]; 4]| [a, b, c, a, c, d].map(corner);
            // As it is seen, and across the lamp's light: neither is thick.
            let front = [(-1.0, 0.0), (1.0, 0.0), (1.0, 3.0), (-1.0, 3.0)];
            let across = [(0.0, -9.0), (0.0, -11.0), (3.0, -11.0), (3.0, -9.0)];
            [
                square(front.map(|(x, y)| [x + beside, y, -POST])),
                square(across.map(|(y, z)| [beside, y, z])),
            ]
            .concat()
        };
        let full = std::cell::Cell::new(false);
        let set_up =
            |cb: vk::CommandBuffer, scene: Scene, shade: &mut Option<Shade>, rays: bool| {
                let device = &gpu.device;
                crate::compute_pass::initialize(device, cb, &textures.each_ref());
                let of = |int32: i32| vk::ClearColorValue { int32: [int32; 4] };
                let all = vk::ClearColorValue { float32: [1.0; 4] };
                for (image, clear) in textures.iter().zip([of(1), of(0), all]) {
                    let layout = vk::ImageLayout::GENERAL;
                    // SAFETY: a live image in that layout.
                    unsafe {
                        device.cmd_clear_color_image(
                            cb,
                            image.image,
                            layout,
                            &clear,
                            &[crate::compute_pass::WHOLE_COLOR],
                        )
                    };
                }
                barrier(device, cb);
                let shade = shade.insert(Shade::new(gpu, scene).unwrap());
                if rays {
                    shade.rays = Some(gpu::rays::testing::drawn(gpu, cb, &post_at(0.0)));
                    // As Roblox's shaders would have it said of the floor.
                    let floors = depths
                        .iter()
                        .map(|depth| match *depth == camera.near / POST {
                            true => 0,
                            false if wet.get() => crate::gloss::said(*depth, 0.0, 1.0),
                            false => crate::gloss::said(*depth, polished.get(), 0.6),
                        });
                    crate::gloss::say_for_test(gpu, cb, &floors.collect::<Vec<_>>(), width);
                }
                let views = textures.each_ref().map(|image| Some(image.view));
                let none = [std::ptr::null_mut(); 3];
                shade.lighting = Some(Lighting::new(gpu, shade, none, views, full.get()).unwrap());
            };
        let tell = |shadow: i32, strength: [f32; 4]| {
            // SAFETY: a mapped buffer this long, idle between runs.
            let told = unsafe {
                std::slice::from_raw_parts_mut(
                    lamps.contents.cast::<f32>(),
                    ((GLOBALS_BYTES + LAMPS_BYTES) / 4) as usize,
                )
            };
            let rows = camera.rows();
            told[..4].copy_from_slice(&rows[0]);
            told[4..8].copy_from_slice(&rows[1]);
            told[11] = camera.near;
            told[12..16].copy_from_slice(&rows[2]);
            told[80..84].fill(1.0);
            for at in 0..4 {
                told[32 + at * 4..36 + at * 4].copy_from_slice(&camera.axis(at));
            }
            told[51 * 4 + 3] = 1000.0;
            told[52 * 4 + 1] = 1.0;
            told[57 * 4 + 2] = -1.0;
            told[32 * 4..32 * 4 + 3].copy_from_slice(&sky.get());
            // A sun as bright, from the left and above.
            told[15 * 4..15 * 4 + 3].fill(strength[1]);
            told[16 * 4..16 * 4 + 3].copy_from_slice(&[0.8, -0.6, 0.0]);
            // Thirty studs of reach.
            let lamp = &mut told[248..268];
            lamp[..4].copy_from_slice(&[-6.0, 1.0, -POST, 30000.7]);
            lamp[4..7].copy_from_slice(&colour.get());
            lamp[7] = f32::from_bits(shadow as u32);
        };
        let lit = Lit {
            globals: (lamps.buffer, 0),
            light: std::ptr::null_mut(),
            lamps: Some(Lamps {
                list: (lamps.buffer, GLOBALS_BYTES),
                textures: [std::ptr::null_mut(); 2],
            }),
        };
        if compare {
            let strength = [1.0, 1.0, 0.0, 0.0];
            tell(-1, strength);
            let scene = crate::compute_pass::testing::TestScene::new(gpu, width, height);
            let colors = |depths: &[f32]| {
                depths
                    .iter()
                    .map(|&depth| {
                        if depth == camera.near / POST {
                            [0.7, 0.05, 0.05, 1.0]
                        } else {
                            [0.5, 0.5, 0.5, 1.0]
                        }
                    })
                    .collect::<Vec<_>>()
            };
            let still = colors(&depths);
            let after = depth_at(3.0);
            let moved = colors(&after);
            let run = |reconstruct: bool, average: bool| {
                full.set(reconstruct);
                let frames = if average { 96 } else { 8 };
                let mut picture: Vec<[f32; 4]> = Vec::new();
                for frame in 0..frames + usize::from(reconstruct && !average) {
                    let moves = frame == frames;
                    let (input, depth) = if moves {
                        (&moved, &after)
                    } else {
                        (&still, &depths)
                    };
                    let image = scene.run(input, depth, |cb, scene| {
                        let mut slot = SHADE.lock().unwrap();
                        let shade = slot.get_or_insert(None);
                        if frame == 0 {
                            set_up(cb, scene, shade, true);
                        }
                        let shade = shade.as_mut().unwrap();
                        if moves || frame == 1 {
                            let post = post_at(if moves { 3.0 } else { 0.0 });
                            shade.rays = Some(gpu::rays::testing::drawn(gpu, cb, &post));
                        }
                        shade.record(cb, scene, &camera, 0.0, strength, Some(lit), 0.0);
                        drop(slot);
                        if !average {
                            let size = (width, height);
                            assert!(crate::dlss::record(gpu, cb, &scene, size, camera, &[]));
                        }
                    });
                    if moves {
                        // Where the red post was, the floor should already be grey.
                        let old = still.iter().zip(&image).filter(|(was, _)| was[0] > 0.6);
                        let (sum, n) = old.fold((0.0, 0), |(sum, n), (_, rgb)| {
                            (sum + (rgb[0] - rgb[1]).abs(), n + 1)
                        });
                        let trail = sum / n as f32;
                        eprintln!("red excess where the post was: {trail}");
                        assert!(trail < 0.03);
                        let post = image[floor(3.75, 12.5)];
                        assert!(post[0] > post[1] + 0.4, "{post:?}");
                    } else if average && frame > 0 {
                        for (sum, rgb) in picture.iter_mut().zip(image) {
                            for c in 0..3 {
                                sum[c] += rgb[c];
                            }
                        }
                    } else {
                        picture = image;
                    }
                }
                SHADE.lock().unwrap().take().unwrap().unwrap().destroy();
                if average {
                    for rgb in &mut picture {
                        for v in &mut rgb[..3] {
                            *v /= frames as f32;
                        }
                    }
                }
                picture
            };
            // Reference: the same full-size paths, averaged without either filter.
            let reference = run(true, true);
            let error = |image: Vec<[f32; 4]>| {
                let mut sum = 0.0;
                let mut count = 0;
                for ((a, b), depth) in image.iter().zip(&reference).zip(&depths) {
                    if *depth > 0.0 {
                        for c in 0..3 {
                            sum += f64::from(a[c] - b[c]).powi(2);
                            count += 1;
                        }
                    }
                }
                (sum / count as f64).sqrt()
            };
            let filtered = error(run(false, false));
            let reconstructed = error(run(true, false));
            eprintln!("8 frames RGB RMS: filtered {filtered}, reconstructed {reconstructed}");
            assert!(reconstructed < filtered);
            return;
        }
        let paths = std::cell::Cell::new(0);
        let look_by = |rays: bool, shadow: i32, strength: [f32; 4], bounce: f32| {
            tell(shadow, strength);
            let scene = crate::compute_pass::testing::TestScene::new(gpu, width, height);
            // Kept until the work is done.
            let mut shade = None;
            let mut picture = Vec::new();
            // A red post, for what light it gives on, of which each frame finds a little.
            let colors: Vec<_> = depths
                .iter()
                .map(|depth| match bounce > 0.0 && *depth == camera.near / POST {
                    true => [0.7, 0.05, 0.05, 1.0],
                    false => [0.5, 0.5, 0.5, 1.0],
                })
                .collect();
            for _ in 0..if bounce > 0.0 { 40 } else { 1 } {
                picture = scene.run(&colors, &depths, |cb, scene| {
                    let shade = match &mut shade {
                        Some(shade) => shade,
                        None => {
                            set_up(cb, scene, &mut shade, rays);
                            let shade = shade.as_mut().unwrap();
                            shade.bounce = bounce;
                            shade.lighting.as_mut().unwrap().paths = paths.get();
                            shade
                        }
                    };
                    shade.record(cb, scene, &camera, 0.0, strength, Some(lit), 0.0);
                    if wet.get() {
                        shade.copy(cb, scene);
                        let lighting = shade.lighting.as_ref().unwrap();
                        lighting.draw_water(cb, scene, bounce, 0);
                    }
                });
            }
            picture
        };
        let points = |picture: Vec<[f32; 4]>| {
            // Behind the post, beside that, before it, where the floor mirrors the lamp, and
            // where that is seen before the floor.
            [
                (2.5, 10.3),
                (2.5, 15.0),
                (-3.0, 10.3),
                (-5.0, 8.33),
                (-7.5, 12.5),
            ]
            .map(|(x, away)| picture[floor(x, away)][0])
        };
        let look = |shadow, strength| points(look_by(false, shadow, strength, 0.0));
        let off = look(-1, [0.0; 4]);
        assert!(off.iter().all(|at| (at - 0.5).abs() < 1e-3), "{off:?}");
        let shadows = look(-1, [1.0, 0.0, 0.0, 0.0]);
        eprintln!("behind, beside, before, mirrored, through: {shadows:?}");
        assert!(shadows[0] < 0.3, "{shadows:?}");
        assert!(shadows[1..].iter().all(|&at| at > 0.495), "{shadows:?}");
        // Blocking a red lamp leaves the blue of the sky alone.
        sky.set([0.02, 0.02, 1.0]);
        colour.set([1.0, 0.0, 0.0]);
        let behind = look_by(false, -1, [1.0, 0.0, 0.0, 0.0], 0.0)[floor(2.5, 10.3)];
        assert!(
            behind[0] < 0.3 && (behind[2] - 0.5).abs() < 1e-3,
            "{behind:?}"
        );
        sky.set([0.02; 3]);
        colour.set([1.0; 3]);
        let sun = look(-1, [0.0, 1.0, 0.0, 0.0]);
        assert!(sun[0] < 0.47 && sun[1] > 0.495, "{sun:?}");
        // Neither lights up what the lamp does not reach.
        let shine = look(-1, [1.0, 0.0, 1.0, 0.0]);
        assert!(shine[3] > 0.55 && shine[0] < 0.32, "{shine:?}");
        let glow = look(-1, [1.0, 0.0, 0.0, 1.0]);
        assert!(glow[4] > 0.52 && glow[0] < 0.32, "{glow:?}");
        // Roblox drew this one's itself.
        assert!(look(1, [1.0, 0.0, 0.0, 0.0]).iter().all(|&at| at > 0.495));
        // The same by rays, through what the device kept of the post.
        if gpu.casts_rays() {
            let shadows = points(look_by(true, -1, [1.0, 0.0, 0.0, 0.0], 0.0));
            eprintln!("by rays: {shadows:?}");
            assert!(shadows[0] < 0.3, "{shadows:?}");
            assert!(shadows[1..].iter().all(|&at| at > 0.495), "{shadows:?}");
            // The sun's fades where it is looked for no farther, with no edge.
            let picture = look_by(true, -1, [0.0, 1.0, 0.0, 0.0], 0.0);
            let along: Vec<f32> = (10..60)
                .map(|x| picture[floor(x as f32 / 10.0, 10.3)][0])
                .collect();
            let darkest = along.iter().copied().fold(1.0, f32::min);
            let ends = along.iter().rposition(|at| *at < darkest + 0.02).unwrap();
            let step = along[ends..].windows(2).map(|two| two[1] - two[0]);
            let step = step.fold(0.0, f32::max);
            eprintln!("sun by rays: {along:.3?}");
            assert!(darkest < 0.47 && step < 0.04, "{step} {along:?}");
            // What the red post is lit by, it gives on to the floor before it.
            let picture = look_by(true, -1, [0.0; 4], 1.0);
            let around = |x: f32, away: f32| {
                let at = floor(x, away);
                let few: Vec<_> = (0..9).map(|i| picture[at + i % 3 + i / 3 * 640]).collect();
                let mean = |of: usize| few.iter().map(|c| c[of]).sum::<f32>() / 9.0;
                let apart = few
                    .iter()
                    .map(|c| (c[0] - mean(0)).abs())
                    .fold(0.0, f32::max);
                (mean(0), mean(1), apart)
            };
            let (near, far) = (around(0.0, 9.5), around(-9.0, 9.5));
            eprintln!("red, green, noise: before the post {near:?}, far from it {far:?}");
            assert!(near.0 > near.1 + 0.03, "{near:?}");
            assert!(
                (far.0 - far.1).abs() < 0.01 && (far.0 - 0.5).abs() < 0.03,
                "{far:?}"
            );
            assert!(near.2 < 0.02 && far.2 < 0.02, "{near:?} {far:?}");
            // By paths as well; and where all is as open as Roblox has it, nothing changes.
            paths.set(4);
            let by_paths = look_by(true, -1, [0.0; 4], 1.0);
            paths.set(0);
            let mean = |x: f32, away: f32, of: usize| {
                let at = floor(x, away);
                (0..9)
                    .map(|i| by_paths[at + i % 3 + i / 3 * 640][of])
                    .sum::<f32>()
                    / 9.0
            };
            let (near, far) = ([0, 1].map(|of| mean(0.0, 9.5, of)), mean(-9.0, 9.5, 0));
            eprintln!("by paths: red and green before the post {near:?}, far from it {far}");
            assert!(near[0] > near[1] + 0.03, "{near:?}");
            assert!((far - 0.5).abs() < 0.03, "{far}");
            // What moved by itself is known to have been elsewhere, and the floor to not have.
            let went = gpu.create_buffer(320 * 180 * 16).unwrap();
            let mut shade = None;
            let scene = crate::compute_pass::testing::TestScene::new(gpu, width, height);
            let colors = vec![[0.5, 0.5, 0.5, 1.0]; depths.len()];
            for beside in [0.0, 0.5, 0.0] {
                scene.run(&colors, &depths, |cb, scene| {
                    if shade.is_none() {
                        set_up(cb, scene, &mut shade, true);
                    }
                    let shade = shade.as_mut().unwrap();
                    let post = post_at(beside);
                    shade.rays = Some(gpu::rays::testing::drawn(gpu, cb, &post));
                    shade.bounce = 1.0;
                    shade.record(cb, scene, &camera, 0.0, [0.0; 4], Some(lit), 0.0);
                    let layers = vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1);
                    let region = vk::BufferImageCopy::default()
                        .image_subresource(layers)
                        .image_extent(vk::Extent3D {
                            width: 320,
                            height: 180,
                            depth: 1,
                        });
                    let image = shade.lighting.as_ref().unwrap().went.image;
                    let general = vk::ImageLayout::GENERAL;
                    barrier(&gpu.device, cb);
                    // SAFETY: a live image in that layout, and room for all of it.
                    unsafe {
                        gpu.device.cmd_copy_image_to_buffer(
                            cb,
                            image,
                            general,
                            went.buffer,
                            &[region],
                        )
                    };
                });
            }
            // SAFETY: a mapped buffer this long, which nothing writes to any more.
            let went =
                unsafe { std::slice::from_raw_parts(went.contents.cast::<[f32; 4]>(), 320 * 180) };
            let middle = went[134 * 320 + 160];
            let across = (0.5 / 320.0) + 0.5 * camera.fx / POST;
            eprintln!(
                "the post was at {middle:?}, beside it {:?}",
                went[134 * 320 + 40]
            );
            assert!(
                (middle[0] - across).abs() < 2e-3 && middle[3] == 1.0,
                "{middle:?}"
            );
            assert!((middle[2] - POST).abs() < 0.01, "{middle:?}");
            assert_eq!(went[134 * 320 + 40], [0.0; 4]);
            // Under a blue sky as well, the post takes only its part of that light away.
            sky.set([0.05, 0.05, 1.0]);
            let blue = look_by(true, -1, [0.0; 4], 1.0)[floor(0.0, 9.5)];
            sky.set([0.02; 3]);
            eprintln!("before the post under a blue sky: {blue:?}");
            assert!((0.33..0.5).contains(&blue[2]), "{blue:?}");
            // Where the middle of the post is to be seen in the floor, if that is polished.
            let seen = around(0.0, 7.69);
            for (rough, least, most) in [(0.1, 0.15, 0.5), (0.4, 0.05, 0.3), (0.9, -0.02, 0.02)] {
                polished.set(rough);
                let picture = look_by(true, -1, [0.0; 4], 1.0);
                let at = floor(0.0, 7.69);
                let few = (0..25).map(|i| picture[at + i % 5 + i / 5 * 640]);
                let (red, green) = few.fold((0.0, 0.0), |sum, c| (sum.0 + c[0], sum.1 + c[1]));
                let more = (red - green) / 25.0 - (seen.0 - seen.1);
                let beside = picture[floor(-9.0, 7.69)][0];
                eprintln!("rough {rough}: redder by {more}, beside it {beside}");
                assert!((least..most).contains(&more), "{rough}: {more}");
                assert!((beside - 0.5).abs() < 0.03, "{rough}: {beside}");
            }
            // Water shows it too, three tenths as bright from there, and nothing where
            // there is only the sky.
            wet.set(true);
            let picture = look_by(true, -1, [0.0; 4], 1.0);
            let dry = look_by(true, -1, [0.0; 4], 0.0)[0][0];
            let at = picture[floor(0.0, 7.69)];
            // One and a half up the post, which is where that is seen from there.
            let down = (3.5 / POST * camera.fy + 1.0) / 2.0 * height as f32;
            let post = picture[(down as u32 * width + width / 2) as usize];
            let beside = picture[floor(-9.0, 7.69)][0];
            eprintln!("in water: {at:?} of {post:?}, beside it {beside}");
            let mixed = |was: f32, is: f32| (was * was * 0.7 + is * is * 0.3).sqrt();
            assert!((at[0] - mixed(seen.0, post[0])).abs() < 0.03, "{at:?}");
            assert!((at[1] - mixed(seen.1, post[1])).abs() < 0.03, "{at:?}");
            assert!((beside - dry).abs() < 0.03, "{beside}");
        }
    }
}
