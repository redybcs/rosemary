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

use std::sync::Mutex;

use ash::vk;
use static_init::dynamic;

use crate::compute_pass::{self, Binding, ComputePass, barrier, image};
use crate::gpu::{self, Gpu, GpuBuffer, GpuImage};
use crate::latewarp::{Camera, Scene};

mod data {
    include!(concat!(env!("OUT_DIR"), "/shade.rs"));
}
mod lamps {
    include!(concat!(env!("OUT_DIR"), "/lamps.rs"));
}
mod vertex {
    include!(concat!(env!("OUT_DIR"), "/shade_vert.rs"));
}
mod shine {
    include!(concat!(env!("OUT_DIR"), "/shine_frag.rs"));
}
mod smooth {
    include!(concat!(env!("OUT_DIR"), "/smooth_frag.rs"));
}
mod fragment {
    include!(concat!(env!("OUT_DIR"), "/shade_frag.rs"));
}

/// How strong, up to one; nothing by default.
fn strength(name: &str) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<f32>().ok())
        .filter(|strength| strength.is_finite())
        .map_or(0.0, |strength| strength.clamp(0.0, 1.0))
}

#[dynamic]
static CORNERS: f32 = strength("ROSEMARY_CORNER_SHADOWS");
#[dynamic]
static LAMPS: f32 = strength("ROSEMARY_LAMP_SHADOWS");
#[dynamic]
static SUN: f32 = strength("ROSEMARY_SUN_SHADOWS");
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
    none: [GpuImage; 2],
    shine: vk::Pipeline,
    fresh: bool,
}

impl Lighting {
    fn new(
        gpu: &'static Gpu,
        shade: &Shade,
        textures: [objc::object::Id; 3],
        [parts, list, light]: [Option<vk::ImageView>; 3],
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
            Binding::Image(&shade.small),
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
        let pass = ComputePass::new(gpu, lamps::LAMPS, &bindings)?;
        let shader = (shine::SHINE_FRAG, "shine.frag");
        let shine = over_all(gpu, pass.shared().0, shade.format, shader, false)?;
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
            none: [none, nowhere],
            shine,
            fresh: true,
        })
    }

    /// Once nothing uses it any more.
    fn destroy(self) {
        self.gpu.destroy_buffer(self.frame);
        for image in [self.brightest, self.glow, self.facing]
            .into_iter()
            .chain(self.none)
        {
            self.gpu.destroy_image(image);
        }
        // SAFETY: nothing uses it any more.
        unsafe { self.gpu.device.destroy_pipeline(self.shine, None) };
        for texture in self.textures {
            objc::arc::release(texture as objc::object::Id);
        }
    }

    fn record(
        &mut self,
        cb: vk::CommandBuffer,
        lit: &Lit,
        (width, height): (u32, u32),
        strength: [f32; 4],
    ) {
        let device = &self.gpu.device;
        if std::mem::take(&mut self.fresh) {
            let [none, nowhere] = &self.none;
            let images = [&self.brightest, &self.glow, &self.facing, none, nowhere];
            compute_pass::initialize(device, cb, &images);
            for image in [none, nowhere] {
                let (layout, zero) = (vk::ImageLayout::GENERAL, vk::ClearColorValue::default());
                let all = [compute_pass::WHOLE_COLOR];
                // SAFETY: a live image in that layout, outside a render pass.
                unsafe { device.cmd_clear_color_image(cb, image.image, layout, &zero, &all) };
            }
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
        let params = LampParams {
            strength,
            size: [width, height],
        };
        self.pass
            .dispatch(cb, params, width.div_ceil(2), height.div_ceil(2));
        barrier(device, cb);
    }

    /// Draw what is brighter over `scene`, once that is darkened and copied.
    fn shine(&self, cb: vk::CommandBuffer, scene: Scene, strength: [f32; 4]) {
        let device = &self.gpu.device;
        let size = (scene.width, scene.height);
        let params = LampParams {
            strength,
            size: [size.0, size.1],
        };
        self.pass.push(cb, params);
        draw_over(device, cb, scene, self.shine, self.pass.shared());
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

/// Draw one triangle over all of `scene` with `pipeline`, whose constants were pushed.
fn draw_over(
    device: &ash::Device,
    cb: vk::CommandBuffer,
    scene: Scene,
    pipeline: vk::Pipeline,
    (layout, set): (vk::PipelineLayout, vk::DescriptorSet),
) {
    let (width, height) = (scene.width, scene.height);
    let area = vk::Rect2D::default().extent(vk::Extent2D { width, height });
    let colors = [vk::RenderingAttachmentInfo::default()
        .image_view(scene.color_view)
        .image_layout(vk::ImageLayout::GENERAL)
        .load_op(vk::AttachmentLoadOp::LOAD)
        .store_op(vk::AttachmentStoreOp::STORE)];
    let rendering = vk::RenderingInfo::default()
        .render_area(area)
        .layer_count(1)
        .color_attachments(&colors);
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
    lighting: Option<Lighting>,
    fresh: bool,
}

// SAFETY: the handles are the device's, and only used under `SHADE`'s lock.
unsafe impl Send for Shade {}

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
        let format_open = vk::Format::R16G16_SFLOAT;
        let open = image(gpu, format_open, half.0, half.1)?;
        let even = image(gpu, format_open, half.0, half.1)?;
        let small = image(gpu, vk::Format::R32_SFLOAT, half.0, half.1)?;
        let before = compute_pass::texture(gpu, scene.color_format, width, height)?;
        let info = vk::ImageViewCreateInfo::default()
            .image(scene.depth)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(scene.depth_format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: the image is live, and shaders may read it.
        let depth = unsafe { gpu.device.create_image_view(&info, None) }
            .map_err(|error| format!("a view of the scene's depth: {error:?}"))?;
        let bindings = [
            Binding::Texture(depth),
            Binding::Image(&open),
            Binding::Image(&even),
            Binding::Image(&small),
            Binding::Texture(before.view),
        ];
        let find = ComputePass::new(gpu, data::SHADE, &bindings)?;
        let shader = (fragment::SHADE_FRAG, "shade.frag");
        let darken = over_all(gpu, find.shared().0, scene.color_format, shader, true)?;
        let shader = (smooth::SMOOTH_FRAG, "smooth.frag");
        let smooth = over_all(gpu, find.shared().0, scene.color_format, shader, false)?;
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
            lighting: None,
            fresh: true,
        })
    }

    fn destroy(self) {
        // A resize, never a frame.
        self.gpu.wait_queue_idle();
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
        if std::mem::take(&mut self.fresh) {
            let images = [&self.small, &self.open, &self.even, &self.before];
            compute_pass::initialize(device, cb, &images);
        }
        let mut params = Params {
            lens: [camera.fx, camera.fy, camera.near, corners],
            size: [width, height],
            stage: 0,
        };
        barrier(device, cb);
        let shades = corners > 0.0 || lit.is_some();
        for stage in 0..if shades { 3 } else { 0 } {
            params.stage = stage;
            self.find
                .dispatch(cb, params, width.div_ceil(2), height.div_ceil(2));
            barrier(device, cb);
            if stage == 1
                && let Some((lamps, lit)) = self.lighting.as_mut().zip(lit)
            {
                lamps.record(cb, &lit, self.size, strength);
            }
        }
        if shades {
            draw_over(device, cb, scene, self.darken, self.find.shared());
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
            draw_over(device, cb, scene, self.smooth, self.find.shared());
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

/// A pipeline that draws over all of a picture of `format` by `shader`, or multiplies it
/// by what that says.
fn over_all(
    gpu: &Gpu,
    layout: vk::PipelineLayout,
    format: vk::Format,
    (fragment, name): (&[u8], &str),
    multiplies: bool,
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
        .blend_enable(multiplies)
        .src_color_blend_factor(vk::BlendFactor::DST_COLOR)
        .dst_color_blend_factor(vk::BlendFactor::ZERO)
        .color_write_mask(
            vk::ColorComponentFlags::R | vk::ColorComponentFlags::G | vk::ColorComponentFlags::B,
        )];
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

/// `None` once it failed.
static SHADE: Mutex<Option<Option<Shade>>> = Mutex::new(None);

/// Shade `scene`, whose pass has just ended on `cb`.
/// `lit` is by which lamps, if any of its draws was.
pub(crate) fn record(
    gpu: &'static Gpu,
    cb: vk::CommandBuffer,
    scene: Scene,
    camera: &Camera,
    lit: Option<Lit>,
) {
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
        old.destroy();
    }
    let made = shade.get_or_insert_with(|| {
        Shade::new(gpu, scene)
            .inspect_err(|reason| {
                gpu::report_once(format!("Shading and smooth edges off: {reason}"))
            })
            .ok()
    });
    if let Some(shade) = made {
        if let Some(lit) = &lit {
            let textures = lit.textures();
            // Without lamps for a while, it says so by there being none in the list.
            let same = |made: &Lighting| {
                let of = textures.map(|texture| texture as usize);
                made.textures == of || lit.lamps.is_none() && made.textures[2] == of[2]
            };
            if !shade.lighting.as_ref().is_some_and(same) {
                if let Some(old) = shade.lighting.take() {
                    // A setting changed, never a frame.
                    gpu.wait_queue_idle();
                    old.destroy();
                }
                // SAFETY: textures of this crate's, which the command buffer keeps for now.
                let views = textures.map(|texture| unsafe {
                    (!texture.is_null()).then(|| {
                        crate::object::body_ref::<crate::resource::Texture>(texture)
                            .image
                            .view
                    })
                });
                shade.lighting = Lighting::new(gpu, shade, textures, views)
                    .inspect_err(|reason| {
                        gpu::report_once(format!("Lamps, sun, shine and glow off: {reason}"))
                    })
                    .ok();
            }
        }
        let strength = [*LAMPS, *SUN, *SHINE, *GLOW];
        // Nor is there anything to find but what the sun does not reach.
        let lit = lit.filter(|lit| lit.lamps.is_some() || strength[1] > 0.0);
        let strength = match lit {
            Some(Lit { lamps: None, .. }) => [0.0, strength[1], 0.0, 0.0],
            _ => strength,
        };
        shade.record(cb, scene, camera, *CORNERS, strength, lit, *SMOOTH);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A striped wall whose top is a little aslant, before the sky.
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

    /// A floor with a post on it, and a lamp to the left of that.
    #[test]
    fn behind_a_post_a_lamp_without_a_shadow_has_one() {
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
        const POST: f32 = 10.0;
        let depths: Vec<_> = (0..width * height)
            .map(|i| {
                let ndc = |at: u32, of: u32| (at as f32 + 0.5) / of as f32 * 2.0 - 1.0;
                let across = ndc(i % width, width) / camera.fx;
                let up = -ndc(i / width, height) / camera.fy;
                let on_post =
                    (across * POST).abs() < 1.0 && (0.0..3.0).contains(&(5.0 + up * POST));
                match up {
                    _ if on_post => camera.near / POST,
                    up if up < 0.0 => camera.near * up / -5.0,
                    _ => 0.0,
                }
            })
            .collect();
        let floor = |x: f32, away: f32| {
            let across = (x / away * camera.fx + 1.0) / 2.0 * width as f32;
            let down = (5.0 / away * camera.fy + 1.0) / 2.0 * height as f32;
            (down as u32 * width + across as u32) as usize
        };
        let colors = vec![[0.5, 0.5, 0.5, 1.0]; depths.len()];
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
        let look = |shadow: i32, strength: [f32; 4]| {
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
            told[80..84].fill(1.0);
            for at in 0..4 {
                told[32 + at * 4..36 + at * 4].copy_from_slice(&camera.axis(at));
            }
            told[51 * 4 + 3] = 1000.0;
            told[52 * 4 + 1] = 1.0;
            told[57 * 4 + 2] = -1.0;
            told[32 * 4..32 * 4 + 3].fill(0.02);
            // A sun as bright, from the left and above.
            told[15 * 4..15 * 4 + 3].fill(strength[1]);
            told[16 * 4..16 * 4 + 3].copy_from_slice(&[0.8, -0.6, 0.0]);
            // Thirty studs of reach, white.
            let lamp = &mut told[248..268];
            lamp[..4].copy_from_slice(&[-6.0, 1.0, -POST, 30000.7]);
            lamp[4..7].fill(1.0);
            lamp[7] = f32::from_bits(shadow as u32);
            let scene = crate::compute_pass::testing::TestScene::new(gpu, width, height);
            // Kept until the work is done.
            let mut shade = None;
            let picture = scene.run(&colors, &depths, |cb, scene| {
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
                let views = textures.each_ref().map(|image| Some(image.view));
                let none = [std::ptr::null_mut(); 3];
                shade.lighting = Some(Lighting::new(gpu, shade, none, views).unwrap());
                let lit = Lit {
                    globals: (lamps.buffer, 0),
                    light: none[0],
                    lamps: Some(Lamps {
                        list: (lamps.buffer, GLOBALS_BYTES),
                        textures: [none[0]; 2],
                    }),
                };
                shade.record(cb, scene, &camera, 0.0, strength, Some(lit), 0.0);
            });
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
        let off = look(-1, [0.0; 4]);
        assert!(off.iter().all(|at| (at - 0.5).abs() < 1e-3), "{off:?}");
        let shadows = look(-1, [1.0, 0.0, 0.0, 0.0]);
        eprintln!("behind, beside, before, mirrored, through: {shadows:?}");
        assert!(shadows[0] < 0.3, "{shadows:?}");
        assert!(shadows[1..].iter().all(|&at| at > 0.495), "{shadows:?}");
        let sun = look(-1, [0.0, 1.0, 0.0, 0.0]);
        assert!(sun[0] < 0.47 && sun[1] > 0.495, "{sun:?}");
        // Neither lights up what the lamp does not reach.
        let shine = look(-1, [1.0, 0.0, 1.0, 0.0]);
        assert!(shine[3] > 0.55 && shine[0] < 0.32, "{shine:?}");
        let glow = look(-1, [1.0, 0.0, 0.0, 1.0]);
        assert!(glow[4] > 0.52 && glow[0] < 0.32, "{glow:?}");
        // Roblox drew this one's itself.
        assert!(look(1, [1.0, 0.0, 0.0, 0.0]).iter().all(|&at| at > 0.495));
    }
}
