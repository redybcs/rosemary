//! The game's textures, not an inferred scene or camera. NGX parameter names
//! follow NVIDIA/DLSS v310.9.16 include/nvsdk_ngx_helpers{,_dlssd,_dlssg}_vk.h.

use super::super::{FORMAT, Resource, SUPER_SAMPLING, check, quality};
use super::*;
use crate::compute_pass::{self, ComputePass, barrier};
use crate::encoder::CommandBuffer;
use crate::gpu::GpuImage;
use crate::resource::Texture;

include!(concat!(env!("OUT_DIR"), "/metalfx.rs"));

const FRAME_GENERATION: i32 = 11;

#[derive(Clone, Copy)]
#[repr(C)]
struct Params {
    from: [u32; 2],
    to: [u32; 2],
    jitter: [f32; 2],
    mode: u32,
}

pub(super) struct State {
    gpu: &'static Gpu,
    kind: Kind,
    ngx: Option<Ngx>,
    // Depth direction is a creation flag, but MetalFX can change it each frame.
    features: [*mut c_void; 2],
    pub(super) previous_depth: Option<bool>,
    pub(super) failed: bool,
    fsr: Option<ComputePass<Params>>,
    converted: Option<GpuImage>,
}

impl Drop for State {
    fn drop(&mut self) {
        // Every command buffer keeps its scaler alive through completion.
        if let Some(ngx) = &self.ngx {
            for feature in self.features {
                if !feature.is_null() {
                    // SAFETY: our live NGX handle, no longer in flight.
                    unsafe { (ngx.driver.release)(feature) };
                }
            }
        }
        if let Some(image) = self.converted.take() {
            self.gpu.destroy_image(image);
        }
    }
}

impl Held {
    fn image(
        &self,
        command: &mut CommandBuffer,
        format: u64,
        size: [u32; 2],
        output: bool,
    ) -> Result<&GpuImage, String> {
        if !object::is_kind(self.0, c"RosemaryMTLTexture") {
            return Err("missing texture".into());
        }
        // SAFETY: the property holds this texture, and the command takes a
        // separate reference so the game can replace it after encoding.
        let t = unsafe { object::body_ref::<Texture>(self.0) };
        let image = &t.image;
        if !ptr::eq(t.gpu, command.gpu)
            || t.descriptor.pixel_format != format
            || t.descriptor.texture_type != 2
            || image.samples != vk::SampleCountFlags::TYPE_1
            || image.level_extent(image.base_level) != [size[0], size[1], 1]
            || image.view == vk::ImageView::null()
            || gpu::is_integer(image.format)
            || gpu::shader_aspect(format) == vk::ImageAspectFlags::STENCIL
            || (!output && !image.usage.contains(vk::ImageUsageFlags::SAMPLED))
        {
            return Err(format!("expected a {size:?} texture of format {format}"));
        }
        command.retain(self.0);
        if output {
            command.note_surface_write(self.0);
        } else {
            command.note_surface_use(self.0);
        }
        Ok(image)
    }
}

impl State {
    pub(super) fn new(gpu: &'static Gpu, kind: Kind, p: &Properties) -> Result<Self, String> {
        let ngx = match kind {
            Spatial => None,
            Temporal if !gpu.dlss => None,
            Temporal => kind.ngx(gpu).ok(),
            _ => Some(kind.ngx(gpu)?),
        };
        let fsr = if ngx.is_none() && (kind == Spatial || p.synchronous) {
            Some(ComputePass::for_textures(gpu, METALFX)?)
        } else {
            None
        };
        Ok(Self {
            gpu,
            kind,
            ngx,
            features: [ptr::null_mut(); 2],
            previous_depth: None,
            failed: false,
            fsr,
            converted: None,
        })
    }

    pub(super) fn record(
        &mut self,
        command: &mut CommandBuffer,
        p: &Properties,
    ) -> Result<(), String> {
        if !ptr::eq(self.gpu, command.gpu)
            || !(1..=p.width).contains(&p.content_width)
            || !(1..=p.height).contains(&p.content_height)
            || !p.jitter_x.is_finite()
            || !p.jitter_y.is_finite()
        {
            return Err("invalid device, input content size or jitter".into());
        }
        let input = [p.width as u32, p.height as u32];
        let size = [p.out_width as u32, p.out_height as u32];
        let content = [p.content_width as u32, p.content_height as u32];
        let color_size = if self.kind == Interpolated {
            size
        } else {
            input
        };
        let color = p.color.image(command, p.color_format, color_size, false)?;
        let destination = p.output.image(command, p.output_format, size, true)?;
        if color.image == destination.image {
            return Err("input and output alias".into());
        }
        let cb = command.command_buffer;
        let device = &self.gpu.device;
        barrier(device, cb);
        // DLSS-G requires the backbuffer's format. EASU writes RGBA16Float.
        let format = if self.kind == Interpolated {
            color.format
        } else {
            FORMAT
        };
        let direct = destination.format == format
            && destination.base_level == 0
            && destination.levels == 1
            && destination.usage.contains(vk::ImageUsageFlags::STORAGE);
        let output = if direct {
            destination
        } else {
            if self.converted.is_none() {
                let image = compute_pass::image(self.gpu, format, size[0], size[1])?;
                self.converted = Some(image);
            }
            self.converted.as_ref().expect("conversion image")
        };
        let mut scaled = false;
        if let Some(ngx) = self.ngx.as_ref().filter(|_| !self.failed) {
            let feature = &mut self.features[usize::from(p.reversed)];
            let reset = p.reset || self.previous_depth != Some(p.reversed);
            let result = ngx.scale(
                command, self.kind, p, feature, color, output, input, content, reset,
            );
            match result {
                Ok(()) => {
                    self.previous_depth = Some(p.reversed);
                    scaled = true;
                }
                Err(reason) if self.kind == Temporal => {
                    gpu::report(format!("MetalFX falling back to FSR 1: {reason}"));
                    self.failed = true;
                    barrier(device, cb);
                }
                Err(reason) => return Err(reason),
            }
        }
        if !scaled {
            if self.fsr.is_none() {
                self.fsr = Some(ComputePass::for_textures(self.gpu, METALFX)?);
            }
            let params = Params {
                from: content,
                to: size,
                jitter: [p.jitter_x, p.jitter_y],
                mode: match (self.kind, p.color_format) {
                    (Temporal, 92 | 115 | 125) => 2,
                    (_, 71 | 81) => 1, // Sampling sRGB already converted it to linear.
                    _ => p.mode as u32,
                },
            };
            self.fsr
                .as_ref()
                .expect("FSR pipeline")
                .scale(command, params, color, output)?;
        }
        barrier(device, cb);
        if !direct {
            let layers = vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(1);
            let offsets = [
                vk::Offset3D::default(),
                vk::Offset3D {
                    x: size[0] as i32,
                    y: size[1] as i32,
                    z: 1,
                },
            ];
            let region = vk::ImageBlit::default()
                .src_subresource(layers)
                .src_offsets(offsets)
                .dst_subresource(
                    layers
                        .mip_level(destination.base_level)
                        .base_array_layer(destination.base_layer),
                )
                .dst_offsets(offsets);
            let general = vk::ImageLayout::GENERAL;
            // SAFETY: single-sample color images of matching size in GENERAL.
            unsafe {
                device.cmd_blit_image(
                    cb,
                    output.image,
                    general,
                    destination.image,
                    general,
                    &[region],
                    vk::Filter::NEAREST,
                )
            };
            barrier(device, cb);
        }
        Ok(())
    }
}

impl Ngx {
    fn make_effect(
        &self,
        command: &CommandBuffer,
        kind: Kind,
        p: &Properties,
        feature: &mut *mut c_void,
    ) -> Result<(), String> {
        self.set_unsigned(c"CreationNodeMask", 1);
        self.set_unsigned(c"VisibilityNodeMask", 1);
        let id = if kind == Interpolated {
            self.set_unsigned(c"Width", p.out_width as u32);
            self.set_unsigned(c"Height", p.out_height as u32);
            self.set_unsigned(
                c"DLSSG.BackbufferFormat",
                gpu::pixel_format(p.color_format).as_raw() as u32,
            );
            self.set_unsigned(
                c"DLSSG.UserInterfaceRecompositionEnabled",
                u32::from(p.ui_format != 0),
            );
            FRAME_GENERATION
        } else {
            self.set_unsigned(c"Width", p.width as u32);
            self.set_unsigned(c"Height", p.height as u32);
            self.set_unsigned(c"OutWidth", p.out_width as u32);
            self.set_unsigned(c"OutHeight", p.out_height as u32);
            self.set_int(
                c"PerfQualityValue",
                quality(p.width as f32 / p.out_width as f32),
            );
            // Preset K keeps still, fine detail at 2x where M blurs it.
            if kind == Temporal {
                self.set_unsigned(c"DLSS.Hint.Render.Preset.Performance", 11);
            }
            // HDR, render-resolution motion, reversed depth, auto exposure.
            let flags = i32::from(matches!(p.color_format, 92 | 115 | 125))
                | 2
                | (i32::from(p.reversed) << 3)
                | (i32::from(p.auto_exposure) << 6);
            self.set_int(c"DLSS.Feature.Create.Flags", flags);
            if kind == Denoised {
                self.reconstruct(false)
            } else {
                SUPER_SAMPLING
            }
        };
        // SAFETY: the device and recording command buffer are live, as are the parameters.
        check("creating MetalFX DLSS feature", unsafe {
            (self.driver.create)(
                command.gpu.device.handle(),
                command.command_buffer,
                id,
                self.parameters,
                feature,
            )
        })
    }

    fn scale(
        &self,
        command: &mut CommandBuffer,
        kind: Kind,
        p: &Properties,
        feature: &mut *mut c_void,
        color: &GpuImage,
        output: &GpuImage,
        input: [u32; 2],
        content: [u32; 2],
        reset: bool,
    ) -> Result<(), String> {
        let depth = Resource::new(p.depth.image(command, p.depth_format, input, false)?, false);
        let motion = Resource::new(
            p.motion.image(command, p.motion_format, input, false)?,
            false,
        );
        let color = Resource::new(color, false);
        let output = Resource::new(output, true);
        if feature.is_null() {
            self.make_effect(command, kind, p, feature)?;
        }
        let mut input_texture = |t: &Held, format, size| {
            t.image(command, format, size, false)
                .map(|i| Resource::new(i, false))
        };
        let exposure = (!p.auto_exposure && !p.exposure.0.is_null())
            .then(|| input_texture(&p.exposure, 25, [1, 1]))
            .transpose()?;
        let reactive = p
            .reactive_enabled
            .then(|| input_texture(&p.reactive, p.reactive_format, input))
            .transpose()?;
        let guides = if kind == Denoised {
            Some([
                input_texture(&p.diffuse, p.diffuse_format, input)?,
                input_texture(&p.specular, p.specular_format, input)?,
                input_texture(&p.normal, p.normal_format, input)?,
                input_texture(&p.roughness, p.roughness_format, input)?,
            ])
        } else {
            None
        };
        let distance = p
            .distance_enabled
            .then(|| input_texture(&p.distance, p.distance_format, input))
            .transpose()?;
        let strength = p
            .strength_enabled
            .then(|| input_texture(&p.strength, p.strength_format, input))
            .transpose()?;
        let overlay = p
            .overlay_enabled
            .then(|| input_texture(&p.overlay, p.overlay_format, input))
            .transpose()?;
        let ui = (!p.ui.0.is_null())
            .then(|| input_texture(&p.ui, p.ui_format, [output.width, output.height]))
            .transpose()?;
        let optional = |name: &CStr, value: &Option<Resource>| {
            self.set_pointer(
                name,
                value
                    .as_ref()
                    .map_or(ptr::null(), |v| ptr::from_ref(v).cast()),
            );
        };
        let projection;
        let inverse;
        if kind == Interpolated {
            // MetalFX supplies the projection parameters, and the motion
            // texture already includes the camera's movement.
            if !(p.aspect > 0.0 && p.fov > 0.0 && p.fov < 180.0 && p.near > 0.0 && p.far > p.near) {
                return Err("invalid frame interpolator projection".into());
            }
            let y = (0.5 * p.fov.to_radians()).tan().recip();
            let x = y / p.aspect;
            let ratio = p.near / p.far;
            let scale = (1.0 - ratio).recip();
            let (z, w) = if p.reversed {
                (-ratio * scale, p.near * scale)
            } else {
                (scale, -p.near * scale)
            };
            projection = [
                [x, 0., 0., 0.],
                [0., y, 0., 0.],
                [0., 0., z, 1.],
                [0., 0., w, 0.],
            ];
            inverse = [
                [1. / x, 0., 0., 0.],
                [0., 1. / y, 0., 0.],
                [0., 0., 0., 1. / w],
                [0., 0., 1., -z / w],
            ];
            const IDENTITY: [[f32; 4]; 4] = [
                [1., 0., 0., 0.],
                [0., 1., 0., 0.],
                [0., 0., 1., 0.],
                [0., 0., 0., 1.],
            ];
            self.set_pointer(c"DLSSG.CameraViewToClip", projection.as_ptr().cast());
            self.set_pointer(c"DLSSG.ClipToCameraView", inverse.as_ptr().cast());
            self.set_pointer(c"DLSSG.ClipToLensClip", IDENTITY.as_ptr().cast());
            self.set_pointer(c"DLSSG.ClipToPrevClip", IDENTITY.as_ptr().cast());
            self.set_pointer(c"DLSSG.PrevClipToClip", IDENTITY.as_ptr().cast());
            self.set_float(c"DLSSG.CameraRightX", 1.0);
            self.set_float(c"DLSSG.CameraUpY", 1.0);
            self.set_float(c"DLSSG.CameraFwdZ", 1.0);
            // DLSS-G keeps its own previous backbuffer, unlike MetalFX.
            self.set_resource(c"DLSSG.Backbuffer", &color);
            self.set_resource(c"DLSSG.Depth", &depth);
            self.set_resource(c"DLSSG.MVecs", &motion);
            self.set_resource(c"DLSSG.OutputInterpolated", &output);
            optional(c"DLSSG.UI", &ui);
            self.set_pointer(
                c"DLSSG.HUDLess",
                if p.composited {
                    ptr::null()
                } else {
                    ptr::from_ref(&color).cast()
                },
            );
            self.set_unsigned(c"DLSSG.MultiFrameCount", 1);
            self.set_unsigned(c"DLSSG.MultiFrameIndex", 1);
            self.set_unsigned(c"DLSSG.DepthInverted", u32::from(p.reversed));
            self.set_unsigned(c"DLSSG.CameraMotionIncluded", 1);
            self.set_unsigned(c"DLSSG.Reset", u32::from(reset));
            self.set_unsigned(c"DLSSG.BackbufferSubrectWidth", output.width);
            self.set_unsigned(c"DLSSG.BackbufferSubrectHeight", output.height);
            self.set_unsigned(c"DLSSG.OutputInterpolatedSubrectWidth", output.width);
            self.set_unsigned(c"DLSSG.OutputInterpolatedSubrectHeight", output.height);
            self.set_unsigned(
                c"DLSSG.ColorBuffersHDR",
                u32::from(matches!(p.color_format, 92 | 115 | 125)),
            );
            self.set_unsigned(c"DLSSG.DepthSubrectWidth", input[0]);
            self.set_unsigned(c"DLSSG.DepthSubrectHeight", input[1]);
            self.set_unsigned(c"DLSSG.MVecsSubrectWidth", input[0]);
            self.set_unsigned(c"DLSSG.MVecsSubrectHeight", input[1]);
            self.set_float(c"DLSSG.MvecScaleX", p.scale_x / input[0] as f32);
            self.set_float(c"DLSSG.MvecScaleY", p.scale_y / input[1] as f32);
            self.set_float(c"DLSSG.JitterOffsetX", p.jitter_x);
            self.set_float(c"DLSSG.JitterOffsetY", p.jitter_y);
            self.set_float(c"DLSSG.CameraNear", p.near);
            self.set_float(c"DLSSG.CameraFar", p.far);
            self.set_float(c"DLSSG.CameraFOV", p.fov.to_radians());
            self.set_float(c"DLSSG.CameraAspectRatio", p.aspect);
        } else {
            self.set_resource(c"Color", &color);
            self.set_resource(c"Output", &output);
            self.set_resource(c"Depth", &depth);
            self.set_resource(c"MotionVectors", &motion);
            optional(c"ExposureTexture", &exposure);
            optional(c"DLSS.Input.Bias.Current.Color.Mask", &reactive);
            self.set_float(c"DLSS.Pre.Exposure", p.pre_exposure);
            self.set_float(c"DLSS.Exposure.Scale", 1.0);
            self.set_float(c"Jitter.Offset.X", p.jitter_x);
            self.set_float(c"Jitter.Offset.Y", p.jitter_y);
            self.set_float(c"MV.Scale.X", p.scale_x);
            self.set_float(c"MV.Scale.Y", p.scale_y);
            self.set_int(c"Reset", i32::from(reset));
            self.set_unsigned(c"DLSS.Render.Subrect.Dimensions.Width", content[0]);
            self.set_unsigned(c"DLSS.Render.Subrect.Dimensions.Height", content[1]);
            if let Some([diffuse, specular, normal, roughness]) = &guides {
                self.set_resource(c"DLSS.Input.DiffuseAlbedo", diffuse);
                self.set_resource(c"DLSS.Input.SpecularAlbedo", specular);
                self.set_resource(c"GBuffer.Normals", normal);
                self.set_resource(c"GBuffer.Roughness", roughness);
                optional(c"DLSSD.SpecularHitDistance", &distance);
                optional(c"DLSSD.ResponsivityMask", &strength);
                optional(c"DLSS.TransparencyLayer", &overlay);
                self.set_pointer(c"WorldToViewMatrix", p.world_to_view.0.as_ptr().cast());
                self.set_pointer(c"ViewToClipMatrix", p.view_to_clip.0.as_ptr().cast());
            }
        }
        // SAFETY: the resource descriptors above outlive evaluation, the
        // command buffer retains the images and feature until completion.
        check("evaluating MetalFX DLSS feature", unsafe {
            (self.driver.evaluate)(
                command.command_buffer,
                *feature,
                self.parameters,
                ptr::null(),
            )
        })
    }
}
