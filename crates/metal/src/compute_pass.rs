//! What the passes Rosemary adds between a program's own share: a compute
//! pipeline with one descriptor set, and the copies in and out of a scene.

use ash::vk;

use crate::gpu::{self, Gpu, GpuBuffer, GpuImage, ImageDescription};

const EVERYTHING: vk::AccessFlags = vk::AccessFlags::from_raw(
    vk::AccessFlags::MEMORY_READ.as_raw() | vk::AccessFlags::MEMORY_WRITE.as_raw(),
);
/// The stages push constants go to.
pub(crate) const PUSHED: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::COMPUTE.as_raw() | vk::ShaderStageFlags::FRAGMENT.as_raw(),
);
pub(crate) const WHOLE_COLOR: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};

/// What a shader's binding is given.
pub(crate) enum Binding<'a> {
    Image(&'a GpuImage),
    Buffer(&'a GpuBuffer),
    /// Only read, as a texture.
    Texture(vk::ImageView),
    Rays(vk::AccelerationStructureKHR),
}

impl Binding<'_> {
    fn kind(&self) -> vk::DescriptorType {
        match self {
            Self::Image(_) => vk::DescriptorType::STORAGE_IMAGE,
            Self::Buffer(_) => vk::DescriptorType::STORAGE_BUFFER,
            Self::Texture(_) => vk::DescriptorType::SAMPLED_IMAGE,
            Self::Rays(_) => vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
        }
    }
}

/// A compute pipeline over `P` push constants, and its bindings in order; without a
/// shader, only what other pipelines need to run over those.
pub(crate) struct ComputePass<P> {
    device: ash::Device,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    params: std::marker::PhantomData<P>,
}

impl<P: Copy> ComputePass<P> {
    pub(crate) fn new(gpu: &Gpu, spirv: &[u8], bindings: &[Binding]) -> Result<Self, String> {
        Self::make(
            gpu,
            spirv,
            bindings.iter().map(Binding::kind),
            Some(bindings),
        )
    }

    fn make(
        gpu: &Gpu,
        spirv: &[u8],
        kinds: impl Iterator<Item = vk::DescriptorType>,
        fixed: Option<&[Binding]>,
    ) -> Result<Self, String> {
        let device = &gpu.device;
        let fail = |what: &str, error: vk::Result| format!("{what}: {error:?}");
        let pushed = std::mem::size_of::<P>() as u32;
        if gpu.limits.max_push_constants_size < pushed {
            return Err(format!(
                "the device holds {} bytes of push constants of the {pushed} needed",
                gpu.limits.max_push_constants_size
            ));
        }
        let slots: Vec<_> = kinds
            .enumerate()
            .map(|(index, kind)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(index as u32)
                    .descriptor_type(kind)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::FRAGMENT)
            })
            .collect();
        // SAFETY: well-formed create infos on this live device, here and below.
        let set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&slots),
                None,
            )
        }
        .map_err(|e| fail("descriptor set layout", e))?;
        let push = [vk::PushConstantRange::default()
            .stage_flags(PUSHED)
            .size(pushed)];
        let set_layouts = [set_layout];
        let layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&push),
                None,
            )
        }
        .map_err(|e| fail("pipeline layout", e))?;
        let pipeline = |spirv: &[u8]| {
            let words =
                ash::util::read_spv(&mut std::io::Cursor::new(spirv)).map_err(|e| e.to_string())?;
            let module = unsafe {
                device
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
            }
            .map_err(|e| fail("shader module", e))?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let info = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout)];
            let made =
                unsafe { device.create_compute_pipelines(gpu.pipeline_cache(), &info, None) };
            unsafe { device.destroy_shader_module(module, None) };
            made.map(|pipelines| pipelines[0])
                .map_err(|(_, e)| fail("pipeline", e))
        };
        let pipeline = match spirv.is_empty() {
            true => vk::Pipeline::null(),
            false => pipeline(spirv)?,
        };
        let mut pass = Self {
            device: device.clone(),
            pipeline,
            layout,
            set_layout,
            pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
            params: std::marker::PhantomData,
        };
        let Some(bindings) = fixed else {
            return Ok(pass);
        };
        let sizes: Vec<_> = slots
            .iter()
            .map(|slot| vk::DescriptorPoolSize {
                ty: slot.descriptor_type,
                descriptor_count: 1,
            })
            .collect();
        pass.pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )
        }
        .map_err(|e| fail("descriptor pool", e))?;
        // SAFETY: a pool with room for exactly this set.
        pass.set = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pass.pool)
                    .set_layouts(&set_layouts),
            )
        }
        .map_err(|e| fail("descriptor set", e))?[0];
        pass.bind(pass.set, bindings);
        Ok(pass)
    }

    fn bind(&self, set: vk::DescriptorSet, bindings: &[Binding]) {
        for (index, binding) in bindings.iter().enumerate() {
            let write = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(index as u32)
                .descriptor_type(binding.kind());
            let (images, buffers, structures);
            let mut rays;
            let write = match binding {
                Binding::Image(image) => {
                    images = [vk::DescriptorImageInfo::default()
                        .image_view(image.view)
                        .image_layout(vk::ImageLayout::GENERAL)];
                    write.image_info(&images)
                }
                Binding::Texture(view) => {
                    images = [vk::DescriptorImageInfo::default()
                        .image_view(*view)
                        .image_layout(vk::ImageLayout::GENERAL)];
                    write.image_info(&images)
                }
                Binding::Buffer(buffer) => {
                    buffers = [vk::DescriptorBufferInfo::default()
                        .buffer(buffer.buffer)
                        .range(vk::WHOLE_SIZE)];
                    write.buffer_info(&buffers)
                }
                Binding::Rays(structure) => {
                    structures = [*structure];
                    rays = vk::WriteDescriptorSetAccelerationStructureKHR::default()
                        .acceleration_structures(&structures);
                    write.descriptor_count(1).push_next(&mut rays)
                }
            };
            // SAFETY: the set and the view or buffer named are live.
            unsafe { self.device.update_descriptor_sets(&[write], &[]) };
        }
    }

    /// MetalFX gets different textures each frame. Never overwrite a set in flight.
    pub(crate) fn for_textures(gpu: &Gpu, spirv: &[u8]) -> Result<Self, String> {
        use vk::DescriptorType as D;
        Self::make(
            gpu,
            spirv,
            [D::SAMPLED_IMAGE, D::STORAGE_IMAGE].into_iter(),
            None,
        )
    }

    pub(crate) fn scale(
        &self,
        command: &mut crate::encoder::CommandBuffer,
        params: P,
        color: &GpuImage,
        output: &GpuImage,
    ) -> Result<(), String> {
        let set = command
            .allocate_set(self.set_layout)
            .ok_or("no MetalFX descriptor set")?;
        self.bind(set, &[Binding::Texture(color.view), Binding::Image(output)]);
        self.run(
            command.command_buffer,
            set,
            params,
            output.width,
            output.height,
        );
        Ok(())
    }

    /// Its layout and set, for another pipeline over the same bindings.
    pub(crate) fn shared(&self) -> (vk::PipelineLayout, vk::DescriptorSet) {
        (self.layout, self.set)
    }

    /// Push the constants for another pipeline over its layout.
    pub(crate) fn push(&self, cb: vk::CommandBuffer, params: P) {
        // SAFETY: `P` is plain old data of exactly the pushed size.
        unsafe {
            let push = std::slice::from_raw_parts(
                (&raw const params).cast::<u8>(),
                std::mem::size_of::<P>(),
            );
            self.device
                .cmd_push_constants(cb, self.layout, PUSHED, 0, push);
        }
    }

    /// Run the shader over a `width` by `height` image in groups of 8 by 8.
    pub(crate) fn dispatch(&self, cb: vk::CommandBuffer, params: P, width: u32, height: u32) {
        self.run(cb, self.set, params, width, height);
    }

    fn run(
        &self,
        cb: vk::CommandBuffer,
        set: vk::DescriptorSet,
        params: P,
        width: u32,
        height: u32,
    ) {
        let (device, stage) = (&self.device, vk::PipelineBindPoint::COMPUTE);
        // SAFETY: the pipeline, layout and set are live and match, and `P` is
        // plain old data of exactly the pushed size.
        unsafe {
            device.cmd_bind_pipeline(cb, stage, self.pipeline);
            device.cmd_bind_descriptor_sets(cb, stage, self.layout, 0, &[set], &[]);
            self.push(cb, params);
            device.cmd_dispatch(cb, width.div_ceil(8), height.div_ceil(8), 1);
        }
    }
}

impl<P> Drop for ComputePass<P> {
    fn drop(&mut self) {
        // SAFETY: objects of this device's, which the owner lets go of only
        // once no work uses them.
        unsafe {
            self.device.destroy_descriptor_pool(self.pool, None);
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device
                .destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// An image shaders read and write.
pub(crate) fn image(
    gpu: &Gpu,
    format: vk::Format,
    width: u32,
    height: u32,
) -> Result<GpuImage, String> {
    let usage = gpu::USAGE_SHADER_READ | gpu::USAGE_SHADER_WRITE;
    made(gpu, format, (width, height), usage)
}

/// An image shaders only read, copied into.
pub(crate) fn texture(
    gpu: &Gpu,
    format: vk::Format,
    width: u32,
    height: u32,
) -> Result<GpuImage, String> {
    made(gpu, format, (width, height), gpu::USAGE_SHADER_READ)
}

fn made(
    gpu: &Gpu,
    format: vk::Format,
    (width, height): (u32, u32),
    usage: u64,
) -> Result<GpuImage, String> {
    gpu.create_image(&ImageDescription {
        image_type: vk::ImageType::TYPE_2D,
        view_type: vk::ImageViewType::TYPE_2D,
        format,
        width,
        height,
        depth: 1,
        levels: 1,
        layers: 1,
        samples: 1,
        usage,
        cube: false,
        components: vk::ComponentMapping::default(),
    })
}

/// A view of the depth of an image of `format`, for shaders to read or passes to draw.
pub(crate) fn depth_view(
    gpu: &Gpu,
    image: vk::Image,
    format: vk::Format,
) -> Result<vk::ImageView, String> {
    let info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            ..WHOLE_COLOR
        });
    // SAFETY: a live image of this format.
    unsafe { gpu.device.create_image_view(&info, None) }
        .map_err(|error| format!("a view of a scene's depth: {error:?}"))
}

/// Order everything recorded after this behind everything before it.
///
/// The passes here follow a program's own, which may have been left to order
/// themselves against later work; this is later work no tracker knows about.
pub(crate) fn barrier(device: &ash::Device, cb: vk::CommandBuffer) {
    let all = vk::PipelineStageFlags::ALL_COMMANDS;
    let memory = [vk::MemoryBarrier::default()
        .src_access_mask(EVERYTHING)
        .dst_access_mask(EVERYTHING)];
    // SAFETY: recording into a command buffer outside a render pass.
    unsafe {
        device.cmd_pipeline_barrier(
            cb,
            all,
            all,
            vk::DependencyFlags::empty(),
            &memory,
            &[],
            &[],
        )
    };
}

/// Give fresh images the layout every image here is used in.
pub(crate) fn initialize(device: &ash::Device, cb: vk::CommandBuffer, images: &[&GpuImage]) {
    let barriers: Vec<_> = images
        .iter()
        .map(|image| {
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: gpu::aspect_of(image.format),
                    ..WHOLE_COLOR
                })
                .dst_access_mask(EVERYTHING)
        })
        .collect();
    // SAFETY: as above.
    unsafe {
        device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &barriers,
        )
    };
}

/// Copy a whole colour image to one of the same size, converting its format.
pub(crate) fn copy_color(
    device: &ash::Device,
    cb: vk::CommandBuffer,
    from: vk::Image,
    to: vk::Image,
    width: u32,
    height: u32,
) {
    let layers = vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .layer_count(1);
    let corners = [
        vk::Offset3D::default(),
        vk::Offset3D {
            x: width as i32,
            y: height as i32,
            z: 1,
        },
    ];
    let region = vk::ImageBlit::default()
        .src_subresource(layers)
        .src_offsets(corners)
        .dst_subresource(layers)
        .dst_offsets(corners);
    let general = vk::ImageLayout::GENERAL;
    // SAFETY: both images are live, whole and in the general layout.
    unsafe {
        device.cmd_blit_image(
            cb,
            from,
            general,
            to,
            general,
            &[region],
            vk::Filter::NEAREST,
        )
    };
}

/// Copy a whole 32-bit depth image to a buffer of a float per pixel.
pub(crate) fn copy_depth(
    device: &ash::Device,
    cb: vk::CommandBuffer,
    from: vk::Image,
    to: &GpuBuffer,
    width: u32,
    height: u32,
) {
    let region = vk::BufferImageCopy::default()
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::DEPTH)
                .layer_count(1),
        )
        .image_extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        });
    // SAFETY: the image is live and in the general layout, and the buffer
    // holds a 32-bit depth texel per pixel.
    unsafe {
        device.cmd_copy_image_to_buffer(cb, from, vk::ImageLayout::GENERAL, to.buffer, &[region])
    };
}

#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use crate::latewarp::Scene;

    pub(crate) fn gpu() -> Option<&'static Gpu> {
        crate::vulkan::adapters().ok()?.first()?.gpu().ok()
    }

    /// A scene uploaded from memory, run through a pass and read back.
    pub(crate) struct TestScene {
        gpu: &'static Gpu,
        color: GpuImage,
        depth: GpuImage,
        upload: GpuBuffer,
        depths: GpuBuffer,
    }

    impl TestScene {
        pub(crate) fn new(gpu: &'static Gpu, width: u32, height: u32) -> Self {
            let texels = u64::from(width) * u64::from(height);
            let depth = gpu
                .create_image(&ImageDescription {
                    image_type: vk::ImageType::TYPE_2D,
                    view_type: vk::ImageViewType::TYPE_2D,
                    format: vk::Format::D32_SFLOAT,
                    width,
                    height,
                    depth: 1,
                    levels: 1,
                    layers: 1,
                    samples: 1,
                    usage: gpu::USAGE_RENDER_TARGET | gpu::USAGE_SHADER_READ,
                    cube: false,
                    components: vk::ComponentMapping::default(),
                })
                .unwrap();
            Self {
                gpu,
                color: made(
                    gpu,
                    vk::Format::R16G16B16A16_SFLOAT,
                    (width, height),
                    gpu::USAGE_RENDER_TARGET | gpu::USAGE_SHADER_READ | gpu::USAGE_SHADER_WRITE,
                )
                .unwrap(),
                depth,
                upload: gpu.create_buffer(texels * 8).unwrap(),
                depths: gpu.create_buffer(texels * 4).unwrap(),
            }
        }

        /// What its picture is by now.
        pub(crate) fn read_for_test(&self) -> Vec<[f32; 4]> {
            let (width, height) = (self.color.width, self.color.height);
            let region = [vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })];
            self.gpu
                .one_shot(|device, cb| {
                    barrier(device, cb);
                    let (from, to) = (self.color.image, self.upload.buffer);
                    let general = vk::ImageLayout::GENERAL;
                    // SAFETY: a live image, and a buffer with room for it.
                    unsafe { device.cmd_copy_image_to_buffer(cb, from, general, to, &region) };
                    barrier(device, cb);
                })
                .unwrap();
            // SAFETY: the work is done, and the buffer holds the picture.
            let picture = unsafe {
                let texels = self.upload.contents.cast::<[half::f16; 4]>();
                std::slice::from_raw_parts(texels, (width * height) as usize)
            };
            let floats = picture.iter().map(|texel| texel.map(half::f16::to_f32));
            floats.collect()
        }

        pub(crate) fn run(
            &self,
            colors: &[[f32; 4]],
            depths: &[f32],
            pass: impl FnOnce(vk::CommandBuffer, Scene),
        ) -> Vec<[f32; 4]> {
            self.run_with_depth(colors, depths, pass).0
        }

        pub(crate) fn run_with_depth(
            &self,
            colors: &[[f32; 4]],
            depths: &[f32],
            pass: impl FnOnce(vk::CommandBuffer, Scene),
        ) -> (Vec<[f32; 4]>, Vec<f32>) {
            let (width, height) = (self.color.width, self.color.height);
            let halves: Vec<_> = colors.iter().map(|c| c.map(half::f16::from_f32)).collect();
            // SAFETY: mapped buffers of exactly these sizes, idle between runs.
            unsafe {
                self.upload
                    .contents
                    .cast::<[half::f16; 4]>()
                    .copy_from_nonoverlapping(halves.as_ptr(), halves.len());
                self.depths
                    .contents
                    .cast::<f32>()
                    .copy_from_nonoverlapping(depths.as_ptr(), depths.len());
            }
            let region = |aspect| {
                [vk::BufferImageCopy::default()
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(aspect)
                            .layer_count(1),
                    )
                    .image_extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })]
            };
            let color = region(vk::ImageAspectFlags::COLOR);
            let general = vk::ImageLayout::GENERAL;
            self.gpu
                .one_shot(|device, cb| {
                    initialize(device, cb, &[&self.color]);
                    let fresh = [vk::ImageMemoryBarrier::default()
                        .new_layout(general)
                        .image(self.depth.image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::DEPTH,
                            ..WHOLE_COLOR
                        })
                        .dst_access_mask(EVERYTHING)];
                    // SAFETY: live images and buffers of matching sizes.
                    unsafe {
                        device.cmd_pipeline_barrier(
                            cb,
                            vk::PipelineStageFlags::TOP_OF_PIPE,
                            vk::PipelineStageFlags::ALL_COMMANDS,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &fresh,
                        );
                        let (from, to) = (self.upload.buffer, self.color.image);
                        device.cmd_copy_buffer_to_image(cb, from, to, general, &color);
                        device.cmd_copy_buffer_to_image(
                            cb,
                            self.depths.buffer,
                            self.depth.image,
                            general,
                            &region(vk::ImageAspectFlags::DEPTH),
                        );
                    }
                    let scene = Scene {
                        color: self.color.image,
                        color_view: self.color.view,
                        color_format: self.color.format,
                        depth: self.depth.image,
                        depth_format: self.depth.format,
                        depth_texture: 0,
                        samples_depth: true,
                        one_sample: true,
                        width,
                        height,
                        jitter: [0.0; 2],
                    };
                    pass(cb, scene);
                    barrier(device, cb);
                    // SAFETY: as above.
                    unsafe {
                        let (from, to) = (self.color.image, self.upload.buffer);
                        device.cmd_copy_image_to_buffer(cb, from, general, to, &color);
                    }
                    copy_depth(device, cb, self.depth.image, &self.depths, width, height);
                    barrier(device, cb);
                })
                .unwrap();
            // SAFETY: the work is done, and the buffers hold the picture and its depth.
            let (picture, depth) = unsafe {
                (
                    std::slice::from_raw_parts(
                        self.upload.contents.cast::<[half::f16; 4]>(),
                        colors.len(),
                    ),
                    std::slice::from_raw_parts(self.depths.contents.cast::<f32>(), depths.len()),
                )
            };
            let picture = picture.iter().map(|c| c.map(half::f16::to_f32));
            (picture.collect(), depth.to_vec())
        }
    }
}
