//! `ROSEMARY_RAY_TRACING=1`: what a scene is made of, for rays to be cast through.
//!
//! A program that draws triangles does not say what they are of, and its shaders move and
//! bend them. So the device is asked to keep where each corner went as the scene is drawn,
//! and what rays are cast through is built from those, anew each frame. They are kept as the
//! picture's own x, y and distance, before the last divides the others: a place in the world
//! goes there by a matrix, so that what is straight stays straight.
//!
//! What is out of view is not known, and a leaf or fence cut out of a texture still throws no shadow.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

use ash::vk;
use static_init::dynamic;

use super::Gpu;
use crate::compute_pass::barrier;
use crate::pipeline::clusters::{HEADER, instructions};

#[dynamic]
static ON: bool = std::env::var("ROSEMARY_RAY_TRACING").is_ok_and(|value| value == "1");

pub(crate) fn on() -> bool {
    (*ON || crate::shade::wants_bounce()) && !crate::potato::on()
}

pub(super) const EXTENSIONS: [&std::ffi::CStr; 4] = [
    ash::ext::transform_feedback::NAME,
    ash::khr::acceleration_structure::NAME,
    ash::khr::deferred_host_operations::NAME,
    ash::khr::ray_query::NAME,
];

pub(crate) struct Api {
    feedback: ash::ext::transform_feedback::Device,
    structure: ash::khr::acceleration_structure::Device,
}

impl Api {
    pub(super) fn new(instance: &ash::Instance, device: &ash::Device) -> Self {
        Self {
            feedback: ash::ext::transform_feedback::Device::new(instance, device),
            structure: ash::khr::acceleration_structure::Device::new(instance, device),
        }
    }
}

impl Gpu {
    pub(crate) fn casts_rays(&self) -> bool {
        self.rays.is_some()
    }
}

/// How many triangles there is room for: 38 MB of corners.
const MOST: u32 = 1 << 20;
const CORNER_BYTES: u64 = 12;
pub(crate) const CORNERS_BYTES: u64 = MOST as u64 * 3 * CORNER_BYTES;
const ONTO_DEVICE: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::DEVICE_LOCAL;

/// What rays are cast through. It is made once, and never let go of.
struct World {
    corners: vk::Buffer,
    corners_at: u64,
    things: Built,
    instance_at: u64,
    whole: Built,
}

struct Built {
    structure: vk::AccelerationStructureKHR,
    scratch: u64,
}

static LAST_CORNERS: AtomicU32 = AtomicU32::new(0);
/// `None` once it failed.
static WORLD: Mutex<Option<Option<World>>> = Mutex::new(None);

fn buffer(
    gpu: &Gpu,
    size: u64,
    usage: vk::BufferUsageFlags,
    memory: vk::MemoryPropertyFlags,
) -> Result<(vk::Buffer, vk::DeviceMemory, u64), String> {
    let fail = |error: vk::Result| format!("{size} bytes for rays: {error:?}");
    let device = &gpu.device;
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
    // SAFETY: well-formed create infos on this live device, whose bufferDeviceAddress is on.
    unsafe {
        let buffer = device.create_buffer(&info, None).map_err(fail)?;
        let needs = device.get_buffer_memory_requirements(buffer);
        let kind = gpu
            .memory_type(needs.memory_type_bits, memory)
            .ok_or("no memory for rays")?;
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(needs.size)
            .memory_type_index(kind)
            .push_next(&mut flags);
        let memory = device.allocate_memory(&info, None).map_err(fail)?;
        device.bind_buffer_memory(buffer, memory, 0).map_err(fail)?;
        let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        Ok((buffer, memory, device.get_buffer_device_address(&info)))
    }
}

/// So many bytes for shaders to share, and where the device has them.
pub(crate) fn shared_buffer(gpu: &Gpu, size: u64) -> Result<(vk::Buffer, u64), String> {
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
    // The device checked for buffer addresses with the rest of what rays need.
    gpu.rays.as_ref().ok_or("the device casts no rays")?;
    buffer(gpu, size, usage, ONTO_DEVICE).map(|(buffer, _, at)| (buffer, at))
}

fn triangles(at: u64, most: u32) -> vk::AccelerationStructureGeometryKHR<'static> {
    let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
        .vertex_format(vk::Format::R32G32B32_SFLOAT)
        .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: at })
        .vertex_stride(CORNER_BYTES)
        .max_vertex(most * 3 - 1)
        .index_type(vk::IndexType::NONE_KHR);
    vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
        .geometry(vk::AccelerationStructureGeometryDataKHR { triangles })
        .flags(vk::GeometryFlagsKHR::OPAQUE)
}

fn instance(at: u64) -> vk::AccelerationStructureGeometryKHR<'static> {
    let instances = vk::AccelerationStructureGeometryInstancesDataKHR::default()
        .data(vk::DeviceOrHostAddressConstKHR { device_address: at });
    vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::INSTANCES)
        .geometry(vk::AccelerationStructureGeometryDataKHR { instances })
}

fn how<'a>(
    kind: vk::AccelerationStructureTypeKHR,
    of: &'a [vk::AccelerationStructureGeometryKHR<'a>],
) -> vk::AccelerationStructureBuildGeometryInfoKHR<'a> {
    vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(kind)
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .geometries(of)
}

const THINGS: vk::AccelerationStructureTypeKHR = vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL;
const WHOLE: vk::AccelerationStructureTypeKHR = vk::AccelerationStructureTypeKHR::TOP_LEVEL;
const FRAME: vk::BuildAccelerationStructureFlagsKHR =
    vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD;
const INPUT: vk::BufferUsageFlags =
    vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
const HOST: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
    vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw()
        | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw(),
);
const INSTANCE_BYTES: u64 = size_of::<vk::AccelerationStructureInstanceKHR>() as u64;
impl Built {
    fn new(
        gpu: &Gpu,
        api: &Api,
        kind: vk::AccelerationStructureTypeKHR,
        of: vk::AccelerationStructureGeometryKHR,
        most: u32,
    ) -> Result<Self, String> {
        /// More than any device asks for.
        const ALIGNED: u64 = 1024;
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        // SAFETY: a well-formed description, here and below.
        unsafe {
            api.structure.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &how(kind, &[of]).flags(FRAME),
                &[most],
                &mut sizes,
            )
        };
        let size = sizes.acceleration_structure_size;
        let usage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR;
        let (kept, ..) = buffer(gpu, size, usage, ONTO_DEVICE)?;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let size_scratch = sizes.build_scratch_size + ALIGNED;
        let (_, _, scratch) = buffer(gpu, size_scratch, usage, ONTO_DEVICE)?;
        let info = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(kept)
            .size(size)
            .ty(kind);
        let structure = unsafe { api.structure.create_acceleration_structure(&info, None) }
            .map_err(|error| format!("what rays go through: {error:?}"))?;
        Ok(Self {
            structure,
            scratch: scratch.next_multiple_of(ALIGNED),
        })
    }

    fn address(&self, api: &Api) -> u64 {
        let info = vk::AccelerationStructureDeviceAddressInfoKHR::default()
            .acceleration_structure(self.structure);
        // SAFETY: a live structure.
        unsafe {
            api.structure
                .get_acceleration_structure_device_address(&info)
        }
    }

    fn build(
        &self,
        api: &Api,
        cb: vk::CommandBuffer,
        kind: vk::AccelerationStructureTypeKHR,
        of: vk::AccelerationStructureGeometryKHR,
        count: u32,
    ) {
        let of = [of];
        let info = how(kind, &of)
            .flags(FRAME)
            .dst_acceleration_structure(self.structure)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: self.scratch,
            });
        let range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count)];
        // SAFETY: there is room for the most there can be, outside a render pass.
        unsafe {
            api.structure
                .cmd_build_acceleration_structures(cb, &[info], &[&range])
        };
    }
}

impl World {
    fn new(gpu: &'static Gpu, api: &'static Api) -> Result<Self, String> {
        let (corners, _, corners_at) = buffer(
            gpu,
            CORNERS_BYTES,
            INPUT
                | vk::BufferUsageFlags::TRANSFORM_FEEDBACK_BUFFER_EXT
                | vk::BufferUsageFlags::TRANSFER_SRC,
            ONTO_DEVICE,
        )?;
        let of = triangles(corners_at, MOST);
        let things = Built::new(gpu, api, THINGS, of, MOST)?;
        let device_handle = things.address(api);
        let as_it_is = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let one = vk::AccelerationStructureInstanceKHR {
            transform: vk::TransformMatrixKHR { matrix: as_it_is },
            instance_custom_index_and_mask: vk::Packed24_8::new(0, 1),
            instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(0, 0),
            acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                device_handle,
            },
        };
        let size = INSTANCE_BYTES;
        let (_, memory, instance_at) = buffer(gpu, size, INPUT, HOST)?;
        // SAFETY: fresh coherent memory of this size. The queue takes over from here.
        unsafe {
            let mapped = gpu
                .device
                .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
                .map_err(|error| format!("memory for rays: {error:?}"))?
                .cast::<vk::AccelerationStructureInstanceKHR>();
            mapped.write(one);
            gpu.device.unmap_memory(memory);
        }
        let whole = Built::new(gpu, api, WHOLE, instance(instance_at), 1)?;
        Ok(Self {
            corners,
            corners_at,
            things,
            instance_at,
            whole,
        })
    }

    fn build(&self, api: &Api, device: &ash::Device, cb: vk::CommandBuffer, count: u32) {
        barrier(device, cb);
        self.things
            .build(api, cb, THINGS, triangles(self.corners_at, MOST), count);
        barrier(device, cb);
        self.whole
            .build(api, cb, WHOLE, instance(self.instance_at), 1);
        barrier(device, cb);
    }
}

/// Keeps what is drawn, for the length of a scene's pass.
pub(crate) struct Caught {
    api: &'static Api,
    into: vk::Buffer,
    corners: u32,
    /// How many triangles of the frame before were kept, where this one is drawn again.
    kept: u32,
    draws: super::moved::Draws,
}

impl Caught {
    /// Begin anew, once what was built last is no longer needed by what is recorded later.
    pub(crate) fn begin(gpu: &'static Gpu, cb: vk::CommandBuffer) -> Option<Self> {
        let mut world = WORLD.lock().unwrap_or_else(|e| e.into_inner());
        let made = world.get_or_insert_with(|| {
            let api = gpu.rays.as_ref().ok_or("the device does not do it");
            api.map_err(str::to_owned)
                .and_then(|api| World::new(gpu, api))
                .inspect(|_| super::report("Ray tracing on"))
                .inspect_err(|reason| super::report(format!("Ray tracing off: {reason}")))
                .ok()
        });
        let into = made.as_ref()?.corners;
        // A little more than there were last, for a frame that is drawn again has its own.
        let last = LAST_CORNERS.load(Ordering::Relaxed);
        let size = (last + last / 8 + 4096).min(MOST * 3);
        super::moved::begin(&gpu.device, cb, (into, u64::from(size) * CORNER_BYTES));
        Some(Self {
            api: gpu.rays.as_ref()?,
            into,
            corners: 0,
            kept: size / 3,
            draws: Default::default(),
        })
    }

    /// Keep what `draw` draws, triangles with so many `corners` in all, if there is room.
    /// `kind` is the same for whatever draws the same.
    pub(crate) fn during(
        &mut self,
        cb: vk::CommandBuffer,
        (kind, corners): (u64, u64),
        draw: impl FnOnce(),
    ) {
        let room = u64::from(MOST * 3 - self.corners);
        if corners > room {
            super::report_once("Ray tracing: more than there is room for goes without shadows");
            return draw();
        }
        let at = u64::from(self.corners) * CORNER_BYTES;
        self.draws.note(kind, self.corners / 3);
        self.corners += corners as u32;
        let feedback = self.api.feedback.fp();
        // SAFETY: inside a render pass, with a pipeline that says what to keep, and with
        // room for that.
        unsafe {
            let size = corners * CORNER_BYTES;
            let none = std::ptr::null();
            (feedback.cmd_bind_transform_feedback_buffers_ext)(cb, 0, 1, &self.into, &at, &size);
            (feedback.cmd_begin_transform_feedback_ext)(cb, 0, 0, none, std::ptr::null());
            draw();
            (feedback.cmd_end_transform_feedback_ext)(cb, 0, 0, none, std::ptr::null());
        }
    }

    /// Have rays go through what was kept, after the pass.
    pub(crate) fn build(
        self,
        device: &ash::Device,
        cb: vk::CommandBuffer,
    ) -> Option<vk::AccelerationStructureKHR> {
        let mut world = WORLD.lock().unwrap_or_else(|e| e.into_inner());
        let world = world.as_mut()?.as_mut()?;
        LAST_CORNERS.store(self.corners, Ordering::Relaxed);
        self.draws.keep(device, cb, self.kept);
        world.build(self.api, device, cb, self.corners / 3);
        Some(world.whole.structure)
    }
}

const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_POINTER: u32 = 32;
const OP_FUNCTION: u32 = 54;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_DECORATE: u32 = 71;
const OP_VECTOR_SHUFFLE: u32 = 79;
const OP_RETURN: u32 = 253;
const CAPABILITY_TRANSFORM_FEEDBACK: u32 = 53;
const MODE_XFB: u32 = 11;
const BUILTIN: u32 = 11;
const POSITION: u32 = 0;
const LOCATION: u32 = 30;
const OFFSET: u32 = 35;
const XFB_BUFFER: u32 = 36;
const XFB_STRIDE: u32 = 37;
const INVARIANT: u32 = 18;
const OUTPUT: u32 = 3;
/// Beyond those of any shader, and within what devices have beside the position.
const FREE_LOCATION: u32 = 28;

/// The vertex shader `words`, saying where each corner went for [`Caught`] to keep.
pub(crate) fn telling(words: &[u32]) -> Option<Vec<u32>> {
    let (mut entry, mut position, mut functions, mut number) = (None, None, None, None);
    let (mut three, mut four) = (None, None);
    let mut within = 0;
    let mut returns = Vec::new();
    for (at, i) in instructions(words) {
        match (i[0] & 0xffff, i) {
            (OP_ENTRY_POINT, [_, _, function, ..]) => {
                if entry.replace((at, i.len(), *function)).is_some() {
                    return None;
                }
            }
            (OP_DECORATE, [_, id, BUILTIN, POSITION]) => position = Some((at, *id)),
            (OP_DECORATE, [_, _, LOCATION, at]) if *at >= FREE_LOCATION => return None,
            (OP_TYPE_FLOAT, [_, id, 32, ..]) => number = Some(*id),
            (OP_TYPE_VECTOR, [_, id, of, 3]) if Some(*of) == number => three = Some(*id),
            (OP_TYPE_VECTOR, [_, id, of, 4]) if Some(*of) == number => four = Some(*id),
            (OP_FUNCTION, [_, _, id, ..]) => {
                functions.get_or_insert(at);
                within = *id;
            }
            (OP_RETURN, _) if entry.is_some_and(|entry| entry.2 == within) => returns.push(at),
            _ => {}
        }
    }
    let ((entry, length, _), (decorations, position)) = (entry?, position?);
    let (functions, number, four) = (functions?, number?, four?);
    let mut next = words[3];
    let mut new = || {
        next += 1;
        next - 1
    };
    let (pointer, told) = (new(), new());
    let mut types = Vec::new();
    let three = three.unwrap_or_else(|| {
        let id = new();
        types.extend([4 << 16 | OP_TYPE_VECTOR, id, number, 3]);
        id
    });
    types.extend([4 << 16 | OP_TYPE_POINTER, pointer, OUTPUT, three]);
    types.extend([4 << 16 | OP_VARIABLE, pointer, told, OUTPUT]);
    let mut out = Vec::with_capacity(words.len() + 64);
    out.extend_from_slice(&words[..HEADER]);
    out.extend([2 << 16 | OP_CAPABILITY, CAPABILITY_TRANSFORM_FEEDBACK]);
    let mut copied = HEADER;
    let mut up_to = |out: &mut Vec<u32>, at: usize| {
        out.extend_from_slice(&words[copied..at]);
        copied = at;
    };
    up_to(&mut out, entry + length);
    let head = out.len() - length;
    out[head] += 1 << 16;
    out.push(told);
    out.extend([3 << 16 | OP_EXECUTION_MODE, words[entry + 2], MODE_XFB]);
    up_to(&mut out, decorations);
    // A program may draw how far things are first, and then only what is just as far: this
    // must not come out differently in one shader than in the other.
    out.extend([3 << 16 | OP_DECORATE, position, INVARIANT]);
    for (what, value) in [
        (LOCATION, FREE_LOCATION),
        (OFFSET, 0),
        (XFB_BUFFER, 0),
        (XFB_STRIDE, CORNER_BYTES as u32),
    ] {
        out.extend([4 << 16 | OP_DECORATE, told, what, value]);
    }
    up_to(&mut out, functions);
    out.append(&mut types);
    for at in returns {
        up_to(&mut out, at);
        let (whole, part) = (new(), new());
        out.extend([4 << 16 | OP_LOAD, four, whole, position]);
        let shuffle = [8 << 16 | OP_VECTOR_SHUFFLE, three, part, whole, whole];
        out.extend(shuffle.into_iter().chain([0, 1, 3]));
        out.extend([3 << 16 | OP_STORE, told, part]);
    }
    up_to(&mut out, words.len());
    out[3] = next;
    Some(out)
}

#[cfg(test)]
pub(crate) mod testing {
    use super::*;

    /// A vertex shader that puts each corner where it is told to.
    fn shader() -> Vec<u32> {
        let mut words = vec![0x0723_0203, 0x0001_0300, 0, 12, 0];
        let mut op = |code: u32, operands: &[u32]| {
            words.push((operands.len() as u32 + 1) << 16 | code);
            words.extend(operands);
        };
        op(OP_CAPABILITY, &[1]);
        op(14, &[0, 1]);
        op(OP_ENTRY_POINT, &[0, 1, 0x6e69_616d, 0, 2, 3]);
        op(OP_DECORATE, &[2, LOCATION, 0]);
        op(OP_DECORATE, &[3, BUILTIN, POSITION]);
        op(19, &[4]);
        op(33, &[5, 4]);
        op(OP_TYPE_FLOAT, &[6, 32]);
        op(OP_TYPE_VECTOR, &[7, 6, 4]);
        op(OP_TYPE_POINTER, &[8, 1, 7]);
        op(OP_TYPE_POINTER, &[9, OUTPUT, 7]);
        op(OP_VARIABLE, &[8, 2, 1]);
        op(OP_VARIABLE, &[9, 3, OUTPUT]);
        op(OP_FUNCTION, &[4, 1, 0, 5]);
        op(248, &[10]);
        op(OP_LOAD, &[7, 11, 2]);
        op(OP_STORE, &[3, 11]);
        op(OP_RETURN, &[]);
        op(56, &[]);
        words
    }

    /// Have `corners`, which are where they go in a picture, drawn in two draws, and rays
    /// go through what the device kept of those.
    pub(crate) fn drawn(
        gpu: &'static Gpu,
        cb: vk::CommandBuffer,
        corners: &[[f32; 4]],
    ) -> vk::AccelerationStructureKHR {
        let device = &gpu.device;
        let module = gpu
            .create_shader_module(&telling(&shader()).unwrap(), "corners")
            .unwrap();
        let stages = [vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(module)
            .name(c"main")];
        let bindings = [vk::VertexInputBindingDescription::default().stride(16)];
        let attributes =
            [vk::VertexInputAttributeDescription::default()
                .format(vk::Format::R32G32B32A32_SFLOAT)];
        let vertices = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attributes);
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .rasterizer_discard_enable(true)
            .line_width(1.0);
        let mut rendering = vk::PipelineRenderingCreateInfo::default();
        let from = gpu.create_buffer(size_of_val(corners) as u64).unwrap();
        let mut caught = Caught::begin(gpu, cb).expect("the device casts rays");
        // SAFETY: well-formed create infos, and a buffer of this size.
        unsafe {
            let layout = device
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
                .unwrap();
            let info = [vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertices)
                .input_assembly_state(&assembly)
                .rasterization_state(&raster)
                .layout(layout)
                .push_next(&mut rendering)];
            let pipeline = device
                .create_graphics_pipelines(vk::PipelineCache::null(), &info, None)
                .unwrap()[0];
            from.contents
                .cast::<[f32; 4]>()
                .copy_from_nonoverlapping(corners.as_ptr(), corners.len());
            let area = vk::Rect2D::default().extent(vk::Extent2D {
                width: 1,
                height: 1,
            });
            let info = vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1);
            device.cmd_begin_rendering(cb, &info);
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipeline);
            device.cmd_bind_vertex_buffers(cb, 0, &[from.buffer], &[0]);
            let count = corners.len() as u32;
            for (first, count) in [(0, 3), (3, count - 3)] {
                caught.during(cb, (0, u64::from(count)), || {
                    device.cmd_draw(cb, count, 1, first, 0)
                });
            }
            device.cmd_end_rendering(cb);
        }
        caught.build(device, cb).unwrap()
    }
}
