use super::*;

/// Every parameter of a blit is an `NSUInteger` the guest chose, and `ash`
/// hands each one straight to the driver. A copy which names a level, a slice,
/// a region or a buffer range the resource does not have is undefined
/// behaviour in Vulkan, so each entry point below checks its own against the
/// resources first and records nothing when the check fails - which is what
/// Metal's own validation layer does, and the alternative is a corrupted
/// driver command or a panic across `extern "C"`.
fn refuse(what: &str, reason: impl std::fmt::Display) {
    gpu::trace(format!("{what}: {reason}, so the copy is not recorded"));
}

/// Why a copy is refused whose buffer resolved to none.
const UNREACHABLE: &str = "the device could not be given the buffer's memory";

/// Whether a buffer holds `length` bytes from `offset`.
fn holds(buffer: &Buffer, offset: u64, length: u64) -> bool {
    offset
        .checked_add(length)
        .is_some_and(|end| end <= buffer.inner.length)
}

/// The buffer layout one Metal buffer/texture copy names, as Vulkan spells it.
struct LinearLayout {
    row_texels: u32,
    /// The rows of texels between one image and the next, where `per_image`
    /// is unset.
    image_rows: u32,
    /// The bytes between images which are not a whole number of rows apart:
    /// Vulkan cannot say so, and each is a copy of its own.
    per_image: Option<u64>,
    /// The bytes the copy reaches.
    total: u64,
}

/// Lay out a copy of one `aspect` of `image`, or `None` where the guest's
/// numbers overflow, do not fit a Vulkan `uint32_t` or overlap the images.
fn linear_layout(
    image: &crate::gpu::GpuImage,
    aspect: vk::ImageAspectFlags,
    size: &MtlSize,
    bytes_per_row: u64,
    bytes_per_image: u64,
) -> Option<LinearLayout> {
    let (block_width, block_height) = gpu::block_extent(image.format);
    // A buffer holds one aspect of a combined texture, packed by itself.
    let texel = match (aspect, image.format) {
        (vk::ImageAspectFlags::STENCIL, _) => 1,
        (vk::ImageAspectFlags::DEPTH, vk::Format::D32_SFLOAT_S8_UINT) => 4,
        (_, format) => u64::from(gpu::texel_size(format)).max(1),
    };
    let row_texels = if bytes_per_row == 0 {
        size.width
    } else {
        bytes_per_row / texel * u64::from(block_width)
    };
    // The last image reaches only the region's own height, and its last row
    // only the region's own width. Each step is checked, because every input
    // is a guest `NSUInteger`.
    let row_bytes = row_texels
        .max(size.width)
        .max(1)
        .div_ceil(u64::from(block_width))
        .checked_mul(texel)?;
    let rows = size.height.max(1).div_ceil(u64::from(block_height));
    let last_row = size
        .width
        .max(1)
        .div_ceil(u64::from(block_width))
        .checked_mul(texel)?;
    let tight_image = rows.checked_mul(row_bytes)?;
    // Metal reads `bytesPerImage` only where there is more than one image.
    let image_bytes = if bytes_per_image != 0 && size.depth > 1 {
        bytes_per_image
    } else {
        tight_image
    };
    // Metal wants whole texels between images, as Vulkan does.
    if image_bytes < tight_image || image_bytes % texel != 0 {
        return None;
    }
    let image_rows = (image_bytes / row_bytes).checked_mul(u64::from(block_height))?;
    let total = image_bytes
        .checked_mul(size.depth.max(1) - 1)?
        .checked_add(tight_image - row_bytes)?
        .checked_add(last_row)?;
    Some(LinearLayout {
        row_texels: u32::try_from(row_texels).ok()?,
        image_rows: u32::try_from(image_rows).ok()?,
        per_image: (image_bytes % row_bytes != 0).then_some(image_bytes),
        total,
    })
}

impl LinearLayout {
    /// The Vulkan copies between a buffer from `offset` and `region` of an
    /// image: one, unless each image needs its own.
    fn copies(
        &self,
        offset: u64,
        aspect: vk::ImageAspectFlags,
        region: &gpu::CheckedRegion,
    ) -> impl Iterator<Item = vk::BufferImageCopy> {
        let [x, y, z] = region.origin.map(|axis| axis as i32);
        let [width, height, depth] = region.size;
        let (copies, step, depth) = match self.per_image {
            Some(step) => (depth, step, 1),
            None => (1, 0, depth),
        };
        let copy = vk::BufferImageCopy::default()
            .buffer_row_length(self.row_texels)
            .buffer_image_height(self.image_rows)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: aspect,
                mip_level: region.level,
                base_array_layer: region.slice,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width,
                height,
                depth,
            });
        (0..copies).map(move |at| {
            copy.buffer_offset(offset + u64::from(at) * step)
                .image_offset(vk::Offset3D {
                    x,
                    y,
                    z: z + at as i32,
                })
        })
    }
}

/// `-synchronizeResource:`: the CPU's copy of a managed buffer takes what the
/// device wrote to its own. A texture has one copy only.
pub(super) unsafe extern "C" fn synchronize_resource(receiver: Id, _sel: Sel, resource: Id) {
    // SAFETY: an encoder of this crate's.
    let encoder = unsafe { EncoderHandle::of(receiver) };
    encoder.call(move |encoder| record_synchronize_resource(encoder, resource));
}

#[allow(clippy::too_many_arguments)]
fn record_synchronize_resource(encoder: &mut Encoder, resource: Id) {
    if resource.is_null() || !object::is_kind(resource, c"RosemaryMTLBuffer") {
        return;
    }
    let command = encoder.command();
    command.leave_redrawing();
    // SAFETY: a buffer of this crate's, checked above.
    let buffer = unsafe { object::body::<Buffer>(resource) };
    let Some((device, length)) = buffer.device_copy() else {
        return;
    };
    let (host, offset) = buffer.host_range(0, length);
    if host == vk::Buffer::null() {
        return refuse("synchronizeResource:", UNREACHABLE);
    }
    let region = vk::BufferCopy::default()
        .src_offset(0)
        .dst_offset(offset)
        .size(length);
    encoder.track_copy(
        Operand::Buffer(device, 0, length),
        Operand::Buffer(host, offset, length),
    );
    // Hazard tracking orders images only; a shader's earlier write to this
    // buffer needs its own barrier. Commit already makes the copy host visible.
    let written = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
    encoder.record_named("blit synchronizeResource", || unsafe {
        let gpu = &command.gpu.device;
        gpu.cmd_pipeline_barrier(
            command.command_buffer,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[written],
            &[],
            &[],
        );
        gpu.cmd_copy_buffer(command.command_buffer, device, host, &[region]);
    });
    super::hazards::count_barrier();
}

pub(super) unsafe extern "C" fn copy_buffer_to_buffer(
    receiver: Id,
    _sel: Sel,
    source: Id,
    source_offset: u64,
    destination: Id,
    destination_offset: u64,
    size: u64,
) {
    // SAFETY: an encoder of this crate's.
    let encoder = unsafe { EncoderHandle::of(receiver) };
    encoder.call(move |encoder| {
        record_copy_buffer_to_buffer(
            encoder,
            source,
            source_offset,
            destination,
            destination_offset,
            size,
        )
    });
}

#[allow(clippy::too_many_arguments)]
fn record_copy_buffer_to_buffer(
    encoder: &mut Encoder,
    source: Id,
    source_offset: u64,
    destination: Id,
    destination_offset: u64,
    size: u64,
) {
    if source.is_null() || destination.is_null() || size == 0 {
        return;
    }
    let command = encoder.command();
    command.leave_redrawing();
    // SAFETY: only buffers of this crate's reach a blit encoder.
    let (from, to) = unsafe {
        (
            object::body::<Buffer>(source),
            object::body::<Buffer>(destination),
        )
    };
    if !holds(from, source_offset, size) || !holds(to, destination_offset, size) {
        return refuse(
            "copyFromBuffer:toBuffer:",
            format!(
                "{size} bytes at {source_offset} of a {}-byte buffer and {destination_offset} of \
                 a {}-byte one",
                from.inner.length, to.inner.length
            ),
        );
    }
    // Destination first: a copy within one buffer imports it, so the source
    // is then read on the device rather than snapshotted.
    let (to, destination_offset) = to.device_range(destination_offset, size);
    if to == vk::Buffer::null() {
        return refuse("copyFromBuffer:toBuffer:", UNREACHABLE);
    }
    let (from, source_offset) = command.copy_source(source, source_offset, size);
    if from == vk::Buffer::null() {
        return refuse("copyFromBuffer:toBuffer:", UNREACHABLE);
    }
    let region = vk::BufferCopy::default()
        .src_offset(source_offset)
        .dst_offset(destination_offset)
        .size(size);
    encoder.track_copy(
        Operand::Buffer(from, source_offset, size),
        Operand::Buffer(to, destination_offset, size),
    );
    // SAFETY: recording into this command buffer.
    encoder.record_named("blit copyBuffer", || unsafe {
        command
            .gpu
            .device
            .cmd_copy_buffer(command.command_buffer, from, to, &[region]);
    });
}

/// `-fillBuffer:range:value:`.
pub(super) unsafe extern "C" fn fill_buffer(
    receiver: Id,
    _sel: Sel,
    destination: Id,
    range: NsRange,
    value: u8,
) {
    // SAFETY: an encoder of this crate's.
    unsafe { EncoderHandle::of(receiver) }
        .call(move |encoder| record_fill_buffer(encoder, destination, range, value));
}

fn record_fill_buffer(encoder: &mut Encoder, destination: Id, range: NsRange, value: u8) {
    if destination.is_null() || range.length == 0 {
        return;
    }
    let command = encoder.command();
    // SAFETY: only buffers of this crate's reach a blit encoder.
    let buffer = unsafe { object::body::<Buffer>(destination) };
    let (offset, size) = (range.location, range.length);
    // macOS asks for multiples of four, as Vulkan does.
    if !holds(buffer, offset, size) || !(offset | size).is_multiple_of(4) {
        return refuse(
            "fillBuffer:range:value:",
            format!(
                "{size} bytes at {offset} of a {}-byte buffer",
                buffer.inner.length
            ),
        );
    }
    let (to, at) = buffer.device_range(offset, size);
    encoder.track_fill(Operand::Buffer(to, at, size));
    // SAFETY: recording into this command buffer.
    encoder.record_named("blit fillBuffer", || unsafe {
        command.gpu.device.cmd_fill_buffer(
            command.command_buffer,
            to,
            at,
            size,
            u32::from_ne_bytes([value; 4]),
        );
    });
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "C" fn copy_buffer_to_texture(
    receiver: Id,
    sel: Sel,
    source: Id,
    source_offset: u64,
    bytes_per_row: u64,
    bytes_per_image: u64,
    size: MtlSize,
    destination: Id,
    slice: u64,
    level: u64,
    origin: MtlOrigin,
) {
    unsafe {
        copy_buffer_to_texture_options(
            receiver,
            sel,
            source,
            source_offset,
            bytes_per_row,
            bytes_per_image,
            size,
            destination,
            slice,
            level,
            origin,
            0,
        )
    }
}

/// The one aspect of `image` a copy with these `MTLBlitOption`s names. Metal
/// has a copy of a combined depth/stencil texture name exactly one of them.
fn blit_aspect(image: &crate::gpu::GpuImage, options: u64) -> Option<vk::ImageAspectFlags> {
    const DEPTH_FROM_DEPTH_STENCIL: u64 = 1;
    const STENCIL_FROM_DEPTH_STENCIL: u64 = 2;
    let aspect = match options & (DEPTH_FROM_DEPTH_STENCIL | STENCIL_FROM_DEPTH_STENCIL) {
        0 => image.aspect,
        DEPTH_FROM_DEPTH_STENCIL => vk::ImageAspectFlags::DEPTH,
        STENCIL_FROM_DEPTH_STENCIL => vk::ImageAspectFlags::STENCIL,
        _ => return None,
    };
    (aspect.as_raw().is_power_of_two() && image.aspect.contains(aspect)).then_some(aspect)
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "C" fn copy_buffer_to_texture_options(
    receiver: Id,
    _sel: Sel,
    source: Id,
    source_offset: u64,
    bytes_per_row: u64,
    bytes_per_image: u64,
    size: MtlSize,
    destination: Id,
    slice: u64,
    level: u64,
    origin: MtlOrigin,
    options: u64,
) {
    // SAFETY: an encoder of this crate's.
    let encoder = unsafe { EncoderHandle::of(receiver) };
    encoder.call(move |encoder| {
        record_copy_buffer_to_texture_options(
            encoder,
            source,
            source_offset,
            bytes_per_row,
            bytes_per_image,
            size,
            destination,
            slice,
            level,
            origin,
            options,
        )
    });
}

#[allow(clippy::too_many_arguments)]
fn record_copy_buffer_to_texture_options(
    encoder: &mut Encoder,
    source: Id,
    source_offset: u64,
    bytes_per_row: u64,
    bytes_per_image: u64,
    size: MtlSize,
    destination: Id,
    slice: u64,
    level: u64,
    origin: MtlOrigin,
    options: u64,
) {
    if source.is_null() || destination.is_null() {
        return;
    }
    let command = encoder.command();
    command.leave_redrawing();
    // SAFETY: only resources of this crate's reach a blit encoder.
    let (from, to) = unsafe {
        (
            object::body::<Buffer>(source),
            object::body_ref::<Texture>(destination),
        )
    };
    if to.is_texture_buffer() {
        return refuse("copyFromBuffer:toTexture:", "a texture buffer has no image");
    }
    let checked = match to.image.region(gpu::Region {
        level,
        slice,
        origin: [origin.x, origin.y, origin.z],
        size: [size.width, size.height, size.depth],
    }) {
        Ok(checked) => checked,
        Err(reason) => return refuse("copyFromBuffer:toTexture:", reason),
    };
    let Some(aspect) = blit_aspect(&to.image, options) else {
        return refuse(
            "copyFromBuffer:toTexture:",
            format!(
                "options {options:#x} do not name one aspect of a {:?} texture",
                to.image.format
            ),
        );
    };
    let Some(layout) = linear_layout(&to.image, aspect, &size, bytes_per_row, bytes_per_image)
    else {
        return refuse(
            "copyFromBuffer:toTexture:",
            format!("{bytes_per_row} bytes a row and {bytes_per_image} an image"),
        );
    };
    let total = layout.total;
    if !holds(from, source_offset, total) {
        return refuse(
            "copyFromBuffer:toTexture:",
            format!(
                "{total} bytes at {source_offset} of a {}-byte buffer",
                from.inner.length
            ),
        );
    }
    if crate::materials::on() && !from.inner.contents.is_null() {
        // SAFETY: the buffer is mapped, and holds this much from there.
        let bytes = unsafe {
            let begin = from.inner.contents.add(source_offset as usize);
            std::slice::from_raw_parts(begin, total as usize)
        };
        if let Some(other) = crate::materials::uploaded(to, &checked, bytes, bytes_per_row) {
            return record_material(encoder, destination, other);
        }
    }
    let (buffer, source_offset) = command.copy_source(source, source_offset, total);
    if buffer == vk::Buffer::null() {
        return refuse("copyFromBuffer:toTexture:", UNREACHABLE);
    }
    encoder.track_copy(
        Operand::Buffer(buffer, source_offset, total),
        Operand::Texture(
            destination,
            to.image.image,
            Texels::of(aspect, &checked, checked.size),
        ),
    );
    // SAFETY: recording into this command buffer; the image is in GENERAL.
    encoder.record_named("blit copyBufferToTexture", || unsafe {
        for copy in layout.copies(source_offset, aspect, &checked) {
            command.gpu.device.cmd_copy_buffer_to_image(
                command.command_buffer,
                buffer,
                to.image.image,
                vk::ImageLayout::GENERAL,
                &[copy],
            );
        }
    });
}

/// Copy a picture of [`crate::materials`] in place of what a program does.
fn record_material(encoder: &mut Encoder, destination: Id, other: crate::materials::Upload) {
    if other.copies.is_empty() {
        return;
    }
    let command = encoder.command();
    let length = other.bytes.len() as u64;
    let Some((buffer, offset, target)) = command.arena.reserve_snapshot(command.gpu, length) else {
        return refuse("a material", "there is no memory to upload it from");
    };
    // SAFETY: memory reserved for this many bytes, and a texture of this crate's.
    let to = unsafe {
        std::ptr::copy_nonoverlapping(other.bytes.as_ptr(), target, other.bytes.len());
        object::body_ref::<Texture>(destination)
    };
    encoder.track_copy(
        Operand::Buffer(buffer, offset, length),
        Operand::Texture(destination, to.image.image, Texels::all(&to.image)),
    );
    let mut copies = other.copies;
    for copy in &mut copies {
        copy.buffer_offset += offset;
    }
    // SAFETY: recording into this command buffer; the image is in GENERAL.
    encoder.record_named("blit material", || unsafe {
        command.gpu.device.cmd_copy_buffer_to_image(
            command.command_buffer,
            buffer,
            to.image.image,
            vk::ImageLayout::GENERAL,
            &copies,
        );
    });
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "C" fn copy_texture_to_buffer(
    receiver: Id,
    sel: Sel,
    source: Id,
    slice: u64,
    level: u64,
    origin: MtlOrigin,
    size: MtlSize,
    destination: Id,
    destination_offset: u64,
    bytes_per_row: u64,
    bytes_per_image: u64,
) {
    unsafe {
        copy_texture_to_buffer_options(
            receiver,
            sel,
            source,
            slice,
            level,
            origin,
            size,
            destination,
            destination_offset,
            bytes_per_row,
            bytes_per_image,
            0,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "C" fn copy_texture_to_buffer_options(
    receiver: Id,
    _sel: Sel,
    source: Id,
    slice: u64,
    level: u64,
    origin: MtlOrigin,
    size: MtlSize,
    destination: Id,
    destination_offset: u64,
    bytes_per_row: u64,
    bytes_per_image: u64,
    options: u64,
) {
    // SAFETY: an encoder of this crate's.
    let encoder = unsafe { EncoderHandle::of(receiver) };
    encoder.call(move |encoder| {
        record_copy_texture_to_buffer_options(
            encoder,
            source,
            slice,
            level,
            origin,
            size,
            destination,
            destination_offset,
            bytes_per_row,
            bytes_per_image,
            options,
        )
    });
}

#[allow(clippy::too_many_arguments)]
fn record_copy_texture_to_buffer_options(
    encoder: &mut Encoder,
    source: Id,
    slice: u64,
    level: u64,
    origin: MtlOrigin,
    size: MtlSize,
    destination: Id,
    destination_offset: u64,
    bytes_per_row: u64,
    bytes_per_image: u64,
    options: u64,
) {
    if source.is_null() || destination.is_null() {
        return;
    }
    let command = encoder.command();
    command.leave_redrawing();
    // SAFETY: only resources of this crate's reach a blit encoder.
    let (from, to) = unsafe {
        (
            object::body_ref::<Texture>(source),
            object::body::<Buffer>(destination),
        )
    };
    if from.is_texture_buffer() {
        return refuse("copyFromTexture:toBuffer:", "a texture buffer has no image");
    }
    let checked = match from.image.region(gpu::Region {
        level,
        slice,
        origin: [origin.x, origin.y, origin.z],
        size: [size.width, size.height, size.depth],
    }) {
        Ok(checked) => checked,
        Err(reason) => return refuse("copyFromTexture:toBuffer:", reason),
    };
    let Some(aspect) = blit_aspect(&from.image, options) else {
        return refuse(
            "copyFromTexture:toBuffer:",
            format!(
                "options {options:#x} do not name one aspect of a {:?} texture",
                from.image.format
            ),
        );
    };
    let Some(layout) = linear_layout(&from.image, aspect, &size, bytes_per_row, bytes_per_image)
    else {
        return refuse(
            "copyFromTexture:toBuffer:",
            format!("{bytes_per_row} bytes a row and {bytes_per_image} an image"),
        );
    };
    let total = layout.total;
    if !holds(to, destination_offset, total) {
        return refuse(
            "copyFromTexture:toBuffer:",
            format!(
                "{total} bytes at {destination_offset} of a {}-byte buffer",
                to.inner.length
            ),
        );
    }
    let (buffer, destination_offset) = to.device_range(destination_offset, total);
    if buffer == vk::Buffer::null() {
        return refuse("copyFromTexture:toBuffer:", UNREACHABLE);
    }
    encoder.track_copy(
        Operand::Texture(
            source,
            from.image.image,
            Texels::of(aspect, &checked, checked.size),
        ),
        Operand::Buffer(buffer, destination_offset, total),
    );
    // SAFETY: recording into this command buffer; the image is in GENERAL.
    encoder.record_named("blit copyTextureToBuffer", || unsafe {
        for copy in layout.copies(destination_offset, aspect, &checked) {
            command.gpu.device.cmd_copy_image_to_buffer(
                command.command_buffer,
                from.image.image,
                vk::ImageLayout::GENERAL,
                buffer,
                &[copy],
            );
        }
    });
}

#[allow(clippy::too_many_arguments)]
/// `-copyFromTexture:sourceSlice:sourceLevel:toTexture:destinationSlice:destinationLevel:sliceCount:levelCount:`:
/// whole levels of a run of slices, each the size of the source's level.
pub(super) unsafe extern "C" fn copy_texture_slices(
    receiver: Id,
    sel: Sel,
    source: Id,
    source_slice: u64,
    source_level: u64,
    destination: Id,
    destination_slice: u64,
    destination_level: u64,
    slice_count: u64,
    level_count: u64,
) {
    if source.is_null() || destination.is_null() {
        return;
    }
    let from = unsafe { object::body_ref::<Texture>(source) };
    let origin = MtlOrigin { x: 0, y: 0, z: 0 };
    for level in 0..level_count {
        let [width, height, depth] = from.image.level_extent((source_level + level) as u32);
        let size = MtlSize {
            width: width.into(),
            height: height.into(),
            depth: depth.into(),
        };
        for slice in 0..slice_count {
            unsafe {
                copy_texture_to_texture(
                    receiver,
                    sel,
                    source,
                    source_slice + slice,
                    source_level + level,
                    origin,
                    size,
                    destination,
                    destination_slice + slice,
                    destination_level + level,
                    origin,
                )
            };
        }
    }
}

pub(super) unsafe extern "C" fn copy_texture_to_texture(
    receiver: Id,
    _sel: Sel,
    source: Id,
    source_slice: u64,
    source_level: u64,
    source_origin: MtlOrigin,
    size: MtlSize,
    destination: Id,
    destination_slice: u64,
    destination_level: u64,
    destination_origin: MtlOrigin,
) {
    // SAFETY: an encoder of this crate's.
    let encoder = unsafe { EncoderHandle::of(receiver) };
    encoder.call(move |encoder| {
        record_copy_texture_to_texture(
            encoder,
            source,
            source_slice,
            source_level,
            source_origin,
            size,
            destination,
            destination_slice,
            destination_level,
            destination_origin,
        )
    });
}

#[allow(clippy::too_many_arguments)]
fn record_copy_texture_to_texture(
    encoder: &mut Encoder,
    source: Id,
    source_slice: u64,
    source_level: u64,
    source_origin: MtlOrigin,
    size: MtlSize,
    destination: Id,
    destination_slice: u64,
    destination_level: u64,
    destination_origin: MtlOrigin,
) {
    if source.is_null() || destination.is_null() {
        return;
    }
    let command = encoder.command();
    // SAFETY: only textures of this crate's reach a blit encoder.
    let (from, to) = unsafe {
        (
            object::body_ref::<Texture>(source),
            object::body_ref::<Texture>(destination),
        )
    };
    if from.is_texture_buffer() || to.is_texture_buffer() {
        return refuse(
            "copyFromTexture:toTexture:",
            "a texture buffer has no image",
        );
    }
    let source_region = gpu::Region {
        level: source_level,
        slice: source_slice,
        origin: [source_origin.x, source_origin.y, source_origin.z],
        size: [size.width, size.height, size.depth],
    };
    let destination_region = gpu::Region {
        level: destination_level,
        slice: destination_slice,
        origin: [
            destination_origin.x,
            destination_origin.y,
            destination_origin.z,
        ],
        size: [size.width, size.height, size.depth],
    };
    let (source_checked, destination_checked) = match (
        from.image.region(source_region),
        to.image.region(destination_region),
    ) {
        (Ok(source), Ok(destination)) => (source, destination),
        (Err(reason), _) | (_, Err(reason)) => {
            return refuse("copyFromTexture:toTexture:", reason);
        }
    };
    let region = vk::ImageCopy::default()
        .src_subresource(vk::ImageSubresourceLayers {
            aspect_mask: from.image.aspect,
            mip_level: source_checked.level,
            base_array_layer: source_checked.slice,
            layer_count: 1,
        })
        .src_offset(vk::Offset3D {
            x: source_checked.origin[0] as i32,
            y: source_checked.origin[1] as i32,
            z: source_checked.origin[2] as i32,
        })
        .dst_subresource(vk::ImageSubresourceLayers {
            aspect_mask: to.image.aspect,
            mip_level: destination_checked.level,
            base_array_layer: destination_checked.slice,
            layer_count: 1,
        })
        .dst_offset(vk::Offset3D {
            x: destination_checked.origin[0] as i32,
            y: destination_checked.origin[1] as i32,
            z: destination_checked.origin[2] as i32,
        })
        // One extent serves both images, and each clamps to its own level.
        .extent(vk::Extent3D {
            width: source_checked.size[0].min(destination_checked.size[0]),
            height: source_checked.size[1].min(destination_checked.size[1]),
            depth: source_checked.size[2].min(destination_checked.size[2]),
        });
    let extent = region.extent;
    let copied = [extent.width, extent.height, extent.depth];
    let all = |image: &crate::gpu::GpuImage| {
        (image.levels, image.layers) == (1, 1) && copied == image.level_extent(0)
    };
    command.redraw_copy(from.image.image, to.image.image, all(&to.image));
    encoder.track_copy(
        Operand::Texture(
            source,
            from.image.image,
            Texels::of(from.image.aspect, &source_checked, copied),
        ),
        Operand::Texture(
            destination,
            to.image.image,
            Texels::of(to.image.aspect, &destination_checked, copied),
        ),
    );
    // SAFETY: recording into this command buffer; both images are in GENERAL.
    encoder.record_named("blit copyTexture", || unsafe {
        command.gpu.device.cmd_copy_image(
            command.command_buffer,
            from.image.image,
            vk::ImageLayout::GENERAL,
            to.image.image,
            vk::ImageLayout::GENERAL,
            &[region],
        );
    });
}

/// `-generateMipmapsForTexture:`: a chain of halving blits, which is what
/// Metal's own implementation does for a colour texture.
pub(super) unsafe extern "C" fn generate_mipmaps(receiver: Id, _sel: Sel, texture: Id) {
    // SAFETY: an encoder of this crate's.
    let encoder = unsafe { EncoderHandle::of(receiver) };
    encoder.call(move |encoder| record_generate_mipmaps(encoder, texture));
}

#[allow(clippy::too_many_arguments)]
fn record_generate_mipmaps(encoder: &mut Encoder, texture: Id) {
    if texture.is_null() {
        return;
    }
    let command = encoder.command();
    // SAFETY: only a texture of this crate's reaches a blit encoder.
    let image = unsafe { object::body_ref::<Texture>(texture) };
    if image.is_texture_buffer() {
        return gpu::trace("generateMipmapsForTexture: of a texture buffer, which has no image");
    }
    command.redraw_copy(image.image.image, image.image.image, true);
    let whole = Operand::Texture(texture, image.image.image, Texels::all(&image.image));
    encoder.track_copy(whole, whole);
    let device = &command.gpu.device;
    let vk_command = command.command_buffer;
    let (base, layer) = (image.image.base_level, image.image.base_layer);
    // The far corner of a level, whose depth is one but for a 3D texture.
    let corner = |level: u32| {
        let [x, y, z] = image.image.level_extent(level).map(|axis| axis as i32);
        vk::Offset3D { x, y, z }
    };
    for level in base + 1..base + image.image.levels {
        if level > base + 1 {
            // Each level is made from the one the last blit made.
            command.order_copies();
        }
        let blit = vk::ImageBlit::default()
            .src_subresource(vk::ImageSubresourceLayers {
                aspect_mask: image.image.aspect,
                mip_level: level - 1,
                base_array_layer: layer,
                layer_count: image.image.layers,
            })
            .src_offsets([vk::Offset3D::default(), corner(level - 1)])
            .dst_subresource(vk::ImageSubresourceLayers {
                aspect_mask: image.image.aspect,
                mip_level: level,
                base_array_layer: layer,
                layer_count: image.image.layers,
            })
            .dst_offsets([vk::Offset3D::default(), corner(level)]);
        // SAFETY: recording into this command buffer; the image is in GENERAL.
        encoder.record_named("blit generateMipmaps", || unsafe {
            device.cmd_blit_image(
                vk_command,
                image.image.image,
                vk::ImageLayout::GENERAL,
                image.image.image,
                vk::ImageLayout::GENERAL,
                &[blit],
                vk::Filter::LINEAR,
            );
        });
    }
}
