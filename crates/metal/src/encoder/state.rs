use super::*;

// Each setter below notes the call on the guest's thread; the methods of
// [`Encoder`] under them are what the recorder runs.

pub(super) const COMPUTE: usize = 0;

pub(super) const VERTEX: usize = 1;

pub(super) const FRAGMENT: usize = 2;
/// Each stage's name, by its index above, for diagnostics.
pub(super) const STAGE_NAMES: [&str; 3] = ["kernel", "vertex", "fragment"];

pub(super) unsafe extern "C" fn set_compute_pipeline(receiver: Id, _sel: Sel, pipeline: Id) {
    // SAFETY: an encoder of this crate's.
    let encoder = unsafe { EncoderHandle::of(receiver) };
    // SAFETY: a compute pipeline of this crate's, or null.
    if !pipeline.is_null()
        && unsafe { object::body_ref::<ComputePipeline>(pipeline) }
            .layouts
            .reads_argument_buffers()
    {
        encoder.record_rest_here();
    }
    encoder.call(move |encoder| encoder.compute_pipeline = pipeline);
}

pub(super) unsafe extern "C" fn set_render_pipeline(receiver: Id, _sel: Sel, pipeline: Id) {
    // SAFETY: an encoder of this crate's.
    unsafe { EncoderHandle::of(receiver) }.set_render_pipeline(pipeline);
}

pub(super) unsafe extern "C" fn set_depth_stencil_state(receiver: Id, _sel: Sel, state: Id) {
    // SAFETY: an encoder of this crate's.
    unsafe { EncoderHandle::of(receiver) }.set_depth_stencil(state);
}

pub(super) unsafe extern "C" fn set_buffer<const STAGE: usize>(
    receiver: Id,
    _sel: Sel,
    buffer: Id,
    offset: u64,
    index: u64,
) {
    // SAFETY: an encoder of this crate's.
    unsafe { EncoderHandle::of(receiver) }.set_buffer(STAGE, index, buffer, offset);
}

/// `-setBytes:length:atIndex:` and its per-stage spellings.
///
/// Metal's small inline constants, which have no `MTLBuffer` of their own. The
/// bytes are copied into the command buffer's upload chunks, which outlive the
/// recording exactly as a bound buffer does. Metal's own limit is four
/// kilobytes; a larger one is refused rather than quietly turned into an
/// allocation the guest never asked for.
///
/// A game calls this for nearly every draw, so it must not make an object: a
/// whole `MTLBuffer` here was a heap lock, a `VkBuffer`, a memory bind and two
/// trips through the Objective-C runtime's global retain table per call.
pub(super) unsafe extern "C" fn set_bytes<const STAGE: usize>(
    receiver: Id,
    _sel: Sel,
    bytes: *const u8,
    length: u64,
    index: u64,
) {
    const LIMIT: u64 = 4096;
    // SAFETY: an encoder of this crate's.
    let encoder = unsafe { EncoderHandle::of(receiver) };
    if bytes.is_null() || length == 0 || length > LIMIT {
        gpu::trace(format!("setBytes:length:atIndex: refused {length} byte(s)"));
        return;
    }
    stats::count(Counter::SetBytesCalls);
    stats::add(Counter::SetBytesBytes, length);
    // SAFETY: the guest promised `length` readable bytes.
    let source = unsafe { std::slice::from_raw_parts(bytes, length as usize) };
    let Some(copy) = encoder.upload(source) else {
        return;
    };
    encoder.forget_buffer(STAGE, index);
    encoder.emit(Op::SetUpload {
        stage: STAGE as u8,
        index: index.min(u64::from(u32::MAX)) as u32,
        buffer: copy.0,
        offset: copy.1,
        length: length as u32,
    });
    if crate::capture::enabled() {
        let bytes = source.to_vec();
        encoder.emit(Op::Call(Box::new(move |encoder| {
            encoder.note_capture_constants(STAGE, index as usize, 0, 0, bytes);
        })));
    }
}

pub(super) unsafe extern "C" fn set_buffer_offset<const STAGE: usize>(
    receiver: Id,
    _sel: Sel,
    offset: u64,
    index: u64,
) {
    // SAFETY: an encoder of this crate's.
    unsafe { EncoderHandle::of(receiver) }.set_buffer_offset(STAGE, index, offset);
}

pub(super) unsafe extern "C" fn set_texture<const STAGE: usize>(
    receiver: Id,
    _sel: Sel,
    texture: Id,
    index: u64,
) {
    // SAFETY: an encoder of this crate's.
    unsafe { EncoderHandle::of(receiver) }.set_texture(STAGE, index, texture);
}

/// `-waitForFence:`, `-useResource:` and `-useHeap:` and their forms with
/// stages: an encoder reads what earlier work wrote through a resource it
/// does not name, so it waits for all the work before it. A compute encoder
/// already does.
pub(super) unsafe extern "C" fn order_after_earlier_passes(receiver: Id, _sel: Sel) {
    // SAFETY: an encoder of this crate's.
    unsafe { EncoderHandle::of(receiver) }.call(|encoder| match encoder.kind {
        // A blit's copies wait as they are recorded, so this one waits now.
        Kind::Blit => {
            if encoder.command().flush_hazards() {
                encoder.copy_accesses.clear();
            }
        }
        Kind::Compute | Kind::Render => encoder.writes_elsewhere = true,
    });
}

/// `-useResource:usage:` and its form with stages: as
/// [`order_after_earlier_passes`], and a texture may be read from here on.
pub(super) unsafe extern "C" fn use_resource(receiver: Id, sel: Sel, resource: Id) {
    if object::is_kind(resource, c"RosemaryMTLTexture") {
        let image = hazards::tracked_image(resource);
        // SAFETY: an encoder of this crate's.
        unsafe { EncoderHandle::of(receiver) }.call(move |encoder| {
            encoder.command().note_surface_use(resource);
            if let Some(image) = image {
                encoder.note_indirect_read(image);
            }
        });
    }
    // SAFETY: as the caller guarantees.
    unsafe { order_after_earlier_passes(receiver, sel) };
}

pub(super) unsafe extern "C" fn set_sampler<const STAGE: usize>(
    receiver: Id,
    _sel: Sel,
    sampler: Id,
    index: u64,
) {
    // SAFETY: an encoder of this crate's.
    unsafe { EncoderHandle::of(receiver) }.set_sampler(STAGE, index, sampler);
}

/// `-setSamplerState:lodMinClamp:lodMaxClamp:atIndex:` and its per-stage
/// spellings.
pub(super) unsafe extern "C" fn set_sampler_clamped<const STAGE: usize>(
    receiver: Id,
    sel: Sel,
    sampler: Id,
    min: f32,
    max: f32,
    index: u64,
) {
    let sampler = match sampler.is_null() {
        true => sampler,
        // SAFETY: a sampler state of this crate's, which only this crate makes.
        false => {
            unsafe { object::body_ref::<SamplerState>(sampler) }.with_clamps(sampler, min, max)
        }
    };
    // SAFETY: the plain setter's own arguments.
    unsafe { set_sampler::<STAGE>(receiver, sel, sampler, index) };
}

pub(super) unsafe extern "C" fn set_stencil_reference(receiver: Id, _sel: Sel, value: u32) {
    // SAFETY: an encoder of this crate's.
    unsafe { EncoderHandle::of(receiver) }.emit(Op::SetStencilReference(value));
}

/// The raster states a draw's pipeline variant is chosen by. One function
/// each rather than one which reads the selector's name: a game sets them
/// for nearly every draw.
macro_rules! raster_setter {
    ($name:ident, $op:ident, $field:ident) => {
        pub(super) unsafe extern "C" fn $name(receiver: Id, _sel: Sel, value: u64) {
            // SAFETY: an encoder of this crate's.
            unsafe { EncoderHandle::of(receiver) }.emit(Op::$op(value));
        }

        impl Encoder {
            pub(super) fn $name(&mut self, value: u64) {
                if self.$field != value {
                    self.$field = value;
                    self.variant_stale = true;
                }
            }
        }
    };
}

raster_setter!(set_cull_mode, SetCullMode, cull_mode);
raster_setter!(set_front_facing_winding, SetWinding, winding);
raster_setter!(set_triangle_fill_mode, SetFillMode, fill_mode);
raster_setter!(set_depth_clip_mode, SetDepthClip, depth_clip);

pub(super) unsafe extern "C" fn set_depth_bias(
    receiver: Id,
    _sel: Sel,
    bias: f32,
    slope_scale: f32,
    clamp: f32,
) {
    // SAFETY: an encoder of this crate's.
    unsafe { EncoderHandle::of(receiver) }.emit(Op::SetDepthBias(DepthBias {
        bias,
        slope_scale,
        clamp,
    }));
}

pub(super) unsafe extern "C" fn set_blend_color(
    receiver: Id,
    _sel: Sel,
    red: f32,
    green: f32,
    blue: f32,
    alpha: f32,
) {
    // SAFETY: an encoder of this crate's.
    unsafe { EncoderHandle::of(receiver) }.call(move |encoder| {
        let command = encoder.command();
        // SAFETY: recording into this command buffer.
        unsafe {
            command
                .gpu
                .device
                .cmd_set_blend_constants(command.command_buffer, &[red, green, blue, alpha])
        };
    });
}

/// `-setBuffers:offsets:withRange:` and its per-stage spellings: one
/// `-setBuffer:offset:atIndex:` per element of the range.
pub(super) unsafe extern "C" fn set_buffers<const STAGE: usize>(
    receiver: Id,
    sel: Sel,
    buffers: *const Id,
    offsets: *const u64,
    range: NsRange,
) {
    if buffers.is_null() || offsets.is_null() {
        return;
    }
    for at in 0..range.length as usize {
        // SAFETY: the guest passed `range.length` buffers and offsets.
        let (buffer, offset) = unsafe { (*buffers.add(at), *offsets.add(at)) };
        unsafe { set_buffer::<STAGE>(receiver, sel, buffer, offset, range.location + at as u64) };
    }
}

/// `-setTextures:withRange:` and its per-stage spellings.
pub(super) unsafe extern "C" fn set_textures<const STAGE: usize>(
    receiver: Id,
    sel: Sel,
    textures: *const Id,
    range: NsRange,
) {
    if textures.is_null() {
        return;
    }
    for at in 0..range.length as usize {
        // SAFETY: the guest passed `range.length` textures.
        let texture = unsafe { *textures.add(at) };
        unsafe { set_texture::<STAGE>(receiver, sel, texture, range.location + at as u64) };
    }
}

/// `-setSamplerStates:withRange:` and its per-stage spellings.
pub(super) unsafe extern "C" fn set_samplers<const STAGE: usize>(
    receiver: Id,
    sel: Sel,
    samplers: *const Id,
    range: NsRange,
) {
    if samplers.is_null() {
        return;
    }
    for at in 0..range.length as usize {
        // SAFETY: the guest passed `range.length` samplers.
        let sampler = unsafe { *samplers.add(at) };
        unsafe { set_sampler::<STAGE>(receiver, sel, sampler, range.location + at as u64) };
    }
}

/// `-setStencilFrontReferenceValue:backReferenceValue:`.
pub(super) unsafe extern "C" fn set_stencil_references(
    receiver: Id,
    _sel: Sel,
    front: u32,
    back: u32,
) {
    // SAFETY: an encoder of this crate's.
    unsafe { EncoderHandle::of(receiver) }
        .call(move |encoder| encoder.set_stencil_references(front, back));
}

// The objects these name are kept by the command buffer's handle.
impl Encoder {
    pub(super) fn set_render_pipeline(&mut self, pipeline: Id) {
        self.render_pipeline = pipeline;
        self.variant_stale = true;
    }

    pub(super) fn set_depth_stencil(&mut self, state: Id) {
        self.depth_state = state;
        self.variant_stale = true;
    }

    pub(super) fn set_buffer(&mut self, stage: usize, index: usize, buffer: Id, offset: u64) {
        if let Some(buffers) = &mut self.overlay_buffers
            && stage == VERTEX
        {
            buffers[index] = (buffer, offset);
        }
        if self.late_warp.is_some() && (stage, index) == (VERTEX, 0) {
            self.late_warp_buffer = buffer;
            self.look_for_camera(offset);
        }
        if let Some(slot) = moving_slot(index) {
            self.redraw_buffers[stage][slot] = buffer;
            self.note_moving(stage, slot, offset);
        }
        if self.captures_constants() {
            self.capture_buffers
                .retain(|(slot, _)| *slot != (stage, index));
            if !buffer.is_null() {
                self.capture_buffers.push(((stage, index), buffer));
                self.snapshot_buffer(stage, index, buffer, offset);
            }
        }
        self.dirty.insert(Table::Buffers, stage, index);
        self.buffers[stage][index] = if buffer.is_null() {
            BufferBinding::default()
        } else {
            // SAFETY: only a buffer of this crate's is ever bound.
            let body = unsafe { object::body_ref::<Buffer>(buffer) };
            let (device, base) = self
                .command()
                .own_copy(buffer)
                .unwrap_or_else(|| (body.device_buffer(), 0));
            BufferBinding {
                buffer: device,
                base,
                offset: base + offset,
                end: base + body.inner.length,
                range: vk::WHOLE_SIZE,
                uploaded: false,
                object: buffer,
            }
        };
        self.note_buffer_read(buffer);
    }

    pub(super) fn set_buffer_offset(&mut self, stage: usize, index: usize, offset: u64) {
        if let Some(buffers) = &mut self.overlay_buffers
            && stage == VERTEX
        {
            buffers[index].1 = offset;
        }
        if self.late_warp.is_some() && (stage, index) == (VERTEX, 0) {
            self.look_for_camera(offset);
        }
        if let Some(slot) = moving_slot(index) {
            self.note_moving(stage, slot, offset);
        }
        if self.captures_constants()
            && let Some(&(_, buffer)) = self
                .capture_buffers
                .iter()
                .find(|(slot, _)| *slot == (stage, index))
        {
            self.snapshot_buffer(stage, index, buffer, offset);
        }
        self.dirty.insert(Table::Buffers, stage, index);
        let slot = &mut self.buffers[stage][index];
        slot.offset = slot.base + offset;
        // Metal allows this only on a buffer set with `-setBuffer:`. On a
        // `-setBytes:` copy it would move a dynamic offset past the bytes the
        // chunk was written with, so it stays an ordinary descriptor.
        slot.uploaded = false;
    }

    /// Bind `length` bytes copied to `offset` of an upload chunk.
    pub(super) fn set_upload(
        &mut self,
        stage: usize,
        index: usize,
        buffer: vk::Buffer,
        offset: u64,
        length: u64,
    ) {
        self.dirty.insert(Table::Buffers, stage, index);
        if let Some(slot) = self.buffers[stage].get_mut(index) {
            *slot = BufferBinding {
                buffer,
                base: 0,
                offset,
                end: offset + length,
                range: length,
                uploaded: true,
                object: std::ptr::null_mut(),
            };
        }
    }

    pub(super) fn set_texture(&mut self, stage: usize, index: usize, texture: Id) {
        if let Some(slot) = self.textures[stage].get_mut(index) {
            *slot = texture;
            self.dirty.insert(Table::Textures, stage, index);
        }
        self.command().note_surface_use(texture);
        self.note_read(texture);
        if self.capture_pass.is_some() {
            self.note_capture_read(stage, index, texture);
        }
    }

    /// `ROSEMARY_LATE_WARP`: look for a camera at `offset` of the buffer at
    /// vertex slot 0, as the host sees it now.
    fn look_for_camera(&mut self, offset: u64) {
        let buffer = self.late_warp_buffer;
        let Some(candidate) = self.late_warp.as_mut().filter(|c| c.wants_camera()) else {
            return;
        };
        if buffer.is_null() {
            return;
        }
        // SAFETY: only a buffer of this crate's is ever bound.
        let inner = &unsafe { object::body_ref::<Buffer>(buffer) }.inner;
        let length = crate::latewarp::CAMERA_BYTES as u64;
        if inner.contents.is_null()
            || offset
                .checked_add(length)
                .is_none_or(|end| end > inner.length)
        {
            return;
        }
        // SAFETY: the mapping covers `inner.length` bytes, and the camera's
        // bytes end within it.
        let bytes = unsafe {
            std::slice::from_raw_parts(inner.contents.add(offset as usize), length as usize)
        };
        let (jitter, scale) = candidate.look(bytes);
        self.viewports.set_moved(jitter, scale);
    }

    /// `ROSEMARY_TICK_FPS`: remember what may be a camera at `offset` of the
    /// buffer at slot 0 of `stage`, or bodies' places or bones at their vertex slots:
    /// `slot` of [`crate::redraw::MOVING_SLOTS`].
    fn note_moving(&mut self, stage: usize, slot: usize, offset: u64) {
        let buffer = self.redraw_buffers[stage][slot];
        if buffer.is_null() || !(slot == 0 || stage == VERTEX) || self.kind != Kind::Render {
            return;
        }
        // SAFETY: only a buffer of this crate's is ever bound.
        let body = unsafe { object::body_ref::<Buffer>(buffer) };
        let inner = &body.inner;
        if inner.contents.is_null() || offset >= inner.length {
            return;
        }
        // SAFETY: the mapping covers `inner.length` bytes, and the command
        // buffer keeps the buffer for as long as its frame is held.
        let own = self.command().own_copy(buffer);
        let copied = own.is_some() || body.device_copy().is_some();
        let (at, length, device) = unsafe {
            (
                inner.contents.add(offset as usize),
                (inner.length - offset) as usize,
                match own {
                    Some((copy, base)) => (copy, base + offset),
                    None => body.device_range(offset, inner.length - offset),
                },
            )
        };
        let drawing = &mut self.command().drawing;
        // SAFETY: as above.
        match slot {
            0 => unsafe { crate::redraw::Block::camera_at(at, length, device, copied) }
                .into_iter()
                .for_each(|block| drawing.note_camera(block)),
            1 => unsafe { crate::redraw::Block::bodies_at(at, length, device, copied) }
                .into_iter()
                .for_each(|block| drawing.note_bodies(block)),
            _ => unsafe { crate::redraw::Block::bones_at(at, length, device, copied) }
                .into_iter()
                .for_each(|block| drawing.note_bones(block)),
        }
    }

    /// Whether this pass is captured and has a depth target: a 3D pass, whose
    /// constants may hold its camera.
    fn captures_constants(&self) -> bool {
        self.capture_pass.is_some() && self.capture_targets.iter().any(|t| t.role == "d")
    }

    /// Keep a window of a bound buffer's CPU-visible bytes from `offset`.
    fn snapshot_buffer(&mut self, stage: usize, index: usize, buffer: Id, offset: u64) {
        // SAFETY: only a buffer of this crate's is ever bound.
        let inner = &unsafe { object::body_ref::<Buffer>(buffer) }.inner;
        if inner.contents.is_null() || offset >= inner.length {
            return;
        }
        let length = (inner.length - offset).min(crate::capture::CONSTANTS_WINDOW) as usize;
        // SAFETY: the mapping covers `inner.length` bytes, and the window
        // ends within it.
        let bytes =
            unsafe { std::slice::from_raw_parts(inner.contents.add(offset as usize), length) };
        self.note_capture_constants(stage, index, buffer as u64, offset, bytes.to_vec());
    }

    /// Record constants for `passNNNN-constants.bin`, once per slot and content.
    pub(super) fn note_capture_constants(
        &mut self,
        stage: usize,
        index: usize,
        buffer: u64,
        offset: u64,
        bytes: Vec<u8>,
    ) {
        if !self.captures_constants() {
            return;
        }
        let known = self
            .capture_constants
            .iter()
            .any(|seen| (seen.stage, seen.index) == (stage, index) && seen.bytes == bytes);
        if !known {
            self.capture_constants.push(crate::capture::Constants {
                stage,
                index,
                buffer,
                offset,
                bytes,
            });
        }
    }

    /// Remember a texture a captured pass binds, by the image it sees into.
    fn note_capture_read(&mut self, stage: usize, index: usize, texture: Id) {
        let mut root = texture;
        while !root.is_null() {
            // SAFETY: only textures of this crate's are bound, and a view
            // retains the texture it sees into.
            let body = unsafe { object::body_ref::<Texture>(root) };
            if body.parent.is_null() {
                break;
            }
            root = body.parent;
        }
        if root.is_null() {
            return;
        }
        // SAFETY: as above.
        let image = &unsafe { object::body_ref::<Texture>(root) }.image;
        let read = crate::capture::Read {
            stage,
            index,
            image: image.image,
            width: image.width,
            height: image.height,
            format: image.format,
        };
        let known = self.capture_reads.iter().any(|seen| {
            (seen.stage, seen.index, seen.image) == (read.stage, read.index, read.image)
        });
        if !known {
            self.capture_reads.push(read);
        }
    }

    pub(super) fn set_sampler(&mut self, stage: usize, index: usize, sampler: Id) {
        if let Some(slot) = self.samplers[stage].get_mut(index) {
            *slot = sampler;
            self.dirty.insert(Table::Samplers, stage, index);
        }
    }

    pub(super) fn set_depth_bias(&mut self, bias: DepthBias) {
        let command = self.command();
        self.depth_bias
            .record(&command.gpu.device, command.command_buffer, bias);
    }

    pub(super) fn set_stencil_references(&mut self, front: u32, back: u32) {
        self.stencil_reference = front;
        let command = self.command();
        let device = &command.gpu.device;
        // SAFETY: recording into this command buffer.
        unsafe {
            if front == back {
                device.cmd_set_stencil_reference(
                    command.command_buffer,
                    vk::StencilFaceFlags::FRONT_AND_BACK,
                    front,
                );
                return;
            }
            device.cmd_set_stencil_reference(
                command.command_buffer,
                vk::StencilFaceFlags::FRONT,
                front,
            );
            device.cmd_set_stencil_reference(
                command.command_buffer,
                vk::StencilFaceFlags::BACK,
                back,
            );
        };
    }
}

/// Which of the slots that tell how things move `index` is, if any is to be noted.
#[inline]
fn moving_slot(index: usize) -> Option<usize> {
    let slot = crate::redraw::MOVING_SLOTS
        .iter()
        .position(|slot| *slot == index)?;
    crate::redraw::tracks().then_some(slot)
}
