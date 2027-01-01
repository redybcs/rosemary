use super::*;

/// A draw or dispatch whose argument buffer names a resource that cannot be
/// bound: it is not recorded.
struct Rejected;

impl Encoder {
    pub(super) fn new(command_buffer: Id, kind: Kind) -> Box<Self> {
        stats::count(Counter::Encoders);
        if kind != Kind::Render && crate::redraw::on() {
            // SAFETY: the caller has this command buffer's recorder half.
            unsafe { CommandBuffer::of(command_buffer) }.leave_redrawing();
        }
        crate::capture::note(|| {
            let kind = match kind {
                Kind::Render => "render",
                Kind::Compute => "compute",
                Kind::Blit => "blit",
            };
            format!("{kind} encoder on {command_buffer:p}")
        });
        if kind == Kind::Compute {
            // Dispatches are not tracked by what they touch, so they wait for
            // all the work before them. Blits wait copy by copy.
            // SAFETY: the caller has this command buffer's recorder half.
            unsafe { CommandBuffer::of(command_buffer) }.flush_hazards();
        }
        let (bound, set_cache, wanted, dynamic_offsets, descriptor_scratch, attachments) =
            Encoder::scratch_fields(super::EncoderScratch::take());
        Box::new(Encoder {
            command_buffer,
            kind,
            concurrent: false,
            ordered: std::cell::Cell::new(Ordered::Not),
            compute_pipeline: std::ptr::null_mut(),
            render_pipeline: std::ptr::null_mut(),
            depth_state: std::ptr::null_mut(),
            buffers: [[BufferBinding::default(); SLOTS]; STAGES],
            textures: [[std::ptr::null_mut(); SLOTS]; STAGES],
            samplers: [[std::ptr::null_mut(); SLOTS]; STAGES],
            stencil_reference: 0,
            cull_mode: 0,
            winding: 0,
            fill_mode: 0,
            depth_clip: 0,
            depth_bias: RecordedDepthBias::default(),
            viewports: ViewportState::default(),
            in_render_pass: false,
            lazy: None,
            sub_encoder: false,
            inheritance: None,
            resolve_mask: 0,
            depth_resolve: None,
            pending_copies: Vec::new(),
            pending_depth_stencil_bridges: Vec::new(),
            capture_targets: Vec::new(),
            capture_pass: None,
            capture_reads: Vec::new(),
            capture_constants: Vec::new(),
            capture_buffers: Vec::new(),
            late_warp: None,
            caught: None,
            water: false,
            left_out: false,
            shadow: None,
            late_warp_buffer: std::ptr::null_mut(),
            lit: None,
            redraw_buffers: [[std::ptr::null_mut(); crate::redraw::MOVING_SLOTS.len()]; STAGES],
            overlay_buffers: None,
            visibility: None,
            visibility_run: None,
            render_variant: None,
            variant_stale: true,
            render_dynamic: None,
            compute_variant: None,
            attachments,
            copies: Hazards::default(),
            copy_accesses: CopyAccesses::default(),
            writes_elsewhere: false,
            bound,
            set_cache,
            wanted,
            resolved: std::ptr::null(),
            dirty: SlotSet::default(),
            dynamic_offsets,
            vertex_buffers: [(vk::Buffer::null(), 0); SLOTS],
            index_buffer: (vk::Buffer::null(), 0, vk::IndexType::UINT16),
            descriptor_scratch,
        })
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        self.give_back_scratch();
    }
}

pub(super) fn bind_point_slot(bind_point: vk::PipelineBindPoint) -> usize {
    usize::from(bind_point == vk::PipelineBindPoint::GRAPHICS)
}

impl Encoder {
    /// `-endEncoding`.
    pub(super) fn end(&mut self) {
        let encoder = self;
        if encoder.sub_encoder {
            // The pass belongs to the parallel encoder, which ends it; this
            // encoder's recording is a secondary command buffer, closed here so
            // the parallel encoder only has to execute it.
            if encoder.in_render_pass {
                encoder.finish_visibility();
                encoder.in_render_pass = false;
                close_secondary(encoder.command());
            }
            return;
        }
        let mut recorded = true;
        if encoder.in_render_pass {
            encoder.finish_visibility();
        }
        if encoder.in_render_pass {
            let command = encoder.command();
            if encoder.lazy.is_some() {
                recorded = encoder.end_lazy_pass();
            } else {
                // A pass began when the encoder was made.
                end_pass(command.gpu, command.command_buffer);
                if let Some(profile) = &command.profile {
                    profile.end_pass(&command.gpu.device, command.command_buffer);
                }
            }
            encoder.in_render_pass = false;
            visibility::resolve(encoder);
            let mut bridges = std::mem::take(&mut encoder.pending_depth_stencil_bridges);
            let copies = std::mem::take(&mut encoder.pending_copies);
            if !bridges.is_empty() || !copies.is_empty() {
                // The copies read what the pass just drew.
                for &(image, aspect) in &encoder.attachments {
                    command
                        .hazards
                        .note_written(image, aspect, ATTACHMENT_WRITES);
                }
                command.flush_hazards();
            }
            for bridge in &mut bridges {
                if let Err(reason) = record_depth_stencil_bridge(command, bridge, false) {
                    gpu::trace(format!("depth/stencil bridge store failed: {reason}"));
                    continue;
                }
                command.hazards.note_written(
                    bridge.original,
                    bridge.aspect,
                    vk::AccessFlags::TRANSFER_WRITE,
                );
            }
            for copy in copies {
                let source = vk::ImageSubresourceLayers {
                    aspect_mask: copy.aspect,
                    mip_level: copy.source_level,
                    base_array_layer: copy.source_slice,
                    layer_count: 1,
                };
                let destination = vk::ImageSubresourceLayers {
                    aspect_mask: copy.aspect,
                    mip_level: copy.destination_level,
                    base_array_layer: copy.destination_slice,
                    layer_count: 1,
                };
                let extent = vk::Extent3D {
                    width: copy.width,
                    height: copy.height,
                    depth: 1,
                };
                let region = vk::ImageCopy::default()
                    .src_subresource(source)
                    .dst_subresource(destination)
                    .extent(extent);
                // SAFETY: recording into this command buffer, outside the pass.
                unsafe {
                    command.gpu.device.cmd_copy_image(
                        command.command_buffer,
                        copy.source,
                        vk::ImageLayout::GENERAL,
                        copy.destination,
                        vk::ImageLayout::GENERAL,
                        &[region],
                    )
                };
            }
            // Captures write buffers.
            encoder.writes_elsewhere |= encoder.capture_pass.is_some();
            let targets = std::mem::take(&mut encoder.capture_targets);
            let reads = std::mem::take(&mut encoder.capture_reads);
            let constants = std::mem::take(&mut encoder.capture_constants);
            encoder.capture_buffers.clear();
            encoder.late_warp_buffer = std::ptr::null_mut();
            encoder.overlay_buffers = None;
            let caught = encoder.caught.take();
            if let Some(candidate) = encoder.late_warp.take() {
                let (gpu, cb) = (command.gpu, command.command_buffer);
                let drawn = candidate.drawn();
                if encoder.lit.is_some() {
                    crate::shade::is_lit(&candidate.scene, candidate.begins());
                }
                if crate::shade::on()
                    && let Some((scene, camera)) = candidate.begins_a_frame()
                    && let Some(caught) =
                        crate::shade::owe_until_lit(&scene, encoder.lit.is_some(), caught)
                {
                    let (width, height) =
                        drawn.map_or((scene.width, scene.height), |(size, _)| size);
                    let scene = crate::latewarp::Scene {
                        width,
                        height,
                        ..scene
                    };
                    let rays = caught.and_then(|caught| caught.build(&gpu.device, cb));
                    crate::shade::record(gpu, cb, scene, &camera, encoder.lit.take(), rays);
                }
                // Which may be in a later pass than all that hides something.
                if std::mem::take(&mut encoder.water) && drawn.is_none() {
                    crate::shade::reflect_in_water(cb, candidate.scene);
                }
                if let Some((small, camera)) = drawn {
                    let movers = match crate::dlss::requested() {
                        true => command.movers(&camera),
                        false => Vec::new(),
                    };
                    crate::world::enlarge(gpu, cb, candidate.scene, small, camera, &movers);
                    command.note_dlss();
                }
                crate::latewarp::scene_ended(candidate);
            }
            if let Some(pass) = encoder.capture_pass.take() {
                crate::capture::log_pass(pass, &targets, &reads, &super::state::STAGE_NAMES);
                crate::capture::write_constants(pass, &constants);
                for target in &targets {
                    if let Some(capture) = crate::capture::record(
                        command.gpu,
                        command.command_buffer,
                        pass,
                        "post",
                        target,
                    ) {
                        command.captures.push(capture);
                    }
                }
            }
        }
        if encoder.lazy.is_some() && !encoder.writes_elsewhere {
            if recorded {
                encoder.leave_pending();
            }
            encoder.lazy = None;
            return;
        }
        if encoder.kind == Kind::Blit && !encoder.writes_elsewhere {
            encoder.leave_copies_pending();
            return;
        }
        encoder.lazy = None;
        if recorded {
            encoder.barrier();
        }
    }
}

/// Report a resource the pipeline declares which nothing satisfies.
///
/// The draw is still recorded: see [`Encoder::collect_writes`].
fn unbound(binding: &metal_translate::ResourceBinding, what: &str, represented: bool) {
    let result = if represented {
        "it is represented by a null descriptor"
    } else {
        "its descriptor keeps whatever the set last held"
    };
    gpu::trace_once(format_args!("a shader resource {what}; {result}"));
    gpu::trace(format_args!(
        "{:?} at Metal index {} of set {} {what}",
        binding.kind, binding.metal_index, binding.descriptor_set
    ));
}

impl Encoder {
    pub(super) fn command<'a>(&self) -> &'a mut CommandBuffer {
        // SAFETY: whoever runs an encoder has its command buffer's recorder
        // half, and the command buffer outlives it.
        unsafe { CommandBuffer::of(self.command_buffer) }
    }

    /// Record one draw or dispatch, timed under `ROSEMARY_METAL_PROFILE`.
    pub(super) fn record(&self, body: impl FnOnce()) {
        self.ordered.set(Ordered::Not);
        let command = self.command();
        let Some(profile) = &command.profile else {
            return body();
        };
        let label = match self.kind {
            // SAFETY: only pipeline states of this crate's are ever bound.
            Kind::Render => unsafe { object::body::<RenderPipeline>(self.render_pipeline) }
                .profile_label
                .as_ref(),
            Kind::Compute => unsafe { object::body::<ComputePipeline>(self.compute_pipeline) }
                .profile_label
                .as_ref(),
            Kind::Blit => None,
        };
        match label {
            Some(label) => profile.span(&command.gpu.device, command.command_buffer, label, body),
            None => body(),
        }
    }

    /// Record a draw of so many corners in all, and keep them if rays are to meet it.
    /// `of` says which corners those are of its buffers.
    pub(super) fn record_draw(&mut self, corners: u64, of: [u64; 3], draw: impl FnOnce()) {
        if self.caught.is_none() {
            return self.record(draw);
        }
        let mut caught = self.caught.take();
        // SAFETY: only pipeline states of this crate's are ever bound.
        let traced = || unsafe { object::body::<RenderPipeline>(self.render_pipeline) }.is_traced();
        match &mut caught {
            Some(caught) if self.render_dynamic.is_some_and(|d| d.is_solid()) && traced() => {
                let cb = self.command().command_buffer;
                let kind = self.drawn_from(of, corners);
                self.record(|| caught.during(cb, (kind, corners), draw));
            }
            _ => self.record(draw),
        }
        self.caught = caught;
    }

    /// The same for draws of the same corners of the same buffers.
    fn drawn_from(&self, of: [u64; 3], corners: u64) -> u64 {
        use std::hash::Hasher;
        let mut kind = crate::hash::FastHasher::default();
        // SAFETY: only pipeline states of this crate's are ever bound.
        let state = unsafe { object::body::<RenderPipeline>(self.render_pipeline) };
        let streams = state.vertex_streams.iter();
        for (buffer, offset) in streams.filter_map(|at| self.vertex_buffers.get(*at as usize)) {
            kind.write_u64(ash::vk::Handle::as_raw(*buffer));
            kind.write_u64(*offset);
        }
        of.into_iter()
            .chain([corners])
            .for_each(|part| kind.write_u64(part));
        kind.finish()
    }

    /// Record work timed under a fixed name rather than the bound pipeline's.
    pub(super) fn record_named(&self, name: &'static str, body: impl FnOnce()) {
        self.ordered.set(Ordered::Not);
        let command = self.command();
        match &command.profile {
            Some(profile) => profile.span(
                &command.gpu.device,
                command.command_buffer,
                &crate::profile::named(name),
                body,
            ),
            None => body(),
        }
    }

    /// Record work timed under an explicit label, or untimed without one.
    pub(super) fn record_as(&self, label: Option<std::sync::Arc<str>>, body: impl FnOnce()) {
        self.ordered.set(Ordered::Not);
        let command = self.command();
        match (&command.profile, label) {
            (Some(profile), Some(label)) => {
                profile.span(&command.gpu.device, command.command_buffer, &label, body)
            }
            _ => body(),
        }
    }

    /// Write the descriptor sets one pipeline's resources need and bind them.
    ///
    /// `false` only where no descriptor set could be allocated at all, which
    /// is the caller's cue to record nothing: there is no set to bind, so the
    /// draw would consume whichever one the bind point last held.
    #[must_use]
    pub(super) fn bind_resources(
        &mut self,
        resources: &[metal_translate::ResourceBinding],
        inline_samplers: &[vk::Sampler],
        layouts: &Layouts,
        bind_point: vk::PipelineBindPoint,
    ) -> bool {
        let start = stats::enabled().then(std::time::Instant::now);
        let bound = self.bind_resources_inner(resources, inline_samplers, layouts, bind_point);
        if let Some(start) = start {
            stats::add(Counter::BindMicros, start.elapsed().as_micros() as u64);
        }
        bound
    }

    #[must_use]
    pub(super) fn bind_resources_inner(
        &mut self,
        resources: &[metal_translate::ResourceBinding],
        inline_samplers: &[vk::Sampler],
        layouts: &Layouts,
        bind_point: vk::PipelineBindPoint,
    ) -> bool {
        // A set whose slots are as the last draw with this pipeline left them
        // is already bound or pushed with what this one needs.
        let resolved = std::ptr::eq(self.resolved, layouts);
        let stale = if resolved {
            let mut stale = layouts.reads.map(|reads| reads.intersects(&self.dirty));
            // The guest can re-encode a resource without rebinding its parent.
            for (stale, indirect) in stale.iter_mut().zip(layouts.indirect) {
                *stale |= indirect;
            }
            stale
        } else {
            [true; SETS]
        };
        if !stale.contains(&true) {
            return true;
        }
        // Until every stale set is bound, the bind point holds no pipeline's
        // resources in full.
        self.resolved = std::ptr::null();
        let Some(used) = self.collect_writes(resources, inline_samplers, layouts, &stale, resolved)
        else {
            gpu::trace_once(
                "invalid or unavailable argument buffer resource; draw or dispatch rejected",
            );
            return false;
        };
        let push_compatible = self.bound[bind_point_slot(bind_point)].layouts == layouts.sets;
        let Some(sets) = self.materialize_sets(&layouts.sets, &used, &stale, layouts.push_set)
        else {
            gpu::trace_once(
                "a descriptor set could not be allocated, so the draw or dispatch which needed \
                 it is not recorded",
            );
            return false;
        };
        self.bind_sets(&used, &sets, &layouts.sets, layouts.pipeline, bind_point);
        if let Some(index) = layouts
            .push_set
            .filter(|index| used[*index] && stale[*index])
        {
            self.push_set(index, layouts, bind_point, push_compatible);
        }
        self.resolved = layouts;
        self.dirty = SlotSet::default();
        true
    }

    // Out of line: a resource in an argument buffer is the rare case, and
    // inlined it weighs down every direct binding's entry.
    #[cold]
    #[inline(never)]
    fn indirect_resource(
        &mut self,
        parent: BufferBinding,
        at: u32,
        resource: ResourceKind,
    ) -> Option<(Id, u64)> {
        use crate::argument::{self, Kind};
        use metal_translate::ir::{ARGUMENT_HANDLE_SIZE, ARGUMENT_POINTER_SIZE};
        let kind = match resource {
            ResourceKind::Buffer => Kind::Buffer,
            ResourceKind::Texture => Kind::Texture,
            ResourceKind::Sampler => Kind::Sampler,
            _ => return None,
        };
        let width = if kind == Kind::Buffer {
            ARGUMENT_POINTER_SIZE
        } else {
            ARGUMENT_HANDLE_SIZE
        };
        // Where the guest has it, which may not be where the device reads it.
        let start = (parent.offset - parent.base).checked_add(u64::from(at))?;
        let end = parent.end - parent.base;
        if parent.object.is_null() || start.checked_add(u64::from(width))? > end {
            return None;
        }
        let buffer = unsafe { object::body_ref::<Buffer>(parent.object) };
        if buffer.inner.contents.is_null() || buffer.inner.private {
            return None;
        }
        // SAFETY: the bound buffer is retained and both words are in range.
        let record = unsafe { buffer.inner.contents.add(start as usize).cast::<u64>() };
        let token = unsafe { record.read_unaligned() };
        let gpu = self.command().gpu;
        if token == 0 {
            return Some((std::ptr::null_mut(), 0));
        }
        let id = argument::resolve(token, kind, gpu)?;
        // The command buffer's epoch keeps it from here on.
        objc::arc::release(id);
        let offset = if kind == Kind::Buffer {
            let offset = unsafe { record.add(1).read_unaligned() };
            let target = unsafe { object::body_ref::<Buffer>(id) };
            if offset >= target.inner.length
                || !offset.is_multiple_of(gpu.limits.min_storage_buffer_offset_alignment.max(1))
            {
                return None;
            }
            offset
        } else {
            0
        };
        match kind {
            Kind::Texture => {
                self.command().note_surface_use(id);
                self.note_read(id);
            }
            Kind::Buffer => self.note_buffer_read(id),
            _ => {}
        }
        Some((id, offset))
    }

    /// Gather each binding of a `stale` set into the descriptor writes that
    /// set wants, and report which sets the pipeline actually uses, or none
    /// where an argument buffer names a resource that cannot be bound.
    ///
    /// With robustness2, a resource the pipeline declares but the guest never
    /// bound becomes an explicit null descriptor. Vulkan does not admit null
    /// standalone samplers, so those use the device's neutral sampler; the
    /// paired null image still supplies the defined zero result. Without the
    /// feature, retain the old skip fallback until reflection carries enough
    /// descriptor shape to create matching placeholder images.
    ///
    /// `resolved` says these are the layouts the bind point last held in
    /// full. A stale set is then its last entries with the dirty slots' ones
    /// rewritten, rather than every entry gathered again - unless it reads an
    /// argument buffer, whose contents can change with no slot set.
    fn collect_writes(
        &mut self,
        resources: &[metal_translate::ResourceBinding],
        inline_samplers: &[vk::Sampler],
        layouts: &Layouts,
        stale: &[bool; SETS],
        resolved: bool,
    ) -> Option<[bool; SETS]> {
        debug_assert_eq!(resources.len(), inline_samplers.len());
        let mut used = [false; SETS];
        for binding in resources {
            // A set past the last is rejected by `layouts_for`, so not
            // reachable through a pipeline which exists.
            if let Some(used) = used.get_mut(binding.descriptor_set as usize) {
                *used = true;
            }
        }
        for set in (0..SETS).filter(|set| stale[*set]) {
            let rewritten = used[set]
                && resolved
                && !layouts.indirect[set]
                && self.rewrite_dirty_entries(set, resources, inline_samplers, layouts);
            if !rewritten {
                self.gather_entries(set, resources, inline_samplers, layouts)
                    .ok()?;
            }
        }
        if stale[BUFFER_SET] {
            // One offset per dynamic binding of the layout, in binding order,
            // including one nothing satisfied.
            self.dynamic_offsets.clear();
            for binding in &layouts.dynamic {
                let offset = self.wanted[BUFFER_SET]
                    .iter()
                    .rev()
                    .find(|entry| entry.binding == *binding)
                    .map_or(0, |entry| entry.dynamic_offset);
                self.dynamic_offsets.push(offset);
            }
        }
        Some(used)
    }

    /// Every entry of `set`, gathered from the bindings as they stand.
    fn gather_entries(
        &mut self,
        set: usize,
        resources: &[metal_translate::ResourceBinding],
        inline_samplers: &[vk::Sampler],
        layouts: &Layouts,
    ) -> Result<(), Rejected> {
        let mut wanted = std::mem::take(&mut self.wanted[set]);
        wanted.clear();
        let mut result = Ok(());
        for (at, (binding, inline_sampler)) in resources.iter().zip(inline_samplers).enumerate() {
            if binding.descriptor_set as usize != set {
                continue;
            }
            match self.entry_for(at, binding, *inline_sampler, layouts) {
                Ok(Some(entry)) => wanted.push(entry),
                Ok(None) => {}
                Err(rejected) => {
                    result = Err(rejected);
                    break;
                }
            }
        }
        self.wanted[set] = wanted;
        result
    }

    /// `set`'s entries as it last held them, with those of the slots set since
    /// rewritten. `false`, with nothing to rely on in `wanted`, where a slot's
    /// entry would appear or go - a binding left out without robustness2 -
    /// which changes the set's shape: the caller gathers it whole.
    fn rewrite_dirty_entries(
        &mut self,
        set: usize,
        resources: &[metal_translate::ResourceBinding],
        inline_samplers: &[vk::Sampler],
        layouts: &Layouts,
    ) -> bool {
        let mut wanted = std::mem::take(&mut self.wanted[set]);
        wanted.clear();
        wanted.extend_from_slice(&self.set_cache[set].entries);
        let mut whole = true;
        for (at, (binding, inline_sampler)) in resources.iter().zip(inline_samplers).enumerate() {
            if binding.descriptor_set as usize != set {
                continue;
            }
            let Some(table) = slot_table(binding) else {
                // A `constexpr sampler`, made with the pipeline: never set.
                continue;
            };
            if !self.dirty.contains(
                table,
                stage_slot(binding.stage),
                binding.metal_index as usize,
            ) {
                continue;
            }
            // A rejected entry is gathered again, to be reported there.
            let Ok(entry) = self.entry_for(at, binding, *inline_sampler, layouts) else {
                whole = false;
                break;
            };
            let position = wanted.iter().position(|old| old.source == at as u32);
            match (entry, position) {
                (Some(entry), Some(position)) => wanted[position] = entry,
                (None, None) => {}
                _ => {
                    whole = false;
                    break;
                }
            }
        }
        self.wanted[set] = wanted;
        whole
    }

    /// The entry the resource at `at` of the pipeline's list wants, or none
    /// where a binding without robustness2 is left out.
    fn entry_for(
        &mut self,
        at: usize,
        binding: &metal_translate::ResourceBinding,
        inline_sampler: vk::Sampler,
        layouts: &Layouts,
    ) -> Result<Option<DescriptorEntry>, Rejected> {
        let slot = stage_slot(binding.stage);
        let index = binding.metal_index as usize;
        let Some(kind) = binding_type(binding, layouts) else {
            return Ok(None);
        };
        let indirect = match binding.argument_offset {
            Some(at) => {
                let parent = self.buffers[slot].get(index).copied().ok_or(Rejected)?;
                Some(
                    self.indirect_resource(parent, at, binding.kind)
                        .ok_or(Rejected)?,
                )
            }
            None => None,
        };
        let gpu = self.command().gpu;
        let (null_descriptors, null_sampler) = (gpu.null_descriptors, gpu.null_sampler);
        let dynamic = matches!(
            kind,
            vk::DescriptorType::STORAGE_BUFFER_DYNAMIC | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
        );
        let mut dynamic_offset = 0;
        let (handle, offset, range) = match binding.kind {
            ResourceKind::Buffer => {
                let bound = match indirect {
                    Some((id, offset)) if !id.is_null() => {
                        let body = unsafe { object::body_ref::<Buffer>(id) };
                        let (buffer, base) = self
                            .command()
                            .own_copy(id)
                            .unwrap_or_else(|| (body.device_buffer(), 0));
                        BufferBinding {
                            buffer,
                            base,
                            offset: base + offset,
                            end: base + body.inner.length,
                            object: id,
                            ..Default::default()
                        }
                    }
                    Some(_) => BufferBinding::default(),
                    None => self.buffers[slot].get(index).copied().unwrap_or_default(),
                };
                if bound.buffer == vk::Buffer::null() {
                    let what = if index < SLOTS {
                        "has no buffer bound to it"
                    } else {
                        "is past the Metal buffer index this encoder tracks"
                    };
                    unbound(binding, what, null_descriptors);
                    if !null_descriptors {
                        return Ok(None);
                    }
                }
                // A uniform buffer is no longer than its shader declares:
                // the rest of a guest's buffer can be more than a device
                // takes.
                let range = match binding.uniform_size {
                    Some(size) => u64::from(size).min(bound.end.saturating_sub(bound.offset)),
                    None => bound.range,
                };
                use vk::Handle;
                if bound.buffer == vk::Buffer::null() {
                    (bound.buffer.as_raw(), 0, vk::WHOLE_SIZE)
                } else if dynamic && bound.uploaded {
                    // The chunk from its start, moved to the copy by the
                    // dynamic offset: the descriptor is then the same for
                    // every copy in the chunk.
                    dynamic_offset = bound.offset as u32;
                    (bound.buffer.as_raw(), 0, range)
                } else {
                    (bound.buffer.as_raw(), bound.offset.min(bound.end), range)
                }
            }
            ResourceKind::Texture => {
                let bound = indirect.map(|(id, _)| id).unwrap_or_else(|| {
                    self.textures[slot]
                        .get(index)
                        .copied()
                        .unwrap_or(std::ptr::null_mut())
                });
                if bound.is_null() {
                    let what = if index < SLOTS {
                        "has no texture bound to it"
                    } else {
                        "is past the Metal texture index this encoder tracks"
                    };
                    unbound(binding, what, null_descriptors);
                    if !null_descriptors {
                        return Ok(None);
                    }
                    (0, 0, 0)
                } else {
                    // SAFETY: only a texture of this crate's is ever bound.
                    let texture = unsafe { object::body_ref::<Texture>(bound) };
                    use vk::Handle;
                    let is_texel_buffer = texture.texel_view != vk::BufferView::null();
                    if is_texel_buffer != binding.texel_buffer {
                        let what = match binding.texel_buffer {
                            true => "is a texture_buffer bound to a texture with an image",
                            false => "is a texture bound to a texture buffer",
                        };
                        unbound(binding, what, null_descriptors);
                        if !null_descriptors {
                            return Ok(None);
                        }
                        (0, 0, 0)
                    } else if is_texel_buffer {
                        (texture.texel_view.as_raw(), 0, 0)
                    } else if binding.cube_faces {
                        match texture.cube_faces_view() {
                            Ok(view) => (view.as_raw(), 0, 0),
                            Err(reason) => {
                                unbound(
                                    binding,
                                    &format!("is a cube without a view of its faces: {reason}"),
                                    null_descriptors,
                                );
                                if !null_descriptors {
                                    return Ok(None);
                                }
                                (0, 0, 0)
                            }
                        }
                    } else {
                        (texture.image.view.as_raw(), 0, 0)
                    }
                }
            }
            ResourceKind::Sampler if binding.inline_sampler.is_some() => {
                let made = inline_sampler;
                use vk::Handle;
                if made == vk::Sampler::null() {
                    unbound(
                        binding,
                        "is a constexpr sampler the device cannot make",
                        null_descriptors,
                    );
                    if !null_descriptors {
                        return Ok(None);
                    }
                    (null_sampler.as_raw(), 0, 0)
                } else {
                    (made.as_raw(), 0, 0)
                }
            }
            ResourceKind::Sampler => {
                let bound = indirect.map(|(id, _)| id).unwrap_or_else(|| {
                    self.samplers[slot]
                        .get(index)
                        .copied()
                        .unwrap_or(std::ptr::null_mut())
                });
                if bound.is_null() {
                    let what = if index < SLOTS {
                        "has no sampler bound to it"
                    } else {
                        "is past the Metal sampler index this encoder tracks"
                    };
                    unbound(binding, what, null_descriptors);
                    if !null_descriptors {
                        return Ok(None);
                    }
                    use vk::Handle;
                    (null_sampler.as_raw(), 0, 0)
                } else {
                    // SAFETY: only a sampler state of this crate's is bound.
                    let sampler = unsafe { object::body::<SamplerState>(bound) };
                    use vk::Handle;
                    (sampler.sampler.as_raw(), 0, 0)
                }
            }
            _ => return Ok(None),
        };
        Ok(Some(DescriptorEntry {
            binding: binding.binding,
            kind,
            handle,
            offset,
            range,
            dynamic_offset,
            source: at as u32,
        }))
    }

    /// Allocate or reuse a descriptor set per used set index, writing it only
    /// when no set this command buffer wrote already holds its contents.
    fn materialize_sets(
        &mut self,
        layouts: &[vk::DescriptorSetLayout; SETS],
        used: &[bool; SETS],
        stale: &[bool; SETS],
        push_set: Option<usize>,
    ) -> Option<[vk::DescriptorSet; SETS]> {
        let command = self.command();
        let gpu = command.gpu;
        // A set whose layout and contents match the one this encoder last
        // wrote is still valid: nothing writes a set once a draw has used it.
        let mut sets = [vk::DescriptorSet::null(); SETS];
        let mut fresh = [false; SETS];
        for index in 0..SETS {
            if !used[index] || push_set == Some(index) {
                continue;
            }
            let cache = &mut self.set_cache[index];
            if !stale[index] {
                sets[index] = cache.set;
                continue;
            }
            if cache.set != vk::DescriptorSet::null()
                && cache.layout == layouts[index]
                && cache.entries == self.wanted[index]
            {
                sets[index] = cache.set;
                // Equal as descriptors, but the new entries carry the dynamic
                // offsets the next draw's rewrite starts from.
                std::mem::swap(&mut cache.entries, &mut self.wanted[index]);
                continue;
            }
            if let Some(set) = command.written_set(layouts[index], &self.wanted[index]) {
                cache.layout = layouts[index];
                cache.set = set;
                std::mem::swap(&mut cache.entries, &mut self.wanted[index]);
                sets[index] = set;
                continue;
            }
            let set = command.allocate_set(layouts[index])?;
            cache.layout = layouts[index];
            cache.set = set;
            std::mem::swap(&mut cache.entries, &mut self.wanted[index]);
            sets[index] = set;
            fresh[index] = true;
        }

        if fresh.iter().any(|fresh| *fresh) {
            let mut scratch = std::mem::take(&mut self.descriptor_scratch);
            scratch.clear();
            let super::DescriptorScratch {
                buffer_infos,
                image_infos,
                texel_views,
                writes: spare_writes,
            } = &mut scratch;
            for index in (0..SETS).filter(|index| fresh[*index]) {
                for entry in &self.set_cache[index].entries {
                    use vk::Handle;
                    match entry.kind {
                        vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                        | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                            texel_views.push(vk::BufferView::from_raw(entry.handle))
                        }
                        vk::DescriptorType::STORAGE_BUFFER
                        | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC
                        | vk::DescriptorType::UNIFORM_BUFFER
                        | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC => buffer_infos.push(
                            vk::DescriptorBufferInfo::default()
                                .buffer(vk::Buffer::from_raw(entry.handle))
                                .offset(entry.offset)
                                .range(entry.range),
                        ),
                        vk::DescriptorType::SAMPLER => image_infos.push(
                            vk::DescriptorImageInfo::default()
                                .sampler(vk::Sampler::from_raw(entry.handle)),
                        ),
                        _ => image_infos.push(
                            vk::DescriptorImageInfo::default()
                                .image_view(vk::ImageView::from_raw(entry.handle))
                                .image_layout(vk::ImageLayout::GENERAL),
                        ),
                    }
                }
            }
            let (mut next_buffer, mut next_image, mut next_texel) = (0, 0, 0);
            let mut writes = super::recycle_writes(std::mem::take(spare_writes));
            for index in (0..SETS).filter(|index| fresh[*index]) {
                for entry in &self.set_cache[index].entries {
                    let write = vk::WriteDescriptorSet::default()
                        .dst_set(sets[index])
                        .dst_binding(entry.binding)
                        .descriptor_type(entry.kind);
                    writes.push(match entry.kind {
                        vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                        | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                            next_texel += 1;
                            write.texel_buffer_view(std::slice::from_ref(
                                &texel_views[next_texel - 1],
                            ))
                        }
                        vk::DescriptorType::STORAGE_BUFFER
                        | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC
                        | vk::DescriptorType::UNIFORM_BUFFER
                        | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC => {
                            next_buffer += 1;
                            write.buffer_info(std::slice::from_ref(&buffer_infos[next_buffer - 1]))
                        }
                        _ => {
                            next_image += 1;
                            write.image_info(std::slice::from_ref(&image_infos[next_image - 1]))
                        }
                    });
                }
            }
            if !writes.is_empty() {
                // SAFETY: every referenced info lives across the call, and the
                // sets are fresh, so no recorded command refers to them yet.
                unsafe { gpu.device.update_descriptor_sets(&writes, &[]) };
            }
            for index in (0..SETS).filter(|index| fresh[*index]) {
                command.remember_set(layouts[index], &self.set_cache[index].entries, sets[index]);
            }
            scratch.writes = super::recycle_writes(writes);
            self.descriptor_scratch = scratch;
        }
        Some(sets)
    }

    /// Record one set directly into the command buffer. Its contents belong
    /// to the bind point and remain live until an incompatible layout disturbs
    /// them, so an unchanged draw can skip the command just like a bound set.
    ///
    /// Vulkan lets pushed descriptors be updated incrementally, so a draw
    /// which changes one buffer of an otherwise identical set pushes that
    /// buffer alone rather than the whole set again.
    fn push_set(
        &mut self,
        index: usize,
        layouts: &Layouts,
        bind_point: vk::PipelineBindPoint,
        compatible: bool,
    ) {
        let (layout, pipeline_layout) = (layouts.sets[index], layouts.pipeline);
        let cache = &self.set_cache[index];
        let entries = &self.wanted[index];
        // What the bind point already holds is the cached push, only where
        // nothing disturbed it and the last write here was a push.
        let live = compatible && cache.layout == layout && cache.set == vk::DescriptorSet::null();
        if live && cache.entries == *entries {
            // As for a bound set: keep the entries with the newest offsets.
            let cache = &mut self.set_cache[index];
            std::mem::swap(&mut cache.entries, &mut self.wanted[index]);
            return;
        }
        let incremental = live
            && cache.entries.len() == entries.len()
            && cache
                .entries
                .iter()
                .zip(entries)
                .all(|(old, new)| (old.binding, old.kind) == (new.binding, new.kind))
            && !layouts.repeats[index];
        let changed = entries
            .iter()
            .enumerate()
            .filter(|(at, entry)| !incremental || cache.entries[*at] != **entry)
            .map(|(_, entry)| entry);

        let mut scratch = std::mem::take(&mut self.descriptor_scratch);
        scratch.clear();
        let super::DescriptorScratch {
            buffer_infos,
            image_infos,
            texel_views,
            writes: spare_writes,
        } = &mut scratch;
        for entry in changed.clone() {
            use vk::Handle;
            match entry.kind {
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                    texel_views.push(vk::BufferView::from_raw(entry.handle))
                }
                vk::DescriptorType::STORAGE_BUFFER | vk::DescriptorType::UNIFORM_BUFFER => {
                    buffer_infos.push(
                        vk::DescriptorBufferInfo::default()
                            .buffer(vk::Buffer::from_raw(entry.handle))
                            .offset(entry.offset)
                            .range(entry.range),
                    )
                }
                vk::DescriptorType::SAMPLER => image_infos.push(
                    vk::DescriptorImageInfo::default().sampler(vk::Sampler::from_raw(entry.handle)),
                ),
                _ => image_infos.push(
                    vk::DescriptorImageInfo::default()
                        .image_view(vk::ImageView::from_raw(entry.handle))
                        .image_layout(vk::ImageLayout::GENERAL),
                ),
            }
        }
        let (mut next_buffer, mut next_image, mut next_texel) = (0, 0, 0);
        let mut writes = super::recycle_writes(std::mem::take(spare_writes));
        for entry in changed {
            let write = vk::WriteDescriptorSet::default()
                .dst_binding(entry.binding)
                .descriptor_type(entry.kind);
            writes.push(match entry.kind {
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                    next_texel += 1;
                    write.texel_buffer_view(std::slice::from_ref(&texel_views[next_texel - 1]))
                }
                vk::DescriptorType::STORAGE_BUFFER | vk::DescriptorType::UNIFORM_BUFFER => {
                    next_buffer += 1;
                    write.buffer_info(std::slice::from_ref(&buffer_infos[next_buffer - 1]))
                }
                _ => {
                    next_image += 1;
                    write.image_info(std::slice::from_ref(&image_infos[next_image - 1]))
                }
            });
        }
        let command = self.command();
        let api = command
            .gpu
            .push_descriptor_api()
            .expect("a push layout requires VK_KHR_push_descriptor");
        // SAFETY: every referenced info lives across the call, the selected
        // layout is the pipeline's unique push layout, and recording is live.
        unsafe {
            api.cmd_push_descriptor_set(
                command.command_buffer,
                bind_point,
                pipeline_layout,
                index as u32,
                &writes,
            )
        };
        stats::add(Counter::PushDescriptorWrites, writes.len() as u64);
        scratch.writes = super::recycle_writes(writes);
        self.descriptor_scratch = scratch;
        let cache = &mut self.set_cache[index];
        cache.layout = layout;
        cache.set = vk::DescriptorSet::null();
        std::mem::swap(&mut cache.entries, &mut self.wanted[index]);
    }

    /// Bind the sets the pipeline uses, skipping any already bound under a
    /// compatible layout with the same dynamic offsets.
    fn bind_sets(
        &mut self,
        used: &[bool; SETS],
        sets: &[vk::DescriptorSet; SETS],
        layouts: &[vk::DescriptorSetLayout; SETS],
        pipeline_layout: vk::PipelineLayout,
        bind_point: vk::PipelineBindPoint,
    ) {
        let command = self.command();
        let gpu = command.gpu;
        // Pipeline layouts built from the same set layouts are compatible, so
        // a set already bound under an identical shape stays bound.
        let bound = &mut self.bound[bind_point_slot(bind_point)];
        let compatible = bound.layouts == *layouts;
        if !compatible {
            bound.layouts = *layouts;
            bound.sets = [vk::DescriptorSet::null(); SETS];
            bound.offsets.clear();
        }
        for index in (0..SETS).filter(|index| used[*index]) {
            if sets[index] == vk::DescriptorSet::null() {
                // The push set, which `push_set` records.
                continue;
            }
            let offsets: &[u32] = match index {
                BUFFER_SET => &self.dynamic_offsets,
                _ => &[],
            };
            if bound.sets[index] == sets[index] && (index != BUFFER_SET || bound.offsets == offsets)
            {
                continue;
            }
            bound.sets[index] = sets[index];
            if index == BUFFER_SET {
                bound.offsets.clear();
                bound.offsets.extend_from_slice(offsets);
            }
            // SAFETY: recording into this command buffer.
            unsafe {
                gpu.device.cmd_bind_descriptor_sets(
                    command.command_buffer,
                    bind_point,
                    pipeline_layout,
                    index as u32,
                    &[sets[index]],
                    offsets,
                )
            };
        }
    }

    /// Bind `pipeline` unless it is already what this bind point has bound.
    pub(super) fn bind_pipeline(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        pipeline: vk::Pipeline,
    ) {
        let bound = &mut self.bound[bind_point_slot(bind_point)];
        if bound.pipeline == pipeline {
            return;
        }
        bound.pipeline = pipeline;
        let command = self.command();
        command.pipelines.push(pipeline);
        // SAFETY: recording into this command buffer.
        unsafe {
            command
                .gpu
                .device
                .cmd_bind_pipeline(command.command_buffer, bind_point, pipeline)
        };
    }

    /// A full barrier: everything recorded before it completes, and its
    /// writes are visible, before anything after it runs. It closes compute
    /// encoders, which are not tracked by what they touch, and render passes
    /// and blit encoders which wrote more than tracked images; see
    /// [`hazards`](super::hazards) for those which did not.
    ///
    /// A second barrier with no work recorded since the first orders
    /// nothing more and is skipped.
    pub(super) fn barrier(&self) {
        if self.ordered.replace(Ordered::All) == Ordered::All {
            return;
        }
        let command = self.command();
        let memory = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        // SAFETY: recording into this command buffer.
        unsafe {
            command.gpu.device.cmd_pipeline_barrier(
                command.command_buffer,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[memory],
                &[],
                &[],
            )
        };
        command.hazards.clear();
        count_barrier();
    }

    /// The pipeline variant a draw of `primitive` uses, and the state it
    /// sets per draw.
    fn choose_variant(
        &mut self,
        state: &RenderPipeline,
        primitive: u64,
    ) -> Option<(vk::Pipeline, RenderDynamicState)> {
        let viewport_count = self.viewports.count();
        if !self.variant_stale
            && let Some((_, cached, pipeline, dynamic)) = self.render_variant
            && cached.topology == primitive
            && cached.viewport_count == viewport_count
        {
            return Some((pipeline, dynamic));
        }
        let depth = if self.depth_state.is_null() {
            DepthStencilState::default()
        } else {
            // SAFETY: only a depth/stencil state of this crate's is bound.
            *unsafe { object::body::<DepthStencilState>(self.depth_state) }
        };
        let key = RenderVariantKey {
            topology: primitive,
            viewport_count,
            cull_mode: self.cull_mode,
            winding: self.winding,
            fill_mode: self.fill_mode,
            depth_clip: self.depth_clip,
            depth: DepthStencilKey::from(&depth),
            resolve_mask: self.resolve_mask,
            depth_resolve: self.depth_resolve,
        };
        let (pipeline, wanted) = match self.render_variant {
            Some((object, cached, pipeline, dynamic))
                if object == self.render_pipeline && cached == key =>
            {
                (pipeline, dynamic)
            }
            _ => match state.variant(&state.pipeline_key(&key)) {
                Ok(pipeline) => {
                    let dynamic = state.dynamic_state(&key);
                    self.render_variant = Some((self.render_pipeline, key, pipeline, dynamic));
                    (pipeline, dynamic)
                }
                Err(reason) => {
                    gpu::trace(format!("render pipeline creation failed: {reason}"));
                    return None;
                }
            },
        };
        self.variant_stale = false;
        Some((pipeline, wanted))
    }

    /// What Roblox lights a draw with `state` by: the light of each four studs, and
    /// lamps, if it does so lamp by lamp.
    fn lit_by(&self, state: &RenderPipeline) -> Option<crate::shade::Lit> {
        // Where its shaders are given them.
        const GLOBALS: usize = 0;
        const LAMPS: usize = 6;
        const LIGHT: usize = 7;
        const PARTS: usize = 12;
        const LIST: usize = 13;
        let texture = |index: usize, format: vk::Format, depth: u32| {
            let texture = self.textures[FRAGMENT][index];
            // SAFETY: only textures of this crate's are bound.
            let image = &unsafe { object::body_ref::<Texture>(texture) }.image;
            (image.format == format && image.depth >= depth).then_some(texture)
        };
        let bound = |index: usize| !self.textures[FRAGMENT][index].is_null();
        let reads = |index: usize| reads_texture(state, index);
        let holds = |index: usize, length: u64| {
            let binding = &self.buffers[FRAGMENT][index];
            (binding.buffer != vk::Buffer::null()
                && binding.end.saturating_sub(binding.offset) >= length)
                .then_some((binding.buffer, binding.offset))
        };
        // Once it is known what lights the scene, only lamps are missing.
        let by_lamp = bound(PARTS) && bound(LIST) && reads(PARTS);
        if !bound(LIGHT) || self.lit.is_some() && !by_lamp {
            return None;
        }
        let light = texture(LIGHT, vk::Format::R8G8_UNORM, 2)?;
        let globals = holds(GLOBALS, crate::shade::GLOBALS_BYTES).filter(|_| reads(LIGHT))?;
        let lamps = (by_lamp && reads(LIST))
            .then(|| {
                Some(crate::shade::Lamps {
                    list: holds(LAMPS, crate::shade::LAMPS_BYTES)?,
                    textures: [
                        texture(PARTS, vk::Format::R32_SINT, 2)?,
                        texture(LIST, vk::Format::R16_SINT, 1)?,
                    ],
                })
            })
            .flatten();
        Some(crate::shade::Lit {
            globals,
            light,
            lamps,
        })
    }

    /// Whether a draw with `state` looks Roblox's own ambient occlusion up, which it does by
    /// window position. Where there is none it is given a texture of a few pixels.
    fn shaded_by_window(&self, state: &RenderPipeline) -> bool {
        const OCCLUSION: usize = 10;
        let texture = self.textures[FRAGMENT][OCCLUSION];
        // SAFETY: only textures of this crate's are bound.
        !texture.is_null()
            && unsafe { object::body_ref::<Texture>(texture) }.image.width > 16
            && reads_texture(state, OCCLUSION)
    }

    /// Whether a buffer bound to one of `slots` starts where a uniform buffer
    /// cannot. The state's plain form reads it instead, until the guest sets
    /// a pipeline state again.
    pub(super) fn misplaces_a_uniform(&self, slots: &[(usize, usize)]) -> bool {
        slots.iter().any(|&(stage, index)| {
            let Some(bound) = self.buffers[stage].get(index) else {
                return false;
            };
            let alignment = self
                .command()
                .gpu
                .limits
                .min_uniform_buffer_offset_alignment;
            bound.buffer != vk::Buffer::null()
                && (!bound.offset.is_multiple_of(alignment.max(1)) || bound.offset >= bound.end)
        })
    }

    /// Bind the pipeline variant and the resources one draw needs.
    pub(super) fn prepare_draw(
        &mut self,
        primitive: u64,
        base_instance: u64,
    ) -> Option<(&'static ash::Device, vk::CommandBuffer)> {
        if self.kind != Kind::Render || self.render_pipeline.is_null() || !self.in_render_pass {
            return None;
        }
        if let Some(image) = self.shadow.take()
            && let Some(lazy) = self.lazy.as_mut().filter(|lazy| !lazy.begun)
            && seen_from(&self.buffers[VERTEX][0])
                .is_some_and(|from| crate::reuse::shadow(image, &from))
        {
            lazy.works_undrawn = false;
            self.left_out = true;
        }
        if self.left_out {
            return None;
        }
        // SAFETY: only a render pipeline state of this crate's is ever bound.
        let mut state = unsafe { object::body::<RenderPipeline>(self.render_pipeline) };
        if self.misplaces_a_uniform(&state.plain.slots) {
            self.render_pipeline = state.plain();
            self.variant_stale = true;
            if self.render_pipeline.is_null() {
                return None;
            }
            // SAFETY: as above.
            state = unsafe { object::body::<RenderPipeline>(self.render_pipeline) };
        }
        if state.left_out {
            return None;
        }
        self.writes_elsewhere |= state.writes_resources;
        self.water |= state.water;
        if !state.supports_base_instance(base_instance) {
            gpu::trace_once(
                "a draw with a vertex step rate greater than one and a non-zero base instance is unsupported by this Vulkan device",
            );
            return None;
        }
        if self.late_warp.as_ref().is_some_and(|c| c.drawn().is_some())
            && self.shaded_by_window(state)
        {
            crate::world::refuse();
        }
        if self.lit.is_none_or(|lit| lit.lamps.is_none())
            && self.late_warp.is_some()
            && crate::shade::wants_lamps()
        {
            self.lit = self.lit_by(state).or(self.lit);
        }
        let (pipeline, wanted) = self.choose_variant(state, primitive)?;

        self.bind_pipeline(vk::PipelineBindPoint::GRAPHICS, pipeline);
        let command = self.command();
        let device = &command.gpu.device;
        let vk_command = command.command_buffer;
        self.viewports
            .record(device, vk_command, command.gpu.dynamic_render_state);
        if command.gpu.dynamic_render_state && self.render_dynamic != Some(wanted) {
            wanted.record(command.gpu, vk_command, self.render_dynamic.as_ref());
            self.render_dynamic = Some(wanted);
        }

        // Vertex streams are the buffer indices the vertex descriptor claims;
        // every other bound buffer is a descriptor resource. The buffers were
        // retained when they were bound.
        for stream in &state.vertex_streams {
            let bound = self.buffers[VERTEX][*stream as usize % SLOTS];
            if bound.buffer == vk::Buffer::null() {
                continue;
            }
            let binding = (bound.buffer, bound.offset.min(bound.end));
            let Some(current) = self.vertex_buffers.get_mut(*stream as usize) else {
                continue;
            };
            if *current == binding {
                continue;
            }
            *current = binding;
            // SAFETY: recording into this command buffer.
            unsafe {
                device.cmd_bind_vertex_buffers(vk_command, *stream, &[binding.0], &[binding.1])
            };
        }
        if !self.bind_resources(
            &state.resources,
            &state.inline_samplers,
            &state.layouts,
            vk::PipelineBindPoint::GRAPHICS,
        ) {
            return None;
        }
        if !self.ensure_pass() {
            return None;
        }
        self.begin_visibility();
        gpu::milestone("draw");
        stats::count(Counter::Draws);
        Some((device, vk_command))
    }
}

/// The matrix a shader's constants begin with, as the program wrote it.
fn seen_from(binding: &BufferBinding) -> Option<[u8; crate::reuse::SEEN_FROM]> {
    if binding.object.is_null() {
        return None;
    }
    // SAFETY: only a buffer of this crate's is ever bound.
    let inner = &unsafe { object::body_ref::<Buffer>(binding.object) }.inner;
    let at = binding.offset.checked_sub(binding.base)?;
    let end = at.checked_add(crate::reuse::SEEN_FROM as u64)?;
    (!inner.contents.is_null() && end <= inner.length).then(|| {
        // SAFETY: the mapping covers `inner.length` bytes.
        unsafe { inner.contents.add(at as usize).cast::<[u8; 64]>().read() }
    })
}

/// Whether the fragment shader of `state` reads the texture at `index`.
fn reads_texture(state: &RenderPipeline, index: usize) -> bool {
    state.resources.iter().any(|resource| {
        resource.stage == metal_translate::ir::Stage::Fragment
            && resource.kind == ResourceKind::Texture
            && resource.metal_index as usize == index
    })
}
