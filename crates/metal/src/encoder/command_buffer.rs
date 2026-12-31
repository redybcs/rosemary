use super::*;

/// `ROSEMARY_TICK_FPS`: whether a frame has shown a camera, without which none
/// is drawn again and an [`OwnCopy`] is of no use.
pub(crate) static CAMERA_SHOWN: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

pub(super) unsafe extern "C" fn new_command_buffer(receiver: Id, _sel: Sel) -> Id {
    // SAFETY: a command queue of this crate's.
    let queue = unsafe { object::body_ref::<CommandQueue>(receiver) };
    let gpu = queue.gpu;
    let context = match gpu.acquire_context() {
        Ok(context) => context,
        Err(reason) => {
            gpu::trace(reason);
            return std::ptr::null_mut();
        }
    };
    let CommandContext {
        pool,
        command_buffer,
        fence,
    } = context;
    let begin =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: the command buffer is fresh or was reset with its pool.
    if let Err(error) = unsafe { gpu.device.begin_command_buffer(command_buffer, &begin) } {
        gpu::trace(format!("vkBeginCommandBuffer failed with {error:?}"));
        gpu.release_context(CommandContext {
            pool,
            command_buffer,
            fence,
        });
        return std::ptr::null_mut();
    }
    let timestamps = gpu.timestamp_pool();
    if timestamps != vk::QueryPool::null() {
        // SAFETY: recording into the command buffer opened above.
        unsafe {
            gpu.device.cmd_reset_query_pool(
                command_buffer,
                timestamps,
                0,
                crate::redraw::TIMES.end,
            );
            gpu.device.cmd_write_timestamp(
                command_buffer,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                timestamps,
                0,
            );
        }
    }
    let profile = crate::profile::Profile::begin(gpu, command_buffer);
    stats::count(Counter::CommandBuffers);
    // `-commandBuffer` owns nothing it hands back: Metal vends an autoreleased
    // command buffer, and a guest which keeps one retains it itself.
    objc::arc::autorelease(object::make(
        c"RosemaryMTLCommandBuffer",
        CommandObject::new(CommandBuffer {
            gpu,
            timestamps,
            queue: receiver,
            pool,
            command_buffer,
            fence,
            batches: Vec::new(),
            waits: Vec::new(),
            drawing: Default::default(),
            paintings: Vec::new(),
            descriptor_pools: Vec::new(),
            written_sets: Default::default(),
            hazards: Hazards::default(),
            retained: Vec::new(),
            retained_set: AddressSet::default(),
            pipelines: Vec::new(),
            arena: UploadArena::default(),
            snapshots: Vec::new(),
            own_copies: Vec::new(),
            own_copy_at: Default::default(),
            makes_own_copies: CAMERA_SHOWN.load(Ordering::Relaxed),
            surface_uses: Vec::new(),
            surface_writes: Vec::new(),
            framebuffers: Vec::new(),
            secondaries: Vec::new(),
            secondary: false,
            secondary_closed: false,
            captures: Vec::new(),
            completion: Arc::new(CommandCompletion::new()),
            recording: true,
            encoder: None,
            profile,
            occlusion: Occlusion::default(),
        }),
    ))
}

/// `-[MTLCommandBuffer dealloc]`.
///
/// A committed command buffer gave everything it held to its [`Submission`],
/// which retires it; what is left here belongs to one which was never
/// committed, and to the queue every command buffer retains.
pub(super) unsafe extern "C" fn command_buffer_dealloc(receiver: Id, _sel: Sel) {
    // SAFETY: a command buffer of this crate's. Ops handed over hold a
    // reference to it, so with none left both halves are this thread's.
    let (handle, command) = unsafe { (CommandHandle::of(receiver), CommandBuffer::of(receiver)) };
    let gpu = command.gpu;
    if command.recording {
        command.recording = false;
        for framebuffer in std::mem::take(&mut command.framebuffers) {
            // SAFETY: nothing was submitted, so nothing refers to it.
            unsafe { gpu.device.destroy_framebuffer(framebuffer, None) };
        }
        for capture in std::mem::take(&mut command.captures) {
            gpu.destroy_buffer(capture.buffer);
        }
        command.written_sets.clear();
        for pool in std::mem::take(&mut command.descriptor_pools) {
            gpu.release_descriptor_pool(pool);
        }
        command.snapshots.clear();
        command.arena.release(gpu);
        handle.arena.release(gpu);
        for secondary in std::mem::take(&mut command.secondaries) {
            gpu.release_secondary(secondary);
        }
        // Never submitted, so nothing allocated from the pool is pending.
        if let Some(first) = command.batches.first().map(|batch| batch.command_buffer) {
            let mut split: Vec<_> = command
                .batches
                .drain(1..)
                .map(|batch| batch.command_buffer)
                .collect();
            split.push(std::mem::replace(&mut command.command_buffer, first));
            command.batches.clear();
            // SAFETY: as above; all were allocated from this pool.
            unsafe { gpu.device.free_command_buffers(command.pool, &split) };
        }
        if command.secondary {
            gpu.release_secondary(gpu::SecondaryContext {
                pool: command.pool,
                command_buffer: command.command_buffer,
            });
        } else {
            gpu.release_context(CommandContext {
                pool: command.pool,
                command_buffer: command.command_buffer,
                fence: command.fence,
            });
        }
        gpu.release_timestamp_pool(std::mem::replace(
            &mut command.timestamps,
            vk::QueryPool::null(),
        ));
        for pool in command.occlusion.take_pools() {
            gpu.release_occlusion_pool(pool);
        }
        if let Some(profile) = command.profile.take() {
            profile.finish(gpu, false);
        }
        command.retained.clear();
        for drawable in handle.presents.drain(..) {
            crate::present::complete(drawable.as_id());
        }
        handle.epoch = None;
        handle.scheduled_handlers.clear();
        handle.completed_handlers.clear();
    }
    objc::arc::release(std::mem::replace(&mut handle.queue, std::ptr::null_mut()));
    // The `Arc` in the body is Rust's, and nothing else here owns memory.
    // SAFETY: the body was established by `object::make` and is not read again.
    unsafe { std::ptr::drop_in_place(object::body_ptr::<CommandObject>(receiver)) };
    objc::arc::finalize(receiver);
}

pub(super) unsafe extern "C" fn command_buffer_queue(receiver: Id, _sel: Sel) -> Id {
    // SAFETY: a command buffer of this crate's.
    unsafe { CommandHandle::of(receiver) }.queue
}

pub(super) unsafe extern "C" fn command_buffer_status(receiver: Id, _sel: Sel) -> u64 {
    unsafe { CommandHandle::of(receiver) }.completion.get()
}

/// `-error`: why a command buffer failed, or nil when it has not.
pub(super) unsafe extern "C" fn command_buffer_error(receiver: Id, sel: Sel) -> Id {
    /// `MTLCommandBufferStatusError`.
    const ERROR: u64 = 5;
    /// `MTLCommandBufferErrorInternal`.
    const INTERNAL: i64 = 1;
    // SAFETY: a command buffer of this crate's.
    if unsafe { command_buffer_status(receiver, sel) } != ERROR {
        return std::ptr::null_mut();
    }
    foundation::error::make(
        "MTLCommandBufferErrorDomain",
        INTERNAL,
        "The command buffer could not be executed.",
    )
}

pub(super) unsafe extern "C" fn set_threadgroup_memory(
    _receiver: Id,
    _sel: Sel,
    _length: u64,
    _index: u64,
) {
}

pub(super) unsafe extern "C" fn command_buffer_gpu_start_time(receiver: Id, _sel: Sel) -> f64 {
    unsafe { CommandHandle::of(receiver) }
        .completion
        .gpu_time(false)
}

pub(super) unsafe extern "C" fn command_buffer_gpu_end_time(receiver: Id, _sel: Sel) -> f64 {
    unsafe { CommandHandle::of(receiver) }
        .completion
        .gpu_time(true)
}

pub(super) unsafe extern "C" fn add_handler(receiver: Id, sel: Sel, block: Id) {
    let command = unsafe { CommandHandle::of(receiver) };
    // SAFETY: the guest passed a block.
    let retained = unsafe { objc::shorthand::objc_retainBlock(block) };
    if retained.is_null() {
        return;
    }
    // SAFETY: a selector the runtime owns.
    let scheduled = unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() == b"addScheduledHandler:";
    match scheduled {
        true => command
            .scheduled_handlers
            .push(OwnedBlock::from_retained(retained)),
        false => command
            .completed_handlers
            .push(OwnedBlock::from_retained(retained)),
    }
}

/// Bytes the CPU wrote to a managed buffer, on their way to its device copy.
pub(super) struct Carried {
    /// The `MTLBuffer`, which the command buffer's epoch keeps.
    buffer: usize,
    from: vk::Buffer,
    at: u64,
    to: vk::Buffer,
    start: u64,
    length: u64,
}

/// Held by a commit from taking the modified buffers until the recorder has
/// their bytes, so that no later commit overtakes what it too must see.
static CARRYING: Mutex<()> = Mutex::new(());

/// Copy what the CPU wrote to managed buffers since the last commit into
/// upload memory. Taken as the guest commits: what it writes afterwards is for
/// the next command buffer.
fn carry_modified(
    gpu: &'static Gpu,
    epoch: &crate::graveyard::Epoch,
    changes: Vec<crate::resource::Modified>,
    arena: &mut UploadArena,
) -> Vec<Carried> {
    let mut carried = Vec::new();
    let mut failed = Vec::new();
    for object in crate::resource::settle_modified(changes) {
        // SAFETY: the command buffer's epoch keeps every buffer changed.
        let body = unsafe { object::body_ref::<Buffer>(object) };
        let (to, stale) = body.take_stale().expect("only managed buffers are marked");
        for &(start, end) in stale.as_slice() {
            let length = end - start;
            let Some((from, at, target)) = arena.reserve_snapshot(gpu, length) else {
                gpu::trace("managed buffer upload memory failed");
                failed.push((object, start, end));
                continue;
            };
            // SAFETY: the stale range lies inside the buffer's contents, and
            // the reservation holds `length` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    body.inner.contents.add(start as usize),
                    target,
                    length as usize,
                )
            };
            stats::add(Counter::CarriedBytes, length);
            carried.push(Carried {
                buffer: object as usize,
                from,
                at,
                to,
                start,
                length,
            });
        }
    }
    epoch.mark_again(failed);
    carried
}

/// Leave what never reached the device copies to the next commit.
fn carry_again(epoch: Option<&crate::graveyard::Epoch>, carried: &[Carried]) {
    if let Some(epoch) = epoch {
        epoch.mark_again(
            carried
                .iter()
                .map(|c| (c.buffer as Id, c.start, c.start + c.length))
                .collect(),
        );
    }
}

/// Record copies which run ahead of what `command` recorded into a command
/// buffer of their own, visible to everything after it.
fn record_prelude(
    command: &CommandBuffer,
    copies: impl FnOnce(vk::CommandBuffer),
) -> Option<vk::CommandBuffer> {
    let gpu = command.gpu;
    let allocate = vk::CommandBufferAllocateInfo::default()
        .command_pool(command.pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let begin =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: the pool belongs to this command buffer, which is not recording
    // into it on any other thread.
    let prelude = match unsafe { gpu.device.allocate_command_buffers(&allocate) } {
        Ok(buffers) => buffers[0],
        Err(error) => {
            gpu::trace(format!(
                "vkAllocateCommandBuffers for blit sources failed with {error:?}"
            ));
            return None;
        }
    };
    // SAFETY: freshly allocated from this pool.
    if let Err(error) = unsafe { gpu.device.begin_command_buffer(prelude, &begin) } {
        gpu::trace(format!(
            "vkBeginCommandBuffer for blit sources failed with {error:?}"
        ));
        unsafe { gpu.device.free_command_buffers(command.pool, &[prelude]) };
        return None;
    }
    copies(prelude);
    let memory = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
    // SAFETY: recording into the prelude.
    let ended = unsafe {
        gpu.device.cmd_pipeline_barrier(
            prelude,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[memory],
            &[],
            &[],
        );
        gpu.device.end_command_buffer(prelude)
    };
    if let Err(error) = ended {
        gpu::trace(format!(
            "vkEndCommandBuffer for blit sources failed with {error:?}"
        ));
        // SAFETY: never submitted.
        unsafe { gpu.device.free_command_buffers(command.pool, &[prelude]) };
        return None;
    }
    Some(prelude)
}

/// Record what the guest's commit [`carried`](Carried) into the device copies.
fn record_carried(command: &CommandBuffer, carried: &[Carried]) -> Option<vk::CommandBuffer> {
    if carried.is_empty() {
        return None;
    }
    let gpu = command.gpu;
    record_prelude(command, |prelude| {
        // Earlier work may still read or write the device copies.
        let before = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
        // SAFETY: recording into the prelude.
        unsafe {
            gpu.device.cmd_pipeline_barrier(
                prelude,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[before],
                &[],
                &[],
            )
        };
        for carried in carried {
            let region = vk::BufferCopy::default()
                .src_offset(carried.at)
                .dst_offset(carried.start)
                .size(carried.length);
            // SAFETY: recording into the prelude; the command buffer holds the
            // upload memory and the managed buffer until the work completes.
            unsafe {
                gpu.device
                    .cmd_copy_buffer(prelude, carried.from, carried.to, &[region])
            };
        }
    })
}

/// Fill the upload memory of every snapshotted blit source. Where the device
/// may have written the source since the copy was encoded, or an event wait
/// queued since may hold this work until the CPU writes more, the device
/// copies the bytes instead, in the command buffer this returns.
fn resolve_snapshots(command: &mut CommandBuffer) -> Option<vk::CommandBuffer> {
    let snapshots = std::mem::take(&mut command.snapshots);
    if snapshots.is_empty() {
        return None;
    }
    let gpu = command.gpu;
    let behind_event = gpu.event_waits_in_flight.load(Ordering::Acquire) != 0;
    let mut on_device = Vec::new();
    for snapshot in snapshots {
        // SAFETY: the command buffer retained the buffer with the copy.
        let source = unsafe { object::body_ref::<Buffer>(snapshot.source) };
        let pages = source
            .host_pages()
            .expect("only host pages are snapshotted");
        if behind_event || pages.imported() {
            let (from, offset) = source.device_range(snapshot.offset, snapshot.length);
            if from != vk::Buffer::null() {
                on_device.push((snapshot, from, offset));
                continue;
            }
            // FIXME (ACCURACY): the import failed, so the copy misses what the
            // device or the CPU has yet to write there.
        }
        // SAFETY: the range was checked against the buffer when the copy was
        // encoded, and the reservation holds `length` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                pages.contents().add(snapshot.offset as usize),
                snapshot.target,
                snapshot.length as usize,
            )
        };
    }
    if on_device.is_empty() {
        return None;
    }
    record_prelude(command, |prelude| {
        for (snapshot, from, offset) in on_device {
            let region = vk::BufferCopy::default()
                .src_offset(offset)
                .dst_offset(snapshot.at)
                .size(snapshot.length);
            // SAFETY: recording into the prelude; both buffers outlive the work.
            unsafe {
                gpu.device
                    .cmd_copy_buffer(prelude, from, snapshot.buffer, &[region])
            };
        }
    })
}

/// Put what makes each of the `own_copies` ahead of what reads it in `batches`.
/// Returns the command buffers that do.
fn make_own_copies(
    command: &mut CommandBuffer,
    batches: &mut Vec<gpu::Batch>,
) -> Vec<vk::CommandBuffer> {
    let copies = std::mem::take(&mut command.own_copies);
    let device = &command.gpu.device;
    let mut made = Vec::new();
    for copies in copies.chunk_by(|a, b| a.run == b.run) {
        let Some(at) = batches
            .iter()
            .position(|batch| batch.command_buffer == copies[0].run)
        else {
            continue;
        };
        let recorded = record_prelude(command, |prelude| {
            // The device may have written them ahead of this.
            let before = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            // SAFETY: recording into the prelude; the command buffer holds all
            // of these buffers until the work completes.
            unsafe {
                device.cmd_pipeline_barrier(
                    prelude,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[before],
                    &[],
                    &[],
                );
                for copy in copies {
                    let region = vk::BufferCopy::default()
                        .dst_offset(copy.at)
                        .size(copy.length);
                    device.cmd_copy_buffer(prelude, copy.from, copy.to, &[region]);
                }
            }
        });
        if let Some(recorded) = recorded {
            batches.insert(at, gpu::Batch::plain(recorded));
            made.push(recorded);
        }
    }
    made
}

/// `-[MTLCommandBuffer commit]`: settle what the guest is owed now, and leave
/// the end of the recording and its submission to the recorder.
pub(super) unsafe extern "C" fn commit(receiver: Id, _sel: Sel) {
    // SAFETY: commit implicitly reserves a place if enqueue was not called.
    unsafe { enqueue(receiver, _sel) };
    // SAFETY: a command buffer of this crate's.
    let handle = unsafe { CommandHandle::of(receiver) };
    if !std::mem::take(&mut handle.recording) {
        return;
    }
    // Before the recorder has it, which moves the status on from here.
    handle.completion.set(2); // MTLCommandBufferStatusCommitted
    let epoch = handle
        .epoch
        .take()
        .unwrap_or_else(crate::graveyard::Epoch::open);
    // One copy serves both sides on a device with unified memory.
    let mut carrying =
        (!handle.gpu.unified_memory).then(|| CARRYING.lock().unwrap_or_else(|e| e.into_inner()));
    let modified = epoch.take_modified(handle.gpu);
    let carried = match carrying {
        Some(_) => carry_modified(handle.gpu, &epoch, modified, &mut handle.arena),
        None => Vec::new(),
    };
    if carried.is_empty() {
        carrying = None;
    }
    let packet = CommitPacket {
        carried,
        epoch: Some(epoch),
        arena: std::mem::take(&mut handle.arena),
        scheduled_handlers: std::mem::take(&mut handle.scheduled_handlers),
        completed_handlers: std::mem::take(&mut handle.completed_handlers),
        presents: std::mem::take(&mut handle.presents),
    };
    let presents = !packet.presents.is_empty();
    crate::capture::note(|| {
        let queue = handle.queue;
        format!("commit {receiver:p} on {queue:p}, presents {presents}")
    });
    let gpu = handle.gpu;
    handle.commit(receiver, packet);
    drop(carrying);
    if let Some(latency) = &gpu.latency {
        let start = std::time::Instant::now();
        latency.committed(&gpu.device, presents);
        crate::latewarp::note_wait(crate::latewarp::Wait::Reflex, start.elapsed());
    }
}

/// End the recording of a command buffer the guest committed, and submit it.
pub(super) fn finish_recording(receiver: Id, packet: CommitPacket) {
    // SAFETY: the caller has this command buffer's recorder half.
    let command = unsafe { CommandBuffer::of(receiver) };
    let CommitPacket {
        epoch,
        mut arena,
        carried,
        scheduled_handlers,
        completed_handlers,
        presents,
    } = packet;
    command.recording = false;
    // An encoder the guest never ended records nothing more.
    command.encoder = None;
    let gpu = command.gpu;
    let frame = crate::redraw::on() && (command.drawing.frame.is_some() || !presents.is_empty());
    // What ends the recording is not part of the frame.
    let drawing = command.drawing.frame.is_some().then(|| {
        if command.drawing.running {
            command.time_redraw(crate::redraw::TIMES.end - 1);
        }
        command.leave_redrawing();
        std::mem::take(&mut command.drawing)
    });
    let held = drawing
        .filter(|drawing| !drawing.running)
        // Without them it would read what the program writes for its next.
        .filter(|_| command.makes_own_copies)
        .filter(|_| command.profile.is_none() || !crate::profile::enabled())
        .filter(|_| command.captures.is_empty())
        .and_then(|drawing| {
            let timed = command.profile.as_ref().map(|profile| profile.again());
            drawing.hold(gpu, command.timestamps, command.occlusion.pools(), timed)
        });
    // Later submissions, and the presentation of what this one drew, see
    // everything it wrote.
    command.flush_hazards();
    let surface_copies = command.synchronize_surfaces();
    command.make_writes_host_visible();
    if command.timestamps != vk::QueryPool::null() {
        // SAFETY: recording into this command buffer, which has not ended.
        unsafe {
            gpu.device.cmd_write_timestamp(
                command.command_buffer,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                command.timestamps,
                1,
            )
        };
    }
    // Everything the command buffer holds moves into the submission before
    // recording is ended, because a `Submission` is the only thing which knows
    // how to give it all back: `dealloc` cleans up only a command buffer which
    // is still recording, so a failure between the two would otherwise strand
    // the pool, the fence, the descriptor pools, the retained objects and
    // every handler for good.
    let uploads = record_carried(command, &carried);
    if uploads.is_none() {
        carry_again(epoch.as_ref(), &carried);
    }
    let prelude = resolve_snapshots(command);
    arena.adopt(&mut command.arena);
    let mut batches = std::mem::take(&mut command.batches);
    batches.push(gpu::Batch {
        waits: std::mem::take(&mut command.waits),
        command_buffer: command.command_buffer,
        signals: Vec::new(),
    });
    let first = held.as_ref().map(crate::redraw::Held::first);
    let stereo = held.as_ref().and_then(crate::redraw::Held::stereo_first);
    let waits_for_event = batches.iter().any(|batch| !batch.waits.is_empty());
    let mut submission = Some(Submission {
        gpu,
        timestamps: std::mem::replace(&mut command.timestamps, vk::QueryPool::null()),
        occlusion_pools: command.occlusion.take_pools(),
        pool: command.pool,
        command_buffer: batches[0].command_buffer,
        split_buffers: batches[1..]
            .iter()
            .map(|batch| batch.command_buffer)
            .collect(),
        fence: command.fence,
        descriptor_pools: {
            command.written_sets.clear();
            std::mem::take(&mut command.descriptor_pools)
        },
        retained: {
            command.retained_set.clear();
            std::mem::take(&mut command.retained)
        },
        pipelines: std::mem::take(&mut command.pipelines),
        epoch,
        uploads: arena.chunks,
        staging: arena.staging,
        surface_copies,
        framebuffers: std::mem::take(&mut command.framebuffers),
        secondaries: std::mem::take(&mut command.secondaries),
        captures: std::mem::take(&mut command.captures),
        paintings: Vec::new(),
        completed_handlers,
        presents,
        object: OwnedObjcRef::retain(receiver),
        serial: 0,
        completion: Arc::clone(&command.completion),
        scheduled_time: 0.0,
        profile: command.profile.take(),
        waits_for_event: false,
        failure: None,
        signal: command.fence,
        held,
        told: false,
    });
    if waits_for_event {
        submission
            .as_mut()
            .expect("pending submission")
            .begin_event_wait();
    }
    if let Some(prelude) = prelude {
        // Ahead of everything this command buffer recorded, which has no
        // event wait before its snapshotted copies.
        batches.insert(0, gpu::Batch::plain(prelude));
        submission
            .as_mut()
            .expect("pending submission")
            .split_buffers
            .push(prelude);
    }
    submission
        .as_mut()
        .expect("pending submission")
        .split_buffers
        .extend(uploads);
    let copies = make_own_copies(command, &mut batches);
    submission
        .as_mut()
        .expect("pending submission")
        .split_buffers
        .extend(copies);
    // Not one of this pool's, which the submission gives back.
    if let Some((before, frame)) = first
        && let Some(at) = batches
            .iter()
            .position(|batch| batch.command_buffer == frame)
    {
        batches.insert(at, gpu::Batch::plain(before));
    }
    if let Some(put) = stereo {
        batches.push(gpu::Batch::plain(put));
    }
    // SAFETY: recording began when the command buffer was made.
    if let Err(error) = unsafe { gpu.device.end_command_buffer(command.command_buffer) } {
        gpu::trace(format!("vkEndCommandBuffer failed with {error:?}"));
        command.completion.set(5); // MTLCommandBufferStatusError
        for block in scheduled_handlers {
            // SAFETY: the retained block reference is transferred to the
            // handler worker, and `receiver` is live during this call.
            unsafe { crate::completion::deliver(block.into_raw(), receiver) };
        }
        // Nothing reached the queue, so the fence never signals: `finish`
        // returns every resource and delivers the completion handlers with
        // the error status.
        let submission = submission.take().expect("unrecorded command");
        carry_again(submission.epoch.as_ref(), &carried);
        submission.finish(Err(format!("vkEndCommandBuffer failed with {error:?}")));
        // SAFETY: the command buffer retains its queue.
        unsafe { object::body_ref::<CommandQueue>(command.queue) }.submit_ready(receiver, None);
        return;
    }
    if let Some(uploads) = uploads {
        gpu.run_before_next_commit(uploads);
    }
    gpu.submissions.start(gpu);
    let mut submission = submission.take().expect("pending submission");
    let commit = gpu::Commit {
        batches,
        fence: command.fence,
        paintings: std::mem::take(&mut command.paintings),
        submitted: Box::new(move |serial, result, signal, paintings| {
            submission.paintings = paintings;
            let object = submission.object.as_id();
            if let (Some(held), Ok(())) = (&submission.held, &result) {
                held.queued();
            }
            submission.serial = serial;
            submission.signal = signal;
            match result {
                Ok(()) => {
                    submission.scheduled_time = darwin::mach::media_time();
                    submission.completion.set(3); // MTLCommandBufferStatusScheduled
                }
                Err(reason) => {
                    gpu::trace(format!("command buffer submission failed: {reason}"));
                    submission.completion.set(5); // MTLCommandBufferStatusError
                    // Finished by the completion worker, in order and with no
                    // lock held; the error status is installed then.
                    submission.failure = Some(reason);
                }
            }
            for block in scheduled_handlers {
                // SAFETY: the retained block reference is transferred to the
                // handler worker, and the submission retains `object`.
                unsafe { crate::completion::deliver(block.into_raw(), object) };
            }
            if submission.failure.is_none() {
                submission.schedule_presents();
            }
            if submission.failure.is_none() {
                gpu.shaders
                    .submitted(serial, std::mem::take(&mut submission.pipelines));
            }
            gpu.submissions.push(submission);
        }),
        frame,
        waiters: Arc::clone(&command.completion.waiters),
    };
    // SAFETY: the command buffer retains its queue.
    unsafe { object::body_ref::<CommandQueue>(command.queue) }.submit_ready(receiver, Some(commit));
}

pub(super) unsafe extern "C" fn wait_until_completed(receiver: Id, _sel: Sel) {
    // SAFETY: a command buffer of this crate's.
    let command = unsafe { CommandHandle::of(receiver) };
    wait_for(command, 4); // MTLCommandBufferStatusCompleted
}

/// Wait until `command` has come to `status`. Nothing is drawn again meanwhile:
/// that keeps back what is committed after it, and what it draws from being
/// completed.
fn wait_for(command: &CommandHandle, status: u64) {
    if command.completion.get() >= status {
        return;
    }
    // Noted before looking for a frame that is held, as who holds one does the
    // other way round, in one order for all: either sees the other.
    command.completion.waiters.fetch_add(1, Ordering::SeqCst);
    let waiting = crate::redraw::Waiting::begin();
    if crate::redraw::holding() {
        command.gpu.submit_waited_for();
    }
    let start = std::time::Instant::now();
    command.completion.wait_for(|now| now >= status);
    drop(waiting);
    command.completion.waiters.fetch_sub(1, Ordering::Release);
    crate::latewarp::note_wait(crate::latewarp::Wait::Work, start.elapsed());
}

pub(super) unsafe extern "C" fn wait_until_scheduled(receiver: Id, _sel: Sel) {
    // SAFETY: as above. Error is also terminal and must release the waiter.
    let command = unsafe { CommandHandle::of(receiver) };
    wait_for(command, 3); // MTLCommandBufferStatusScheduled
}

pub(super) unsafe extern "C" fn present_drawable(receiver: Id, _sel: Sel, drawable: Id) {
    if drawable.is_null() {
        return;
    }
    // SAFETY: a command buffer of this crate's.
    let command = unsafe { CommandHandle::of(receiver) };
    if crate::present::submit(drawable) {
        command.presents.push(OwnedObjcRef::retain(drawable));
    }
}

fn present_drawable_timed(receiver: Id, drawable: Id, timing: crate::present::Timing) {
    if drawable.is_null() {
        return;
    }
    // SAFETY: a command buffer of this crate's.
    let command = unsafe { CommandHandle::of(receiver) };
    if crate::present::submit_timed(drawable, timing) {
        command.presents.push(OwnedObjcRef::retain(drawable));
    }
}

pub(super) unsafe extern "C" fn present_drawable_at_time(
    receiver: Id,
    _sel: Sel,
    drawable: Id,
    time: f64,
) {
    present_drawable_timed(receiver, drawable, crate::present::Timing::At(time));
}

pub(super) unsafe extern "C" fn present_drawable_after_minimum_duration(
    receiver: Id,
    _sel: Sel,
    drawable: Id,
    duration: f64,
) {
    present_drawable_timed(
        receiver,
        drawable,
        crate::present::Timing::AfterMinimumDuration(duration),
    );
}

/// `-encodeSignalEvent:value:`: the event reaches `value` once everything
/// encoded before it has completed.
pub(super) unsafe extern "C" fn encode_signal_event(
    receiver: Id,
    _sel: Sel,
    event: Id,
    value: u64,
) {
    // SAFETY: a command buffer of this crate's.
    let command = unsafe { here(receiver) };
    if let Some(semaphore) = event_semaphore(command, event) {
        // SAFETY: event_semaphore checked the class and retained its live body.
        let submitted_value = unsafe { object::body_ref::<crate::event::Event>(event) }
            .submitted_value
            .clone();
        command.leave_redrawing();
        split(
            command,
            vec![gpu::EventSignal {
                semaphore,
                value,
                submitted_value,
            }],
            Vec::new(),
            vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
        );
    }
}

/// `-encodeWaitForEvent:value:`: nothing encoded after this starts until the
/// event reaches `value`.
pub(super) unsafe extern "C" fn encode_wait_for_event(
    receiver: Id,
    _sel: Sel,
    event: Id,
    value: u64,
) {
    // SAFETY: a command buffer of this crate's.
    let command = unsafe { here(receiver) };
    if let Some(semaphore) = event_semaphore(command, event) {
        let once = vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT;
        command.leave_redrawing();
        split(command, Vec::new(), vec![(semaphore, value)], once);
    }
}

/// How many command buffers of `command` can run again, and how many copies
/// they have of buffers the program writes in place.
#[cfg(test)]
pub(crate) fn runs_and_copies_for_test(command: Id) -> (usize, usize) {
    settle_for_test(command);
    // SAFETY: a command buffer a test made, all of it recorded.
    let command = unsafe { CommandBuffer::of(command) };
    (command.drawing.runs.len(), command.own_copies.len())
}

/// Finish recording queued encoders before an event or a MetalFX pass.
///
/// # Safety
/// `receiver` is a command buffer of this crate's, called by the guest.
pub(crate) unsafe fn here<'a>(receiver: Id) -> &'a mut CommandBuffer {
    record_here(receiver);
    // SAFETY: the caller guarantees the class, and nothing is outstanding.
    unsafe { CommandBuffer::of(receiver) }
}

/// The timeline behind `event`, which the command buffer keeps alive until
/// its work is done.
fn event_semaphore(command: &mut CommandBuffer, event: Id) -> Option<vk::Semaphore> {
    if !command.recording || command.secondary {
        return None;
    }
    if !object::is_kind(event, c"RosemaryMTLEvent")
        && !object::is_kind(event, c"RosemaryMTLSharedEvent")
    {
        gpu::trace("an event encoded into a command buffer is not an MTLEvent of this device");
        return None;
    }
    command.retain(event);
    // SAFETY: an event of this crate's, checked above.
    Some(unsafe { object::body_ref::<crate::event::Event>(event) }.semaphore)
}

impl CommandBuffer {
    /// A pass begins, on images it loads or not. It is recorded where it can
    /// run again, if it can.
    pub(super) fn keep_redrawing(&mut self, attachments: &[(vk::Image, bool)], secondary: bool) {
        // What it loads must be made again before it, or every run would add
        // to the last.
        let again = !secondary
            && attachments
                .iter()
                .all(|(image, loads)| !loads || self.drawing.drawn.contains(image));
        if again {
            self.go_on_redrawing();
            let drawn = attachments.iter().map(|(image, _)| *image);
            self.drawing.drawn.extend(drawn);
        } else {
            gpu::report_once(match secondary {
                true => "A pass is not drawn again with its frame: it is recorded in parts",
                false => "A pass is not drawn again with its frame: it goes on from what is not",
            });
            self.leave_redrawing();
            // Nor can what goes on from what it draws.
            self.drawing
                .drawn
                .retain(|drawn| attachments.iter().all(|(image, _)| image != drawn));
        }
    }

    /// An image is about to be copied, all of one or not. A copy of what is
    /// drawn again is made again, or it would show the program's own frame.
    pub(super) fn redraw_copy(&mut self, from: vk::Image, to: vk::Image, whole: bool) {
        if !crate::redraw::on() {
            return;
        }
        if self.drawing.drawn.contains(&from) {
            self.go_on_redrawing();
            if whole {
                self.drawing.drawn.push(to);
            }
        } else {
            self.leave_redrawing();
            self.drawing.drawn.retain(|drawn| *drawn != to);
        }
    }

    /// See [`crate::redraw::Drawing::movers`].
    pub(crate) fn movers(&mut self, camera: &crate::latewarp::Camera) -> Vec<crate::redraw::Mover> {
        if self.drawing.movers.is_none() {
            self.drawing.movers = Some(self.drawing.movers(camera));
        }
        self.drawing.movers.clone().unwrap_or_default()
    }

    /// All of the frame that asks how bodies moved in it has.
    pub(crate) fn forget_movers(&mut self) {
        self.drawing.movers = None;
    }

    /// Keep what DLSS was given for the scene that has just been through it.
    pub(crate) fn note_dlss(&mut self) {
        let Some(recorded) = crate::dlss::recorded() else {
            return;
        };
        self.drawing.once |= recorded.once;
        if let Some(told) = recorded.told {
            self.drawing.told.push(crate::redraw::Told {
                buffer: told.buffer.buffer,
                was: told.was,
                movers: told.movers,
            });
            self.arena.staging.push(told.buffer);
        }
    }

    /// Have the device raise the first of these once all recorded so far is done, and go on
    /// with what is recorded next once the host has raised the other. No encoder may be
    /// open. `false`, with nothing changed, if that cannot be.
    pub(crate) fn wait_for_host(
        &mut self,
        raise: vk::Semaphore,
        wait: vk::Semaphore,
        replay: &crate::neural::Replay,
    ) -> bool {
        let before = self.command_buffer;
        let raise = gpu::EventSignal {
            semaphore: raise,
            value: 0,
            submitted_value: None,
        };
        let usage = match self.drawing.running {
            true => vk::CommandBufferUsageFlags::empty(),
            false => vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
        };
        split(self, vec![raise], vec![(wait, 0)], usage);
        let waits = self.command_buffer != before;
        if waits && self.drawing.running {
            self.drawing.painted = Some((self.drawing.runs.len(), replay.clone()));
            self.drawing.runs.push(self.command_buffer);
        }
        // Drawn again without, it would flicker.
        self.drawing.once |= waits && !self.drawing.running;
        waits
    }

    fn go_on_redrawing(&mut self) {
        if self.drawing.running {
            return;
        }
        let before = self.command_buffer;
        let usage = vk::CommandBufferUsageFlags::empty();
        split(self, Vec::new(), Vec::new(), usage);
        self.drawing.running = self.command_buffer != before;
        if self.drawing.running {
            self.drawing.runs.push(self.command_buffer);
        }
    }

    /// Note when the device is done with what is recorded so far.
    fn time_redraw(&self, query: u32) {
        if self.timestamps != vk::QueryPool::null() {
            // SAFETY: recording outside a pass, and the pool has the query.
            unsafe {
                self.gpu.device.cmd_write_timestamp(
                    self.command_buffer,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    self.timestamps,
                    query,
                )
            };
        }
    }

    /// A pass into the drawable begins: what is left of the frame is the HUD.
    pub(super) fn time_scene(&mut self) {
        if self.drawing.running && !self.drawing.scene_timed {
            self.drawing.scene_timed = true;
            self.time_redraw(crate::redraw::TIMES.start + 1);
        }
    }

    /// Where what is recorded now reads `buffer`, if that may run again and the
    /// program writes the buffer in place: it is told that the frame is done
    /// while that is still drawn again.
    ///
    /// FIXME (ACCURACY): what a shader of the pass writes to the buffer goes to
    /// the copy, and the program never sees it.
    pub(super) fn own_copy(&mut self, buffer: Id) -> Option<(vk::Buffer, u64)> {
        if !self.makes_own_copies || !self.drawing.running || buffer.is_null() {
            return None;
        }
        // SAFETY: only a buffer of this crate's is ever bound.
        let body = unsafe { object::body_ref::<Buffer>(buffer) };
        let length = body.inner.length;
        if body.inner.contents.is_null() || body.device_copy().is_some() {
            return None;
        }
        let run = self.command_buffer;
        if let Some(&at) = self.own_copy_at.get(&buffer)
            && self.own_copies[at].run == run
        {
            let copy = &self.own_copies[at];
            return Some((copy.to, copy.at));
        }
        if length > LARGEST_OWN_COPY {
            gpu::report_once("Frames drawn again read a large buffer the program may be writing");
            return None;
        }
        let from = body.device_buffer();
        if from == vk::Buffer::null() {
            return None;
        }
        let (to, at, _) = self.arena.reserve_snapshot(self.gpu, length)?;
        self.own_copy_at.insert(buffer, self.own_copies.len());
        self.own_copies.push(OwnCopy {
            run,
            from,
            to,
            at,
            length,
        });
        Some((to, at))
    }

    /// Something is recorded that is not to run again.
    pub(super) fn leave_redrawing(&mut self) {
        if self.drawing.running {
            let before = self.command_buffer;
            // What waits for this may be recorded where it does not run again.
            crate::compute_pass::barrier(&self.gpu.device, self.command_buffer);
            let once = vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT;
            split(self, Vec::new(), Vec::new(), once);
            self.drawing.running = self.command_buffer == before;
        }
    }
}

/// End the recording so far as one batch, signalling `signals` once it is
/// done, and continue in a new command buffer that first waits for `waits`.
/// Vulkan waits and signals only between submitted batches, and Metal allows
/// either between any two encoders.
fn split(
    command: &mut CommandBuffer,
    signals: Vec<gpu::EventSignal>,
    waits: Vec<(vk::Semaphore, u64)>,
    usage: vk::CommandBufferUsageFlags,
) {
    let gpu = command.gpu;
    // Work on another queue waiting for the signal, or the CPU waiting on a
    // shared event, reads what came before.
    command.flush_hazards();
    command.make_writes_host_visible();
    let allocate = vk::CommandBufferAllocateInfo::default()
        .command_pool(command.pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    // SAFETY: the pool belongs to this recording command buffer.
    let next = match unsafe { gpu.device.allocate_command_buffers(&allocate) } {
        Ok(buffers) => buffers[0],
        Err(error) => {
            gpu::trace(format!(
                "vkAllocateCommandBuffers for an event failed with {error:?}"
            ));
            return;
        }
    };
    let begin = vk::CommandBufferBeginInfo::default().flags(usage);
    // SAFETY: freshly allocated; the current one is still recording, and no
    // encoder is open, which Metal requires around an event.
    let switched = unsafe { gpu.device.begin_command_buffer(next, &begin) }
        .and_then(|()| unsafe { gpu.device.end_command_buffer(command.command_buffer) });
    if let Err(error) = switched {
        gpu::trace(format!(
            "splitting a command buffer at an event failed with {error:?}"
        ));
        // SAFETY: never submitted.
        unsafe { gpu.device.free_command_buffers(command.pool, &[next]) };
        return;
    }
    command.batches.push(gpu::Batch {
        waits: std::mem::replace(&mut command.waits, waits),
        command_buffer: std::mem::replace(&mut command.command_buffer, next),
        signals,
    });
}
