use super::*;

unsafe fn copy_command(queue: Id, source: Id, target: Id) -> Id {
    // SAFETY: the fixture owns the queue and both four-byte buffers.
    unsafe {
        let command = send(queue, "commandBuffer");
        let blit = send(command, "blitCommandEncoder");
        copy_buffer(blit, source, target, 4);
        send_void(blit, "endEncoding");
        command
    }
}

#[test]
fn enqueued_buffers_keep_order_when_workers_commit_in_reverse() {
    isolate_metal_fixture!();
    let Some(device) = gpu_device() else {
        return;
    };
    // SAFETY: test-owned buffers and queues, through their registered methods.
    unsafe {
        let queue = new_command_queue(device, std::ptr::null());
        let independent = new_command_queue(device, std::ptr::null());
        let first_value = new_buffer(device, std::ptr::null(), 4, 0);
        let second_value = new_buffer(device, std::ptr::null(), 4, 0);
        let target = new_buffer(device, std::ptr::null(), 4, 0);
        object::body::<resource::Buffer>(first_value)
            .inner
            .contents
            .cast::<u32>()
            .write(11);
        object::body::<resource::Buffer>(second_value)
            .inner
            .contents
            .cast::<u32>()
            .write(22);
        let first = copy_command(queue, first_value, target);
        let second = copy_command(queue, second_value, target);
        assert_eq!(send_number_result(first, "status"), 0);
        send_void(first, "enqueue");
        send_void(first, "enqueue");
        send_void(second, "enqueue");
        assert_eq!(send_number_result(first, "status"), 1);
        assert_eq!(send_number_result(second, "status"), 1);

        let address = second as usize;
        std::thread::spawn(move || {
            crate::enter_darwin_thread();
            send_void(address as Id, "commit");
        })
        .join()
        .unwrap();

        // This queue must progress while the first queue has an empty reservation.
        let probe = send(independent, "commandBuffer");
        send_void(probe, "commit");
        send_void(probe, "waitUntilCompleted");
        assert_eq!(send_number_result(probe, "status"), 4);
        assert_eq!(send_number_result(second, "status"), 2);
        assert_eq!(
            object::body::<resource::Buffer>(target)
                .inner
                .contents
                .cast::<u32>()
                .read(),
            0
        );

        send_void(first, "commit");
        send_void(second, "waitUntilCompleted");
        assert_eq!(send_number_result(first, "status"), 4);
        assert_eq!(send_number_result(second, "status"), 4);
        assert_eq!(
            object::body::<resource::Buffer>(target)
                .inner
                .contents
                .cast::<u32>()
                .read(),
            22
        );
        for object in [
            first_value,
            second_value,
            target,
            queue,
            independent,
            device,
        ] {
            objc::arc::release(object);
        }
    }
}

#[test]
fn implicit_enqueue_reserves_at_commit_instead_of_creation() {
    isolate_metal_fixture!();
    let Some(device) = gpu_device() else {
        return;
    };
    // SAFETY: test-owned buffers and queue, through their registered methods.
    unsafe {
        let queue = new_command_queue(device, std::ptr::null());
        let source = new_buffer(device, std::ptr::null(), 4, 0);
        let target = new_buffer(device, std::ptr::null(), 4, 0);
        let old = send(queue, "commandBuffer");
        object::body::<resource::Buffer>(source)
            .inner
            .contents
            .cast::<u32>()
            .write(42);
        let newer = copy_command(queue, source, target);
        send_void(newer, "commit");
        send_void(newer, "waitUntilCompleted");
        assert_eq!(send_number_result(old, "status"), 0);
        assert_eq!(send_number_result(newer, "status"), 4);
        assert_eq!(
            object::body::<resource::Buffer>(target)
                .inner
                .contents
                .cast::<u32>()
                .read(),
            42
        );
        send_void(old, "commit");
        send_void(old, "waitUntilCompleted");
        send_void(old, "enqueue");
        assert_eq!(send_number_result(old, "status"), 4);
        for object in [source, target, queue, device] {
            objc::arc::release(object);
        }
    }
}

unsafe fn write_managed(buffer: Id, value: u32) {
    // SAFETY: a four-byte managed buffer of the caller's.
    unsafe {
        let contents = object::body::<resource::Buffer>(buffer).inner.contents;
        contents.cast::<u32>().write(value);
        did_modify_range(buffer, 0, 4);
    }
}

/// `-didModifyRange:` reaches every command buffer committed after it, even
/// one which runs ahead of the first to be committed, and none before it.
#[test]
fn a_modified_range_reaches_every_command_buffer_committed_after_it() {
    isolate_metal_fixture!();
    let Some(device) = gpu_device_without_unified_memory() else {
        return;
    };
    let gpu = gpu_of(device).expect("a Vulkan device");
    // SAFETY: test-owned buffers and queue, through their registered methods.
    unsafe {
        let queue = new_command_queue(device, std::ptr::null());
        let managed = new_buffer(device, std::ptr::null(), 4, MANAGED);
        let targets: [Id; 3] = std::array::from_fn(|_| new_buffer(device, std::ptr::null(), 4, 0));
        let [before, first, second] = targets.map(|target| copy_command(queue, managed, target));
        for command in [before, first, second] {
            send_void(command, "enqueue");
        }
        write_managed(managed, 11);
        // `before` is still waiting to be submitted when the range changes.
        gpu.with_queue_locked_for_test(|| {
            send_void(before, "commit");
            write_managed(managed, 22);
            send_void(second, "commit");
            send_void(first, "commit");
            gpu.recorder.wait_for_commits();
        });
        send_void(second, "waitUntilCompleted");
        let read = targets.map(|target| buffer_bytes(target, 4)[0]);
        assert_eq!(read, [11, 22, 22]);
        for object in targets.into_iter().chain([managed, queue]) {
            objc::arc::release(object);
        }
    }
}

/// A commit with no memory to carry a range leaves it to the next, though the
/// program let go of the buffer in between.
#[test]
fn a_modified_range_that_was_not_carried_is_by_the_next_commit() {
    isolate_metal_fixture!();
    let Some(device) = gpu_device_without_unified_memory() else {
        return;
    };
    // SAFETY: test-owned buffers and queue, through their registered methods.
    unsafe {
        let queue = new_command_queue(device, std::ptr::null());
        let managed = new_buffer(device, std::ptr::null(), 4, MANAGED);
        let targets: [Id; 2] = std::array::from_fn(|_| new_buffer(device, std::ptr::null(), 4, 0));
        let [starved, next] = targets.map(|target| copy_command(queue, managed, target));
        write_managed(managed, 44);
        objc::arc::release(managed);

        crate::encoder::TEST_REFUSE_SNAPSHOTS.store(true, Ordering::Release);
        send_void(starved, "commit");
        send_void(starved, "waitUntilCompleted");
        crate::encoder::TEST_REFUSE_SNAPSHOTS.store(false, Ordering::Release);
        assert!(!resource::none_modified_for_test());

        send_void(next, "commit");
        send_void(next, "waitUntilCompleted");
        assert_eq!(buffer_bytes(targets[1], 4), 44u32.to_ne_bytes());
        for object in targets.into_iter().chain([queue]) {
            objc::arc::release(object);
        }
    }
}

/// The same while another thread's commit is still copying the range.
#[test]
fn a_commit_waits_for_the_modified_range_another_thread_is_carrying() {
    isolate_metal_fixture!();
    let Some(device) = gpu_device_without_unified_memory() else {
        return;
    };
    // SAFETY: test-owned buffers and queues, through their registered methods.
    unsafe {
        let queues: [Id; 2] = std::array::from_fn(|_| new_command_queue(device, std::ptr::null()));
        let managed = new_buffer(device, std::ptr::null(), 4, MANAGED);
        let targets: [Id; 2] = std::array::from_fn(|_| new_buffer(device, std::ptr::null(), 4, 0));
        let commands: [Id; 2] =
            std::array::from_fn(|at| copy_command(queues[at], managed, targets[at]));
        write_managed(managed, 33);

        let carrying = object::body::<resource::Buffer>(managed).lock_stale_for_test();
        let commit = |command: Id| {
            let address = command as usize;
            let (done, committed) = std::sync::mpsc::channel();
            let thread = std::thread::spawn(move || {
                send_void(address as Id, "commit");
                // Nobody listens for the carrier.
                let _ = done.send(());
            });
            (thread, committed)
        };
        let (carrier, _) = commit(commands[0]);
        while !resource::none_modified_for_test() {
            std::thread::yield_now();
        }
        let (overtaker, committed) = commit(commands[1]);
        let overtook = committed.recv_timeout(std::time::Duration::from_millis(200));
        drop(carrying);
        carrier.join().unwrap();
        overtaker.join().unwrap();
        assert!(overtook.is_err(), "committed ahead of the range it reads");
        for (command, target) in commands.into_iter().zip(targets) {
            send_void(command, "waitUntilCompleted");
            assert_eq!(buffer_bytes(target, 4), 33u32.to_ne_bytes());
        }
        for object in targets.into_iter().chain(queues).chain([managed]) {
            objc::arc::release(object);
        }
    }
}
