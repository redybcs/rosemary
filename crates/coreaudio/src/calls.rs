//! Which threads are inside a guest's callbacks.
//!
//! No lock is held while a guest's callback runs, because it may stop or change
//! the very thing calling it. A stop from any other thread still has to wait
//! for the callback: the guest frees what it was filling as soon as it returns.

use std::sync::{Arc, Condvar, Mutex, MutexGuard};

#[derive(Default)]
struct Running {
    next: u64,
    /// The order each call was entered in, and the thread it is on.
    calls: Vec<(u64, libc::pthread_t)>,
}

/// The callbacks one registration has running.
pub struct Calls {
    running: Mutex<Running>,
    left: Condvar,
}

/// One running callback, until it is dropped.
pub struct Call {
    calls: Arc<Calls>,
    order: u64,
}

impl Calls {
    /// Room for playback, recording and a nested render, so that entering one
    /// does not allocate on the audio thread.
    const ROOM: usize = 4;

    pub fn new() -> Arc<Calls> {
        Arc::new(Calls {
            running: Mutex::new(Running {
                next: 0,
                calls: Vec::with_capacity(Self::ROOM),
            }),
            left: Condvar::new(),
        })
    }

    fn running(&self) -> MutexGuard<'_, Running> {
        self.running.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Enter a callback, under the lock that says it may still be called.
    pub fn enter(self: &Arc<Self>) -> Call {
        let mut running = self.running();
        let order = running.next;
        running.next += 1;
        // SAFETY: always succeeds, and touches nothing.
        running.calls.push((order, unsafe { libc::pthread_self() }));
        Call {
            calls: Arc::clone(self),
            order,
        }
    }

    /// Wait for every callback running now, or return at once from inside one.
    ///
    /// The registration's own lock must not be held: a callback takes it.
    pub fn wait(&self) {
        // SAFETY: always succeeds, and touches nothing.
        let me = unsafe { libc::pthread_self() };
        let mut running = self.running();
        if running.calls.iter().any(|(_, thread)| *thread == me) {
            return;
        }
        // Only those already entered: a device still playing enters another
        // every period.
        let next = running.next;
        while running.calls.iter().any(|(order, _)| *order < next) {
            running = self.left.wait(running).unwrap_or_else(|e| e.into_inner());
        }
    }
}

impl Drop for Call {
    fn drop(&mut self) {
        self.calls
            .running()
            .calls
            .retain(|(order, _)| *order != self.order);
        self.calls.left.notify_all();
    }
}
