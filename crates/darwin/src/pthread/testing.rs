use std::sync::Arc;

/// Give the process's main thread, which only waits for the tests, a niceness.
#[cfg(target_os = "linux")]
pub fn set_main_nice(nice: i32) {
    // SAFETY: changes one thread's niceness, by the id it shares with the process.
    let set = unsafe { libc::setpriority(libc::PRIO_PROCESS, libc::getpid() as u32, nice) };
    assert_eq!(set, 0);
}

/// Run `test` on a thread of its own in a process whose base niceness is `base`.
/// Does nothing on a host that lets no thread raise its own priority.
#[cfg(target_os = "linux")]
pub fn at_base(base: i32, test: impl FnOnce() + Send) {
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: changes the niceness of the thread that asks, which then ends.
    let set = |nice| unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, nice) } == 0;
    if !std::thread::scope(|scope| scope.spawn(|| set(19) && set(0)).join().unwrap()) {
        eprintln!("skipped: this host does not let a thread raise its priority");
        return;
    }
    // SAFETY: reads the main thread's niceness.
    let before = unsafe { libc::getpriority(libc::PRIO_PROCESS, libc::getpid() as u32) };
    set_main_nice(base);
    let result = std::thread::scope(|scope| scope.spawn(test).join());
    set_main_nice(before);
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
}

#[repr(C, align(8))]
pub struct Guest<const N: usize>([u8; N]);

// SAFETY: the bytes are only ever touched through the `pthread_*` entry points, whose
// whole job is to make concurrent access to them safe.
unsafe impl<const N: usize> Send for Guest<N> {}
unsafe impl<const N: usize> Sync for Guest<N> {}

impl<const N: usize> Guest<N> {
    pub fn zeroed() -> Arc<Self> {
        Arc::new(Self([0; N]))
    }

    pub fn statically_initialised(signature: u64) -> Arc<Self> {
        let mut object = Self([0; N]);
        object.0[..8].copy_from_slice(&signature.to_le_bytes());
        Arc::new(object)
    }

    /// A byte-for-byte copy of another object, which POSIX does not allow and the
    /// identity word exists to catch.
    pub fn copy_of(other: &Self) -> Arc<Self> {
        Arc::new(Self(other.0))
    }

    pub fn at(&self) -> u64 {
        self as *const Self as usize as u64
    }
}
