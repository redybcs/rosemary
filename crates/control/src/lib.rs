//! `ROSEMARY_CONTROL_SOCKET`: let another program of the same user see the
//! frames a guest presents, send its window input, and ask how it is doing.
//!
//! Off unless the variable is set. The protocol is in `docs/control.md`.

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub mod bodies;
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub mod clip;
pub mod frames;
#[cfg(target_os = "linux")]
mod keys;
pub mod limit;
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub mod overlay;
#[cfg(target_os = "linux")]
mod protocol;
#[cfg(target_os = "linux")]
mod socket;

/// The socket's path, or `1` for `$XDG_RUNTIME_DIR/rosemary-control.sock`.
pub const ENV: &str = "ROSEMARY_CONTROL_SOCKET";

/// Whether [`ENV`] asks for a socket.
#[inline]
pub fn requested() -> bool {
    #[static_init::dynamic]
    static ON: bool = cfg!(target_os = "linux")
        && std::env::var_os(ENV).is_some_and(|value| !value.is_empty() && value != "0");
    *ON
}

/// Open the socket. Only the first call does anything.
fn start() {
    #[cfg(target_os = "linux")]
    socket::start();
}

/// `CLOCK_MONOTONIC`, in nanoseconds.
fn now() -> u64 {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: a writable timespec.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut time) };
    time.tv_sec as u64 * 1_000_000_000 + time.tv_nsec as u64
}
