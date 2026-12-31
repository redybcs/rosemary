//! `ROSEMARY_MOTION_LOG`: a file with where the camera, and who it follows, was
//! in each frame shown, to measure how evenly a game moves.
//!
//! A line is `own` for a frame as the program made it, `made` for one of those that
//! another was shown instead of, or `drawn` for one of [`crate::redraw`]'s, then `CLOCK_MONOTONIC` nanoseconds as it was given to
//! the window, the camera's place, its yaw and pitch in radians, and for
//! `drawn` how far past the program's frame it is, in frames, and the place of
//! who is followed, if anyone.

use std::collections::VecDeque;
use std::fs::File;
use std::io::Write;
use std::sync::Mutex;

use ash::vk;

use crate::latewarp::Camera;

struct Log {
    file: File,
    /// The program's frames last drawn again, and the rest of the line of each: one may be
    /// shown after the next is drawn.
    drawn: VecDeque<(u64, String)>,
    /// What the program made and is yet to be shown, by the image it is in.
    made: VecDeque<(vk::Image, String)>,
}

#[static_init::dynamic]
static LOG: Option<Mutex<Log>> = {
    let path = std::env::var_os("ROSEMARY_MOTION_LOG")?;
    match File::create(&path) {
        Ok(file) => Some(Mutex::new(Log {
            file,
            drawn: VecDeque::new(),
            made: VecDeque::new(),
        })),
        Err(error) => {
            eprintln!("ROSEMARY_MOTION_LOG: cannot write {path:?}: {error}");
            None
        }
    }
};

pub(crate) fn on() -> bool {
    LOG.is_some()
}

fn place(camera: &Camera) -> String {
    let [x, y, z] = camera.position;
    format!("{x} {y} {z} {} {}", camera.yaw(), camera.pitch())
}

/// `CLOCK_MONOTONIC`, in nanoseconds.
pub(crate) fn now() -> i64 {
    let mut now = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `now` is writable.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut now) };
    now.tv_sec * 1_000_000_000 + now.tv_nsec
}

impl Log {
    fn line(&mut self, kind: &str, rest: &str) {
        let at = now();
        // Whole lines, as a game is often killed. A full disk must not stop it.
        let _ = self
            .file
            .write_all(format!("{kind} {at} {rest}\n").as_bytes());
    }
}

fn with(run: impl FnOnce(&mut Log)) {
    if let Some(log) = &*LOG {
        run(&mut log.lock().unwrap_or_else(|e| e.into_inner()));
    }
}

/// The program made a frame in `image`, and wants it shown.
pub(crate) fn made(image: vk::Image, camera: &Camera) {
    with(|log| {
        log.made.retain(|(of, _)| *of != image);
        log.made.push_back((image, place(camera)));
        if log.made.len() > 8 {
            log.made.pop_front();
        }
    });
}

/// It was `shown`, or one drawn again was instead.
pub(crate) fn own(image: vk::Image, shown: bool) {
    with(|log| {
        if let Some(at) = log.made.iter().position(|(of, _)| *of == image) {
            let (_, rest) = log.made.remove(at).expect("it is there");
            log.line(if shown { "own" } else { "made" }, &rest);
        }
    });
}

/// The program's frame `number` is drawn again like this.
pub(crate) fn drawn(number: u64, camera: &Camera, ahead: f32, followed: Option<[f32; 3]>) {
    with(|log| {
        let mut rest = format!("{} {ahead}", place(camera));
        if let Some([x, y, z]) = followed {
            rest += &format!(" {x} {y} {z}");
        }
        log.drawn.retain(|(of, _)| *of != number);
        log.drawn.push_back((number, rest));
        if log.drawn.len() > 8 {
            log.drawn.pop_front();
        }
    });
}

/// And given to the window.
pub(crate) fn shown(number: u64) {
    with(|log| {
        if let Some(at) = log.drawn.iter().position(|(of, _)| *of == number) {
            let rest = log.drawn[at].1.clone();
            log.line("drawn", &rest);
        }
    });
}
