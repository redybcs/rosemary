//! Frames on their way from the renderer to whoever asked for one.
//!
//! Nothing is copied until a client asks: the renderer reports each frame with
//! [`presented`], and is handed a [`Capture`] to fill only when one is wanted.

use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex, MutexGuard};

/// Where a frame sits in its window.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Placement {
    /// The window's SDL id.
    pub window: u32,
    /// The frame's own size, in pixels.
    pub width: u32,
    pub height: u32,
    /// The rectangle of the window it fills, in the window's pixels.
    pub x: i32,
    pub y: i32,
    pub drawn_width: u32,
    pub drawn_height: u32,
    /// The window's size in pixels, and in the points input is given in.
    pub window_pixels: (i32, i32),
    pub window_points: (i32, i32),
}

impl Placement {
    /// The window point under a pixel of the frame.
    pub fn point(&self, x: f32, y: f32) -> (f32, f32) {
        let map = |at: f32, frame: u32, drawn: u32, origin: i32, pixels: i32, points: i32| {
            let pixel = origin as f32 + at * drawn as f32 / frame.max(1) as f32;
            pixel * points as f32 / pixels.max(1) as f32
        };
        (
            map(
                x,
                self.width,
                self.drawn_width,
                self.x,
                self.window_pixels.0,
                self.window_points.0,
            ),
            map(
                y,
                self.height,
                self.drawn_height,
                self.y,
                self.window_pixels.1,
                self.window_points.1,
            ),
        )
    }
}

/// The camera a frame's scene was drawn with, in the program's own units.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Camera {
    pub position: [f32; 3],
    /// Unit vectors.
    pub forward: [f32; 3],
    pub up: [f32; 3],
    /// Radians from the top of the view to the bottom.
    pub vertical_fov: f32,
}

/// A presented frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Frame {
    /// Counts from one.
    pub number: u64,
    /// When it was handed over to be shown, `CLOCK_MONOTONIC` nanoseconds.
    pub time: u64,
    pub placement: Placement,
    pub camera: Option<Camera>,
}

/// Takes a frame's tightly packed BGRA pixels, written by the function it is
/// given.
pub(crate) type Sink =
    Arc<dyn Fn(usize, &mut dyn FnMut(&mut [u8])) -> Result<(), String> + Send + Sync>;

pub(crate) struct Request {
    pub id: u64,
    /// Only a frame presented later than this will do.
    pub after: u64,
    pub sink: Sink,
    pub done: Sender<Result<Frame, String>>,
}

#[derive(Default)]
struct State {
    waiting: Vec<Request>,
    /// A capture is out, and the next waits for it.
    capturing: bool,
    last: Option<Frame>,
}

static STATE: Mutex<State> = Mutex::new(State {
    waiting: Vec::new(),
    capturing: false,
    last: None,
});

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn last() -> Option<Frame> {
    state().last
}

pub(crate) fn request(request: Request) {
    state().waiting.push(request);
}

/// Take a request back. `false` when a capture already has it.
pub(crate) fn cancel(id: u64) -> bool {
    let waiting = &mut state().waiting;
    let before = waiting.len();
    waiting.retain(|request| request.id != id);
    waiting.len() != before
}

/// Report a frame, once. `Some` when its pixels are wanted.
///
/// The first opens the socket: of a program's processes, which all inherit the
/// variable that asks for it, the one that renders is the one to talk to.
pub fn presented(placement: Placement, camera: Option<Camera>) -> Option<Capture> {
    crate::start();
    record(placement, camera)
}

fn record(placement: Placement, camera: Option<Camera>) -> Option<Capture> {
    let mut state = state();
    let frame = Frame {
        number: state.last.map_or(0, |last| last.number) + 1,
        time: crate::now(),
        placement,
        camera,
    };
    state.last = Some(frame);
    if state.capturing {
        return None;
    }
    let requests: Vec<Request> = state
        .waiting
        .extract_if(.., |request| request.after < frame.time)
        .collect();
    if requests.is_empty() {
        return None;
    }
    state.capturing = true;
    Some(Capture { frame, requests })
}

/// A frame somebody waits for. Dropped unfilled, it fails their requests.
pub struct Capture {
    frame: Frame,
    requests: Vec<Request>,
}

impl Capture {
    /// Hand over the pixels, which `write` puts in a tightly packed BGRA image
    /// of the frame's size, then let the next capture begin once `finished`.
    pub fn fill_then(mut self, mut write: impl FnMut(&mut [u8]), finished: impl FnOnce()) {
        let Placement { width, height, .. } = self.frame.placement;
        let length = width as usize * height as usize * 4;
        let mut filled = Vec::new();
        for request in self.requests.drain(..) {
            let result = (request.sink)(length, &mut write);
            filled.push((request.done, result.map(|()| self.frame)));
        }
        finished();
        drop(self);
        // Last, as a client asks for its next frame at once.
        for (done, result) in filled {
            let _ = done.send(result);
        }
    }

    pub fn fail(mut self, reason: &str) {
        for request in std::mem::take(&mut self.requests) {
            let _ = request.done.send(Err(reason.to_owned()));
        }
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        state().capturing = false;
        for request in self.requests.drain(..) {
            let _ = request
                .done
                .send(Err("the frame was not captured".to_owned()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_pixel_maps_through_its_place_in_a_scaled_window() {
        // A half-resolution frame under a 40-pixel titlebar, at scale 2.
        let placement = Placement {
            window: 1,
            width: 800,
            height: 500,
            x: 0,
            y: 40,
            drawn_width: 1600,
            drawn_height: 1000,
            window_pixels: (1600, 1040),
            window_points: (800, 520),
        };
        assert_eq!(placement.point(0.0, 0.0), (0.0, 20.0));
        assert_eq!(placement.point(400.0, 250.0), (400.0, 270.0));
    }

    /// One test, as the frames are the process's.
    #[test]
    fn only_a_frame_after_the_asked_time_is_captured() {
        let (done, answer) = std::sync::mpsc::channel();
        let ask = |id, after| {
            request(Request {
                id,
                after,
                sink: Arc::new(|length, write| {
                    write(&mut vec![0; length]);
                    Ok(())
                }),
                done: done.clone(),
            })
        };
        let placement = Placement {
            width: 2,
            height: 2,
            ..Placement::default()
        };
        assert!(record(placement, None).is_none(), "nobody asked");
        ask(1, u64::MAX);
        assert!(record(placement, None).is_none(), "too early");
        assert!(cancel(1));
        ask(2, crate::now());
        let capture = record(placement, None).expect("wanted");
        ask(3, 0);
        assert!(record(placement, None).is_none(), "one at a time");
        assert!(!cancel(2), "already being captured");
        capture.fill_then(|pixels| assert_eq!(pixels.len(), 16), || {});
        assert_eq!(answer.recv().unwrap().unwrap().number, 3);
        drop(record(placement, None).expect("the one that waited"));
        assert!(answer.recv().unwrap().is_err());
    }
}
