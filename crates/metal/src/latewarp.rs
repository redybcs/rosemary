//! `ROSEMARY_LATE_WARP=1`: turn each finished 3D scene by the mouse motion
//! made after the program set its camera, just before the pass that draws the
//! scene into the drawable, so the HUD that pass draws over it stays still.
//!
//! FIXME (ACCURACY): this is a deliberate change to what the program drew, for
//! one shape of renderer: a pass with colour and reversed infinite-Z depth
//! whose vertex buffer 0 opens with a view-projection and, 128 bytes in, the
//! camera's world transform; then a pass into a drawable of the same size. It
//! learns how far the camera turns per unit of mouse motion from the frames
//! themselves, and does nothing until it has.
//!
//! The picture is made as NVIDIA's Reflex 2 Frame Warp was measured to make it;
//! that library itself is not public. Unlike it, the newest camera is the
//! mouse's motion through the learned sensitivity, not the program's own.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, Ordering};

use ash::vk;
use static_init::dynamic;

use crate::compute_pass::{self, Binding, ComputePass, barrier, copy_color, copy_depth, image};
use crate::gpu::{self, Gpu, GpuBuffer, GpuImage};
use crate::object;
use crate::resource::Texture;

mod data {
    include!(concat!(env!("OUT_DIR"), "/late_warp.rs"));
}

#[dynamic]
static ENABLED: bool = std::env::var("ROSEMARY_LATE_WARP").is_ok_and(|value| value == "1");

/// `ROSEMARY_LATE_WARP_AHEAD`: how much of a refresh interval to predict the
/// turn through past the warp, from how fast the mouse is moving, so the frame
/// is aimed where the view will be when it is shown. By default nothing is
/// predicted, as Frame Warp does not.
#[dynamic]
static AHEAD: f32 = std::env::var("ROSEMARY_LATE_WARP_AHEAD")
    .ok()
    .and_then(|value| value.parse::<f32>().ok())
    .filter(|ahead| ahead.is_finite())
    .map_or(0.0, |ahead| ahead.clamp(0.0, MAX_AHEAD));
const MAX_AHEAD: f32 = 2.0;
/// The mouse's speed is its motion over this much of the recent past: long
/// enough to span several reports, short enough to stop with the hand.
const VELOCITY_WINDOW: std::time::Duration = std::time::Duration::from_millis(16);
const MOTION_SAMPLES: usize = 512;
/// Those of the program's last two frames, of a mouse that is quick to report.
const READINGS: usize = 256;

/// Recent odometer readings and when they were taken, for the mouse's speed.
static MOTION: Mutex<std::collections::VecDeque<(std::time::Instant, [u32; 2])>> =
    Mutex::new(std::collections::VecDeque::new());
/// The refresh rate of the window frames are shown in, in hertz, as bits.
static REFRESH_RATE: AtomicU32 = AtomicU32::new(0);

/// The refresh rate of the window the program is about to draw a frame for.
pub(crate) fn note_refresh_rate(rate: f32) {
    REFRESH_RATE.store(rate.to_bits(), Ordering::Relaxed);
}

/// The display's own time between refreshes, once it is known.
pub(crate) fn refresh_interval() -> Option<std::time::Duration> {
    let rate = f32::from_bits(REFRESH_RATE.load(Ordering::Relaxed));
    (rate > 0.0).then(|| std::time::Duration::from_secs_f32(1.0 / rate))
}

/// A frame was drawn again from a newer camera.
pub(crate) fn note_redraw() {
    state().status.redraws += 1;
}

/// The device took this many milliseconds for its scene, and for the rest.
pub(crate) fn note_redraw_took(took: [f32; 2]) {
    let status = &mut state().status;
    status.redraws_timed += 1;
    for (sum, took) in status.redraw_took.iter_mut().zip(took) {
        *sum += took;
    }
    status.redraw_most = status.redraw_most.max(took[0] + took[1]);
}

/// What the program was made to wait for.
#[derive(Clone, Copy)]
pub(crate) enum Wait {
    /// What it committed.
    Work,
    Drawable,
    Reflex,
}

pub(crate) fn note_wait(of: Wait, time: std::time::Duration) {
    // As long as this and it may be why a frame comes late.
    if crate::redraw::on() && time > std::time::Duration::from_millis(2) {
        let waited = &mut state().status.waited[of as usize];
        waited.0 += 1;
        waited.1 = waited.1.max(time.as_secs_f32() * 1000.0);
    }
}

/// The program was let begin a frame early.
pub(crate) fn note_early() {
    state().status.early += 1;
}

/// A frame was drawn again until it might be what the program waited for.
pub(crate) fn note_unasked() {
    state().status.unasked += 1;
}

/// A frame took over from one drawn again that was `off` by this far and these
/// radians, `late` or not.
pub(crate) fn note_eased(off: f32, turn: [f32; 2], late: bool) {
    let status = &mut state().status;
    let turn = turn[0].hypot(turn[1]).to_degrees();
    status.eased += 1;
    status.late += u32::from(late);
    for (sum, off) in status.off.iter_mut().zip([off, turn]) {
        *sum += off;
    }
    for (most, off) in status.off_most.iter_mut().zip([off, turn]) {
        *most = most.max(off);
    }
}

#[cfg(test)]
pub(crate) fn redraw_took_for_test() -> [f32; 2] {
    let status = &state().status;
    status
        .redraw_took
        .map(|sum| sum / status.redraws_timed.max(1) as f32)
}

/// While the mouse turns the camera: radians of yaw and pitch per odometer step, once
/// known.
pub(crate) fn turning() -> Option<Option<[f32; 2]>> {
    if !appkit::screen::pointer_is_captured() {
        return None;
    }
    let gains = state().calibration.gains();
    Some(gains.map(|(yaw, pitch)| [yaw, pitch]))
}

/// Move the captured mouse, and give the program the motion at once.
#[cfg(test)]
pub(crate) fn move_mouse_for_test(dx: f32, dy: f32) {
    arrived(dx, dy);
    delivery().deliver([dx, dy]);
}

#[cfg(test)]
pub(crate) fn redraws_for_test() -> u32 {
    state().status.redraws
}

/// Milliseconds the mouse is averaged over while frames are drawn again. It is
/// reported at its own times and in whole steps, so at a high refresh rate one
/// frame would get more of its motion than the next. Half of this is added delay.
#[dynamic]
static MOUSE_SMOOTH: f32 = std::env::var("ROSEMARY_MOUSE_SMOOTH")
    .ok()
    .and_then(|value| value.trim().parse::<f32>().ok())
    .filter(|ms| ms.is_finite())
    .unwrap_or(3.0)
    .clamp(0.0, 50.0);

/// Where the mouse is, and how many steps behind that it is on average over the
/// last while.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Mouse {
    pub(crate) reading: [u32; 2],
    pub(crate) behind: [f32; 2],
}

/// How far the mouse was after each of its last motions, the newest last.
pub(crate) fn readings() -> Vec<[u32; 2]> {
    let motion = MOTION.lock().unwrap_or_else(|e| e.into_inner());
    let recent = motion.len().saturating_sub(READINGS);
    motion.iter().skip(recent).map(|(_, at)| *at).collect()
}

pub(crate) fn mouse() -> Mouse {
    let motion = MOTION.lock().unwrap_or_else(|e| e.into_inner());
    smoothed(
        motion.iter().rev().copied(),
        odometer(),
        std::time::Instant::now(),
        *MOUSE_SMOOTH / 1000.0,
    )
}

/// `motion` is every reading so far, the newest first, and when it was made.
fn smoothed(
    motion: impl Iterator<Item = (std::time::Instant, [u32; 2])>,
    reading: [u32; 2],
    now: std::time::Instant,
    seconds: f32,
) -> Mouse {
    let mut behind = [0.0; 2];
    let mut until = 0.0;
    let mut then = reading;
    for (at, value) in motion {
        let ago = now.saturating_duration_since(at).as_secs_f32().min(seconds);
        for axis in 0..2 {
            let steps = value[axis].wrapping_sub(reading[axis]) as i32 as f32;
            behind[axis] += steps * (ago - until);
        }
        (until, then) = (ago, value);
        if ago >= seconds {
            break;
        }
    }
    // Before all of it is as the oldest has it.
    for axis in 0..2 {
        let steps = then[axis].wrapping_sub(reading[axis]) as i32 as f32;
        behind[axis] += steps * (seconds - until);
        behind[axis] /= seconds.max(f32::MIN_POSITIVE);
    }
    Mouse { reading, behind }
}

/// Odometer steps per second over the last `VELOCITY_WINDOW`; zero once the
/// mouse has stopped, since no report means no motion.
pub(crate) fn velocity() -> [f32; 2] {
    let now = std::time::Instant::now();
    let reading = odometer();
    let motion = MOTION.lock().unwrap_or_else(|e| e.into_inner());
    let Some(&(at, then)) = motion
        .iter()
        .find(|(at, _)| now.duration_since(*at) <= VELOCITY_WINDOW)
    else {
        return [0.0; 2];
    };
    let span = now
        .duration_since(at)
        .as_secs_f32()
        .max(VELOCITY_WINDOW.as_secs_f32() / 4.0);
    [0, 1].map(|axis| reading[axis].wrapping_sub(then[axis]) as i32 as f32 / span)
}

pub(crate) fn enabled() -> bool {
    *ENABLED
}

/// Whether to look for scenes and their cameras: to warp them, to antialias
/// them, or to tell a client of `ROSEMARY_CONTROL_SOCKET`.
pub(crate) fn watching() -> bool {
    enabled()
        || crate::dlss::requested()
        || control::requested()
        || crate::redraw::on()
        || crate::shade::on()
        || crate::world::on()
        || crate::potato::on()
        || crate::quality::on()
        || crate::blur::on()
        || crate::photo::on()
        || crate::gpu_overlay::on()
}

/// Odometer steps per unit of host relative motion: fixed point, so the
/// shader's difference of two readings is exact and wraps cleanly.
const ODOMETER_SCALE: f32 = 64.0;
/// How many bytes of a vertex buffer the camera spans.
pub(crate) const CAMERA_BYTES: usize = 192;
/// FIXME (ACCURACY): the program's own pitch limit is not known; this is a
/// common one, and only bounds how far a warp may tilt.
const PITCH_LIMIT: f32 = 1.396;
/// Calibration forgets old frames at this rate per informative frame.
const FIT_DECAY: f64 = 0.98;
/// The orbit distance is the median of this many recent turns, each at least
/// `PIVOT_SWING` (a squared change of the back vector, about half a degree),
/// so walking or a camera pulled in by a wall in a few of them does not move it.
const PIVOT_SAMPLES: usize = 31;
const PIVOT_SWING: f32 = 1e-4;
/// Frames of mouse motion a fit needs, and how well they must agree with it.
const FIT_SAMPLES: f64 = 20.0;
const FIT_AGREEMENT: f64 = 0.8;
/// A turn or move bigger than this between frames is a cut, not mouse motion.
const CUT_RADIANS: f32 = 0.5;
const CUT_DISTANCE: f32 = 50.0;
const MAX_PIVOT: f32 = 100.0;
/// Calibration compares cameras at least this far apart, and no further
/// than the limit, past which a pause looks like a cut.
const LEARN_SPAN: std::time::Duration = std::time::Duration::from_millis(30);
const LEARN_SPAN_LIMIT: std::time::Duration = std::time::Duration::from_millis(250);
/// Drawables are recreated on resize; the newest few are enough.
const DRAWABLES: usize = 8;

/// The pointer odometer while the pointer is captured.
static ODOMETER: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];
/// The device-visible copy the warp latches as it runs.
static MAPPED: AtomicPtr<u32> = AtomicPtr::new(std::ptr::null_mut());

/// Motion the host has seen and the program has not been given yet.
struct Step {
    motion: [f32; 2],
    /// The odometer once this motion was added.
    after: [u32; 2],
    at: std::time::Instant,
}

/// How far along the odometer the program itself is: the motion its cameras
/// can have turned by, where the odometer runs ahead of its event loop.
struct Delivered {
    pending: std::collections::VecDeque<Step>,
    reading: [u32; 2],
}

/// Motion SDL kept to itself never reaches the program; after this long it is
/// taken as delivered.
const DELIVERY_LIMIT: std::time::Duration = std::time::Duration::from_millis(100);
/// The compositor sends motion in steps of 1/256.
const MOTION_STEP: f32 = 1.0 / 256.0;

static DELIVERED: Mutex<Delivered> = Mutex::new(Delivered {
    pending: std::collections::VecDeque::new(),
    reading: [0; 2],
});
/// Whether [`arrived`] is told of motion, ahead of [`delivered`].
static LISTENING: AtomicBool = AtomicBool::new(false);

impl Delivered {
    fn deliver(&mut self, motion: [f32; 2]) {
        let same = |step: &Step| {
            (0..2).all(|axis| (step.motion[axis] - motion[axis]).abs() <= MOTION_STEP)
        };
        if let Some(found) = self.pending.iter().position(same) {
            self.reading = self.pending[found].after;
            self.pending.drain(..=found);
        }
    }

    fn settle(&mut self, now: std::time::Instant) {
        while let Some(step) = self
            .pending
            .pop_front_if(|step| now.duration_since(step.at) > DELIVERY_LIMIT)
        {
            self.reading = step.after;
        }
    }
}

fn delivery() -> std::sync::MutexGuard<'static, Delivered> {
    DELIVERED.lock().unwrap_or_else(|e| e.into_inner())
}

/// The compositor reported motion, which the program has yet to be given.
fn arrived(dx: f32, dy: f32) {
    // A free cursor turns no camera, and nor does the user's mouse while a
    // client of `ROSEMARY_CONTROL_SOCKET` has the window's input.
    if !sdl3::claim::active() {
        on_its_way(dx, dy);
    }
}

/// Someone who has the window's input moved the mouse, and the program is yet to know.
fn on_its_way(dx: f32, dy: f32) {
    if !appkit::screen::pointer_is_captured() {
        return;
    }
    let mut delivery = delivery();
    moved(dx, dy);
    delivery.pending.push_back(Step {
        motion: [dx, dy],
        after: odometer(),
        at: std::time::Instant::now(),
    });
}

/// The program is being given motion.
fn delivered(dx: f32, dy: f32) {
    if LISTENING.load(Ordering::Acquire) {
        // This motion may have been read from the compositor just now.
        sdl3::wayland::motion::catch_up();
        delivery().deliver([dx, dy]);
    } else if appkit::screen::pointer_is_captured() {
        let mut delivery = delivery();
        moved(dx, dy);
        delivery.reading = odometer();
    }
}

/// The odometer as far as the program has been given it.
pub(crate) fn delivered_odometer() -> [u32; 2] {
    if !watching() {
        return [0; 2];
    }
    let mut delivery = delivery();
    delivery.settle(std::time::Instant::now());
    delivery.reading
}

fn moved(dx: f32, dy: f32) {
    let mapped = MAPPED.load(Ordering::Acquire);
    for (axis, delta) in [dx, dy].into_iter().enumerate() {
        let step = (delta * ODOMETER_SCALE).round() as i32 as u32;
        let value = ODOMETER[axis]
            .fetch_add(step, Ordering::Relaxed)
            .wrapping_add(step);
        if !mapped.is_null() {
            // SAFETY: a permanent mapping of two words, only ever written here.
            unsafe { (*mapped.add(axis).cast::<AtomicU32>()).store(value, Ordering::Relaxed) };
        }
    }
    let mut motion = MOTION.lock().unwrap_or_else(|e| e.into_inner());
    if motion.len() == MOTION_SAMPLES {
        motion.pop_front();
    }
    motion.push_back((std::time::Instant::now(), odometer()));
    drop(motion);
    crate::redraw::mouse_moved();
}

pub(crate) fn odometer() -> [u32; 2] {
    [
        ODOMETER[0].load(Ordering::Relaxed),
        ODOMETER[1].load(Ordering::Relaxed),
    ]
}

/// A camera found in a frame's constants.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Camera {
    pub(crate) right: [f32; 3],
    pub(crate) up: [f32; 3],
    pub(crate) back: [f32; 3],
    pub(crate) position: [f32; 3],
    pub(crate) fx: f32,
    pub(crate) fy: f32,
    pub(crate) near: f32,
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn near(a: f32, b: f32, tolerance: f32) -> bool {
    (a - b).abs() <= tolerance
}

fn near3(a: [f32; 3], b: [f32; 3], tolerance: f32) -> bool {
    (0..3).all(|i| near(a[i], b[i], tolerance))
}

impl Camera {
    /// The camera in `bytes`, only if every part of it agrees with the rest.
    pub(crate) fn recognize(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < CAMERA_BYTES {
            return None;
        }
        let f: Vec<f32> = bytes[..CAMERA_BYTES]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect();
        if f.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let v3 = |at: usize| [f[at], f[at + 1], f[at + 2]];
        let (right, up, back, position) = (v3(32), v3(36), v3(40), v3(44));
        let unit = |v| near(dot(v, v), 1.0, 2e-3);
        let basis = unit(right)
            && unit(up)
            && unit(back)
            && dot(right, up).abs() < 2e-3
            && dot(right, back).abs() < 2e-3
            && dot(up, back).abs() < 2e-3
            && [f[35], f[39], f[43]].iter().all(|w| w.abs() < 1e-4)
            && near(f[47], 1.0, 1e-4);
        // Reversed infinite Z: clip z is the near plane, clip w the distance.
        // It does end somewhere, by a little for each unit from the middle of the world.
        let ends = dot(v3(8), v3(12));
        let near_plane = f[11] - ends * f[15];
        let depth_row = f[8..11].iter().all(|z| z.abs() < 1e-4) && near_plane > 1e-4;
        let w_row = near3(v3(12), back.map(|b| -b), 2e-3)
            && near(
                f[15],
                dot(back, position),
                2e-3 * (1.0 + dot(position, position).sqrt()),
            );
        let (fx, fy) = (dot(v3(0), v3(0)).sqrt(), dot(v3(4), v3(4)).sqrt());
        let lens = fx > 1e-3
            && fy > 1e-3
            && near3(v3(0).map(|x| x / fx), right, 1e-2)
            && near3(v3(4).map(|y| y / fy), up, 1e-2);
        (basis && depth_row && w_row && lens).then_some(Self {
            right,
            up,
            back,
            position,
            fx,
            fy,
            near: near_plane,
        })
    }

    /// The rows of its view-projection for across, up and away.
    pub(crate) fn rows(&self) -> [[f32; 4]; 3] {
        let row = |axis: [f32; 3], scale: f32| {
            let along: f64 = (0..3)
                .map(|i| f64::from(axis[i]) * f64::from(self.position[i]))
                .sum();
            let [x, y, z] = axis.map(|v| v * scale);
            [x, y, z, (-along * f64::from(scale)) as f32]
        };
        [
            row(self.right, self.fx),
            row(self.up, self.fy),
            row(self.back, -1.0),
        ]
    }

    /// The columns of its place in the world: right, up, back and position.
    pub(crate) fn axis(&self, at: usize) -> [f32; 4] {
        let [x, y, z] = [self.right, self.up, self.back, self.position][at];
        [x, y, z, f32::from(u8::from(at == 3))]
    }

    /// Whether `other` looks from the same place in the same direction.
    pub(crate) fn sees_as(&self, other: &Self) -> bool {
        near3(self.back, other.back, 1e-4)
            && near3(self.position, other.position, 1e-2)
            && near(self.fx, other.fx, 1e-3)
    }

    /// This camera turned by `yaw` about the world's up and `pitch` about its
    /// own right, `pivot` behind what it orbits, as `late_warp.comp` turns it.
    pub(crate) fn turned(&self, yaw: f32, pitch: f32, pivot: f32) -> Self {
        let (s, c) = yaw.sin_cos();
        let about_up = |v: [f32; 3]| [c * v[0] + s * v[2], v[1], c * v[2] - s * v[0]];
        let from = self.pitch();
        let (s, c) = ((from + pitch).clamp(-PITCH_LIMIT, PITCH_LIMIT) - from).sin_cos();
        let (up, forward) = (about_up(self.up), about_up(self.back.map(|b| -b)));
        let back: [f32; 3] = std::array::from_fn(|i| -(forward[i] * c + up[i] * s));
        Self {
            right: about_up(self.right),
            up: std::array::from_fn(|i| up[i] * c - forward[i] * s),
            back,
            position: std::array::from_fn(|i| self.position[i] + pivot * (back[i] - self.back[i])),
            ..*self
        }
    }

    /// As [`control`] tells its clients.
    fn described(&self) -> control::frames::Camera {
        control::frames::Camera {
            position: self.position,
            forward: self.back.map(|b| -b),
            up: self.up,
            vertical_fov: 2.0 * (1.0 / self.fy).atan(),
        }
    }

    /// Whether this view has nothing to do with `before`, a frame earlier.
    pub(crate) fn cut_from(&self, before: &Self) -> bool {
        let shift = sub(self.position, before.position);
        dot(self.back, before.back) < CUT_RADIANS.cos()
            || dot(shift, shift) > CUT_DISTANCE * CUT_DISTANCE
    }

    pub(crate) fn yaw(&self) -> f32 {
        (-self.back[0]).atan2(-self.back[2])
    }

    pub(crate) fn pitch(&self) -> f32 {
        (-self.back[1]).clamp(-1.0, 1.0).asin()
    }
}

/// A camera and the odometer when it was set.
#[derive(Clone, Copy)]
pub(crate) struct Sighting {
    camera: Camera,
    odometer: [u32; 2],
    at: std::time::Instant,
}

/// The images of a pass that may be a scene.
#[derive(Clone, Copy)]
pub(crate) struct Scene {
    pub(crate) color: vk::Image,
    pub(crate) color_view: vk::ImageView,
    pub(crate) color_format: vk::Format,
    pub(crate) depth: vk::Image,
    pub(crate) depth_format: vk::Format,
    /// The texture it is the image of, and whether shaders may read that.
    pub(crate) depth_texture: usize,
    pub(crate) samples_depth: bool,
    pub(crate) one_sample: bool,
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// How far DLSS had the viewport moved, in pixels.
    pub(crate) jitter: [f32; 2],
}

/// A render pass being recorded that has a scene's shape.
pub(crate) struct Candidate {
    pub(crate) scene: Scene,
    color_texture: usize,
    /// `ROSEMARY_WORLD_SCALE`: the size it is drawn at, if smaller.
    small: Option<(u32, u32)>,
    /// How much motion the program had when it began the pass.
    odometer: [u32; 2],
    sighting: Option<Sighting>,
    /// Whether its depth was cleared, so nothing of the scene came before it.
    begins: bool,
    /// Whether it lights what one before it only drew the depth of.
    lit_late: bool,
}

/// `MTLLoadActionClear`.
const LOAD_ACTION_CLEAR: u64 = 2;

/// Formats every device can blit from and to.
const COLOR_FORMATS: [vk::Format; 6] = [
    vk::Format::A2B10G10R10_UNORM_PACK32,
    vk::Format::R8G8B8A8_UNORM,
    vk::Format::R8G8B8A8_SRGB,
    vk::Format::B8G8R8A8_UNORM,
    vk::Format::B8G8R8A8_SRGB,
    vk::Format::R16G16B16A16_SFLOAT,
];

fn whole_image(texture: &Texture, level: u64, slice: u64) -> bool {
    let image = &texture.image;
    level == 0 && slice == 0 && image.base_level == 0 && image.base_layer == 0
}

/// What of `descriptor` could be a scene: colour 0 and 32-bit depth of one
/// size, and of one sample for what reads them. Drawing again reads neither.
pub(crate) fn candidate(descriptor: &crate::encoder::RenderPassDescriptor) -> Option<Candidate> {
    // Calibration needs the motion before there is any warp to make.
    static OBSERVING: std::sync::Once = std::sync::Once::new();
    OBSERVING.call_once(|| {
        if !enabled() && !crate::redraw::on() {
            return;
        }
        appkit::cgevent::observe_mouse_motion(delivered);
        let listening = sdl3::video::wayland_display().is_some_and(|display| {
            sdl3::wayland::motion::observe(display, arrived, crate::redraw::pressed)
        });
        LISTENING.store(listening, Ordering::Release);
        if listening {
            sdl3::claim::listen(on_its_way, crate::redraw::pressed);
        }
        gpu::report_once(match listening {
            true => "Late warp: reading the mouse as the compositor reports it",
            false => "Late warp: reading the mouse only as often as the program does",
        });
    });
    let color = &descriptor.colors[0];
    let depth = &descriptor.depth;
    if color.texture.is_null() || depth.texture.is_null() {
        return None;
    }
    // SAFETY: only textures of this crate's are attached.
    let (color_texture, depth_texture) = unsafe {
        (
            object::body_ref::<Texture>(color.texture),
            object::body_ref::<Texture>(depth.texture),
        )
    };
    let (c, d) = (&color_texture.image, &depth_texture.image);
    let one = vk::SampleCountFlags::TYPE_1;
    let readable = COLOR_FORMATS.contains(&c.format) && (c.samples, d.samples) == (one, one);
    let redrawn = crate::redraw::on() && !enabled() && !crate::dlss::requested();
    let shaped = whole_image(color_texture, color.level, color.slice)
        && whole_image(depth_texture, depth.level, depth.slice)
        && (readable || redrawn)
        && matches!(
            d.format,
            vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT
        )
        && (c.width, c.height) == (d.width, d.height);
    if !shaped && crate::redraw::on() && state().frame_size == Some((c.width, c.height)) {
        gpu::report_once(format!(
            "Not taken for a scene to draw again: {:?} of {:?} with {:?} of {:?}",
            c.format, c.samples, d.format, d.samples
        ));
    }
    shaped.then_some(Candidate {
        scene: Scene {
            color: c.image,
            color_view: c.view,
            color_format: c.format,
            depth: d.image,
            depth_format: d.format,
            depth_texture: depth.texture as usize,
            samples_depth: d.usage.contains(vk::ImageUsageFlags::SAMPLED),
            one_sample: (c.samples, d.samples) == (one, one),
            width: c.width,
            height: c.height,
            jitter: [0.0; 2],
        },
        color_texture: color.texture as usize,
        small: None,
        odometer: descriptor.odometer,
        sighting: None,
        begins: depth.load_action == LOAD_ACTION_CLEAR,
        lit_late: false,
    })
}

/// The size of the last picture drawn into a drawable, once there was one.
pub(crate) fn frame_size() -> Option<(u32, u32)> {
    state().frame_size
}

impl Candidate {
    /// Look for the camera in the `bytes` bound at vertex buffer 0. The answer
    /// is how far to move the pass's viewport, in pixels, and how much smaller to
    /// make it.
    pub(crate) fn look(&mut self, bytes: &[u8]) -> ([f32; 2], [f32; 2]) {
        if self.sighting.is_none() {
            self.sighting = Camera::recognize(bytes).map(|camera| Sighting {
                camera,
                odometer: self.odometer,
                at: std::time::Instant::now(),
            });
            let size = (self.scene.width, self.scene.height);
            if self.sighting.is_some() && state().frame_size == Some(size) {
                // One for all that is drawn over one depth: moved apart, what tests against
                // it would miss.
                let drawn_on = (self.scene.color, self.scene.depth);
                let mut state = state();
                let before = state
                    .jitter
                    .filter(|(on, _)| !self.begins && *on == drawn_on);
                self.scene.jitter = match before {
                    Some((_, jitter)) => jitter,
                    None => crate::photo::offset().unwrap_or_else(crate::dlss::next_jitter),
                };
                state.jitter = Some((drawn_on, self.scene.jitter));
                drop(state);
                let readable = COLOR_FORMATS.contains(&self.scene.color_format)
                    && self.scene.one_sample
                    && self.scene.samples_depth;
                if crate::world::on() && self.begins && readable {
                    self.small = Some(crate::world::drawn(size));
                }
            }
        }
        let scale = self.small.map_or([1.0; 2], |(width, height)| {
            [
                width as f32 / self.scene.width as f32,
                height as f32 / self.scene.height as f32,
            ]
        });
        (self.scene.jitter, scale)
    }

    /// The size it is drawn at, if smaller than it is to be, and its camera.
    pub(crate) fn drawn(&self) -> Option<((u32, u32), Camera)> {
        Some((self.small?, self.sighting?.camera))
    }

    /// The scene and its camera, if this was the first of its passes, of the size of
    /// the frame: another draws something else, such as a thumbnail.
    pub(crate) fn begins_a_frame(&self) -> Option<(Scene, Camera)> {
        let size = (self.scene.width, self.scene.height);
        let camera = self.sighting?.camera;
        let first = self.begins || self.lit_late;
        (first && state().frame_size == Some(size)).then_some((self.scene, camera))
    }

    /// Whether it is the first of a frame's passes, as far as is known before a draw.
    pub(crate) fn may_begin_a_frame(&self) -> bool {
        self.begins && state().frame_size == Some((self.scene.width, self.scene.height))
    }

    pub(crate) fn begins(&self) -> bool {
        self.begins
    }

    pub(crate) fn is_lit_late(&mut self) {
        self.lit_late = true;
    }

    pub(crate) fn wants_camera(&self) -> bool {
        self.sighting.is_none()
    }
}

/// A least-squares slope through the origin that forgets old samples.
#[derive(Default)]
struct Fit {
    xx: f64,
    xy: f64,
    yy: f64,
    samples: f64,
}

impl Fit {
    const EMPTY: Self = Self {
        xx: 0.0,
        xy: 0.0,
        yy: 0.0,
        samples: 0.0,
    };

    fn add(&mut self, x: f64, y: f64) {
        self.xx = self.xx * FIT_DECAY + x * x;
        self.xy = self.xy * FIT_DECAY + x * y;
        self.yy = self.yy * FIT_DECAY + y * y;
        self.samples = self.samples * FIT_DECAY + 1.0;
    }

    fn slope(&self) -> Option<f32> {
        let agreement = self.xy * self.xy / (self.xx * self.yy);
        (self.samples >= FIT_SAMPLES && agreement >= FIT_AGREEMENT)
            .then(|| (self.xy / self.xx) as f32)
    }
}

#[derive(Default)]
struct Calibration {
    last: Option<Sighting>,
    yaw: Fit,
    pitch: Fit,
    pivots: [f32; PIVOT_SAMPLES],
    pivot_count: usize,
    pivot_next: usize,
    announced: bool,
}

pub(crate) fn wrap_angle(angle: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    (angle + PI).rem_euclid(TAU) - PI
}

impl Calibration {
    fn learn(&mut self, now: Sighting) {
        // Frames come too fast to carry a whole step of motion each, so
        // cameras are compared across a span of them.
        let Some(before) = self.last else {
            self.last = Some(now);
            return;
        };
        let span = now.at.duration_since(before.at);
        if span < LEARN_SPAN {
            return;
        }
        self.last = Some(now);
        if span > LEARN_SPAN_LIMIT {
            return;
        }
        let (a, b) = (before.camera, now.camera);
        let steps = |axis: usize| now.odometer[axis].wrapping_sub(before.odometer[axis]) as i32;
        let (dx, dy) = (steps(0), steps(1));
        let turned = wrap_angle(b.yaw() - a.yaw());
        let tilted = b.pitch() - a.pitch();
        let shift = sub(b.position, a.position);
        if turned.abs() > CUT_RADIANS || dot(shift, shift).sqrt() > CUT_DISTANCE {
            return;
        }
        let informative = ODOMETER_SCALE as i32;
        if dx.abs() >= informative {
            self.yaw.add(f64::from(dx), f64::from(turned));
        }
        let free = |pitch: f32| pitch.abs() < PITCH_LIMIT - 0.05;
        if dy.abs() >= informative && free(a.pitch()) && free(b.pitch()) {
            self.pitch.add(f64::from(dy), f64::from(tilted));
        }
        // An orbiting camera stays a fixed distance behind its pivot, so its
        // move is that distance times the change of its back vector.
        let swing = sub(b.back, a.back);
        let swung = dot(swing, swing);
        if swung > PIVOT_SWING {
            self.pivots[self.pivot_next] = dot(shift, swing) / swung;
            self.pivot_next = (self.pivot_next + 1) % PIVOT_SAMPLES;
            self.pivot_count = (self.pivot_count + 1).min(PIVOT_SAMPLES);
        }
    }

    /// Radians of yaw and pitch per odometer step, once yaw is known.
    fn gains(&mut self) -> Option<(f32, f32)> {
        let yaw = self.yaw.slope()?;
        // Until it has its own, pitch turns as yaw does, down for a downward move.
        let pitch = self.pitch.slope().unwrap_or(-yaw.abs());
        if !self.announced {
            self.announced = true;
            gpu::report_once(format!(
                "Late warp: learned {yaw:.3e} rad of yaw per 1/{ODOMETER_SCALE} of mouse motion"
            ));
        }
        Some((yaw, pitch))
    }

    fn pivot(&self) -> f32 {
        if self.pivot_count == 0 {
            return 0.0;
        }
        let mut recent = self.pivots[..self.pivot_count].to_vec();
        recent.sort_by(f32::total_cmp);
        recent[recent.len() / 2].clamp(0.0, MAX_PIVOT)
    }
}

/// What the warp saw since the last status line, to tell which step stops it.
#[derive(Default)]
struct Status {
    since: Option<std::time::Instant>,
    candidates: u32,
    cameras: u32,
    drawable_passes: u32,
    warps: u32,
    /// Frames drawn again between the program's own.
    redraws: u32,
    /// Milliseconds the device took for those timed: scenes and the rest,
    /// summed, and the longest of both.
    redraws_timed: u32,
    redraw_took: [f32; 2],
    redraw_most: f32,
    /// Frames that took over from one drawn again, how many came late, and how
    /// far off, in distance and degrees, those before were: summed, and most.
    eased: u32,
    late: u32,
    off: [f32; 2],
    off_most: [f32; 2],
    /// Frames let go of before the next had come.
    unasked: u32,
    /// Frames begun early for a button or key.
    early: u32,
    /// How often the program waited for each [`Wait`], and the longest, in
    /// milliseconds.
    waited: [(u32, f32); 3],
    /// Degrees each warp turned by, as far as the host had seen when it was
    /// recorded; the device latches a little more.
    turned: f32,
    turned_most: f32,
    /// Degrees draw ahead added, and how far ahead, in seconds, it last aimed.
    predicted: f32,
    horizon: f32,
}

/// How often the status line is printed.
const STATUS_INTERVAL: std::time::Duration = std::time::Duration::from_secs(10);

#[derive(Default)]
struct State {
    calibration: Calibration,
    pending: Option<Pending>,
    /// Where the last pass of a scene drew, and how far it was moved.
    jitter: Option<((vk::Image, vk::Image), [f32; 2])>,
    drawables: Vec<vk::Image>,
    /// The camera behind what each drawable holds, if it was recognized.
    shown: Vec<(vk::Image, Camera)>,
    /// The size of the frames drawables last showed.
    frame_size: Option<(u32, u32)>,
    status: Status,
}

impl State {
    fn report_status(&mut self) {
        let now = std::time::Instant::now();
        let since = *self.status.since.get_or_insert(now);
        if now.duration_since(since) < STATUS_INTERVAL {
            return;
        }
        let s = std::mem::take(&mut self.status);
        self.status.since = Some(now);
        let c = &self.calibration;
        let agreement = |fit: &Fit| fit.xy * fit.xy / (fit.xx * fit.yy);
        gpu::report(format!(
            "Late warp: {} scene-shaped passes, {} with a frame-sized camera, {} drawable passes after one, \
             {} warped, {} drawn again between \
             in {:.2} ms of scene and {:.2} of HUD, {:.2} at most, \
             off by {:.3} and {:.3} deg, {:.2} and {:.2} deg at most, {} late, {} let go of, {} early; \
             waits for work, a drawable and Reflex {:?} ms, turning {:.2} deg on average and {:.2} at most, plus {:.2} predicted \
             {:.1} ms ahead at {:.0} Hz; mouse {:?}, captured {}; yaw fit {:.1} samples agreeing {:.2}, \
             pitch fit {:.1} agreeing {:.2}, pivot {:.2}",
            s.candidates,
            s.cameras,
            s.drawable_passes,
            s.warps,
            s.redraws,
            s.redraw_took[0] / s.redraws_timed.max(1) as f32,
            s.redraw_took[1] / s.redraws_timed.max(1) as f32,
            s.redraw_most,
            s.off[0] / s.eased.max(1) as f32,
            s.off[1] / s.eased.max(1) as f32,
            s.off_most[0],
            s.off_most[1],
            s.late,
            s.unasked,
            s.early,
            s.waited,
            s.turned / s.warps.max(1) as f32,
            s.turned_most,
            s.predicted / s.warps.max(1) as f32,
            s.horizon * 1000.0,
            f32::from_bits(REFRESH_RATE.load(Ordering::Relaxed)),
            odometer(),
            appkit::screen::pointer_is_captured(),
            c.yaw.samples,
            agreement(&c.yaw),
            c.pitch.samples,
            agreement(&c.pitch),
            c.pivot(),
        ));
    }
}

static STATE: Mutex<State> = Mutex::new(State {
    calibration: Calibration {
        last: None,
        yaw: Fit::EMPTY,
        pitch: Fit::EMPTY,
        pivots: [0.0; PIVOT_SAMPLES],
        pivot_count: 0,
        pivot_next: 0,
        announced: false,
    },
    pending: None,
    jitter: None,
    drawables: Vec::new(),
    shown: Vec::new(),
    frame_size: None,
    status: Status {
        since: None,
        candidates: 0,
        cameras: 0,
        drawable_passes: 0,
        warps: 0,
        redraws: 0,
        redraws_timed: 0,
        redraw_took: [0.0; 2],
        redraw_most: 0.0,
        eased: 0,
        late: 0,
        off: [0.0; 2],
        off_most: [0.0; 2],
        unasked: 0,
        early: 0,
        waited: [(0, 0.0); 3],
        turned: 0.0,
        turned_most: 0.0,
        predicted: 0.0,
        horizon: 0.0,
    },
});

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// A presentation image, which a pass that finishes a frame draws into.
pub(crate) fn note_drawable(image: vk::Image) {
    if !watching() {
        return;
    }
    let mut state = state();
    if state.drawables.len() == DRAWABLES {
        state.drawables.remove(0);
    }
    state.drawables.push(image);
}

/// One is about to be destroyed, and the driver may give its handle to an image
/// that is none.
pub(crate) fn forget_drawable(image: vk::Image) {
    if watching() {
        state().drawables.retain(|drawable| *drawable != image);
    }
}

/// Whether `image` is one [`note_drawable`] was told of.
pub(crate) fn is_drawable(image: vk::Image) -> bool {
    state().drawables.contains(&image)
}

/// The camera of the frame a drawable is about to show.
pub(crate) fn take_camera(drawable: vk::Image) -> Option<control::frames::Camera> {
    let mut state = state();
    let at = state
        .shown
        .iter()
        .position(|(image, _)| *image == drawable)?;
    let camera = state.shown.swap_remove(at).1;
    drop(state);
    crate::motion_log::made(drawable, &camera);
    Some(camera.described())
}

/// A candidate's pass has ended: it is the scene to warp if it showed a camera.
pub(crate) fn scene_ended(candidate: Candidate) {
    let mut state = state();
    state.status.candidates += 1;
    state.report_status();
    let Some(sighting) = candidate.sighting else {
        return;
    };
    // A camera of another size draws something else, such as a thumbnail.
    let size = (candidate.scene.width, candidate.scene.height);
    if state.frame_size.is_some_and(|frame| frame != size) {
        return;
    }
    state.status.cameras += 1;
    state.calibration.learn(sighting);
    // A later pass may draw more over the same scene at its whole size.
    let before = state.pending.take();
    let enlarged = candidate.small.is_some()
        || before
            .as_ref()
            .is_some_and(|last| last.enlarged && last.scene.color == candidate.scene.color);
    let textures = [candidate.color_texture, candidate.scene.depth_texture];
    state.pending = Some(Pending {
        scene: candidate.scene,
        sighting,
        enlarged,
        kept: Kept::new(textures),
    });
    // What lets go of a texture may come back here.
    drop(state);
    drop(before);
}

/// Textures that are kept until work that uses them has them.
struct Kept([usize; 2]);

impl Kept {
    fn new(textures: [usize; 2]) -> Self {
        Self(textures.map(|texture| objc::arc::retain(texture as objc::object::Id) as usize))
    }
}

impl Drop for Kept {
    fn drop(&mut self) {
        for texture in self.0 {
            objc::arc::release(texture as objc::object::Id);
        }
    }
}

/// A scene that was drawn, until the pass that lays it over a drawable: that may be in
/// another command buffer, once the program let go of the first and of its textures.
struct Pending {
    scene: Scene,
    sighting: Sighting,
    /// It was enlarged, and so went through DLSS.
    enlarged: bool,
    kept: Kept,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    right: [f32; 4],
    up: [f32; 4],
    back: [f32; 4],
    lens: [f32; 4],
    gain: [f32; 4],
    base: [u32; 4],
    /// Odometer steps the turn is predicted to add before the frame is shown.
    ahead: [f32; 4],
    /// Which of [`STAGES`] this dispatch is, and a seed for the dither.
    stage: [u32; 4],
}

/// The shader's passes: find the nearest surface to land on each pixel, find
/// where it came from, fill what the turn uncovered, and make the picture.
const STAGES: u32 = 4;

struct Target {
    width: u32,
    height: u32,
    /// The scene as it was drawn, and its depth.
    source: GpuImage,
    depth: GpuBuffer,
    /// What landed on each pixel: a depth key, and one more than the index it
    /// came from.
    landed: GpuBuffer,
    warped: GpuImage,
    pass: ComputePass<Params>,
    fresh: bool,
}

struct Warp {
    gpu: &'static Gpu,
    /// The odometer as the host last wrote it, and as this frame's warp read it.
    mouse: GpuBuffer,
    latched: GpuBuffer,
    target: Option<Target>,
    frames: u32,
}

// SAFETY: the handles are the device's, and only used under `WARP`'s lock.
unsafe impl Send for Warp {}

/// `None` before the first warp, `Some(None)` once creating it failed.
static WARP: Mutex<Option<Option<Warp>>> = Mutex::new(None);

const WARPED_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
const MOUSE_BYTES: u64 = 8;

impl Warp {
    fn new(gpu: &'static Gpu) -> Result<Self, String> {
        let mouse = gpu.create_buffer(MOUSE_BYTES)?;
        let latched = gpu.create_private_buffer(MOUSE_BYTES, gpu::Fill::Zero)?;
        let words = mouse.contents.cast::<u32>();
        for (axis, value) in odometer().into_iter().enumerate() {
            // SAFETY: a mapped buffer of two words, not yet shared.
            unsafe { words.add(axis).write(value) };
        }
        MAPPED.store(words, Ordering::Release);
        Ok(Self {
            gpu,
            mouse,
            latched,
            target: None,
            frames: 0,
        })
    }

    /// Make sure there is a target of this size.
    fn target_for(&mut self, width: u32, height: u32) -> Result<(), String> {
        if self
            .target
            .as_ref()
            .is_some_and(|t| (t.width, t.height) == (width, height))
        {
            return Ok(());
        }
        let gpu = self.gpu;
        if let Some(old) = self.target.take() {
            // A resize, never a frame: what an upscaler waits for too.
            gpu.wait_queue_idle();
            gpu.destroy_image(old.source);
            gpu.destroy_buffer(old.depth);
            gpu.destroy_buffer(old.landed);
            gpu.destroy_image(old.warped);
        }
        let texels = u64::from(width) * u64::from(height);
        let source = image(gpu, WARPED_FORMAT, width, height)?;
        let warped = image(gpu, WARPED_FORMAT, width, height)?;
        let depth = gpu.create_private_buffer(texels * 4, gpu::Fill::Overwritten)?;
        let landed = gpu.create_private_buffer(texels * 8, gpu::Fill::Overwritten)?;
        let pass = ComputePass::new(
            gpu,
            data::LATE_WARP,
            &[
                Binding::Image(&source),
                Binding::Image(&warped),
                Binding::Buffer(&depth),
                Binding::Buffer(&self.latched),
                Binding::Buffer(&landed),
            ],
        )?;
        self.target = Some(Target {
            width,
            height,
            source,
            depth,
            landed,
            warped,
            pass,
            fresh: true,
        });
        Ok(())
    }

    /// Record the warp of `scene` into `cb`, outside any render pass.
    fn record(
        &mut self,
        cb: vk::CommandBuffer,
        scene: Scene,
        mut params: Params,
    ) -> Result<(), String> {
        let (width, height) = (scene.width, scene.height);
        self.target_for(width, height)?;
        self.frames = self.frames.wrapping_add(1);
        let device = &self.gpu.device;
        let target = self.target.as_mut().expect("a target");
        if std::mem::take(&mut target.fresh) {
            compute_pass::initialize(device, cb, &[&target.source, &target.warped]);
        }
        barrier(device, cb);
        copy_color(device, cb, scene.color, target.source.image, width, height);
        copy_depth(device, cb, scene.depth, &target.depth, width, height);
        // SAFETY: live buffers of these sizes, outside any render pass.
        unsafe {
            device.cmd_fill_buffer(cb, target.landed.buffer, 0, vk::WHOLE_SIZE, 0);
            // Latched once, so every pixel turns by the same motion.
            // FIXME (ACCURACY): this reads host memory the host may still be
            // writing, which Vulkan leaves unordered; that is the point of it.
            device.cmd_copy_buffer(
                cb,
                self.mouse.buffer,
                self.latched.buffer,
                &[vk::BufferCopy::default().size(MOUSE_BYTES)],
            );
        }
        barrier(device, cb);
        for stage in 0..STAGES {
            params.stage = [stage, self.frames, 0, 0];
            target.pass.dispatch(cb, params, width, height);
            barrier(device, cb);
        }
        copy_color(device, cb, target.warped.image, scene.color, width, height);
        barrier(device, cb);
        Ok(())
    }
}

/// Before the pass `descriptor` begins on `command`: antialias and warp the last
/// scene if this pass draws a frame of its size into a drawable. The answer is
/// that frame, if `ROSEMARY_TICK_FPS` is to draw it again, and not this to warp
/// it: its camera, how far the mouse was then, and the drawable.
pub(crate) fn before_pass(
    command: &mut crate::encoder::CommandBuffer,
    descriptor: &crate::encoder::RenderPassDescriptor,
) -> Option<(Camera, [u32; 2], vk::Image)> {
    let texture = descriptor.colors[0].texture;
    if texture.is_null() {
        return None;
    }
    // SAFETY: only textures of this crate's are attached.
    let image = &unsafe { object::body_ref::<Texture>(texture) }.image;
    let pending = {
        let mut state = state();
        if !state.drawables.contains(&image.image) {
            return None;
        }
        state.frame_size = Some((image.width, image.height));
        state.pending.take()?
    };
    let Pending {
        scene,
        sighting,
        enlarged,
        kept,
    } = pending;
    {
        let mut state = state();
        state.status.drawable_passes += 1;
        crate::quality::frame();
        if (scene.width, scene.height) != (image.width, image.height) {
            return None;
        }
        if control::requested() {
            let state = &mut *state;
            state
                .shown
                .retain(|(shown, _)| *shown != image.image && state.drawables.contains(shown));
            state.shown.push((image.image, sighting.camera));
        }
    }
    for texture in kept.0 {
        command.retain(texture as objc::object::Id);
    }
    drop(kept);
    let frame = finish_scene(command, scene, sighting, enlarged, image.image);
    if crate::photo::on() {
        crate::photo::expose(command, &scene, &sighting.camera, image);
    }
    frame
}

/// All that is done to `scene` before it is laid over `drawable`, as [`before_pass`] says.
fn finish_scene(
    command: &mut crate::encoder::CommandBuffer,
    scene: Scene,
    sighting: Sighting,
    enlarged: bool,
    drawable: vk::Image,
) -> Option<(Camera, [u32; 2], vk::Image)> {
    let gpu = command.gpu;
    if crate::dlss::requested() {
        // A scene that is enlarged has been through it.
        if !enlarged {
            let cb = command.command_buffer;
            let size = (scene.width, scene.height);
            let movers = command.movers(&sighting.camera);
            crate::dlss::record(gpu, cb, &scene, size, sighting.camera, &movers);
            command.note_dlss();
        }
        crate::dlss::paint(command, &scene);
    }
    if crate::blur::on() && scene.one_sample {
        crate::blur::record(command, scene, sighting.camera);
    }
    command.forget_movers();
    if crate::redraw::on() {
        return Some((sighting.camera, sighting.odometer, drawable));
    }
    if !enabled() || !appkit::screen::pointer_is_captured() {
        return None;
    }
    let params = {
        let mut state = state();
        let (yaw, pitch) = state.calibration.gains()?;
        state.status.warps += 1;
        let now = odometer();
        let steps = |axis: usize| now[axis].wrapping_sub(sighting.odometer[axis]) as i32 as f32;
        let turned = (yaw * steps(0)).hypot(pitch * steps(1)).to_degrees();
        state.status.turned += turned;
        state.status.turned_most = state.status.turned_most.max(turned);
        let camera = sighting.camera;
        let v4 = |v: [f32; 3]| [v[0], v[1], v[2], 0.0];
        let mut params = Params {
            right: v4(camera.right),
            up: v4(camera.up),
            back: v4(camera.back),
            lens: [camera.fx, camera.fy, camera.near, state.calibration.pivot()],
            gain: [yaw, pitch, PITCH_LIMIT, 0.0],
            base: [
                sighting.odometer[0],
                sighting.odometer[1],
                scene.width,
                scene.height,
            ],
            ahead: [0.0; 4],
            stage: [0; 4],
        };
        let rate = f32::from_bits(REFRESH_RATE.load(Ordering::Relaxed));
        if rate > 0.0 {
            let horizon = *AHEAD / rate;
            let [vx, vy] = velocity();
            params.ahead = [vx * horizon, vy * horizon, 0.0, 0.0];
            let predicted = (yaw * params.ahead[0]).hypot(pitch * params.ahead[1]);
            state.status.predicted += predicted.to_degrees();
            state.status.horizon = horizon;
        }
        params
    };
    let mut warp = WARP.lock().unwrap_or_else(|e| e.into_inner());
    let slot = warp.get_or_insert_with(|| match Warp::new(gpu) {
        Ok(warp) => Some(warp),
        Err(reason) => {
            gpu::report_once(format!("Late warp off: {reason}"));
            None
        }
    });
    if let Some(warp) = slot.as_mut()
        && let Err(reason) = warp.record(command.command_buffer, scene, params)
    {
        gpu::report_once(format!("Late warp off: {reason}"));
        // Trying again would allocate again every frame. Work already
        // submitted may still use what it holds.
        std::mem::forget(slot.take());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame's constants from a capture: view-projection, then the camera.
    fn captured() -> Vec<u8> {
        let mut floats = [0f32; 48];
        floats[..16].copy_from_slice(&[
            0.3419, 0.0, 0.7270, 286.4924, 0.0937, 1.4244, -0.0441, -46.8852, 0.0, 0.0, 0.0,
            0.1001, 0.9025, -0.0725, -0.4245, -125.2583,
        ]);
        floats[32..48].copy_from_slice(&[
            0.4256, 0.0, 0.9049, 0.0, 0.0656, 0.9974, -0.0309, 0.0, -0.9025, 0.0725, 0.4245, 0.0,
            -36.5682, 23.6614, -376.9019, 1.0,
        ]);
        floats.iter().flat_map(|f| f.to_le_bytes()).collect()
    }

    #[test]
    fn the_near_plane_is_the_same_far_from_the_middle_of_the_world() {
        // As one looks at MAFIA, and much farther out: its depth ends at 100000.
        for z in [429.65f32, 50_000.0] {
            let mut floats = [0f32; 48];
            floats[..16].copy_from_slice(&[
                0.8, 0.0, 0.0, 0.0, 0.0, 1.4, 0.0, 0.0, 0.0, 0.0, 1e-6, 0.1, 0.0, 0.0, -1.0, z,
            ]);
            floats[11] = 0.1 - 1e-6 * z;
            floats[32..48].copy_from_slice(&[
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, z, 1.0,
            ]);
            let bytes: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();
            let camera = Camera::recognize(&bytes).expect("a camera");
            assert!((camera.near - 0.1).abs() < 1e-5, "{z}: {}", camera.near);
        }
    }

    #[test]
    fn recognizes_a_reversed_infinite_camera() {
        let camera = Camera::recognize(&captured()).expect("a camera");
        assert!((camera.near - 0.1001).abs() < 1e-6);
        let vertical_fov = 2.0 * (1.0 / camera.fy).atan();
        assert!((vertical_fov.to_degrees() - 70.0).abs() < 0.5);
        assert!((camera.fy / camera.fx - 16.0 / 9.0).abs() < 1e-2);
        let told = camera.described();
        assert_eq!(told.position, [-36.5682, 23.6614, -376.9019]);
        assert_eq!(told.forward, [0.9025, -0.0725, -0.4245]);
        assert!((told.vertical_fov.to_degrees() - 70.0).abs() < 0.5);
    }

    #[test]
    fn rejects_constants_that_are_not_a_camera() {
        let mut bytes = captured();
        // A forward-Z projection's depth row.
        bytes[40..44].copy_from_slice(&1.0f32.to_le_bytes());
        assert_eq!(Camera::recognize(&bytes), None);
        assert_eq!(Camera::recognize(&[0; CAMERA_BYTES]), None);
    }

    #[test]
    fn a_program_is_as_far_as_the_motion_it_was_given() {
        let now = std::time::Instant::now();
        let step = |dx: f32, after: u32| Step {
            motion: [dx, 0.0],
            after: [after, 0],
            at: now,
        };
        let mut delivered = Delivered {
            pending: [step(1.0, 64), step(2.0, 192), step(1.0, 256)].into(),
            reading: [0; 2],
        };
        delivered.deliver([1.0, 0.0]);
        assert_eq!((delivered.reading, delivered.pending.len()), ([64, 0], 2));
        // Motion never seen moves nothing; a skipped one goes with the next.
        delivered.deliver([9.0, 0.0]);
        assert_eq!(delivered.reading, [64, 0]);
        delivered.deliver([1.0, 0.0]);
        assert_eq!((delivered.reading, delivered.pending.len()), ([256, 0], 0));
        delivered.pending.push_back(step(3.0, 448));
        delivered.settle(now + DELIVERY_LIMIT / 2);
        assert_eq!(delivered.reading, [256, 0]);
        delivered.settle(now + DELIVERY_LIMIT * 2);
        assert_eq!(delivered.reading, [448, 0]);
    }

    /// Warp a wall with a box before it, whose colours are their own pixel's
    /// coordinates, and see where each pixel of the picture came from.
    #[test]
    fn a_smoothed_mouse_moves_evenly_and_gets_there() {
        let start = std::time::Instant::now();
        let at = |us: u64| start + std::time::Duration::from_micros(us);
        // Forty steps every 0.9 ms, from ten milliseconds on for twenty.
        let reports: Vec<_> = (0..22u32)
            .map(|i| {
                (
                    at(10_000 + 900 * u64::from(i)),
                    [40 * i, 0u32.wrapping_sub(40 * i)],
                )
            })
            .collect();
        let seen = |us: u64, seconds: f32| {
            let past = reports
                .iter()
                .rev()
                .filter(|(when, _)| *when <= at(us))
                .copied();
            let reading = past.clone().next().map_or([0; 2], |(_, reading)| reading);
            let mouse = smoothed(past, reading, at(us), seconds);
            [0, 1].map(|axis| mouse.reading[axis] as i32 as f32 + mouse.behind[axis])
        };
        let steps = |seconds: f32| -> Vec<f32> {
            let frames: Vec<_> = (0..5)
                .map(|i| seen(20_000 + 2000 * i, seconds)[0])
                .collect();
            frames.windows(2).map(|pair| pair[1] - pair[0]).collect()
        };
        let uneven = |steps: Vec<f32>| {
            steps.iter().copied().fold(0.0, f32::max) - steps.iter().copied().fold(1e9, f32::min)
        };
        assert!(uneven(steps(0.0)) >= 39.0 && uneven(steps(0.008)) < 12.0);
        // It stops where the mouse did, both ways.
        assert_eq!(seen(60_000, 0.008), [840.0, -840.0]);
        assert_eq!(seen(20_000, 0.0)[0], 440.0);
    }

    #[test]
    fn warps_every_pixel_to_where_the_turned_camera_sees_it() {
        if !sdl3::isolated::run_here() {
            return;
        }
        let Some(gpu) = crate::compute_pass::testing::gpu() else {
            return;
        };
        const SIZE: (u32, u32) = (640, 360);
        const YAW: f32 = 0.03;
        const PIVOT: f32 = 4.0;
        let (width, height) = SIZE;
        let near = 0.1;
        let boxed = |x: u32, y: u32| (260..380).contains(&x) && (120..240).contains(&y);
        let depth = |x: u32, y: u32| near / if boxed(x, y) { 6.0 } else { 20.0 };
        let (fx, fy) = (0.8, 0.8 * width as f32 / height as f32);
        // The shader's own arithmetic for a level camera looking down -z.
        let lands = |x: u32, y: u32| {
            let ndc = [
                (x as f32 + 0.5) / width as f32 * 2.0 - 1.0,
                1.0 - (y as f32 + 0.5) / height as f32 * 2.0,
            ];
            let (s, c) = YAW.sin_cos();
            let (right, back) = ([c, 0.0, -s], [s, 0.0, c]);
            let moved = sub(back, [0.0, 0.0, 1.0]).map(|v| v * PIVOT);
            let nearness = depth(x, y) / near;
            let seen = sub(
                [ndc[0] / fx, ndc[1] / fy, -1.0],
                moved.map(|m| m * nearness),
            );
            let away = -dot(back, seen);
            [
                (fx * dot(right, seen) / away * 0.5 + 0.5) * width as f32,
                (0.5 - fy * seen[1] / away * 0.5) * height as f32,
            ]
        };
        moved(1.0, 0.0);
        let mut warp = Warp::new(gpu).unwrap();
        let params = Params {
            right: [1.0, 0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0, 0.0],
            back: [0.0, 0.0, 1.0, 0.0],
            lens: [fx, fy, near, PIVOT],
            gain: [YAW / ODOMETER_SCALE, 0.0, PITCH_LIMIT, 0.0],
            base: [0, 0, width, height],
            ahead: [0.0; 4],
            stage: [0; 4],
        };
        let scene = crate::compute_pass::testing::TestScene::new(gpu, width, height);
        let texels = || (0..height).flat_map(|y| (0..width).map(move |x| (x, y)));
        let colors: Vec<_> = texels()
            .map(|(x, y)| [x as f32, y as f32, 0.0, 1.0])
            .collect();
        let depths: Vec<_> = texels().map(|(x, y)| depth(x, y)).collect();
        let picture = scene.run(&colors, &depths, |cb, scene| {
            warp.record(cb, scene, params).unwrap()
        });
        let mut reached = vec![false; picture.len()];
        for (x, y) in texels() {
            let at = lands(x, y).map(|v| v.floor() as i32 as u32);
            if at[0] < width && at[1] < height {
                reached[(at[1] * width + at[0]) as usize] = true;
            }
        }
        let (mut kept, mut kept_in_box, mut filled, mut worst) = (0, 0, 0, 0.0f32);
        for ((x, y), pixel) in texels().zip(&picture) {
            let from = (pixel[0] as u32, pixel[1] as u32);
            if from == (x, y) {
                kept += 1;
                // Well inside the box's new place, where nothing is hidden.
                let corner = lands(260, 120);
                let inside = |p: u32, start: f32| (p as f32 - start - 60.0).abs() < 40.0;
                kept_in_box += u32::from(inside(x, corner[0]) && inside(y, corner[1]));
                continue;
            }
            let at = lands(from.0, from.1);
            let miss = (at[0] - x as f32 - 0.5)
                .abs()
                .max((at[1] - y as f32 - 0.5).abs());
            if miss > 1.51 && !reached[(y * width + x) as usize] {
                assert!(!boxed(from.0, from.1), "the box shows where it is not");
                filled += 1;
                continue;
            }
            worst = worst.max(miss);
        }
        eprintln!("kept {kept}, in the box {kept_in_box}, filled {filled}, worst miss {worst} px");
        assert!(worst <= 1.51, "a pixel came from {worst} pixels away");
        assert_eq!(kept_in_box, 0, "pinholes opened in a whole surface");
        // The revealed strips and the dither beside them, and no more.
        assert!(kept > 0 && kept < (width * height / 4) as usize, "{kept}");
    }

    /// A square of its own colour before a far wall, each pixel's other colours
    /// its coordinates, seen by a camera that orbits the square or just behind it.
    #[test]
    fn what_a_turn_uncovers_beside_something_near_shows_the_wall_behind_it() {
        if !sdl3::isolated::run_here() {
            return;
        }
        let Some(gpu) = crate::compute_pass::testing::gpu() else {
            return;
        };
        let (width, height) = (640u32, 360u32);
        let (fx, fy) = (0.8, 0.8 * width as f32 / height as f32);
        let (square, wall) = (10.0, 60.0);
        let camera = Camera {
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            back: [0.0, 0.0, 1.0],
            position: [0.0; 3],
            fx,
            fy,
            near: 0.1,
        };
        let squared = |x: u32, y: u32| (260..380).contains(&x) && (120..240).contains(&y);
        let texels = || (0..height).flat_map(|y| (0..width).map(move |x| (x, y)));
        let colors: Vec<_> = texels()
            .map(|(x, y)| [f32::from(u8::from(squared(x, y))), x as f32, y as f32, 1.0])
            .collect();
        let depths: Vec<_> = texels()
            .map(|(x, y)| camera.near / if squared(x, y) { square } else { wall })
            .collect();
        let scene = crate::compute_pass::testing::TestScene::new(gpu, width, height);
        let mut warp = Warp::new(gpu).unwrap();
        let mut turn = |yaw: f32, pitch: f32, pivot: f32| {
            let [x, y] = odometer();
            let params = Params {
                right: camera.axis(0),
                up: camera.axis(1),
                back: camera.axis(2),
                lens: [fx, fy, camera.near, pivot],
                gain: [1.0, 1.0, PITCH_LIMIT, 0.0],
                base: [x, y, width, height],
                ahead: [yaw, pitch, 0.0, 0.0],
                stage: [0; 4],
            };
            scene.run(&colors, &depths, |cb, scene| {
                warp.record(cb, scene, params).unwrap()
            })
        };
        assert!(turn(0.0, 0.0, square) == colors, "a still picture changed");
        for (yaw, pitch) in [(0.07, 0.0), (-0.07, 0.0), (0.0, 0.07), (0.0, -0.07)] {
            for pivot in [square + 1.5, square] {
                let picture = turn(yaw, pitch, pivot);
                let turned = camera.turned(yaw, pitch, pivot);
                let rows = turned.rows();
                // Where the square is now, and a pixel around it for rounding.
                let mut silhouette = vec![false; colors.len()];
                for (x, y) in texels().filter(|&(x, y)| squared(x, y)) {
                    let point = [
                        ((x as f32 + 0.5) / width as f32 * 2.0 - 1.0) / fx * square,
                        (1.0 - (y as f32 + 0.5) / height as f32 * 2.0) / fy * square,
                        -square,
                    ];
                    let [across, up, away] = rows.map(|r| dot([r[0], r[1], r[2]], point) + r[3]);
                    let at = [
                        ((across / away * 0.5 + 0.5) * width as f32) as u32,
                        ((0.5 - up / away * 0.5) * height as f32) as u32,
                    ];
                    for y in at[1] - 1..=at[1] + 1 {
                        let start = (y * width + at[0] - 1) as usize;
                        silhouette[start..start + 3].fill(true);
                    }
                }
                let (mut ghosts, mut unturned, mut streaks) = (0, 0, 0);
                let step = if yaw != 0.0 { 1 } else { width as usize };
                for ((x, y), at) in texels().zip(0..) {
                    if silhouette[at] {
                        continue;
                    }
                    let pixel = picture[at];
                    ghosts += u32::from(pixel[0] != 0.0);
                    // What was never drawn is at the picture's edge, and keeps it.
                    if !(160..480).contains(&x) || !(90..270).contains(&y) {
                        continue;
                    }
                    // One alone may be mirrored onto itself, two in a row not.
                    unturned +=
                        u32::from(pixel == colors[at] && picture[at - step] == colors[at - step]);
                    streaks +=
                        u32::from(pixel == picture[at - step] && pixel == picture[at - 2 * step]);
                }
                eprintln!(
                    "turned {yaw} {pitch} about {pivot}: {ghosts} ghosts, {unturned} left behind, {streaks} in streaks"
                );
                assert_eq!(ghosts, 0, "the square shows where it is not");
                assert_eq!(unturned, 0, "the unturned picture shows beside the square");
                assert_eq!(streaks, 0, "a texel is drawn out into a streak");
                let edge = if yaw != 0.0 {
                    [180 * width, 180 * width + width - 1]
                } else {
                    [320, (height - 1) * width + 320]
                };
                assert!(
                    edge.iter()
                        .any(|&at| picture[at as usize] == colors[at as usize]),
                    "the picture's edge shows something made up"
                );
            }
        }
    }

    #[test]
    fn the_users_mouse_does_not_count_while_a_client_has_the_input() {
        if !sdl3::isolated::run_here_with_dummy_video() {
            return;
        }
        let window = sdl3::video::create_window(c"claimed", 64, 64, 0).expect("a dummy window");
        // SAFETY: a flag; the program takes the pointer for mouse look.
        unsafe { appkit::screen::CGAssociateMouseAndMouseCursorPosition(0) };
        let pump = || while sdl3::video::poll().is_some() {};
        let step = ODOMETER_SCALE as u32;
        arrived(1.0, 0.0);
        assert_eq!(odometer(), [step, 0]);

        sdl3::claim::claim(sdl3::video::window_id(window));
        pump();
        assert!(sdl3::claim::active());
        arrived(5.0, 5.0);
        assert_eq!(odometer(), [step, 0]);

        let (taken, _answer) = std::sync::mpsc::channel();
        sdl3::claim::release(taken);
        pump();
        arrived(1.0, 0.0);
        assert_eq!(odometer(), [2 * step, 0]);
    }

    #[test]
    fn learns_yaw_per_mouse_step() {
        let mut calibration = Calibration::default();
        let start = std::time::Instant::now();
        let base = Camera::recognize(&captured()).unwrap();
        let gain = -0.002f32;
        for frame in 0..60u32 {
            let yaw = base.yaw() + gain * (frame * 100) as f32;
            let (s, c) = yaw.sin_cos();
            let camera = Camera {
                back: [-s, 0.0, -c],
                right: [c, 0.0, -s],
                up: [0.0, 1.0, 0.0],
                ..base
            };
            calibration.learn(Sighting {
                camera,
                odometer: [frame * 100, 0],
                at: start + LEARN_SPAN * frame,
            });
        }
        let (yaw, _) = calibration.gains().expect("a gain");
        assert!((yaw - gain).abs() < 1e-5);
        assert!(calibration.pivot() < 1e-3);
    }

    #[test]
    fn estimates_orbit_distance_despite_a_few_walking_frames() {
        let mut calibration = Calibration::default();
        let base = Camera::recognize(&captured()).unwrap();
        let start = std::time::Instant::now();
        let (distance, pivot) = (12.0f32, [10.0f32, 5.0, -20.0]);
        for frame in 0..40u32 {
            let yaw = 0.05 * frame as f32;
            let (s, c) = yaw.sin_cos();
            let back = [-s, 0.0, -c];
            let mut position = std::array::from_fn(|i| pivot[i] + distance * back[i]);
            if frame % 7 == 0 {
                // A step sideways the turn did not make.
                position[0] += 3.0;
            }
            calibration.learn(Sighting {
                camera: Camera {
                    back,
                    right: [c, 0.0, -s],
                    up: [0.0, 1.0, 0.0],
                    position,
                    ..base
                },
                odometer: [frame * 100, 0],
                at: start + LEARN_SPAN * frame,
            });
        }
        assert!((calibration.pivot() - distance).abs() < 0.1);
    }
}
