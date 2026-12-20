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

use std::sync::Mutex;
use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

use ash::vk;
use static_init::dynamic;

use crate::gpu::{self, Gpu, GpuBuffer, GpuImage, ImageDescription};
use crate::object;
use crate::resource::Texture;

mod data {
    include!(concat!(env!("OUT_DIR"), "/late_warp.rs"));
}

#[dynamic]
static ENABLED: bool = std::env::var("ROSEMARY_LATE_WARP").is_ok_and(|value| value == "1");

/// `ROSEMARY_LATE_WARP_AHEAD`: how much of a refresh interval to predict the
/// turn through past the warp, from how fast the mouse is moving, so the frame
/// is aimed where the view will be when it is shown. `0` predicts nothing.
#[dynamic]
static AHEAD: f32 = std::env::var("ROSEMARY_LATE_WARP_AHEAD")
    .ok()
    .and_then(|value| value.parse::<f32>().ok())
    .filter(|ahead| ahead.is_finite())
    .map_or(DEFAULT_AHEAD, |ahead| ahead.clamp(0.0, MAX_AHEAD));
const DEFAULT_AHEAD: f32 = 0.5;
const MAX_AHEAD: f32 = 2.0;
/// The mouse's speed is its motion over this much of the recent past: long
/// enough to span several reports, short enough to stop with the hand.
const VELOCITY_WINDOW: std::time::Duration = std::time::Duration::from_millis(16);
const MOTION_SAMPLES: usize = 64;

/// Recent odometer readings and when they were taken, for the mouse's speed.
static MOTION: Mutex<std::collections::VecDeque<(std::time::Instant, [u32; 2])>> =
    Mutex::new(std::collections::VecDeque::new());
/// The refresh rate of the window frames are shown in, in hertz, as bits.
static REFRESH_RATE: AtomicU32 = AtomicU32::new(0);

/// The refresh rate of the window the program is about to draw a frame for.
pub(crate) fn note_refresh_rate(rate: f32) {
    REFRESH_RATE.store(rate.to_bits(), Ordering::Relaxed);
}

/// Odometer steps per second over the last `VELOCITY_WINDOW`; zero once the
/// mouse has stopped, since no report means no motion.
fn velocity() -> [f32; 2] {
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

/// Whether to look for scenes and their cameras: to warp them, or to tell a
/// client of `ROSEMARY_CONTROL_SOCKET`.
pub(crate) fn watching() -> bool {
    enabled() || control::requested()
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

fn moved(dx: f32, dy: f32) {
    // A free cursor turns no camera.
    if !appkit::screen::pointer_is_captured() {
        return;
    }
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
}

fn odometer() -> [u32; 2] {
    [
        ODOMETER[0].load(Ordering::Relaxed),
        ODOMETER[1].load(Ordering::Relaxed),
    ]
}

/// A camera found in a frame's constants.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Camera {
    right: [f32; 3],
    up: [f32; 3],
    back: [f32; 3],
    position: [f32; 3],
    fx: f32,
    fy: f32,
    near: f32,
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
        let near_plane = f[11];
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

    /// As [`control`] tells its clients.
    fn described(&self) -> control::frames::Camera {
        control::frames::Camera {
            position: self.position,
            forward: self.back.map(|b| -b),
            up: self.up,
            vertical_fov: 2.0 * (1.0 / self.fy).atan(),
        }
    }

    fn yaw(&self) -> f32 {
        (-self.back[0]).atan2(-self.back[2])
    }

    fn pitch(&self) -> f32 {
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
    color: vk::Image,
    depth: vk::Image,
    width: u32,
    height: u32,
}

/// A render pass being recorded that has a scene's shape.
pub(crate) struct Candidate {
    scene: Scene,
    sighting: Option<Sighting>,
}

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
    level == 0
        && slice == 0
        && image.base_level == 0
        && image.base_layer == 0
        && image.samples == vk::SampleCountFlags::TYPE_1
}

/// What of `descriptor` could be a scene: one-sample colour 0 and 32-bit
/// depth of one size.
pub(crate) fn candidate(descriptor: &crate::encoder::RenderPassDescriptor) -> Option<Candidate> {
    // Calibration needs the motion before there is any warp to make.
    static OBSERVING: std::sync::Once = std::sync::Once::new();
    OBSERVING.call_once(|| appkit::cgevent::observe_mouse_motion(moved));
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
    let shaped = whole_image(color_texture, color.level, color.slice)
        && whole_image(depth_texture, depth.level, depth.slice)
        && COLOR_FORMATS.contains(&c.format)
        && matches!(
            d.format,
            vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT
        )
        && (c.width, c.height) == (d.width, d.height);
    shaped.then_some(Candidate {
        scene: Scene {
            color: c.image,
            depth: d.image,
            width: c.width,
            height: c.height,
        },
        sighting: None,
    })
}

impl Candidate {
    /// Look for the camera in the `bytes` bound at vertex buffer 0.
    pub(crate) fn look(&mut self, bytes: &[u8]) {
        if self.sighting.is_none() {
            self.sighting = Camera::recognize(bytes).map(|camera| Sighting {
                camera,
                odometer: odometer(),
                at: std::time::Instant::now(),
            });
        }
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

fn wrap_angle(angle: f32) -> f32 {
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
    pending: Option<(Scene, Sighting)>,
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
             {} warped, turning {:.2} deg on average and {:.2} at most, plus {:.2} predicted \
             {:.1} ms ahead at {:.0} Hz; mouse {:?}, captured {}; yaw fit {:.1} samples agreeing {:.2}, \
             pitch fit {:.1} agreeing {:.2}, pivot {:.2}",
            s.candidates,
            s.cameras,
            s.drawable_passes,
            s.warps,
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
    drawables: Vec::new(),
    shown: Vec::new(),
    frame_size: None,
    status: Status {
        since: None,
        candidates: 0,
        cameras: 0,
        drawable_passes: 0,
        warps: 0,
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
    Some(state.shown.swap_remove(at).1.described())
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
    state.pending = Some((candidate.scene, sighting));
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
    history_right: [f32; 4],
    history_back: [f32; 4],
    history_offset: [f32; 4],
    /// Odometer steps the turn is predicted to add before the frame is shown.
    ahead: [f32; 4],
}

/// A frame's scene as the warp copied it: what the next frame fills from.
struct Frame {
    source: GpuImage,
    depth: GpuBuffer,
}

struct Target {
    width: u32,
    height: u32,
    /// This frame's copy goes to `frames[parity]`; the other is the last one.
    frames: [Frame; 2],
    warped: GpuImage,
    /// `sets[i]` reads `frames[i]` as this frame and the other as history.
    sets: [vk::DescriptorSet; 2],
    parity: usize,
    fresh: bool,
}

struct Warp {
    gpu: &'static Gpu,
    sampler: vk::Sampler,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    /// The odometer as the host last wrote it, and as this frame's warp read it.
    mouse: GpuBuffer,
    latched: GpuBuffer,
    target: Option<Target>,
    /// The camera of the frame last warped, and when, for the next to fill from.
    history: Option<(Camera, std::time::Instant)>,
}

// SAFETY: the handles are the device's, and only used under `WARP`'s lock.
unsafe impl Send for Warp {}

/// `None` before the first warp, `Some(None)` once creating it failed.
static WARP: Mutex<Option<Option<Warp>>> = Mutex::new(None);

const WARPED_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
const MOUSE_BYTES: u64 = 8;
/// A frame older than this has moved on too far to fill a newer one from.
const HISTORY_AGE: std::time::Duration = std::time::Duration::from_millis(100);

fn image(gpu: &Gpu, (width, height): (u32, u32), usage: u64) -> Result<GpuImage, String> {
    gpu.create_image(&ImageDescription {
        image_type: vk::ImageType::TYPE_2D,
        view_type: vk::ImageViewType::TYPE_2D,
        format: WARPED_FORMAT,
        width,
        height,
        depth: 1,
        levels: 1,
        layers: 1,
        samples: 1,
        usage,
        cube: false,
        components: vk::ComponentMapping::default(),
    })
}

impl Warp {
    fn new(gpu: &'static Gpu) -> Result<Self, String> {
        let device = &gpu.device;
        let fail = |what: &str, error: vk::Result| format!("late warp {what}: {error:?}");
        let pushed = std::mem::size_of::<Params>() as u32;
        if gpu.limits.max_push_constants_size < pushed {
            return Err(format!(
                "the device holds {} bytes of push constants, the warp needs {pushed}",
                gpu.limits.max_push_constants_size
            ));
        }
        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::MIRRORED_REPEAT)
            .address_mode_v(vk::SamplerAddressMode::MIRRORED_REPEAT)
            .address_mode_w(vk::SamplerAddressMode::MIRRORED_REPEAT)
            .max_lod(0.0);
        // SAFETY: well-formed create infos on this live device, here and below.
        let sampler = unsafe { device.create_sampler(&sampler_info, None) }
            .map_err(|e| fail("sampler", e))?;
        let binding = |index: u32, kind: vk::DescriptorType| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(index)
                .descriptor_type(kind)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        };
        let bindings = [
            binding(0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
            binding(1, vk::DescriptorType::STORAGE_IMAGE),
            binding(2, vk::DescriptorType::STORAGE_BUFFER),
            binding(3, vk::DescriptorType::STORAGE_BUFFER),
            binding(4, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
            binding(5, vk::DescriptorType::STORAGE_BUFFER),
        ];
        let set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|e| fail("descriptor set layout", e))?;
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(std::mem::size_of::<Params>() as u32)];
        let set_layouts = [set_layout];
        let layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&push),
                None,
            )
        }
        .map_err(|e| fail("pipeline layout", e))?;
        let words = ash::util::read_spv(&mut std::io::Cursor::new(data::LATE_WARP))
            .map_err(|e| e.to_string())?;
        let module = unsafe {
            device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
        }
        .map_err(|e| fail("shader module", e))?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout)];
        let pipeline =
            unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &info, None) }
                .map_err(|(_, e)| fail("pipeline", e))?[0];
        unsafe { device.destroy_shader_module(module, None) };
        let sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 4,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: 2,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 6,
            },
        ];
        let pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(2)
                    .pool_sizes(&sizes),
                None,
            )
        }
        .map_err(|e| fail("descriptor pool", e))?;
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
            sampler,
            set_layout,
            layout,
            pipeline,
            pool,
            mouse,
            latched,
            target: None,
            history: None,
        })
    }

    /// Make sure there is a target of this size.
    fn target_for(&mut self, width: u32, height: u32) -> Result<(), String> {
        let current = self
            .target
            .as_ref()
            .is_some_and(|t| (t.width, t.height) == (width, height));
        if !current {
            let gpu = self.gpu;
            self.history = None;
            if let Some(old) = self.target.take() {
                // A resize, never a frame: what an upscaler waits for too.
                gpu.wait_queue_idle();
                for frame in old.frames {
                    gpu.destroy_image(frame.source);
                    gpu.destroy_buffer(frame.depth);
                }
                gpu.destroy_image(old.warped);
                // SAFETY: the queue is idle, so no set from this pool is in use.
                unsafe {
                    gpu.device
                        .reset_descriptor_pool(self.pool, vk::DescriptorPoolResetFlags::empty())
                }
                .map_err(|e| format!("late warp descriptor pool reset: {e:?}"))?;
            }
            let frame = || -> Result<Frame, String> {
                Ok(Frame {
                    source: image(gpu, (width, height), gpu::USAGE_SHADER_READ)?,
                    depth: gpu.create_private_buffer(
                        u64::from(width) * u64::from(height) * 4,
                        gpu::Fill::Overwritten,
                    )?,
                })
            };
            let frames = [frame()?, frame()?];
            let warped = image(
                gpu,
                (width, height),
                gpu::USAGE_SHADER_READ | gpu::USAGE_SHADER_WRITE,
            )?;
            let layouts = [self.set_layout, self.set_layout];
            // SAFETY: a pool with room for exactly these sets.
            let sets = unsafe {
                gpu.device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.pool)
                        .set_layouts(&layouts),
                )
            }
            .map_err(|e| format!("late warp descriptor sets: {e:?}"))?;
            let sampled = |frame: &Frame| {
                [vk::DescriptorImageInfo {
                    sampler: self.sampler,
                    image_view: frame.source.view,
                    image_layout: vk::ImageLayout::GENERAL,
                }]
            };
            let depths = |frame: &Frame| {
                [vk::DescriptorBufferInfo {
                    buffer: frame.depth.buffer,
                    offset: 0,
                    range: vk::WHOLE_SIZE,
                }]
            };
            let written = [vk::DescriptorImageInfo {
                sampler: vk::Sampler::null(),
                image_view: warped.view,
                image_layout: vk::ImageLayout::GENERAL,
            }];
            let mouse = [vk::DescriptorBufferInfo {
                buffer: self.latched.buffer,
                offset: 0,
                range: MOUSE_BYTES,
            }];
            let infos: Vec<_> = (0..2)
                .map(|i| {
                    let (now, before) = (&frames[i], &frames[1 - i]);
                    (sampled(now), depths(now), sampled(before), depths(before))
                })
                .collect();
            let mut writes = Vec::new();
            for (i, (scene, depth, history, history_depth)) in infos.iter().enumerate() {
                let write = |binding: u32, kind: vk::DescriptorType| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(sets[i])
                        .dst_binding(binding)
                        .descriptor_type(kind)
                };
                let image = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
                let buffer = vk::DescriptorType::STORAGE_BUFFER;
                writes.extend([
                    write(0, image).image_info(scene),
                    write(1, vk::DescriptorType::STORAGE_IMAGE).image_info(&written),
                    write(2, buffer).buffer_info(depth),
                    write(3, buffer).buffer_info(&mouse),
                    write(4, image).image_info(history),
                    write(5, buffer).buffer_info(history_depth),
                ]);
            }
            // SAFETY: every set, view, buffer and sampler named is live.
            unsafe { gpu.device.update_descriptor_sets(&writes, &[]) };
            self.target = Some(Target {
                width,
                height,
                frames,
                warped,
                sets: [sets[0], sets[1]],
                parity: 0,
                fresh: true,
            });
        }
        Ok(())
    }

    /// Record the warp of `scene` into `cb`, outside any render pass.
    fn record(
        &mut self,
        cb: vk::CommandBuffer,
        scene: Scene,
        camera: Camera,
        mut params: Params,
    ) -> Result<(), String> {
        let (pipeline, layout) = (self.pipeline, self.layout);
        let (mouse, latched) = (self.mouse.buffer, self.latched.buffer);
        let gpu = self.gpu;
        let device = &gpu.device;
        self.target_for(scene.width, scene.height)?;
        // Only a frame through the same lens, and recent enough, fills this one.
        let past = self.history.filter(|(before, at)| {
            at.elapsed() < HISTORY_AGE
                && near(before.fx, camera.fx, 1e-4 * camera.fx)
                && near(before.fy, camera.fy, 1e-4 * camera.fy)
                && near(before.near, camera.near, 1e-4 * camera.near)
        });
        if let Some((before, _)) = past {
            let [x, y, z] = sub(before.position, camera.position);
            let [rx, ry, rz] = before.right;
            let [bx, by, bz] = before.back;
            params.history_right = [rx, ry, rz, 1.0];
            params.history_back = [bx, by, bz, 0.0];
            params.history_offset = [x, y, z, 0.0];
        }
        let target = self.target.as_mut().expect("a target");
        let frame = &target.frames[target.parity];
        let memory = |src_stage, src_access, dst_stage, dst_access| {
            // SAFETY: recording into a command buffer outside a render pass.
            unsafe {
                device.cmd_pipeline_barrier(
                    cb,
                    src_stage,
                    dst_stage,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(src_access)
                        .dst_access_mask(dst_access)],
                    &[],
                    &[],
                )
            }
        };
        let everything = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
        if std::mem::take(&mut target.fresh) {
            let range = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            let images = [
                target.frames[0].source.image,
                target.frames[1].source.image,
                target.warped.image,
            ];
            let barriers = images.map(|image| {
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image)
                    .subresource_range(range)
                    .dst_access_mask(everything)
            });
            // SAFETY: as above.
            unsafe {
                device.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &barriers,
                )
            };
        }
        // The scene's pass may have been left to order itself against later
        // work; the warp is later work no tracker knows about.
        memory(
            vk::PipelineStageFlags::ALL_COMMANDS,
            everything,
            vk::PipelineStageFlags::TRANSFER,
            everything,
        );
        let color = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        let corners = [
            vk::Offset3D { x: 0, y: 0, z: 0 },
            vk::Offset3D {
                x: scene.width as i32,
                y: scene.height as i32,
                z: 1,
            },
        ];
        let blit = |from: vk::Image, to: vk::Image| {
            let region = vk::ImageBlit::default()
                .src_subresource(color)
                .src_offsets(corners)
                .dst_subresource(color)
                .dst_offsets(corners);
            // SAFETY: both images are live, whole and in the general layout.
            unsafe {
                device.cmd_blit_image(
                    cb,
                    from,
                    vk::ImageLayout::GENERAL,
                    to,
                    vk::ImageLayout::GENERAL,
                    &[region],
                    vk::Filter::NEAREST,
                )
            }
        };
        blit(scene.color, frame.source.image);
        let depth_region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                ..color
            })
            .image_extent(vk::Extent3D {
                width: scene.width,
                height: scene.height,
                depth: 1,
            });
        // SAFETY: the buffer holds a 32-bit depth texel per pixel.
        unsafe {
            device.cmd_copy_image_to_buffer(
                cb,
                scene.depth,
                vk::ImageLayout::GENERAL,
                frame.depth.buffer,
                &[depth_region],
            );
            // Latched once, so every pixel turns by the same motion.
            // FIXME (ACCURACY): this reads host memory the host may still be
            // writing, which Vulkan leaves unordered; that is the point of it.
            device.cmd_copy_buffer(
                cb,
                mouse,
                latched,
                &[vk::BufferCopy::default().size(MOUSE_BYTES)],
            );
        }
        memory(
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::AccessFlags::SHADER_READ,
        );
        // SAFETY: `Params` is plain old data of exactly the pushed size.
        let push = unsafe {
            std::slice::from_raw_parts(
                (&params as *const Params).cast::<u8>(),
                std::mem::size_of::<Params>(),
            )
        };
        // SAFETY: the pipeline, layout and set are live and match.
        unsafe {
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
            device.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                layout,
                0,
                &[target.sets[target.parity]],
                &[],
            );
            device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            device.cmd_dispatch(cb, scene.width.div_ceil(8), scene.height.div_ceil(8), 1);
        }
        memory(
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::AccessFlags::SHADER_WRITE,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_READ,
        );
        blit(target.warped.image, scene.color);
        memory(
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::ALL_COMMANDS,
            everything,
        );
        target.parity = 1 - target.parity;
        self.history = Some((camera, std::time::Instant::now()));
        Ok(())
    }
}

/// Before the pass `descriptor` begins on `cb`: warp the last scene if this
/// pass draws a frame of its size into a drawable.
pub(crate) fn before_pass(
    gpu: &'static Gpu,
    cb: vk::CommandBuffer,
    descriptor: &crate::encoder::RenderPassDescriptor,
) {
    let texture = descriptor.colors[0].texture;
    if texture.is_null() {
        return;
    }
    // SAFETY: only textures of this crate's are attached.
    let image = &unsafe { object::body_ref::<Texture>(texture) }.image;
    let (scene, camera, params) = {
        let mut state = state();
        if !state.drawables.contains(&image.image) {
            return;
        }
        state.frame_size = Some((image.width, image.height));
        let Some((scene, sighting)) = state.pending.take() else {
            return;
        };
        state.status.drawable_passes += 1;
        if (scene.width, scene.height) != (image.width, image.height) {
            return;
        }
        if control::requested() {
            let state = &mut *state;
            state
                .shown
                .retain(|(shown, _)| *shown != image.image && state.drawables.contains(shown));
            state.shown.push((image.image, sighting.camera));
        }
        if !enabled() || !appkit::screen::pointer_is_captured() {
            return;
        }
        let Some((yaw, pitch)) = state.calibration.gains() else {
            return;
        };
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
            // Filled by `Warp::record`, which keeps the frame before.
            history_right: [0.0; 4],
            history_back: [0.0; 4],
            history_offset: [0.0; 4],
            ahead: [0.0; 4],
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
        (scene, camera, params)
    };
    let mut warp = WARP.lock().unwrap_or_else(|e| e.into_inner());
    let warp = warp.get_or_insert_with(|| match Warp::new(gpu) {
        Ok(warp) => Some(warp),
        Err(reason) => {
            gpu::report_once(format!("Late warp off: {reason}"));
            None
        }
    });
    if let Some(warp) = warp.as_mut()
        && let Err(reason) = warp.record(cb, scene, camera, params)
    {
        gpu::report_once(format!("Late warp failed: {reason}"));
    }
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
