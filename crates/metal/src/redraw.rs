//! `ROSEMARY_TICK_FPS`: how many frames a second the program makes, for one
//! whose game goes wrong when its frames come faster. Between them its last
//! frame is drawn again, by the commands it was drawn with, from where the
//! mouse has turned the camera since, with the camera and the bodies in the
//! scene carried on as they moved between the program's last two frames.
//!
//! FIXME (ACCURACY): where things are carried to is a guess, up to one of the
//! program's frames ahead. What the program left out as out of view stays left
//! out, and what it computed for the frame, such as which lights reach which
//! part of the picture, is not computed again.
//!
//! The program's own frames are not shown as they come, which is out of step with
//! those between. What draws them again shows them all, at the display's rate.
//!
//! What the program commits in between is kept back until the frame is no longer
//! drawn again, or it would run ahead of drawing that belongs before it: when it
//! commits its next frame, or soon after that was due, in case it waits for
//! that. It is told its frame's work is done as soon as that is, since it may
//! wait for that before it goes on, if the device reads the frame from copies: a
//! buffer the program writes in place is copied for the frame.
//! What it writes next then comes to those with its next commit, behind what
//! puts them back as it left them, and what it writes to textures waits. Otherwise
//! it is told once that has been done.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use ash::vk;
use static_init::dynamic;

use crate::encoder::Submission;
use crate::gpu::Gpu;
use crate::latewarp::{CAMERA_BYTES, Camera, Mouse};
use crate::memory::Going;

#[dynamic]
static RATE: Option<f64> = std::env::var("ROSEMARY_TICK_FPS")
    .ok()
    .and_then(|value| rate(&value));

fn rate(value: &str) -> Option<f64> {
    value
        .trim()
        .parse()
        .ok()
        .filter(|rate: &f64| rate.is_finite() && *rate >= 1.0)
}

/// How far apart the program's own frames are to be, if it was asked.
pub(crate) fn interval() -> Option<Duration> {
    RATE.map(|rate| Duration::from_secs_f64(1.0 / rate))
}

/// `ROSEMARY_FRAME_GENERATION=1`: draw frames between the program's own just the same, at
/// whatever rate it makes those by itself.
///
/// None is guessed from two pictures, as other ways of this do: each is drawn from what
/// the program told of its last, so none is held back for the next and the HUD is whole.
/// It takes as long as a frame does, of time the device has to spare.
#[dynamic]
static GENERATES: bool = std::env::var("ROSEMARY_FRAME_GENERATION").is_ok_and(|value| value == "1");

pub(crate) fn on() -> bool {
    RATE.is_some() || *GENERATES
}

/// Whether to note where bodies are: for DLSS to know how they moved, too.
pub(crate) fn tracks() -> bool {
    on() || crate::dlss::requested() || crate::blur::on()
}

/// How far apart the program makes its frames, in seconds, when nothing holds it to a
/// rate, and when it began the last.
static MADE: Mutex<(f32, Option<Instant>)> = Mutex::new((0.016, None));

/// How far apart they may be for [`MADE`], and how much a new one counts.
const APART: std::ops::RangeInclusive<f32> = 0.001..=0.1;
const APART_EASING: f32 = 0.1;

fn note_made(began: Instant) {
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    let last = made.1.replace(began);
    let apart = last.map(|last| began.saturating_duration_since(last).as_secs_f32());
    if let Some(apart) = apart.filter(|apart| APART.contains(apart)) {
        made.0 += (apart - made.0) * APART_EASING;
    }
}

/// Whether there is room between the program's frames for another, at the display's rate.
fn has_room(apart: Duration, refresh: Option<Duration>) -> bool {
    refresh.is_none_or(|refresh| apart > refresh * 5 / 4)
}

/// The program answers a button or key only frames later: one may have begun before it
/// was given that, and it may leave it for the one after. So as not to have it wait for
/// those, they are let begin early for each, up to so many: a
/// game that goes wrong at more frames than it is held to would with more.
struct Early {
    /// How many frames are to begin early for the last button or key.
    asked: u8,
    /// And how many more once the view turned on: the last of a turn shows a frame later.
    turning: u8,
    /// How far the mouse was when the last frame began.
    mouse: [u32; 2],
    /// How many frames may begin early, as of when.
    left: f32,
    as_of: Option<Instant>,
}

const MOST_EARLY: f32 = 12.0;
const TO_ANSWER: u8 = 10;
const EARLY_PER_SECOND: f32 = 60.0;
/// No frame begins sooner than this after the last.
pub(crate) const SOONEST: Duration = Duration::from_millis(4);
/// Nor than this while the view turns: what is missing at the edge is as wide as it turns
/// in one.
const SOONEST_TURNING: Duration = Duration::from_millis(2);

static EARLY: (Mutex<Early>, Condvar) = (
    Mutex::new(Early {
        asked: 0,
        turning: 0,
        mouse: [0; 2],
        left: MOST_EARLY,
        as_of: None,
    }),
    Condvar::new(),
);

#[dynamic]
static ON_INPUT: bool = std::env::var("ROSEMARY_TICK_ON_INPUT").as_deref() != Ok("0");

impl Early {
    fn affords(&mut self, now: Instant) -> bool {
        let since = self.as_of.replace(now).map_or(0.0, |then| {
            now.saturating_duration_since(then).as_secs_f32()
        });
        self.left = (self.left + since * EARLY_PER_SECOND).min(MOST_EARLY);
        self.left >= 1.0
    }
}

/// A button or key went down or up.
pub(crate) fn pressed() {
    if on() && *ON_INPUT {
        EARLY.0.lock().unwrap_or_else(|e| e.into_inner()).asked = TO_ANSWER;
        EARLY.1.notify_all();
    }
}

/// Radians the view may turn past what the program last drew before it is to draw anew:
/// it draws nothing of what was outside, and a frame drawn again would show that missing.
const UNSEEN_TURN: f32 = 0.035;
/// Frames after the last such until all of a turn is drawn.
const TO_SETTLE: u8 = 2;

/// As many steps of the mouse turn it by that, or zero while that is not known.
static UNSEEN_STEPS: AtomicU32 = AtomicU32::new(0);

/// Frames begun since that was told: with some, no camera that the mouse turns was drawn of
/// late, as in a menu.
static UNTOLD: AtomicU32 = AtomicU32::new(0);

fn turned_unseen(from: [u32; 2]) -> bool {
    if !*ON_INPUT || UNTOLD.load(Ordering::Relaxed) > 8 {
        return false;
    }
    let most = UNSEEN_STEPS.load(Ordering::Relaxed) as f32;
    let [yaw, pitch] = steps(crate::latewarp::odometer(), from);
    most > 0.0 && yaw.hypot(pitch) > most
}

/// The mouse moved and turns the view.
pub(crate) fn mouse_moved() {
    if !on() || !*ON_INPUT || UNSEEN_STEPS.load(Ordering::Relaxed) == 0 {
        return;
    }
    let early = EARLY.0.lock().unwrap_or_else(|e| e.into_inner());
    if turned_unseen(early.mouse) {
        EARLY.1.notify_all();
    }
}

/// When in one of the program's frames the server is heard from.
///
/// A server sends as steadily as the program makes frames, and the program looks at
/// what came once a frame: out of step, all of it would wait for half of one.
struct Beat {
    /// The middle of where on a circle, a frame round, datagrams came of late, and
    /// how many that is of.
    middle: [f64; 2],
    heard: f64,
}

/// How much less one counts than the next.
const BEAT_DECAY: f64 = 0.99;
/// What came less together than this has no beat.
const LEAST_BEAT: f64 = 0.5;
/// A frame begins this long after the beat, for most to have come by then. The ping
/// Roblox shows was least from 2 to 4 ms, and at most half as much again from 6 on.
const BEAT_AFTER: Duration = Duration::from_micros(2500);
/// A frame begins no more than this sooner or later for it.
const BEAT_STEP: Duration = Duration::from_micros(500);

static BEAT: Mutex<Beat> = Mutex::new(Beat {
    middle: [0.0; 2],
    heard: 0.0,
});

#[dynamic]
static ON_SERVER: bool = std::env::var("ROSEMARY_TICK_ON_SERVER").as_deref() != Ok("0");

impl Beat {
    fn hear(&mut self, at: f64) {
        let (sin, cos) = (at * std::f64::consts::TAU).sin_cos();
        self.middle[0] = self.middle[0] * BEAT_DECAY + cos;
        self.middle[1] = self.middle[1] * BEAT_DECAY + sin;
        self.heard = self.heard * BEAT_DECAY + 1.0;
    }

    /// How much later than `at` is `after` the beat, in frames, or sooner.
    fn off(&self, at: f64, after: f64) -> Option<f64> {
        let [cos, sin] = self.middle;
        let beats = self.heard > 40.0 && cos.hypot(sin) > LEAST_BEAT * self.heard;
        let off = sin.atan2(cos) / std::f64::consts::TAU + after - at;
        beats.then(|| off - off.round())
    }
}

/// `at` in frames of `interval` since some time of old.
fn in_frames(at: Instant, interval: Duration) -> f64 {
    #[dynamic]
    static ORIGIN: Instant = Instant::now();
    at.saturating_duration_since(*ORIGIN).as_secs_f64() / interval.as_secs_f64()
}

/// When the program's next frame begins, `due` by itself, to be in step with the
/// server.
pub(crate) fn in_step(due: Instant, interval: Duration) -> Instant {
    if !*ON_SERVER {
        return due;
    }
    static LISTENING: std::sync::Once = std::sync::Once::new();
    LISTENING.call_once(|| {
        let _ = darwin::net::socket::HEARD.set(|| {
            if let Some(interval) = self::interval() {
                let at = in_frames(Instant::now(), interval);
                BEAT.lock().unwrap_or_else(|e| e.into_inner()).hear(at);
            }
        });
    });
    let after = BEAT_AFTER.as_secs_f64() / interval.as_secs_f64();
    let beat = BEAT.lock().unwrap_or_else(|e| e.into_inner());
    let Some(off) = beat.off(in_frames(due, interval), after) else {
        return due;
    };
    let most = BEAT_STEP.as_secs_f64();
    let off = (off * interval.as_secs_f64()).clamp(-most, most);
    match off < 0.0 {
        true => due - Duration::from_secs_f64(-off),
        false => due + Duration::from_secs_f64(off),
    }
}

/// Wait until `due`, when the program's next frame begins, or for a button or
/// key, but until `soonest` at least.
pub(crate) fn wait_until(due: Instant, soonest: Instant) {
    let mut early = EARLY.0.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let now = Instant::now();
        let turned = turned_unseen(early.mouse);
        let hurried = early.asked > 0 && early.affords(now);
        if now >= due {
            // The program may have begun this before it was given what came.
            if !hurried {
                early.asked = 0;
            }
            early.turning = if turned { TO_SETTLE } else { 0 };
            break;
        }
        let turning = turned || early.turning > 0;
        let soonest = match turning {
            true => soonest - (SOONEST - SOONEST_TURNING),
            false => soonest,
        };
        if (hurried || turning) && now >= soonest {
            // A turn is over soon, and is not counted: all of it is to be seen.
            early.turning = match turned {
                true => TO_SETTLE,
                false => early.turning.saturating_sub(1),
            };
            if hurried {
                early.left -= 1.0;
                early.asked -= 1;
            }
            crate::latewarp::note_early();
            break;
        }
        let until = match hurried || turning {
            true => soonest.min(due),
            false => due,
        };
        early = EARLY
            .1
            .wait_timeout(early, until.saturating_duration_since(now))
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    early.mouse = crate::latewarp::odometer();
    UNTOLD.fetch_add(1, Ordering::Relaxed);
}

/// Queries of a command buffer's timestamps for a frame drawn again: when it
/// began, when its scene was drawn, and when all of it was.
pub(crate) const TIMES: std::ops::Range<u32> = 2..5;

/// How much of a buffer from a camera on may hold more of the same camera.
const BLOCK_BYTES: usize = 1024;

/// Memory a frame's commands read a camera from, as the program wrote it and
/// as the device reads it, which may be a copy.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Block {
    at: usize,
    length: usize,
    buffer: vk::Buffer,
    offset: u64,
    /// The device reads a copy, which what the program writes next only comes
    /// to with its next commit.
    copied: bool,
}

impl Block {
    /// What may be a camera at `at`, `length` bytes from the end of its buffer,
    /// which the device reads at `offset` of `buffer`.
    ///
    /// # Safety
    /// `length` bytes at `at` must stay mapped while the frame is held.
    pub(crate) unsafe fn camera_at(
        at: *mut u8,
        length: usize,
        (buffer, offset): (vk::Buffer, u64),
        copied: bool,
    ) -> Option<Self> {
        let length = length.min(BLOCK_BYTES) & !3;
        (length >= CAMERA_BYTES && at.cast::<f32>().is_aligned()).then_some(Self {
            at: at as usize,
            length,
            buffer,
            offset,
            copied,
        })
    }

    /// As [`Self::camera_at`], for what may be bodies' places.
    ///
    /// # Safety
    /// As there.
    pub(crate) unsafe fn bodies_at(
        at: *mut u8,
        length: usize,
        (buffer, offset): (vk::Buffer, u64),
        copied: bool,
    ) -> Option<Self> {
        let length = length.min(PLACES_BYTES) & !3;
        (length >= PLACE_FLOATS * 4 && at.cast::<f32>().is_aligned()).then_some(Self {
            at: at as usize,
            length,
            buffer,
            offset,
            copied,
        })
    }

    /// As [`Self::camera_at`], for what may be bones.
    ///
    /// # Safety
    /// As there.
    pub(crate) unsafe fn bones_at(
        at: *mut u8,
        length: usize,
        device: (vk::Buffer, u64),
        copied: bool,
    ) -> Option<Self> {
        // SAFETY: the caller's.
        unsafe { Self::bodies_at(at, length.min(BONES_BYTES), device, copied) }
    }

    fn floats(&self) -> &[f32] {
        // SAFETY: mapped, aligned memory of this length, as `at` was promised.
        unsafe { std::slice::from_raw_parts(self.at as *const f32, self.length / 4) }
    }

    fn camera(&self) -> Option<Camera> {
        let bytes = self.floats()[..CAMERA_BYTES / 4]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        Camera::recognize(&bytes)
    }
}

/// A command buffer that writes cameras where the device reads them.
struct Writer {
    gpu: &'static Gpu,
    pool: vk::CommandPool,
    commands: vk::CommandBuffer,
    fence: vk::Fence,
    /// The frame's, or null.
    times: vk::QueryPool,
    /// Pools of queries the frame counts samples with, each time anew.
    counts: Vec<vk::QueryPool>,
    /// See [`crate::profile::Profile::again`].
    timed: Option<(vk::QueryPool, Vec<u32>)>,
}

impl Writer {
    fn new(
        gpu: &'static Gpu,
        times: vk::QueryPool,
        counts: Vec<vk::QueryPool>,
        timed: Option<(vk::QueryPool, Vec<u32>)>,
    ) -> Result<Self, vk::Result> {
        let device = &gpu.device;
        let pool = vk::CommandPoolCreateInfo::default()
            .queue_family_index(gpu.queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: well-formed create infos on this live device.
        unsafe {
            let fence = device.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let pool = device
                .create_command_pool(&pool, None)
                .inspect_err(|_| device.destroy_fence(fence, None))?;
            let allocate = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .command_buffer_count(1);
            match device.allocate_command_buffers(&allocate) {
                Ok(commands) => Ok(Self {
                    gpu,
                    pool,
                    commands: commands[0],
                    fence,
                    times,
                    counts,
                    timed,
                }),
                Err(error) => {
                    device.destroy_command_pool(pool, None);
                    device.destroy_fence(fence, None);
                    Err(error)
                }
            }
        }
    }

    /// Record `floats` over each block, ahead of whatever is submitted next.
    /// What it recorded before must be done.
    fn write<'a>(
        &self,
        blocks: impl Iterator<Item = (&'a Block, Vec<f32>)>,
    ) -> Result<(), vk::Result> {
        let device = &self.gpu.device;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: a command buffer of this writer's own, which is not pending;
        // the frame's own command buffer holds the buffers written.
        unsafe {
            device.begin_command_buffer(self.commands, &begin)?;
            crate::compute_pass::barrier(device, self.commands);
            for (block, floats) in blocks {
                let bytes = std::slice::from_raw_parts(
                    floats.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(floats.as_slice()),
                );
                device.cmd_update_buffer(self.commands, block.buffer, block.offset, bytes);
            }
            crate::compute_pass::barrier(device, self.commands);
            // The device may read the very memory the program does.
            let host = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            device.cmd_pipeline_barrier(
                self.commands,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &host,
                &[],
                &[],
            );
            for pool in &self.counts {
                let all = crate::gpu::OCCLUSION_QUERIES;
                device.cmd_reset_query_pool(self.commands, *pool, 0, all);
            }
            if let Some((pool, slots)) = &self.timed {
                for slot in slots {
                    device.cmd_reset_query_pool(self.commands, *pool, *slot, 2);
                }
            }
            if self.times != vk::QueryPool::null() {
                let count = TIMES.end - TIMES.start;
                device.cmd_reset_query_pool(self.commands, self.times, TIMES.start, count);
                let done = vk::PipelineStageFlags::BOTTOM_OF_PIPE;
                device.cmd_write_timestamp(self.commands, done, self.times, TIMES.start);
            }
            device.end_command_buffer(self.commands)
        }
    }

    /// Milliseconds the device took for the frame's scene, and for the rest,
    /// once it is done.
    fn took(&self) -> Option<[f32; 2]> {
        if self.times == vk::QueryPool::null() {
            return None;
        }
        let mut at = [0u64; 3];
        // SAFETY: the pool is the frame's own, which is not given back yet.
        unsafe {
            self.gpu.device.get_query_pool_results(
                self.times,
                TIMES.start,
                &mut at,
                vk::QueryResultFlags::TYPE_64,
            )
        }
        .ok()?;
        let bits = self.gpu.timestamp_valid_bits();
        let ms = |from, to| {
            let ticks = crate::encoder::timestamp_delta(from, to, bits);
            (ticks as f64 * self.gpu.timestamp_period() / 1e6) as f32
        };
        Some([ms(at[0], at[1]), ms(at[1], at[2])])
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        // SAFETY: every submission with them has been waited for.
        unsafe {
            self.gpu.device.destroy_command_pool(self.pool, None);
            self.gpu.device.destroy_fence(self.fence, None);
        }
    }
}

/// `block` with every copy of the camera `from` in it replaced by `to`.
fn turned(block: &[f32], from: &Camera, to: &Camera) -> Vec<f32> {
    let mut out = block.to_vec();
    let (old_rows, new_rows) = (from.rows(), to.rows());
    // How far a row's distance may be from the one worked out here, which grows
    // with how far the camera is from the origin.
    let slack = 1e-5 * (100.0 + from.position.iter().map(|p| p.abs()).sum::<f32>());
    for (at, words) in block.as_chunks::<4>().0.iter().enumerate() {
        let same = |row: &&[f32; 4]| {
            (0..3).all(|i| (words[i] - row[i]).abs() < 2e-3) && (words[3] - row[3]).abs() < slack
        };
        // Kept relative, so a program's own rounding or offset survives.
        let (old, new) = match old_rows.iter().position(|row| same(&row)) {
            Some(row) if at < ROWS => (old_rows[row], new_rows[row]),
            _ if AXES.contains(&at) => (from.axis(at - AXES.start), to.axis(at - AXES.start)),
            _ => continue,
        };
        for i in 0..4 {
            out[at * 4 + i] = words[i] + (new[i] - old[i]);
        }
    }
    out
}

/// Its projections are in this many fours of floats. A row further on belongs to
/// what tells a place's lights, which were worked out for the camera as it was:
/// with that row turned and its others not, places find others' lights.
const ROWS: usize = 8;

/// Where the camera's own axes and position are, in fours of floats.
const AXES: std::ops::Range<usize> = 8..12;

/// Bodies' places in the world, as a frame gives them to its vertex shader: a
/// run of three rows of four floats each, the last of a row how far along it.
const PLACE_FLOATS: usize = 12;
/// Roblox draws many of a kind at once by a place for each, with its size, colour and
/// so on after it: so many floats in all, and at most 73 of them.
const INSTANCE_FLOATS: usize = 28;
/// The most of a buffer searched for them.
const PLACES_BYTES: usize = 73 * INSTANCE_FLOATS * 4;
/// Someone drawn by one such place bends by bones beside it, each a place of three rows
/// from there: so many at most.
const BONES_BYTES: usize = 72 * PLACE_FLOATS * 4;
/// The vertex slots of a frame's constants, of bodies' places and of their bones.
pub(crate) const MOVING_SLOTS: [usize; 3] = [0, 1, 10];
/// A body or camera that went further than this in one frame was put there.
const LEAP: f32 = 5.0;
/// A camera whose step changed by this much was put there, unless it goes on so.
const PUT: f32 = 1.0;
/// A body whose axes changed by more than this in one frame is another one.
const SPIN: f32 = 0.35;

/// The places `floats` begins with, each by where it is: one after another, or each at
/// the start of an instance.
fn places(floats: &[f32]) -> impl Iterator<Item = (usize, &Place)> {
    let place = |at: usize| floats.get(at..)?.first_chunk::<PLACE_FLOATS>();
    let placed =
        |place: &&Place| rigid(place) && position(place).iter().any(|along| along.abs() > 1.0);
    let next = |at: usize| place(at).filter(placed).is_some();
    let apart = match !next(PLACE_FLOATS) && next(INSTANCE_FLOATS) {
        true => INSTANCE_FLOATS,
        false => PLACE_FLOATS,
    };
    (0..)
        .step_by(apart)
        .map_while(move |at| Some((at, place(at).filter(placed)?)))
}

/// Each place in those of `blocks` that lie in `buffers`, once. A program that fills
/// one buffer in the middle of a frame goes on in another.
fn placed_in<'a>(
    buffers: &[vk::Buffer],
    blocks: impl Iterator<Item = &'a Block>,
) -> Vec<(Block, Place)> {
    // Runs may go on into one another.
    let mut found = BTreeMap::new();
    for block in blocks.filter(|block| buffers.contains(&block.buffer)) {
        for (at, place) in places(block.floats()) {
            let bytes = at * 4;
            let block = Block {
                at: block.at + bytes,
                length: PLACE_FLOATS * 4,
                offset: block.offset + bytes as u64,
                ..*block
            };
            found
                .entry((block.buffer, block.offset))
                .or_insert((block, *place));
        }
    }
    found.into_values().collect()
}

/// Whether its axes are as long as one and square to each other.
fn rigid(place: &Place) -> bool {
    let rows = place.as_chunks::<4>().0;
    let along = |a: usize, b: usize| (0..3).map(|i| rows[a][i] * rows[b][i]).sum::<f32>();
    place.iter().all(|value| value.is_finite())
        && (0..3).all(|row| (along(row, row) - 1.0).abs() < 0.02)
        && [(0, 1), (0, 2), (1, 2)]
            .iter()
            .all(|&(a, b)| along(a, b).abs() < 0.02)
}

/// The bones `floats` begins with.
fn bones(floats: &[f32]) -> Vec<Place> {
    let all = floats.as_chunks::<PLACE_FLOATS>().0;
    all.iter().copied().take_while(rigid).collect()
}

/// Bones that lie together in memory, and how each bends.
struct Bent {
    places: Vec<Place>,
    limbs: Vec<Limb>,
}

/// How `now` goes on from the bones a frame before, which were `was`: `None` if those are
/// someone else's. What someone wears bends with them, bone by bone.
fn bend(now: &[Place], was: &Bent, pace: f32, hurried: bool) -> Option<Vec<Limb>> {
    let apart = |(a, b): (&Place, &Place)| (length(minus(position(a), position(b))), spun(a, b));
    let same = now.len() == was.places.len()
        && now
            .iter()
            .zip(&was.places)
            .map(apart)
            .all(|(far, spun)| far < BONE_STEP && spun <= SPIN);
    if !same {
        return None;
    }
    if hurried {
        return Some(was.limbs.clone());
    }
    let still = ([0.0; 3], [0.0; 3], 0.0);
    let limb = |((now, then), limb): ((&Place, &Place), &Limb)| {
        let seen = Swing::between(now, then, still).map(Swing::default(), |v, _| v * pace);
        limb.next(seen)
    };
    let places = now.iter().zip(&was.places).zip(&was.limbs);
    Some(places.map(limb).collect())
}

/// Studs a bone may go in a frame beside the body it is in.
const BONE_STEP: f32 = 1.0;

type Vector = [f32; 3];
type Place = [f32; PLACE_FLOATS];

/// Bodies this near one another, and moving, are parts of one.
const REACH: f32 = 3.0;

fn position(place: &Place) -> Vector {
    [place[3], place[7], place[11]]
}

fn length(v: Vector) -> f32 {
    along(v, v).sqrt() as f32
}

/// How much the axes of `a` and `b` differ at most.
fn spun(a: &Place, b: &Place) -> f32 {
    let axes = (0..PLACE_FLOATS).filter(|at| at % 4 != 3);
    axes.map(|at| (a[at] - b[at]).abs()).fold(0.0, f32::max)
}

/// How a body goes on from where a frame has it.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
struct Motion {
    /// What it turns about.
    centre: Vector,
    went: Vector,
    /// Radians it goes on turning by, about the world's up, and those it did turn by.
    yaw: f32,
    seen_yaw: f32,
    /// It turns with the camera, so with the mouse and not on by itself.
    with_camera: bool,
    /// How far off the frame before had it when this one took over: where it
    /// was, and its yaw.
    off: Vector,
    yaw_off: f32,
    /// How fast it went another way than this, with what makes up for that and
    /// for `off` together: see [`Easing::glide`].
    off_rate: Vector,
    yaw_rate: f32,
    /// It is held before the camera, as a hand is in first person.
    held: bool,
    /// How it goes was read, not told from where it was.
    read: bool,
}

/// What is held is nearer to the camera than this, or turns as it does: an
/// effect round the edges of the view, and not who runs beside the camera.
const HELD: f32 = 6.0;

/// The frame before, for how things moved since: where they were, how each
/// went on from there, and how far on it is by now.
#[derive(Clone, Copy)]
struct Then<'a> {
    places: &'a [Place],
    motions: &'a [Motion],
    limbs: &'a [Limb],
    moment: Moment,
    /// [`SOON`] after that.
    soon: Moment,
}

/// How the camera moved since the frame before, and how far on from this one it
/// is by now.
#[derive(Clone, Copy)]
struct Seen {
    went: Vector,
    /// What makes how far things went that of a usual frame's time.
    pace: f32,
    /// The frame came too soon after the last to tell how things go.
    hurried: bool,
    yaw: f32,
    /// The camera then.
    was: Camera,
    moment: Moment,
    soon: Moment,
}

/// Turning by less than this in a frame does not tell what turns together.
const LEAST_TURN: f32 = 0.005;

/// Which way something faces about the world's up, by where its right points.
fn facing(right: Vector) -> f32 {
    (-right[2]).atan2(right[0])
}

/// How far `now` turned from `then` about the world's up.
fn turned_by(now: &Place, then: &Place) -> f32 {
    let row = |place: &Place, row: usize| [place[row * 4], place[row * 4 + 1], place[row * 4 + 2]];
    let turn = |a: usize, b: usize| along(row(now, a), row(then, b)) as f32;
    (turn(0, 2) - turn(2, 0)).atan2(turn(0, 0) + turn(2, 2))
}

fn median(mut of: Vec<f32>) -> f32 {
    of.sort_by(f32::total_cmp);
    of[of.len() / 2]
}

/// Places in order of how far along the first axis they are, to find those near
/// one without going through all: there may be thousands.
struct Sorted<'a> {
    places: &'a [Place],
    order: Vec<usize>,
}

impl<'a> Sorted<'a> {
    fn new(places: &'a [Place]) -> Self {
        Self::only(places, (0..places.len()).collect())
    }

    /// Of just some of them.
    fn only(places: &'a [Place], mut order: Vec<usize>) -> Self {
        order.sort_unstable_by(|&a, &b| places[a][3].total_cmp(&places[b][3]));
        Self { places, order }
    }

    /// Those no further than `far` from `at`.
    fn near(&self, at: Vector, far: f32) -> impl Iterator<Item = usize> + '_ {
        let first = self
            .order
            .partition_point(|&i| self.places[i][3] < at[0] - far);
        self.order[first..]
            .iter()
            .copied()
            .take_while(move |&i| self.places[i][3] <= at[0] + far)
            .filter(move |&i| length(minus(position(&self.places[i]), at)) <= far)
    }
}

/// The bodies among `now` that move, each by which places are its parts, when
/// `before` is where places were a frame ago.
///
/// All that moves close together goes the same way, as one body does with what
/// it wears. Its parts are too alike to follow one by one, and one that was
/// taken for another would come off it.
///
/// What is where it was may be `going` on all the same, by its place in `before`.
fn moving(
    now: &[Place],
    before: &Sorted,
    eye: Vector,
    going: impl Fn(usize) -> bool,
) -> Vec<Vec<usize>> {
    let still = |(index, place): (usize, &Place)| {
        // Less than anyone could see from where the camera is.
        let least = (UNSEEN_STEP * length(minus(position(place), eye))).max(1e-4);
        let same = |at: usize| spun(place, &before.places[at]) < least && !going(at);
        // Most are drawn in the order they were.
        before.places.get(index).is_some_and(|was| {
            length(minus(position(was), position(place))) <= least && same(index)
        }) || before.near(position(place), least).any(same)
    };
    let mut left: Vec<bool> = now.iter().enumerate().map(|at| !still(at)).collect();
    let sorted = Sorted::only(now, (0..now.len()).filter(|&at| left[at]).collect());
    let mut bodies = Vec::new();
    for first in 0..now.len() {
        if !std::mem::take(&mut left[first]) {
            continue;
        }
        let mut body = vec![first];
        let mut next = 0;
        while let Some(&part) = body.get(next) {
            let near = sorted.near(position(&now[part]), REACH);
            body.extend(near.filter(|&other| std::mem::take(&mut left[other])));
            next += 1;
        }
        bodies.push(body);
    }
    bodies
}

/// Which way a body went.
struct Way {
    /// Those of its parts that did, how far each, and what it was before.
    same: Vec<(usize, Vector, usize)>,
    went: Vector,
    centre: Vector,
    /// How far it goes and turns in a frame, where the program says so.
    goes: Option<(Vector, f32)>,
    /// Which body memory says it is.
    of: Option<u64>,
}

/// How far the `body` among `now` goes in `seconds` by what is `going`, if any of that is
/// a part of it: which may be a little further by now than it was drawn.
fn goes(
    now: &[Place],
    (of, body): (Option<u64>, &[usize]),
    going: &[Going],
    seconds: f32,
) -> Option<(Vector, f32)> {
    /// So many of its parts tell.
    const TELLING_PARTS: usize = 8;
    if going.is_empty() {
        return None;
    }
    let some = body.iter().step_by(body.len().div_ceil(TELLING_PARTS));
    let near: Vec<&Going> = some
        .filter_map(|&part| {
            let far = |going: &&Going| length(minus(going.at, position(&now[part])));
            let its = |going: &&Going| of.is_none_or(|of| going.body == of);
            let near = going
                .iter()
                .filter(its)
                .min_by(|a, b| far(a).total_cmp(&far(b)))?;
            let further = 1.5 * seconds * length(near.speed);
            (!near.sent && far(&near) < 0.05 + further).then_some(near)
        })
        .collect();
    (!near.is_empty()).then(|| {
        let speed = middle(near.iter().map(|going| going.speed));
        let turn = median(near.iter().map(|going| going.turn).collect());
        (speed.map(|v| v * seconds), turn * seconds)
    })
}

/// Which body memory says something is, if it does, and its parts.
type Body = (Option<u64>, Vec<usize>);

/// The `body` among `now` as the bodies it is, where what is `going` tells of more than
/// one: two who stand close move apart all the same. What is worn goes with the nearest.
/// A frame is `seconds` long.
fn apart(now: &[Place], body: Vec<usize>, going: &[Going], seconds: f32) -> Vec<Body> {
    /// So many of what goes tell how long ago it was drawn.
    const TELLING: usize = 32;
    let ends = |least: bool| -> Vector {
        std::array::from_fn(|axis| {
            let along = body.iter().map(|&part| position(&now[part])[axis]);
            match least {
                true => along.fold(f32::INFINITY, f32::min) - 1.0,
                false => along.fold(f32::NEG_INFINITY, f32::max) + 1.0,
            }
        })
    };
    let (first, last) = (ends(true), ends(false));
    let within = |v: Vector| (0..3).all(|axis| (first[axis]..=last[axis]).contains(&v[axis]));
    let among: Vec<&Going> = going.iter().filter(|going| within(going.at)).collect();
    if among.iter().all(|going| going.body == among[0].body) {
        return vec![(among.first().map(|going| going.body), body)];
    }
    // All of it went on since it was drawn, for as long: by how long most of it lies on
    // something that was.
    let was = |going: &Going, ago: f32| -> Vector {
        std::array::from_fn(|axis| going.at[axis] - going.speed[axis] * ago)
    };
    let telling = || among.iter().step_by(among.len().div_ceil(TELLING));
    let off = |ago: f32| -> f32 {
        let nearest = |at: Vector| {
            let far = body
                .iter()
                .map(|&part| length(minus(at, position(&now[part]))));
            far.fold(f32::INFINITY, f32::min)
        };
        telling().map(|going| nearest(was(going, ago))).sum()
    };
    let ago = (0..=6)
        .map(|quarter| quarter as f32 * 0.25 * seconds)
        .map(|ago| (off(ago), ago))
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map_or(0.0, |(_, ago)| ago);
    let were: Vec<(Vector, u64)> = among.iter().map(|g| (was(g, ago), g.body)).collect();
    let mut bodies: Vec<Body> = Vec::new();
    for part in body {
        let far = |(at, _): &&(Vector, u64)| length(minus(*at, position(&now[part])));
        let of = were.iter().min_by(|a, b| far(a).total_cmp(&far(b)));
        let of = of.map(|(_, body)| *body);
        match bodies.iter_mut().find(|(body, _)| *body == of) {
            Some((_, parts)) => parts.push(part),
            None => bodies.push((of, vec![part])),
        }
    }
    bodies
}

/// A step of this much of how far off it is, is some hundredths of a pixel.
const UNSEEN_STEP: f32 = 2e-5;

/// So many of a body's parts stand for all, or it would take too long.
const PARTS: usize = 64;
/// And so many of the ways one may have gone are tried.
const WAYS: usize = 12;

/// How the `body` among `now` moved: the way that puts most of its parts where
/// something like them was.
fn way(now: &[Place], body: &[usize], before: &Sorted, went: &[Motion]) -> Option<Way> {
    let few = |of: usize, most: usize| of.div_ceil(most).max(1);
    let parts = body.iter().step_by(few(body.len(), PARTS)).copied();
    // What `part` was if it went most like `by`, and how unlike it that is.
    let nearest = |part: usize, by: Vector| {
        let place = &now[part];
        before
            .near(minus(position(place), by), 1.0)
            .map(|then| {
                let was = &before.places[then];
                let gone = minus(position(place), position(was));
                (length(minus(gone, by)), spun(place, was), gone, then)
            })
            .filter(|(_, spun, ..)| *spun <= SPIN)
            .map(|(far, spun, gone, then)| (far + spun, gone, then))
            .min_by(|a, b| a.0.total_cmp(&b.0))
    };
    let judges: Vec<usize> = parts.clone().step_by(few(parts.len(), 32)).collect();
    let mut best = (f32::INFINITY, None);
    let mut consider = |by: Vector| {
        // Among others like it, it is the one that went the least far.
        let mut unlike = 0.01 * length(by);
        for &part in &judges {
            unlike += nearest(part, by).map_or(1.0, |(far, ..)| far.min(1.0));
            if unlike >= best.0 {
                return false;
            }
        }
        best = (unlike, Some(by));
        // Good enough to look no further.
        unlike < 0.005 * judges.len() as f32
    };
    // From all over it: what stands beside a body may be taken for part of it.
    let tried = parts.clone().step_by(few(parts.len(), 8));
    let ways = |part: usize| {
        let near = before.near(position(&now[part]), LEAP);
        near.filter(move |&then| spun(&now[part], &before.places[then]) <= SPIN)
    };
    // Most go on as something here did.
    let mut as_before: Vec<Vector> = Vec::new();
    for then in tried.clone().flat_map(ways) {
        if !as_before.contains(&went[then].went) {
            as_before.push(went[then].went);
        }
    }
    // Or else one of these went the way it may have by going least.
    let gone = |part: usize| {
        let mut gone: Vec<Vector> = ways(part)
            .map(|then| minus(position(&now[part]), position(&before.places[then])))
            .collect();
        gone.sort_unstable_by(|a, b| length(*a).total_cmp(&length(*b)));
        gone.truncate(WAYS);
        gone
    };
    let _ = as_before.into_iter().any(&mut consider) || tried.flat_map(gone).any(&mut consider);
    let by = best.1?;
    // Limbs swing about the rest of it, which the middle one goes with.
    let same: Vec<(usize, Vector, usize)> = parts
        .filter_map(|part| Some((part, nearest(part, by)?)))
        .filter(|(_, (far, ..))| *far < 1.0)
        .map(|(part, (_, gone, then))| (part, gone, then))
        .collect();
    // Like those that turned the least: more of who runs may be limbs than not.
    let mut steady: Vec<(f32, Vector)> = same
        .iter()
        .map(|&(part, gone, then)| (spun(&now[part], &before.places[then]), gone))
        .collect();
    steady.sort_by(|a, b| a.0.total_cmp(&b.0));
    if let Some(&(most, _)) = steady.get(steady.len() / 4) {
        steady.retain(|(spun, _)| *spun <= most + 0.01);
    }
    (!same.is_empty()).then(|| Way {
        went: middle(steady.iter().map(|(_, gone)| *gone)),
        centre: middle(same.iter().map(|&(part, ..)| position(&now[part]))),
        same,
        goes: None,
        of: None,
    })
}

/// How a body that went this `way` among `now` goes on.
fn motion(
    now: &[Place],
    way: &Way,
    before: Then,
    sorted: &Sorted,
    camera: Seen,
    followed: bool,
) -> Motion {
    let same: Vec<(&Place, usize)> = way
        .same
        .iter()
        .map(|&(part, _, then)| (&now[part], then))
        .collect();
    let one = same[0].1;
    let turns = same
        .iter()
        .map(|&(part, then)| turned_by(part, &before.places[then]));
    let yaw = median(turns.collect());
    let was = &before.motions[one];
    let (went, turned) = match camera.hurried {
        true => (was.went, was.yaw),
        false => (
            evened(way.went.map(|v| v * camera.pace), was.went),
            yaw * camera.pace,
        ),
    };
    // What stands by its speed and moves all the same is moved by something else.
    let read = way
        .goes
        .filter(|goes| was.read || length(goes.0) + goes.1.abs() > 0.0);
    let went = read.map_or(went, |goes| goes.0);
    // A game may set how something stands, and what is read is not how that turns.
    let alike = |turn: f32| (turn - turned).abs() < 0.5 * turn.abs().max(turned.abs());
    let turned = match read {
        Some((_, turn)) if alike(turn) => turn,
        _ => turned,
    };
    let turning = camera.yaw.abs() > LEAST_TURN;
    let turns_too = (yaw - camera.yaw).abs() < 0.25 * camera.yaw.abs();
    let mut motion = Motion {
        centre: way.centre,
        // Exactly as the camera, or it would shake before it.
        went: if followed { camera.went } else { went },
        yaw: turned,
        seen_yaw: yaw,
        with_camera: followed && turning && turns_too,
        held: false,
        read: read.is_some(),
        ..Motion::default()
    };
    // Held, it goes as the camera does, or stands before it if neither goes.
    let (then, now) = (&before.moment.from, &camera.moment.from);
    let from =
        |place: &Place, camera: &Camera| seen_by(camera, minus(position(place), camera.position));
    let near = length(minus(motion.centre, now.position)) < HELD;
    if !followed && (near || turning) {
        let strayed = middle(
            same.iter()
                .map(|(part, at)| minus(from(part, now), from(&before.places[*at], then))),
        );
        // How far it would have, had it stayed in the world.
        let left = middle(same.iter().map(|(_, at)| {
            let place = &before.places[*at];
            minus(from(place, now), from(place, then))
        }));
        // Brought up to the eye it moves before the camera too, but no more than
        // it does in the world.
        let still_held =
            before.motions[one].held && near && 0.5 * length(strayed) < length(way.went).max(0.1);
        motion.held = match length(left) > 0.02 {
            true => still_held || length(strayed) < 0.5 * length(left) && (near || turns_too),
            false => before.motions[one].held,
        };
    } else if !followed {
        motion.held = before.motions[one].held;
    }
    // Its parts are told by how they are held, not by where they went in the world.
    let same: Vec<(&Place, usize)> = match motion.held {
        true => same
            .iter()
            .filter_map(|&(part, _)| {
                let (then, _) = as_held(part, sorted, &camera.moment.from, &camera.was)?;
                Some((part, then))
            })
            .collect(),
        false => same,
    };
    if same.is_empty() {
        return motion;
    }
    // It goes on from where the frame before has it by now, and as fast.
    let swings: Vec<Swing> = same
        .iter()
        .map(|(part, _)| limb(part, way, &motion, camera, sorted, before.limbs).on)
        .collect();
    let off = |motion: &Motion, then: Moment, now: Moment| {
        let both = same.iter().zip(&swings).map(|(&(part, at), swing)| {
            let was = before.limbs[at].on.on(&before.places[at], then.ahead);
            let is = swing.on(part, now.ahead);
            (
                carried(&was, &before.motions[at], then),
                carried(&is, motion, now),
            )
        });
        let turns = both.clone().map(|(was, is)| turned_by(&was, &is));
        let off = middle(both.map(|(was, is)| minus(position(&was), position(&is))));
        (median(turns.collect()), off)
    };
    let (yaw_off, _) = off(&motion, before.moment, camera.moment);
    if yaw_off.abs() < MOST_TURN_EASED && !motion.held {
        let (soon, _) = off(&motion, before.soon, camera.soon);
        (motion.yaw_off, motion.yaw_rate) = (yaw_off, glide(yaw_off, soon, camera.moment.easing));
    }
    let (_, is) = off(&motion, before.moment, camera.moment);
    let (_, soon) = off(&motion, before.soon, camera.soon);
    let easing = match motion.held {
        true => QUICK_EASING,
        false => camera.moment.easing,
    };
    (motion.off, motion.off_rate) = eased(is, soon, easing);
    motion
}

/// The middle of `of` along each axis.
fn middle(of: impl Iterator<Item = Vector> + Clone) -> Vector {
    std::array::from_fn(|axis| median(of.clone().map(|v| v[axis]).collect()))
}

/// `place` as it stands before the camera `to`, had it stood so before `from`.
fn taken(place: &Place, from: &Camera, to: &Camera) -> Place {
    let along = |v: Vector| before(to, seen_by(from, v));
    let at = along(minus(position(place), from.position));
    let mut out = *place;
    for column in 0..3 {
        let axis = along([place[column], place[4 + column], place[8 + column]]);
        (0..3).for_each(|row| out[row * 4 + column] = axis[row]);
    }
    (0..3).for_each(|row| out[row * 4 + 3] = to.position[row] + at[row]);
    out
}

/// What `part`, held before the camera `now`, was `before`, when that was `was`: which
/// place, and where that would be now had it stayed as it was held.
fn as_held(part: &Place, before: &Sorted, now: &Camera, was: &Camera) -> Option<(usize, Place)> {
    before
        .near(position(&taken(part, now, was)), 1.0)
        .map(|then| (then, taken(&before.places[then], was, now)))
        .filter(|(_, then)| spun(part, then) <= SPIN)
        .map(|(then, place)| {
            let far = length(minus(position(part), position(&place))) + spun(part, &place);
            (far, then, place)
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, then, place)| (then, place))
}

/// `place` carried on by its body's `motion` to `moment`.
fn carried(place: &Place, motion: &Motion, moment: Moment) -> Place {
    if motion.held {
        let mut out = taken(place, &moment.from, &moment.to);
        for row in 0..3 {
            out[row * 4 + 3] += moment.quick.left(motion.off[row], motion.off_rate[row]);
        }
        return out;
    }
    let yaw = moment.off.left(motion.yaw_off, motion.yaw_rate)
        + match motion.with_camera {
            true => moment.camera_yaw,
            false => motion.yaw * moment.ahead,
        };
    let (s, c) = yaw.sin_cos();
    let mut out = *place;
    for column in 0..4 {
        let from = |row: usize| if column == 3 { motion.centre[row] } else { 0.0 };
        let (x, z) = (place[column] - from(0), place[8 + column] - from(2));
        out[column] = from(0) + c * x + s * z;
        out[8 + column] = from(2) + c * z - s * x;
    }
    for row in 0..3 {
        out[row * 4 + 3] += motion.went[row] * moment.ahead
            + moment.off.left(motion.off[row], motion.off_rate[row]);
    }
    out
}

/// How a limb moves beside its body: what is left of how it went in a frame
/// without how that did.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
struct Swing {
    /// What it turned about, as long as the radians it did.
    turn: Vector,
    went: Vector,
}

impl Swing {
    /// By which `now` came from `was`, when its body turned by `yaw` and `went` to be
    /// about `centre`.
    fn between(now: &Place, was: &Place, (centre, went, yaw): (Vector, Vector, f32)) -> Self {
        let from = minus(position(was), minus(centre, went));
        let along = about_up(from, yaw);
        let axis =
            |place: &Place, column: usize| [place[column], place[4 + column], place[8 + column]];
        let mut turn = [0.0; 3];
        for column in 0..3 {
            let (a, b) = (about_up(axis(was, column), yaw), axis(now, column));
            for (i, turn) in turn.iter_mut().enumerate() {
                let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                *turn += (a[j] * b[k] - a[k] * b[j]) / 2.0;
            }
        }
        let at = position(now);
        Self {
            turn,
            went: std::array::from_fn(|i| at[i] - centre[i] - along[i]),
        }
    }

    fn map(self, other: Self, of: impl Fn(f32, f32) -> f32) -> Self {
        Self {
            turn: std::array::from_fn(|i| of(self.turn[i], other.turn[i])),
            went: std::array::from_fn(|i| of(self.went[i], other.went[i])),
        }
    }

    fn size(self) -> f32 {
        length(self.turn) + length(self.went)
    }

    /// `place` having gone on so for `ahead` frames.
    fn on(self, place: &Place, ahead: f32) -> Place {
        let angle = length(self.turn);
        let mut out = *place;
        if angle > 0.0 {
            let axis = self.turn.map(|v| v / angle);
            let (sin, cos) = (angle * ahead).sin_cos();
            for column in 0..3 {
                let v = [place[column], place[4 + column], place[8 + column]];
                let level = along(axis, v) as f32 * (1.0 - cos);
                for i in 0..3 {
                    let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                    let cross = axis[j] * v[k] - axis[k] * v[j];
                    out[i * 4 + column] = v[i] * cos + cross * sin + axis[i] * level;
                }
            }
        }
        (0..3).for_each(|i| out[i * 4 + 3] += self.went[i] * ahead);
        out
    }
}

/// A limb's swing as it was seen, and what it goes on by: nothing where it did not
/// swing much the same the frame before, as it may be another that is taken for it.
#[derive(Clone, Copy, Default)]
struct Limb {
    seen: Swing,
    on: Swing,
}

/// A limb may swing this much more or less from one frame to the next.
const SWING_CHANGE: f32 = 0.15;

impl Limb {
    /// The limb a frame later, that was `seen` to swing so.
    fn next(&self, seen: Swing) -> Self {
        let was = self.seen;
        let change = seen.map(was, |a, b| a - b).size();
        let sure = change < SWING_CHANGE.max(seen.size().max(was.size()) / 2.0);
        Self {
            seen,
            // What it did over the last frame, and as it changed since.
            on: match sure && was != Swing::default() {
                true => seen.map(was, |a, b| a + (a - b) / 2.0),
                false => Swing::default(),
            },
        }
    }
}

/// How `part` moves beside its body, which went this `way` and has this `motion`.
fn limb(
    part: &Place,
    way: &Way,
    motion: &Motion,
    camera: Seen,
    before: &Sorted,
    limbs: &[Limb],
) -> Limb {
    let pace = camera.pace;
    if motion.held {
        // Beside the camera, as it is brought up to the eye, sways or kicks.
        let (now, was) = (&camera.moment.from, &camera.was);
        return as_held(part, before, now, was).map_or_else(Limb::default, |(then, place)| {
            let last = limbs[then];
            if camera.hurried {
                return last;
            }
            let seen = Swing::between(part, &place, ([0.0; 3], [0.0; 3], 0.0))
                .map(Swing::default(), |v, _| v * pace);
            let change = seen.map(last.seen, |a, b| a - b).size();
            Limb {
                seen,
                on: match change < 0.7 * seen.size().max(last.seen.size()) {
                    true => seen,
                    false => Swing::default(),
                },
            }
        });
    }
    let body = (way.centre, way.went, motion.seen_yaw);
    // Too soon after the last to tell how it swings: it goes on as it did.
    if camera.hurried {
        return before
            .near(minus(position(part), body.1), 1.0)
            .map(|then| {
                let was = &before.places[then];
                let far = length(minus(minus(position(part), body.1), position(was)));
                (far + spun(part, was), then)
            })
            .filter(|(unlike, _)| *unlike <= SPIN)
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map_or_else(Limb::default, |(_, then)| limbs[then]);
    }
    before
        .near(minus(position(part), body.1), 1.0)
        .filter(|&then| spun(part, &before.places[then]) <= SPIN)
        .map(|then| {
            let seen = Swing::between(part, &before.places[then], body)
                .map(Swing::default(), |v, _| v * pace);
            let was = limbs[then].seen;
            (seen.map(was, |a, b| a - b).size(), seen, then)
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map_or_else(Limb::default, |(_, seen, then)| limbs[then].next(seen))
}

/// What a command buffer that draws a frame has shown of it so far.
#[derive(Default)]
pub(crate) struct Drawing {
    /// Command buffers that can run again, in order. What was recorded between
    /// them is not: what it made stays as the program's own frame has it.
    pub(crate) runs: Vec<vk::CommandBuffer>,
    /// Whether the last of them is being recorded into.
    pub(crate) running: bool,
    /// The images they have made all of.
    pub(crate) drawn: Vec<vk::Image>,
    pub(crate) scene_timed: bool,
    cameras: Vec<Block>,
    /// By buffer and offset.
    bodies: crate::hash::FastMap<(vk::Buffer, u64), Block>,
    /// In the order they were drawn, which is much the same from frame to frame.
    bones: Vec<Block>,
    /// The scene's camera, how far the mouse was when it was set, and the
    /// drawable the frame goes into.
    pub(crate) frame: Option<(Camera, [u32; 2], vk::Image)>,
    /// `ROSEMARY_DLSS`: what that is told of the frame.
    pub(crate) told: Vec<Told>,
    /// How bodies moved in it, once that was asked for.
    pub(crate) movers: Option<Vec<Mover>>,
    /// Its commands made what the next frame uses, so they are not to run again.
    pub(crate) once: bool,
    /// `ROSEMARY_DLSS5`: which of the runs goes on from the scene once that is painted.
    pub(crate) painted: Option<(usize, crate::neural::Replay)>,
}

/// See [`crate::dlss::Told`], whose buffer the command buffer keeps.
pub(crate) struct Told {
    pub(crate) buffer: vk::Buffer,
    pub(crate) was: Option<Camera>,
    pub(crate) movers: Vec<Mover>,
}

/// What DLSS is told of a frame each time that is drawn: where the camera and bodies are
/// by then, and where they were in the picture shown before the frame.
struct Telling {
    block: Block,
    was: Option<Camera>,
    /// And how each goes on.
    movers: Vec<(Mover, Motion, Swing)>,
}

/// A frame as it was drawn last: its camera, and where bodies were by then that the
/// program had elsewhere.
struct Drawn {
    number: u64,
    at: Instant,
    camera: Camera,
    places: Vec<(Place, Place)>,
}

impl Telling {
    /// Of the frame of this `number`, as it is drawn at `moment` from `camera`.
    fn now(&self, number: u64, camera: &Camera, moment: Moment) -> Vec<f32> {
        /// Of the last frame, and of the one before, which may be drawn a last time after.
        static DRAWN: Mutex<[Option<Drawn>; 2]> = Mutex::new([None, None]);
        let place = |(mover, motion, swing): &(Mover, Motion, Swing)| {
            carried(&swing.on(&mover.now, moment.ahead), motion, moment)
        };
        let places: Vec<_> = self.movers.iter().map(|m| (m.0.now, place(m))).collect();
        let now = Instant::now();
        let mut drawn = DRAWN.lock().unwrap_or_else(|e| e.into_inner());
        let at = (number % 2) as usize;
        let before = drawn[1 - at].as_ref().filter(|b| b.number + 1 == number);
        let since = |drawn: Option<&Drawn>, then: fn(&Mover) -> Place, was: Option<Camera>| {
            let was_at = |place: Place| {
                let known = drawn.and_then(|d| d.places.iter().find(|(then, _)| *then == place));
                known.map_or(place, |(_, drawn)| *drawn)
            };
            let both = self.movers.iter().zip(&places);
            let movers: Vec<_> = both
                .map(|((mover, ..), (_, now))| Mover {
                    now: *now,
                    was: was_at(then(mover)),
                })
                .collect();
            let was = was.map(|was| drawn.map_or(was, |drawn| drawn.camera));
            let was = was.unwrap_or(*camera);
            let seconds = drawn.map_or(usual(), |drawn| now.saturating_duration_since(drawn.at));
            crate::dlss::told(camera, &was, &movers, seconds.as_secs_f32())
        };
        let mut told = since(before, |mover| mover.was, self.was);
        // What is painted goes on from what was last, also if that was this same frame.
        if crate::neural::requested() {
            let last = drawn[at].as_ref().filter(|last| last.number == number);
            let painted = match last {
                Some(_) => since(last, |mover| mover.now, Some(*camera)),
                None => told.clone(),
            };
            told.resize(crate::dlss::MOVED_BYTES / 4, 0.0);
            told.extend(painted);
        }
        drawn[at] = Some(Drawn {
            number,
            at: now,
            camera: *camera,
            places,
        });
        told
    }
}

/// The program's last frame, to tell how things move.
struct Before {
    number: u64,
    view: View,
    orbit: Orbit,
    turning: Turning,
    places: Vec<Place>,
    /// Of each of the places.
    motions: Vec<Motion>,
    limbs: Vec<Limb>,
    bent: Vec<Bent>,
    /// The cameras of the last while and when their frames began, the newest last.
    cameras: VecDeque<(Camera, Instant)>,
    /// For [`control::bodies`]: which body each is by memory, one of its parts, how many it
    /// has, and whether the camera follows it.
    seen: Vec<(Option<u64>, usize, usize, bool)>,
    every: Duration,
}

/// Seconds in which most of what a guess was wrong by is made up for.
///
/// A new frame is never quite where the last was carried to, and going there
/// at once would shake the picture at the program's own rate.
const EASING: f32 = 0.03;
/// What goes faster or slower all at once by more than this a second sets off or stops,
/// and does so for this long as far as is seen.
const SETS_OFF: f32 = 4.0;
const SETTING_OFF: Duration = Duration::from_millis(80);
/// As that, for what the program works out anew for every frame, and evenly: where the
/// camera points, how far it magnifies, and what is held before it.
const QUICK_EASING: f32 = 0.008;
/// Being wrong by more than this is not eased: it was put there.
const MOST_EASED: f32 = 3.0;
const MOST_TURN_EASED: f32 = 0.5;
const MOST_ZOOM_EASED: f32 = 0.1;
/// What turns the camera by itself by more than this in a frame does so at once.
const KICK: f32 = 0.01;
/// Nor does what goes another way by more than this a second go on as it did:
/// it stopped, or set off, and would slide.
const MOST_SPEED_EASED: f32 = 8.0;
/// How much later to look, to tell how fast things go.
const SOON: Duration = Duration::from_millis(2);

/// What goes with [`Easing::glide`] for what is `off` now, and by so much
/// [`SOON`], to begin as fast as that says.
fn glide(off: f32, soon: f32, easing: f32) -> f32 {
    (soon - off) / SOON.as_secs_f32() + off / easing
}

/// Where a frame is seen from, and how that goes on.
#[derive(Clone, Copy)]
struct View {
    camera: Camera,
    odometer: [u32; 2],
    /// Steps before that it has yet to turn by.
    unused: [f32; 2],
    /// See [`Orbit`].
    stands: [f32; 2],
    /// Radians of yaw and pitch per odometer step, if the mouse turns it.
    gains: Option<[f32; 2]>,
    /// Radians of yaw and pitch it turned by in a frame other than by the mouse, as
    /// by keys or a scene of its own, and what of that it goes on by.
    turned: [f32; 2],
    turns: [f32; 2],
    /// How much older its turn is, in frames, when a game eases it.
    turn_age: f32,
    /// How far the camera goes in a frame, but for its turning.
    moved: Vector,
    /// By which power of e it magnified in a frame, and does in the next.
    zoomed: f32,
    zooms: f32,
    zoom_off: f32,
    zoom_rate: f32,
    /// When the program began the frame.
    began: Instant,
    /// When it took over from the frame before, and how far off that was then:
    /// where it was, and its yaw and pitch.
    since: Instant,
    /// [`EASING`], or less of it where the program's frames come sooner and what it follows
    /// sets off, for that to be seen.
    easing: f32,
    /// When it last did.
    set_off: Option<Instant>,
    off: Vector,
    turn_off: [f32; 2],
    /// As [`Motion::off_rate`].
    off_rate: Vector,
    turn_rate: [f32; 2],
}

/// How much of what a guess was wrong by is still to be made up for.
#[derive(Clone, Copy)]
struct Easing {
    off: f32,
    /// Seconds since it was, by that much: with what is `off` by itself the speed of
    /// things would change at once, at the program's own rate.
    glide: f32,
}

impl Easing {
    fn after(seconds: f32, easing: f32) -> Self {
        let off = (-seconds / easing).exp();
        Self {
            off,
            glide: seconds * off,
        }
    }

    /// What is left of being `off`, going on at this `rate`: see [`glide`].
    fn left(self, off: f32, rate: f32) -> f32 {
        off * self.off + rate * self.glide
    }
}

/// How far on from a frame it is.
#[derive(Clone, Copy)]
struct Moment {
    /// In frames.
    ahead: f32,
    /// As [`View::easing`], and by that.
    easing: f32,
    off: Easing,
    /// By [`QUICK_EASING`].
    quick: Easing,
    /// How far the camera has turned about the world's up.
    camera_yaw: f32,
    /// The camera as the program had it, and as it is.
    from: Camera,
    to: Camera,
}

/// Where `v` points for `camera`: right, up and back.
fn seen_by(camera: &Camera, v: Vector) -> Vector {
    [camera.right, camera.up, camera.back].map(|axis| along(v, axis) as f32)
}

/// What `v`, as [`seen_by`] `camera`, is in the world.
fn before(camera: &Camera, v: Vector) -> Vector {
    std::array::from_fn(|i| camera.right[i] * v[0] + camera.up[i] * v[1] + camera.back[i] * v[2])
}

impl View {
    /// How far on it is at `now`.
    ///
    /// That is told from when the program began the frame, which it does evenly,
    /// and not from when it was done, which it is sooner or later. It takes
    /// about a quarter of a frame to be, so then it is as the program made it.
    fn at(&self, now: Instant, mouse: &Mouse) -> (Camera, Moment) {
        let usual = usual().as_secs_f32();
        let since = now.saturating_duration_since(self.began).as_secs_f32();
        let ahead = since / usual - 0.25;
        let eased = now.saturating_duration_since(self.since).as_secs_f32();
        let mut moment = Moment {
            ahead: ahead.clamp(-0.5, 1.75),
            easing: self.easing,
            off: Easing::after(eased, self.easing),
            quick: Easing::after(eased, QUICK_EASING),
            camera_yaw: 0.0,
            from: self.camera,
            to: self.camera,
        };
        let camera = self.camera_at(moment, mouse);
        moment.to = camera;
        moment.camera_yaw =
            crate::latewarp::wrap_angle(facing(camera.right) - facing(self.camera.right));
        (camera, moment)
    }

    /// The camera at `moment`, as the mouse has turned it by now.
    fn camera_at(&self, moment: Moment, mouse: &Mouse) -> Camera {
        let mut camera = self.camera;
        let [yaw, pitch] = std::array::from_fn(|axis| {
            let since = mouse.reading[axis].wrapping_sub(self.odometer[axis]) as i32 as f32;
            self.gains.map_or(0.0, |gains| {
                gains[axis] * (since + mouse.behind[axis] + self.unused[axis])
            }) + self.turns[axis] * (moment.ahead + self.turn_age)
                + moment.quick.left(self.turn_off[axis], self.turn_rate[axis])
        });
        if [yaw, pitch] != [0.0; 2] {
            let [back, right] = self.stands;
            camera = camera.turned(yaw, pitch, back);
            for (i, position) in camera.position.iter_mut().enumerate() {
                *position += right * (camera.right[i] - self.camera.right[i]);
            }
        }
        for (i, position) in camera.position.iter_mut().enumerate() {
            *position +=
                self.moved[i] * moment.ahead + moment.off.left(self.off[i], self.off_rate[i]);
        }
        let zoom = self.zooms * moment.ahead + moment.quick.left(self.zoom_off, self.zoom_rate);
        (camera.fx, camera.fy) = (camera.fx * zoom.exp(), camera.fy * zoom.exp());
        camera
    }

    /// Take over at `now` from `before`, from where that has the camera and as
    /// fast as it goes there.
    fn take_over(&mut self, before: &View, now: Instant, mouse: &Mouse, kicked: bool) {
        self.since = now;
        let was = [now, now + SOON].map(|then| before.at(then, mouse).0);
        let [off, soon] = [0, 1].map(|i| {
            let is = self.at(now + SOON * i as u32, mouse).0;
            [
                crate::latewarp::wrap_angle(was[i].yaw() - is.yaw()),
                was[i].pitch() - is.pitch(),
            ]
        });
        if !kicked && off.iter().all(|off| off.abs() < MOST_TURN_EASED) {
            self.turn_off = off;
            self.turn_rate = std::array::from_fn(|axis| glide(off[axis], soon[axis], QUICK_EASING));
        }
        let [off, soon] = [0, 1].map(|i| {
            let is = self.at(now + SOON * i as u32, mouse).0;
            minus(was[i].position, is.position)
        });
        (self.off, self.off_rate) = eased(off, soon, self.easing);
        let [off, soon] = [0, 1].map(|i| {
            let is = self.at(now + SOON * i as u32, mouse).0;
            (was[i].fy / is.fy).ln()
        });
        // A sight that is there at once is not eased.
        if off.abs() < MOST_ZOOM_EASED {
            (self.zoom_off, self.zoom_rate) = (off, glide(off, soon, QUICK_EASING));
        }
    }
}

/// What to ease of being `off` by this much, and by so much [`SOON`].
fn eased(off: Vector, soon: Vector, easing: f32) -> (Vector, Vector) {
    if length(off) >= MOST_EASED {
        return ([0.0; 3], [0.0; 3]);
    }
    let soon = match length(minus(soon, off)) < MOST_SPEED_EASED * SOON.as_secs_f32() {
        true => soon,
        false => off,
    };
    (off, std::array::from_fn(|i| glide(off[i], soon[i], easing)))
}

/// `now`, evened out with what it was `before` unless that is quite another
/// way: how far things go in a frame wavers with how the program steps them.
fn evened(now: Vector, before: Vector) -> Vector {
    match length(minus(now, before)) < 0.5 * length(now) {
        true => std::array::from_fn(|i| before[i] + (now[i] - before[i]) * 0.3),
        false => now,
    }
}

/// `v` turned by `yaw` about the world's up.
fn about_up(v: Vector, yaw: f32) -> Vector {
    let (s, c) = yaw.sin_cos();
    [c * v[0] + s * v[2], v[1], c * v[2] - s * v[0]]
}

fn minus(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|i| a[i] - b[i])
}

fn along(a: Vector, b: Vector) -> f64 {
    (0..3).map(|i| f64::from(a[i]) * f64::from(b[i])).sum()
}

/// How the camera changed from one frame to the next.
#[derive(Clone, Copy)]
struct Step {
    position: Vector,
    back: Vector,
    right: Vector,
}

/// Where the camera stands from what it orbits: so far back, and so far right.
///
/// That is seen from the body that is drawn there, once it has stayed put
/// before a turning camera: others only pass before it. With none, as in first
/// person, what it orbits moves much as it did a frame ago, so how the camera's
/// step differs from its last is what its turning did. That is fitted over
/// recent frames, forgetting old ones.
#[derive(Clone, Copy, Default)]
struct Orbit {
    /// Where the body that may be orbited was last, and how the camera stood.
    body: Option<(Vector, [f32; 2])>,
    unseen: u32,
    /// How far turning would have swept past something as far off as it, and
    /// how far it did go by, both squared and summed; and how far it went.
    swept: f32,
    ran: f32,
    strayed: f32,
    /// It is what the camera orbits.
    sure: bool,
    last: Option<Step>,
    back_back: f64,
    right_right: f64,
    back_right: f64,
    back_moved: f64,
    right_moved: f64,
    moved_moved: f64,
}

/// Turning differently by less than this says nothing yet of the orbit.
const LEAST_SWING: f64 = 1e-5;
const ORBIT_DECAY: f64 = 0.97;
const FARTHEST: f64 = 100.0;

/// Frames without the body the camera orbits before it is taken to be gone.
const UNSEEN: u32 = 3;
/// Sweeping this far, squared, tells whether a body stays before the camera.
const TELLING: f32 = 0.25;

/// How far back and right of a body at `centre` the camera stands, if it may be
/// what it orbits: it looks just over that, or past its shoulder. What is
/// nearer is held before a camera in first person.
fn orbits(camera: &Camera, centre: Vector) -> Option<[f32; 2]> {
    let from = minus(camera.position, centre);
    let level = camera.back[0] * camera.back[0] + camera.back[2] * camera.back[2];
    if level < 0.05 {
        return None;
    }
    let back = (from[0] * camera.back[0] + from[2] * camera.back[2]) / level;
    let right = along(from, camera.right) as f32;
    let over = from[1] - back * camera.back[1];
    ((3.0..100.0).contains(&back) && right.abs() < 3.0 && (-1.0..4.0).contains(&over))
        .then_some([back, right])
}

impl Orbit {
    /// Look for what `camera`, which has just taken this `step`, orbits among
    /// bodies by their centres and how each went, and say which it is once that
    /// is sure.
    /// A frame that came too soon after the last may show nobody move.
    fn see(
        &mut self,
        camera: &Camera,
        step: Step,
        bodies: &[(Vector, Vector)],
        hurried: bool,
    ) -> Option<usize> {
        let near = |centre: &Vector| match self.body {
            Some((was, _)) => length(minus(*centre, was)),
            None => 0.0,
        };
        // The same one as before, or else the nearest to the camera.
        let seen = bodies
            .iter()
            .enumerate()
            .filter(|(_, (centre, _))| near(centre) <= LEAP)
            .filter_map(|(i, body)| Some((i, *body, orbits(camera, body.0)?)))
            .min_by(|a, b| {
                (near(&a.1.0), a.2[0])
                    .partial_cmp(&(near(&b.1.0), b.2[0]))
                    .unwrap()
            });
        let Some((body, (centre, went), at)) = seen else {
            self.unseen += u32::from(!hurried);
            if self.unseen >= UNSEEN {
                self.lose();
            }
            return None;
        };
        self.unseen = 0;
        let Some((_, was)) = self.body else {
            self.body = Some((centre, at));
            return None;
        };
        // The camera goes as it does, but for swinging about it. Up and down a
        // body sways as it runs, which the camera need not.
        let swung: Vector = std::array::from_fn(|i| was[0] * step.back[i] + was[1] * step.right[i]);
        let level = |v: Vector| v[0] * v[0] + v[2] * v[2];
        let strayed = level(minus(minus(step.position, swung), went));
        self.swept = self.swept * 0.98 + level(swung);
        self.ran = self.ran * 0.98 + level(went);
        self.strayed = self.strayed * 0.98 + strayed;
        // Who runs along beside the camera is only told from it by swinging.
        let all = self.swept + self.ran;
        self.sure = match self.sure {
            true => all < TELLING || self.strayed < 0.25 * all,
            false => self.swept > TELLING && self.strayed < 0.15 * self.swept + 0.02 * self.ran,
        };
        if !self.sure && all > TELLING && self.strayed > 0.5 * all {
            self.lose();
            return None;
        }
        // A body sways as it runs; a camera pulled in or out goes further.
        let further = (at[0] - was[0]).hypot(at[1] - was[1]);
        let by = if further < 1.5 { 0.3 } else { 1.0 };
        let stands = std::array::from_fn(|i| was[i] + (at[i] - was[i]) * by);
        self.body = Some((centre, stands));
        self.sure.then_some(body)
    }

    fn lose(&mut self) {
        (self.body, self.unseen, self.sure) = (None, 0, false);
        (self.swept, self.ran, self.strayed) = (0.0, 0.0, 0.0);
    }

    fn learn(&mut self, step: Step) {
        let Some(last) = self.last.replace(step) else {
            return;
        };
        let moved = minus(step.position, last.position);
        if along(moved, moved).sqrt() > f64::from(LEAP) {
            return;
        }
        let (back, right) = (minus(step.back, last.back), minus(step.right, last.right));
        // Not turning says nothing, and is no reason to forget.
        if along(back, back) < 1e-6 {
            return;
        }
        for (sum, sample) in [
            (&mut self.back_back, along(back, back)),
            (&mut self.right_right, along(right, right)),
            (&mut self.back_right, along(back, right)),
            (&mut self.back_moved, along(back, moved)),
            (&mut self.right_moved, along(right, moved)),
            (&mut self.moved_moved, along(moved, moved)),
        ] {
            *sum = *sum * ORBIT_DECAY + sample;
        }
    }

    fn stands(&self) -> [f32; 2] {
        if let Some((_, stands)) = self.body.filter(|_| self.sure) {
            return stands;
        }
        let area = self.back_back * self.right_right - self.back_right * self.back_right;
        if self.back_back < LEAST_SWING || area < 0.1 * self.back_back * self.right_right {
            return [0.0; 2];
        }
        let back = (self.back_moved * self.right_right - self.right_moved * self.back_right) / area;
        let right = (self.right_moved * self.back_back - self.back_moved * self.back_right) / area;
        // In first person the camera goes its own way, whatever it turns.
        let told = back * self.back_moved + right * self.right_moved;
        if told < 0.7 * self.moved_moved {
            return [0.0; 2];
        }
        [back, right].map(|by| by.clamp(-FARTHEST, FARTHEST) as f32)
    }
}

/// How the program turns its camera by the mouse.
///
/// Roblox turns it by as many radians for every step it was given, all of them at
/// once and none of it eased: by those it was given for the frame, or by those for the
/// frame before, which it had not come to yet. A game may have it turn by less all at
/// once, as while it aims, so what a step turns it by is what the last frames agree
/// on. A frame begun early may have come to only some of what it was given.
#[derive(Clone, Default)]
struct Turning {
    /// How far the mouse was for the last frames, the newest last.
    given: VecDeque<[u32; 2]>,
    /// What they turned by.
    turned: VecDeque<[f32; 2]>,
    /// It turns by what it was given for the frame before.
    late: bool,
    gains: Option<[f32; 2]>,
    /// How far the mouse was where the camera had been turned to.
    used: [u32; 2],
    /// How often of late it had not turned by what it was given a while before, from 0 to
    /// 1, and whether that is because a game eases it: then the mouse does not tell where it
    /// is by now.
    unlike: f32,
    eased: bool,
    /// How far it turned over the last while, and the mouse moved, in radians and steps: what
    /// one turns it by, near enough, also where a game eases it.
    far: [f32; 2],
    /// Where the mouse was for the frames of the last while, the newest last.
    lately: VecDeque<(Instant, [u32; 2])>,
}

/// So many frames are kept, to agree.
const TURNS: usize = 6;
/// Fewer steps than this do not tell what one turns it by.
const TELLING_STEPS: f32 = 128.0;
/// Turning by less than this, in radians, is none.
const NO_TURN: f32 = 2e-4;

fn steps(now: [u32; 2], then: [u32; 2]) -> [f32; 2] {
    std::array::from_fn(|axis| now[axis].wrapping_sub(then[axis]) as i32 as f32)
}

/// A camera later than this behind the mouse is eased: Roblox's own was 36 ms late at 60
/// frames a second, and one that is eased 95.
const EASED: Duration = Duration::from_millis(60);

impl Turning {
    /// What a step turned it by about `axis` in most of the last frames, and how many
    /// agree on that within `by`, had it turned by what it was given then or before.
    fn agreed(&self, axis: usize, late: bool, by: f32) -> Option<(f32, usize)> {
        // Those given are one more, and one more still for the frame before.
        let last = self.given.len().checked_sub(1)?;
        let told: Vec<f32> = (0..self.turned.len())
            .filter_map(|ago| {
                let at = last.checked_sub(ago + usize::from(late))?;
                let gave = steps(self.given[at], self.given[at.checked_sub(1)?])[axis];
                let turned = self.turned[self.turned.len() - 1 - ago][axis];
                (gave.abs() >= TELLING_STEPS).then(|| turned / gave)
            })
            .collect();
        // What most agree on, or the newest such.
        let mut most = None;
        for &gain in told.iter().filter(|gain| **gain != 0.0) {
            let like = |other: &&f32| (**other / gain - 1.0).abs() < by;
            let count = told.iter().filter(like).count();
            if count > most.map_or(1, |(_, count)| count) {
                most = Some((gain, count));
            }
        }
        most
    }

    /// The mouse, which was this far, does not turn the camera for now.
    fn rest(&mut self, given: [u32; 2]) {
        self.turned.clear();
        self.given.clear();
        self.given.push_back(given);
        self.used = given;
        self.lately.clear();
    }

    /// Tell whether a game eases it, of which [`Self::see`] said that `left` was not the
    /// mouse's doing.
    fn judge(&mut self, left: [f32; 2], began: Instant) {
        let Some(&given) = self.given.back() else {
            return;
        };
        self.lately.push_back((began, given));
        // With fewer of the program's frames in that time it is late by more.
        let long = EASED.max(usual() * 3);
        let old = |(at, _): &(Instant, _)| began.saturating_duration_since(*at) > long * 2;
        while self.lately.front().is_some_and(old) {
            self.lately.pop_front();
        }
        // By how far it turned sideways only: up and down it stops at a limit.
        let since = |then: [u32; 2]| steps(given, then)[0].abs();
        // Where the mouse was that long ago.
        let ago = |(at, _): &&(Instant, _)| began.saturating_duration_since(*at) >= long;
        let Some(&(_, then)) = self.lately.iter().rev().find(ago) else {
            return;
        };
        if since(then) < 2.0 * TELLING_STEPS {
            return;
        }
        let unlike = since(self.used) > since(then) || left[0].abs() > NO_TURN;
        self.unlike += (f32::from(unlike) - self.unlike) / 16.0;
        // A gun that kicks or is raised is unlike it for some frames, and no more.
        self.eased = self.unlike > if self.eased { 0.1 } else { 0.5 };
    }

    /// The camera `turned` by this many radians of yaw and pitch for a frame, for which
    /// the mouse had been `given` so far. `usual` is what a step turns it by over a
    /// longer while, and `readings` are how far the mouse was of late, the newest last.
    ///
    /// Says what of that was not the mouse's doing.
    fn see(
        &mut self,
        given: [u32; 2],
        turned: [f32; 2],
        usual: Option<[f32; 2]>,
        readings: &[[u32; 2]],
    ) -> [f32; 2] {
        self.given.push_back(given);
        self.turned.push_back(turned);
        if self.given.len() > TURNS + 2 {
            self.given.pop_front();
        }
        if self.turned.len() > TURNS {
            self.turned.pop_front();
        }
        let agree = |late: bool| -> usize {
            let of = |axis| self.agreed(axis, late, 0.02).map_or(0, |(_, count)| count);
            of(0) + of(1)
        };
        let (now, before) = (agree(false), agree(true));
        let (this, other) = if self.late {
            (before, now)
        } else {
            (now, before)
        };
        if other >= 3 && other > this {
            self.late = !self.late;
        }
        let was = self.gains.or(usual);
        let told: [Option<f32>; 2] = std::array::from_fn(|axis| {
            // Two frames may agree by chance, as when a gun kicks, so it takes one more
            // to go by another than it did; and it may be changing bit by bit.
            let least = if self.gains.is_some() { 3 } else { 2 };
            let sure = |by: f32, least: usize| {
                self.agreed(axis, self.late, by)
                    .filter(|(_, count)| *count >= least)
            };
            let told = sure(0.02, least).or_else(|| sure(0.12, 4));
            told.map(|(gain, _)| gain)
                .filter(|gain| {
                    usual.is_none_or(|usual| (0.1..10.0).contains(&(gain / usual[axis])))
                })
                .or(was.map(|was| was[axis]))
        });
        // Until it has its own, it tilts as it turns, down for a downward move.
        let Some(yaw) = told[0] else {
            self.used = given;
            return turned;
        };
        let gains = [yaw, told[1].unwrap_or(-yaw.abs())];
        self.gains = Some(gains);
        let back = |ago: usize| {
            let at = self.given.len().saturating_sub(1 + ago);
            self.given[at]
        };
        let (due, then) = (
            back(usize::from(self.late)),
            back(1 + usize::from(self.late)),
        );
        let rest = |used: [u32; 2], from: [u32; 2]| -> [f32; 2] {
            let went = steps(used, from);
            std::array::from_fn(|axis| turned[axis] - gains[axis] * went[axis])
        };
        let size = |rest: [f32; 2]| rest[0].abs() + rest[1].abs();
        // As it does, from where it was or from where that should have been.
        for from in [self.used, then] {
            if size(rest(due, from)) < NO_TURN {
                self.used = due;
                return [0.0; 2];
            }
        }
        // Or it came to some of what it was given, or to more than it does.
        let place = |of: [u32; 2]| readings.iter().rposition(|reading| *reading == of);
        if let (Some(from), Some(to), Some(at)) = (place(self.used), place(given), place(due))
            && from <= to
        {
            let unlike =
                |i: &usize| size(rest(readings[*i], self.used)) + 1e-6 * i.abs_diff(at) as f32;
            let best = (from..=to).min_by(|a, b| unlike(a).total_cmp(&unlike(b)));
            // A whole step of the mouse is not to be told from none of it.
            if let Some(best) = best.filter(|i| unlike(i) < 0.6 * 64.0 * gains[0].abs()) {
                self.used = readings[best];
                return [0.0; 2];
            }
        }
        let left = rest(due, self.used);
        self.used = due;
        left
    }
}

static BEFORE: Mutex<Option<Before>> = Mutex::new(None);

/// How long the program's frames are apart.
fn usual() -> Duration {
    interval().unwrap_or_else(|| {
        Duration::from_secs_f32(MADE.lock().unwrap_or_else(|e| e.into_inner()).0)
    })
}

/// How much longer or shorter than usual a frame took that began `every` after the last,
/// as what to multiply its steps by; and whether it came too soon to tell how things go.
fn paced(every: Duration) -> (f32, bool) {
    let usual = usual();
    let pace = usual.as_secs_f32() / every.clamp(usual / 2, usual * 3).as_secs_f32();
    (pace, every < usual * 3 / 4)
}

/// How the frame after `before` goes on from there, by now: one seen by
/// `camera`, for which the program had been given the mouse up to `odometer`,
/// of these `places`, which the program `began` then.
fn follow(
    before: Option<&Before>,
    number: u64,
    (camera, odometer): (Camera, [u32; 2]),
    places: Vec<Place>,
    (began, now): (Instant, Instant),
    (mouse, gains): (&Mouse, Option<Option<[f32; 2]>>),
    (readings, going): (&[[u32; 2]], &[Going]),
) -> Before {
    let mut orbit = before.map(|before| before.orbit).unwrap_or_default();
    let mut turning = before
        .map(|before| before.turning.clone())
        .unwrap_or_default();
    let mut view = View {
        camera,
        odometer,
        unused: [0.0; 2],
        stands: orbit.stands(),
        gains: gains.flatten(),
        turned: [0.0; 2],
        turns: [0.0; 2],
        turn_age: 0.0,
        moved: [0.0; 3],
        zoomed: 0.0,
        zooms: 0.0,
        zoom_off: 0.0,
        zoom_rate: 0.0,
        began,
        since: now,
        easing: EASING,
        set_off: None,
        off: [0.0; 3],
        turn_off: [0.0; 2],
        off_rate: [0.0; 3],
        turn_rate: [0.0; 2],
    };
    let mut cameras = before
        .filter(|before| !camera.cut_from(&before.view.camera))
        .map(|before| before.cameras.clone())
        .unwrap_or_default();
    let (mut told, mut apart_by) = (Vec::new(), Duration::ZERO);
    let mut motions = vec![Motion::default(); places.len()];
    let mut limbs = vec![Limb::default(); places.len()];
    let before = before.filter(|before| !camera.cut_from(&before.view.camera));
    if let Some(before) = before {
        let was = &before.view.camera;
        let usual = usual();
        let every = began.saturating_duration_since(before.view.began);
        // Too soon after the last to tell how things go: they go on as they did.
        let (pace, hurried) = paced(every);
        // Nor may it have moved its bodies yet: its camera is carried on, and who
        // ran before it stays there.
        let was_going = |at: usize| hurried && before.motions[at].went != [0.0; 3];
        let sorted = Sorted::new(&before.places);
        let ways: Vec<(Vec<usize>, Way)> = moving(&places, &sorted, camera.position, was_going)
            .into_iter()
            .flat_map(|body| apart(&places, body, going, usual.as_secs_f32()))
            .filter_map(|(of, body)| {
                let mut way = way(&places, &body, &sorted, &before.motions)?;
                way.of = of;
                way.goes = goes(&places, (of, &body), going, usual.as_secs_f32());
                Some((body, way))
            })
            .collect();
        let bodies: Vec<_> = ways.iter().map(|(_, way)| (way.centre, way.went)).collect();
        let step = Step {
            position: minus(camera.position, was.position),
            back: minus(camera.back, was.back),
            right: minus(camera.right, was.right),
        };
        // Put elsewhere all at once, as over a shoulder, it does not go on so.
        let put = orbit
            .last
            .is_some_and(|last| length(minus(step.position, last.position)) > PUT);
        orbit.learn(step);
        let yaw = crate::latewarp::wrap_angle(facing(camera.right) - facing(was.right));
        let followed = orbit.see(&camera, step, &bodies, hurried);
        view.stands = orbit.stands();
        let [back, right] = view.stands;
        let moved: Vector =
            std::array::from_fn(|i| step.position[i] - back * step.back[i] - right * step.right[i]);
        // One that came too soon after the last still tells how the camera goes, by one
        // that is long enough ago, where there are several such: after one alone what it follows
        // may not have moved yet.
        let since =
            |(_, at): &&(Camera, Instant)| began.saturating_duration_since(*at) >= usual * 3 / 4;
        let since = cameras.iter().rev().find(since).filter(|_| hurried);
        let several = |&(_, at): &(Camera, Instant)| began.saturating_duration_since(at) < usual;
        let since = since.filter(|_| cameras.iter().rev().nth(1).is_some_and(several));
        let since = since.map(|(camera, at)| (camera, paced(began.duration_since(*at)).0));
        if length(moved) <= LEAP {
            // Who runs forward runs where the camera looks.
            let then = about_up(before.view.moved, yaw);
            let raw = moved;
            let moved: Vector = match since {
                Some((from, pace)) => std::array::from_fn(|i| {
                    let turned = back * (camera.back[i] - from.back[i])
                        + right * (camera.right[i] - from.right[i]);
                    (camera.position[i] - from.position[i] - turned) * pace
                }),
                None => moved.map(|v| v * pace),
            };
            view.moved = match hurried && since.is_none() || put && length(minus(moved, then)) > PUT
            {
                true => then,
                false => evened(moved, then),
            };
            // It goes as who it follows does, if it did so far.
            if let Some(way) = followed.map(|at| &ways[at].1)
                && let Some((goes, _)) = way.goes
                && length(minus(raw, way.went)) < 0.05
            {
                view.moved = goes;
            }
        }
        let turned = [
            crate::latewarp::wrap_angle(camera.yaw() - was.yaw()),
            camera.pitch() - was.pitch(),
        ];
        // What of that the mouse did it does by itself, up to now.
        let mut alone = turned;
        if gains.is_none() {
            turning.rest(odometer);
        }
        if let Some(usual) = gains {
            alone = turning.see(odometer, turned, usual, readings);
            turning.judge(alone, began);
            let moved = steps(odometer, before.view.odometer);
            for (far, by) in turning.far.iter_mut().zip([turned, moved]) {
                *far = *far * 0.98 + by[0].hypot(by[1]);
            }
            if turning.eased {
                alone = turned;
                view.gains = None;
            } else {
                view.gains = turning.gains;
                view.unused = steps(odometer, turning.used);
            }
        }
        // And so with how it turns, where that is not the mouse's doing.
        let eased = gains.is_some() && turning.eased;
        let since = if eased {
            // Each eased turn is as of the frame before. A single early frame
            // gives a poor speed, so measure over at least half a usual frame.
            view.turn_age = every.div_duration_f32(usual).min(1.25) - 0.5;
            let past = cameras.iter().rev();
            past.clone()
                .zip(past.skip(1))
                .find_map(|((from, _), (_, at))| {
                    let span = before.view.began.saturating_duration_since(*at);
                    (span >= usual / 2).then(|| (from, usual.div_duration_f32(span)))
                })
        } else {
            since.filter(|_| view.gains.is_none())
        };
        let (too_soon, alone, turning_pace) = match since {
            Some((from, pace)) => {
                let yaw = crate::latewarp::wrap_angle(camera.yaw() - from.yaw());
                (false, [yaw, camera.pitch() - from.pitch()], pace)
            }
            None => (hurried, alone, pace),
        };
        if too_soon {
            (view.turned, view.turns) = (before.view.turned, before.view.turns);
            for axis in 0..2 {
                // It has stopped, or it would have gone on by some.
                if alone[axis].abs() < NO_TURN {
                    (view.turned[axis], view.turns[axis]) = (0.0, 0.0);
                }
            }
        } else {
            view.turned = alone.map(|turned| turned * turning_pace);
            view.turns = std::array::from_fn(|axis| {
                let (now, then) = (view.turned[axis], before.view.turned[axis]);
                // One of several that came soon differs little from the last, and is measured
                // over much the same while.
                if since.is_some() && !eased {
                    return before.view.turns[axis] + (now - before.view.turns[axis]) * 0.3;
                }
                // It goes on where it did much the same the frame before.
                match (now - then).abs() <= now.abs().max(then.abs()) / 2.0 {
                    true if !eased && before.view.turns[axis] != 0.0 => {
                        before.view.turns[axis] + (now - before.view.turns[axis]) * 0.5
                    }
                    true => now,
                    false => 0.0,
                }
            });
        }
        view.zoomed = (camera.fy / was.fy).ln() * pace;
        view.zooms = match (view.zoomed, before.view.zoomed) {
            _ if hurried => before.view.zooms,
            // It slows down as it gets there, if it was on its way.
            (now, then) if now * then > 0.0 => now * (now / then).min(1.0),
            _ => 0.0,
        };
        if hurried {
            view.zoomed = before.view.zoomed;
        }
        // A gun that kicks turns it all at once, however often the program draws.
        let kicked = view.gains.is_some()
            && (0..2).any(|axis| {
                let on = before.view.turns[axis] / pace;
                alone[axis].abs() > KICK && (alone[axis] - on).abs() > KICK
            });
        let changed = length(minus(view.moved, before.view.moved));
        view.set_off = match changed > SETS_OFF * usual.as_secs_f32() {
            true => Some(began),
            false => before.view.set_off,
        };
        let lately = |at: Instant| began.saturating_duration_since(at) < SETTING_OFF;
        if view.set_off.is_some_and(lately) {
            view.easing = EASING * every.div_duration_f32(usual).clamp(0.2, 1.0);
        }
        view.take_over(&before.view, now, mouse, kicked);
        let then = Then {
            places: &before.places,
            motions: &before.motions,
            limbs: &before.limbs,
            moment: before.view.at(now, mouse).1,
            soon: before.view.at(now + SOON, mouse).1,
        };
        let seen = Seen {
            went: view.moved,
            pace,
            hurried,
            yaw,
            was: *was,
            moment: view.at(now, mouse).1,
            soon: view.at(now + SOON, mouse).1,
        };
        apart_by = every;
        if control::requested() {
            let of = ways.iter().enumerate();
            told.extend(
                of.map(|(i, (body, way))| (way.of, body[0], body.len(), followed == Some(i))),
            );
        }
        for (i, (body, way)) in ways.iter().enumerate() {
            let motion = motion(&places, way, then, &sorted, seen, followed == Some(i));
            for &part in body {
                motions[part] = motion;
                limbs[part] = limb(&places[part], way, &motion, seen, &sorted, &before.limbs);
            }
        }
        crate::latewarp::note_eased(length(view.off), view.turn_off, every > usual * 5 / 4);
    }
    if cameras.len() == 16 {
        cameras.pop_front();
    }
    cameras.push_back((camera, began));
    Before {
        number,
        view,
        orbit,
        turning,
        places,
        motions,
        limbs,
        bent: Vec::new(),
        cameras,
        seen: told,
        every: apart_by,
    }
}

/// Tell a client of `ROSEMARY_CONTROL_SOCKET` how what `frame` shows moves.
fn tell(frame: &Before, going: &[Going]) {
    use control::bodies::{Bodies, Followed, Other, tell};
    /// Bodies by what memory calls them, in the order they were seen.
    static KNOWN: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let known = &mut *KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    let second = 1.0 / usual().as_secs_f32();
    let seen = frame.seen.iter().find(|(.., followed)| *followed);
    let followed = seen.map(|&(_, part, ..)| Followed {
        place: frame.motions[part].centre,
        speed: frame.motions[part].went.map(|v| v * second),
        turn: frame.motions[part].yaw * second,
    });
    let mut others = Vec::new();
    for &(of, part, parts, followed) in &frame.seen {
        let Some(of) = of.filter(|_| !followed) else {
            continue;
        };
        let id = known
            .iter()
            .position(|body| *body == of)
            .unwrap_or_else(|| {
                known.push(of);
                known.len() - 1
            });
        let motion = &frame.motions[part];
        others.push(Other {
            id: id as u32,
            speed: length(motion.went) * second,
            turn: motion.yaw * second,
            off: length(motion.off),
            parts: parts as u32,
            sent: going.iter().any(|going| going.body == of && going.sent),
        });
    }
    tell(Bodies {
        time: 0,
        frame: frame.number,
        every: frame.every.as_secs_f32() * 1000.0,
        eased: frame.turning.eased,
        camera_off: length(frame.view.off),
        camera_turn_off: frame.view.turn_off[0]
            .hypot(frame.view.turn_off[1])
            .to_degrees(),
        followed,
        others,
    });
}

/// The bones of a frame, each by how it goes on from `before`, `pace` as in [`paced`].
fn bent(now: Vec<Vec<Place>>, before: &[Bent], (pace, hurried): (f32, bool)) -> Vec<Bent> {
    let mut on = 0;
    now.into_iter()
        .map(|places| {
            // Where the last was found, on from there: someone may have come or gone.
            let limbs = (0..before.len()).find_map(|step| {
                let at = (on + step) % before.len();
                let limbs = bend(&places, &before[at], pace, hurried)?;
                on = at + 1;
                Some(limbs)
            });
            let limbs = limbs.unwrap_or_else(|| vec![Limb::default(); places.len()]);
            Bent { places, limbs }
        })
        .collect()
}

/// Where part of a body is and where it was, for a shader to tell what moved there.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Mover {
    pub(crate) now: Place,
    pub(crate) was: Place,
}

/// So many of them, the nearest first.
pub(crate) const MOVERS: usize = 64;

/// What moved since the places `before`, seen from `eye`.
fn movers(now: &[Place], before: &[Place], eye: Vector) -> Vec<Mover> {
    let sorted = Sorted::new(before);
    let went = vec![Motion::default(); before.len()];
    let far = |mover: &Mover| length(minus(position(&mover.now), eye));
    let mut movers: Vec<_> = moving(now, &sorted, eye, |_| false)
        .iter()
        .filter_map(|body| way(now, body, &sorted, &went))
        .flat_map(|way| way.same)
        .map(|(part, _, then)| Mover {
            now: now[part],
            was: before[then],
        })
        .collect();
    movers.sort_by(|a, b| far(a).total_cmp(&far(b)));
    movers.truncate(MOVERS);
    movers
}

impl Drawing {
    pub(crate) fn note_camera(&mut self, block: Block) {
        if self.running && !self.cameras.contains(&block) && block.camera().is_some() {
            self.cameras.push(block);
        }
    }

    pub(crate) fn note_bodies(&mut self, block: Block) {
        if self.running || !on() {
            self.bodies.insert((block.buffer, block.offset), block);
        }
    }

    pub(crate) fn note_bones(&mut self, block: Block) {
        if self.running && !self.bones.contains(&block) {
            self.bones.push(block);
        }
    }

    /// How bodies moved since the frame before, as `camera` sees them, for DLSS.
    pub(crate) fn movers(&mut self, camera: &Camera) -> Vec<Mover> {
        static LAST: Mutex<(Vec<Place>, Option<Camera>)> = Mutex::new((Vec::new(), None));
        let mut known = crate::hash::FastMap::default();
        let bodies = match on() {
            true => self.bodies.clone(),
            false => std::mem::take(&mut self.bodies),
        };
        for block in bodies.values() {
            for (_, place) in places(block.floats()) {
                known.insert(place.map(f32::to_bits), *place);
            }
        }
        let now: Vec<Place> = known.into_values().collect();
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let cut = last
            .1
            .replace(*camera)
            .is_none_or(|was| camera.cut_from(&was));
        let before = std::mem::replace(&mut last.0, now);
        match cut {
            true => Vec::new(),
            false => movers(&last.0, &before, camera.position),
        }
    }

    /// The frame this drew, to be drawn again.
    /// `times` are its command buffer's timestamps, `counts` the pools of
    /// queries it counts samples with, and `timed` those its passes are timed with.
    pub(crate) fn hold(
        self,
        gpu: &'static Gpu,
        times: vk::QueryPool,
        counts: Vec<vk::QueryPool>,
        timed: Option<(vk::QueryPool, Vec<u32>)>,
    ) -> Option<Held> {
        let (camera, odometer, image) = self.frame.filter(|_| !self.once)?;
        if self.runs.is_empty() || !self.drawn.contains(&image) {
            crate::gpu::report_once(
                "Frames are not drawn again: their last pass goes on from what cannot be",
            );
            return None;
        }
        let cameras: Vec<_> = self
            .cameras
            .into_iter()
            .filter(|block| block.camera().is_some_and(|other| other.sees_as(&camera)))
            .map(|block| (block, block.floats().to_vec()))
            .collect();
        if cameras.is_empty() {
            crate::gpu::report_once("Frames are not drawn again: no camera found in their buffers");
            return None;
        }
        // Held or not, for how far apart they are to be known.
        if RATE.is_none() {
            note_made(Instant::now());
            if !has_room(usual(), crate::latewarp::refresh_interval()) {
                return None;
            }
        }
        let (drawable, began) = crate::present::hold(image).or_else(|| {
            crate::gpu::report_once("Frames are not drawn again: their drawable is gone");
            None
        })?;
        let number = FRAMES.fetch_add(1, Ordering::AcqRel) + 1;
        // Only where the program writes anew for every frame, as it does the
        // camera: its next frame may already read anything else.
        let mut written: Vec<_> = cameras.iter().map(|(block, _)| block.buffer).collect();
        written.dedup();
        let found = placed_in(&written, self.bodies.values());
        // The same body is drawn over and over, into shadows and so on.
        let mut places = Vec::new();
        let mut known = crate::hash::FastMap::default();
        let blocks: Vec<(Block, usize)> = found
            .into_iter()
            .map(|(block, place)| {
                let at = *known.entry(place.map(f32::to_bits)).or_insert_with(|| {
                    places.push(place);
                    places.len() - 1
                });
                (block, at)
            })
            .collect();
        let mut last = BEFORE.lock().unwrap_or_else(|e| e.into_inner());
        let before = last.take().filter(|before| before.number + 1 == number);
        let now = Instant::now();
        let began = began.unwrap_or(now);
        let (mouse, gains) = (crate::latewarp::mouse(), crate::latewarp::turning());
        let going = crate::memory::going();
        let mut frame = follow(
            before.as_ref(),
            number,
            (camera, odometer),
            places,
            (began, now),
            (&mouse, gains),
            (&crate::latewarp::readings(), &going),
        );
        if control::requested() {
            tell(&frame, &going);
        }
        let [turned, moved] = frame.turning.far;
        let unseen = match gains.is_some() && turned > 0.0 {
            true => (UNSEEN_TURN * moved / turned) as u32,
            false => 0,
        };
        UNSEEN_STEPS.store(unseen, Ordering::Relaxed);
        UNTOLD.store(0, Ordering::Relaxed);
        let view = frame.view;
        let bones: Vec<Block> = self
            .bones
            .into_iter()
            .filter(|block| written.contains(&block.buffer))
            .collect();
        let taken = before
            .as_ref()
            .map(|before| paced(began.saturating_duration_since(before.view.began)));
        frame.bent = bent(
            bones
                .iter()
                .map(|block| self::bones(block.floats()))
                .collect(),
            before.as_ref().map_or(&[], |before| &before.bent),
            taken.unwrap_or((1.0, false)),
        );
        let bones = bones
            .into_iter()
            .zip(&frame.bent)
            .filter(|(_, bent)| bent.limbs.iter().any(|limb| limb.on != Swing::default()))
            .map(|(block, bent)| {
                let length = size_of_val(bent.places.as_slice());
                let swings = bent.places.iter().zip(&bent.limbs);
                let swings = swings.map(|(place, limb)| (*place, limb.on)).collect();
                (Block { length, ..block }, swings)
            })
            .collect();
        let bodies = blocks
            .into_iter()
            .map(|(block, at)| {
                (
                    block,
                    frame.places[at],
                    frame.motions[at],
                    frame.limbs[at].on,
                )
            })
            .filter(|(_, _, motion, swing)| {
                *motion != Motion::default() || *swing != Swing::default()
            })
            .collect();
        let telling = self.told.into_iter().map(|told| {
            let goes = |mover: Mover| {
                let at = known.get(&mover.now.map(f32::to_bits));
                at.map_or((mover, Motion::default(), Swing::default()), |&at| {
                    (mover, frame.motions[at], frame.limbs[at].on)
                })
            };
            Telling {
                block: Block {
                    at: 0,
                    length: crate::dlss::MOVED_BYTES,
                    buffer: told.buffer,
                    offset: 0,
                    copied: true,
                },
                was: told.was,
                movers: told.movers.into_iter().map(goes).collect(),
            }
        });
        let telling = telling.collect();
        *last = Some(frame);
        drop(last);
        let writer = Writer::new(gpu, times, counts, timed);
        let back = Writer::new(gpu, vk::QueryPool::null(), Vec::new(), None);
        let held = Held {
            gpu,
            runs: self.runs,
            painted: self.painted,
            view,
            cameras,
            bodies,
            bones,
            telling,
            eyes: {
                let (image, format, size) = crate::present::image_of(drawable);
                crate::stereo::eyes(gpu, image, format, size)
            },
            drawable,
            number,
            held_at: Instant::now(),
            writer: std::mem::ManuallyDrop::new(writer.ok()?),
            back: std::mem::ManuallyDrop::new(back.ok()?),
        };
        held.back.write(held.as_left()).ok()?;
        // The program's own showing of it is from the newest camera too, or it
        // would step back from the last one drawn between. Aimed at now it would stand
        // still for a refresh, and the next go twice as far.
        let late = *UNTIL_SHOWN.lock().unwrap_or_else(|e| e.into_inner());
        held.writer.write(held.after(0, late)).ok()?;
        Some(held)
    }
}

/// Counts the program's frames, in the order they are committed.
static FRAMES: AtomicU64 = AtomicU64::new(0);
/// The frame on the queue which may be drawn again, and which later commits
/// wait for; zero for none.
static HOLDING: AtomicU64 = AtomicU64::new(0);

/// Puts back the memory of a frame as the program left it.
struct Restore {
    /// The frame's.
    number: u64,
    commands: vk::CommandBuffer,
    fence: vk::Fence,
}

/// To run once, when the frame is drawn no more, before anything of the
/// program's.
static RESTORE: Mutex<Option<Restore>> = Mutex::new(None);

/// Take what is to run now that the frame is drawn no more, whichever it is or
/// if it is `of` that one, and the fence it signals. The caller holds the queue.
pub(crate) fn take_restore(of: Option<u64>) -> Option<(vk::CommandBuffer, vk::Fence)> {
    RESTORE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take_if(|restore| of.is_none_or(|number| number == restore.number))
        .map(|restore| (restore.commands, restore.fence))
}

/// The drawable of the frame held, and whether the program's own showing of it
/// was left out for that.
static SHOWING: Mutex<Option<(usize, bool)>> = Mutex::new(None);

/// Whether `drawable`, which the program shows, is shown by what draws it again.
/// Not while that comes to nothing, as it may in a window being resized.
pub(crate) fn shows_instead(drawable: usize) -> bool {
    let last = *LAST_SHOWN.lock().unwrap_or_else(|e| e.into_inner());
    if last.is_none_or(|last| last.elapsed() > Duration::from_millis(100)) {
        return false;
    }
    let mut showing = SHOWING.lock().unwrap_or_else(|e| e.into_inner());
    match &mut *showing {
        Some((held, left_out)) if *held == drawable => {
            *left_out = true;
            true
        }
        _ => false,
    }
}

/// Have a frame count as drawn again, or no longer.
#[cfg(test)]
pub(crate) fn hold_for_test(held: bool) {
    HOLDING.store(u64::from(held), Ordering::Release);
}

/// Whether commits are to wait for a frame that is drawn again.
pub(crate) fn holding() -> bool {
    HOLDING.load(Ordering::SeqCst) != 0
}

/// Draw the last frame no more: later commits are about to be submitted.
pub(crate) fn let_go() {
    if HOLDING.swap(0, Ordering::AcqRel) != 0 {
        drop(RELEASED.0.lock().unwrap_or_else(|e| e.into_inner()));
        RELEASED.1.notify_all();
    }
}

/// Held while the program waits for its work. It may have begun to before there
/// was anything to let go of: it notes that and looks for a frame that is held,
/// and who holds one notes that and looks for this, in one order for all.
pub(crate) struct Waiting(());

static WAITERS: AtomicU64 = AtomicU64::new(0);

/// Whether the program waits for its work.
pub(crate) fn waited_for() -> bool {
    WAITERS.load(Ordering::SeqCst) != 0
}

impl Waiting {
    pub(crate) fn begin() -> Self {
        WAITERS.fetch_add(1, Ordering::SeqCst);
        // Who draws a frame again that the program is not told of stops now.
        drop(RELEASED.0.lock().unwrap_or_else(|e| e.into_inner()));
        RELEASED.1.notify_all();
        Self(())
    }
}

impl Drop for Waiting {
    fn drop(&mut self) {
        WAITERS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Told when a frame is let go of, for the thread that draws it to be ready for
/// the next by its first tick.
static RELEASED: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Sleep until `then`, or until `current` is no longer so.
fn sleep_while(current: impl Fn() -> bool, then: Instant) {
    let mut guard = RELEASED.0.lock().unwrap_or_else(|e| e.into_inner());
    while current()
        && let Some(left) = then.checked_duration_since(Instant::now())
        && !left.is_zero()
    {
        guard = RELEASED
            .1
            .wait_timeout(guard, left)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
}

/// A committed frame which can be drawn again.
pub(crate) struct Held {
    gpu: &'static Gpu,
    /// See [`Drawing::runs`]; never empty.
    runs: Vec<vk::CommandBuffer>,
    painted: Option<(usize, crate::neural::Replay)>,
    view: View,
    /// Where the camera is, and what the program wrote there.
    cameras: Vec<(Block, Vec<f32>)>,
    /// Where bodies' places are, what the program wrote, and how each moved
    /// since the frame before.
    bodies: Vec<(Block, Place, Motion, Swing)>,
    /// And their bones, all that lie together.
    bones: Vec<(Block, Vec<(Place, Swing)>)>,
    telling: Vec<Telling>,
    /// `ROSEMARY_STEREO`: what draws it twice.
    eyes: Option<crate::stereo::Eyes>,
    /// Held, as [`crate::present::hold`] holds it.
    drawable: usize,
    number: u64,
    held_at: Instant,
    /// Dropped by [`Held::run`], once what it wrote is done with.
    writer: std::mem::ManuallyDrop<Writer>,
    /// As that, for what the program wrote: see [`RESTORE`].
    back: std::mem::ManuallyDrop<Writer>,
}

impl Drop for Held {
    fn drop(&mut self) {
        if self.current() {
            self.gpu.submit_kept_back();
        }
        crate::present::presentation_complete(self.drawable);
    }
}

impl Held {
    /// It is on the queue, whose lock the caller holds, with nothing after it.
    pub(crate) fn queued(&self) {
        *RESTORE.lock().unwrap_or_else(|e| e.into_inner()) = Some(Restore {
            number: self.number,
            commands: self.back.commands,
            fence: self.back.fence,
        });
        *SHOWING.lock().unwrap_or_else(|e| e.into_inner()) = Some((self.drawable, false));
        HOLDING.store(self.number, Ordering::SeqCst);
    }

    /// Whether the program may be told its frame is done while it is drawn again.
    fn copied(&self) -> bool {
        self.cameras.iter().all(|(block, _)| block.copied)
    }

    fn current(&self) -> bool {
        HOLDING.load(Ordering::Acquire) == self.number
    }

    /// What to run ahead of the first of the frame's commands, and that, the
    /// first time.
    pub(crate) fn first(&self) -> (vk::CommandBuffer, vk::CommandBuffer) {
        (self.writer.commands, self.runs[0])
    }

    /// What to write for the memory to be as the program left it.
    fn as_left(&self) -> impl Iterator<Item = (&Block, Vec<f32>)> {
        let cameras = self
            .cameras
            .iter()
            .map(|(block, floats)| (block, floats.clone()));
        let bodies = self
            .bodies
            .iter()
            .map(|(block, place, ..)| (block, place.to_vec()));
        let bones = self.bones.iter().map(|(block, bones)| {
            let as_left = bones.iter().flat_map(|(place, _)| *place);
            (block, as_left.collect())
        });
        cameras.chain(bodies).chain(bones)
    }

    /// What to write for the frame as it would be now: the camera, then what
    /// lies beside it. For `eye`, if there are two.
    fn now(&self, eye: usize) -> impl Iterator<Item = (&Block, Vec<f32>)> {
        self.after(eye, 0.0)
    }

    /// As [`Self::now`], so many seconds from now.
    fn after(&self, eye: usize, seconds: f32) -> impl Iterator<Item = (&Block, Vec<f32>)> {
        let mut mouse = crate::latewarp::mouse();
        for (behind, speed) in mouse.behind.iter_mut().zip(crate::latewarp::velocity()) {
            *behind += speed * seconds;
        }
        let then = Instant::now() + Duration::from_secs_f32(seconds);
        let (camera, moment) = self.view.at(then, &mouse);
        if crate::motion_log::on() {
            let followed = self.followed(moment);
            crate::motion_log::drawn(self.number, &camera, moment.ahead, followed);
        }
        // Without what puts both side by side there is one, in the middle.
        let camera = match &self.eyes {
            Some(_) => crate::stereo::eye(&camera, eye),
            None => camera,
        };
        let cameras = self
            .cameras
            .iter()
            .map(move |(block, floats)| (block, turned(floats, &self.view.camera, &camera)));
        let bodies = self
            .bodies
            .iter()
            .map(move |(block, place, motion, swing)| {
                let place = swing.on(place, moment.ahead);
                (block, carried(&place, motion, moment).to_vec())
            });
        let bones = self.bones.iter().map(move |(block, bones)| {
            let bend = |(place, swing): &(Place, Swing)| swing.on(place, moment.ahead);
            (block, bones.iter().flat_map(bend).collect())
        });
        let telling = self.telling.iter().map(move |telling| {
            let told = telling.now(self.number, &camera, moment);
            (&telling.block, told)
        });
        cameras.chain(bodies).chain(bones).chain(telling)
    }

    /// `ROSEMARY_STEREO`: what shows its first drawing, which is one eye's alone, to both.
    pub(crate) fn stereo_first(&self) -> Option<vk::CommandBuffer> {
        self.eyes.as_ref().map(|eyes| eyes.put[0])
    }

    /// Where who the camera orbits is at `moment`: the middle of all that moves
    /// as one there.
    fn followed(&self, moment: Moment) -> Option<Vector> {
        let (camera, [back, right]) = (&self.view.camera, self.view.stands);
        let pivot = std::array::from_fn(|i| {
            camera.position[i] - back * camera.back[i] - right * camera.right[i]
        });
        let off = |motion: &Motion| length(minus(motion.centre, pivot));
        let (_, _, nearest, _) = self
            .bodies
            .iter()
            .filter(|(_, _, motion, _)| !motion.held && off(motion) < HELD)
            .min_by(|a, b| off(&a.2).total_cmp(&off(&b.2)))?;
        let parts = self.bodies.iter().filter(|b| b.2.centre == nearest.centre);
        Some(middle(parts.map(|(_, place, motion, _)| {
            position(&carried(place, motion, moment))
        })))
    }

    /// Show it as it is drawn by now, trying for `long`: the window may be busy
    /// with the one before for a moment, and one it never takes leaves a gap.
    fn show(&self, long: Duration) -> bool {
        let given_up = Instant::now() + long;
        while !crate::present::show_again(self.drawable as objc::object::Id) {
            if Instant::now() >= given_up {
                return false;
            }
            std::thread::sleep(Duration::from_micros(50));
        }
        *LAST_SHOWN.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
        crate::latewarp::note_redraw();
        crate::motion_log::shown(self.number);
        let (image, _, size) = crate::present::image_of(self.drawable);
        crate::motion_clip::shown(self.gpu, image, size);
        true
    }

    /// Draw it again at each refresh, until the program's next is committed.
    /// It is done with being drawn the first time.
    /// `told` is whether the program knows that.
    fn run(&mut self, told: bool) {
        {
            let took = self.held_at.elapsed().as_secs_f32().min(0.01);
            let mut usual = UNTIL_SHOWN.lock().unwrap_or_else(|e| e.into_inner());
            *usual += (took - *usual) * 0.1;
        }
        let writer = &self.writer;
        let current =
            || self.current() && (told || !waited_for()) && !STOPPED.load(Ordering::Acquire);
        // A frame that comes late leaves the picture standing, but it may be late
        // because the program waits for this one, or for what is kept back.
        let deadline = |interval: Duration| match crate::present::frame_began() {
            Some(began) if began > self.view.began => began + interval,
            _ if told && !self.gpu.keeps_back() => self.view.began + interval * 2,
            _ => self.view.began + interval * 9 / 8,
        };
        let mut shown_once = false;
        // Held to fewer frames than this holds it to, it is to do less.
        let limited = RATE.is_some() && crate::present::paced_at() > interval();
        let interval = usual();
        if let Some(refresh) = crate::latewarp::refresh_interval()
            && !limited
        {
            // It was drawn in place of a frame between, which would now be late.
            let last = *LAST_SHOWN.lock().unwrap_or_else(|e| e.into_inner());
            // Of two eyes it is neither.
            if self.eyes.is_none() && last.is_none_or(|last| last.elapsed() >= refresh) {
                shown_once |= self.show(refresh / 2);
            }
            let mut next = tick_after(Instant::now(), refresh);
            let frame: Vec<_> = std::iter::once(writer.commands)
                .chain(self.runs.iter().copied())
                .collect();
            // The writer's commands are ahead of the runs.
            let painted = self.painted.as_ref().map(|(at, _)| at + 1);
            // For each eye, with what puts it into its half at the end.
            let frames: Vec<_> = match &self.eyes {
                Some(eyes) => eyes.put.map(|put| [&frame[..], &[put]].concat()).into(),
                None => vec![frame],
            };
            'ticks: while next < deadline(interval) && current() {
                sleep_while(current, next);
                next = tick_after(next.max(Instant::now()), refresh);
                for (eye, frame) in frames.iter().enumerate() {
                    if eye > 0 && self.gpu.wait(writer.fence).is_err() {
                        return;
                    }
                    let (scene, rest) = frame.split_at(painted.unwrap_or(frame.len()));
                    let again = || self.painted.as_ref().map(|(_, replay)| replay.again());
                    if writer.write(self.now(eye)).is_err()
                        || !self
                            .gpu
                            .submit_again_in_two(scene, rest, writer.fence, current, again)
                    {
                        break 'ticks;
                    }
                }
                // Behind it on the queue, so it need not be waited for first.
                shown_once |= self.show(refresh / 2);
                if self.gpu.wait(writer.fence).is_err() {
                    // The work may still be running, so what it uses stays.
                    return;
                }
                if let Some(took) = writer.took() {
                    crate::latewarp::note_redraw_took(took);
                }
            }
        }
        if current() {
            crate::latewarp::note_unasked();
        }
        // If the program's own showing comes after this, it is not left out.
        let showing = SHOWING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take_if(|(held, _)| *held == self.drawable);
        if !shown_once && showing.is_some_and(|(_, left_out)| left_out) {
            self.show(Duration::from_millis(4));
        }
        // As the program left it, for its next use of the same memory, unless its
        // next commit has already seen to that.
        if !self.gpu.submit_restore(self.number) || self.gpu.wait(self.back.fence).is_err() {
            return;
        }
        // SAFETY: nothing it recorded is pending, and it is used no more: this
        // runs once, last.
        unsafe {
            std::mem::ManuallyDrop::drop(&mut self.writer);
            std::mem::ManuallyDrop::drop(&mut self.back);
        }
    }
}

/// The first tick after `now` of a clock of the display's rate. It runs on from
/// one of the program's frames to the next, or each would leave a gap.
fn tick_after(now: Instant, refresh: Duration) -> Instant {
    #[dynamic]
    static ORIGIN: Instant = Instant::now();
    let since = now.saturating_duration_since(*ORIGIN).as_nanos();
    let ticks = since / refresh.as_nanos().max(1) + 1;
    *ORIGIN + Duration::from_nanos((ticks * refresh.as_nanos()) as u64)
}

/// When a frame was last shown.
static LAST_SHOWN: Mutex<Option<Instant>> = Mutex::new(None);

/// Seconds from when a frame is held until it can be shown the first time, as the last few
/// had it: the device draws all of it then.
static UNTIL_SHOWN: Mutex<f32> = Mutex::new(0.0);

static WAITING: (Mutex<VecDeque<Submission>>, Condvar) =
    (Mutex::new(VecDeque::new()), Condvar::new());
/// Held while a frame is drawn again.
static REDRAWING: Mutex<()> = Mutex::new(());
static STOPPED: AtomicBool = AtomicBool::new(false);

/// Draw nothing again from now on, waiting up to `timeout` for what is being
/// drawn: the process is exiting, and the driver with it.
pub(crate) fn stop(timeout: Duration) {
    STOPPED.store(true, Ordering::Release);
    let deadline = Instant::now() + timeout;
    while REDRAWING.try_lock().is_err() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Finish `submission`, whose work is done, once its frame is not drawn again.
/// Other work goes on completing meanwhile.
pub(crate) fn finish_later(submission: Submission) {
    static WORKER: std::sync::Once = std::sync::Once::new();
    WORKER.call_once(|| {
        std::thread::Builder::new()
            .name("metal:redraw".to_string())
            .spawn(|| {
                crate::enter_darwin_thread();
                // Woken when asked, not up to 50 microseconds later.
                // SAFETY: sets this thread's own timer slack, in nanoseconds.
                #[cfg(target_os = "linux")]
                unsafe {
                    libc::prctl(libc::PR_SET_TIMERSLACK, 1 as libc::c_ulong)
                };
                worker()
            })
            .expect("a thread for drawing frames again");
    });
    WAITING.0.lock().expect("held frames").push_back(submission);
    WAITING.1.notify_one();
}

fn worker() {
    loop {
        let mut submission = {
            let mut waiting = WAITING.0.lock().expect("held frames");
            loop {
                if let Some(submission) = waiting.pop_front() {
                    break submission;
                }
                waiting = WAITING.1.wait(waiting).expect("held frames");
            }
        };
        let mut held = submission.take_held();
        {
            let _redrawing = REDRAWING.lock().unwrap_or_else(|e| e.into_inner());
            if !STOPPED.load(Ordering::Acquire)
                && let Some(held) = &mut held
            {
                let told = held.copied();
                if told {
                    submission.tell_done();
                }
                held.run(told);
            }
        }
        drop(held);
        submission.finish(Ok(()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_rate_a_program_can_run_at_counts() {
        assert_eq!(rate(" 60 "), Some(60.0));
        for refused in ["", "0", "-60", "0.001", "nan", "inf", "fast"] {
            assert_eq!(rate(refused), None, "{refused}");
        }
    }

    #[test]
    fn an_orbit_is_told_from_walking_and_a_moving_mouse() {
        let mut orbit = Orbit::default();
        let place = |frame: f32| {
            // Turning ever faster and slower, as a hand does, while walking.
            let yaw = 0.4 * (frame * 0.2).sin();
            let (s, c) = yaw.sin_cos();
            let (back, right) = ([s, 0.0, c], [c, 0.0, -s]);
            let walked = [0.2 * frame, 0.0, -0.1 * frame];
            let position: Vector =
                std::array::from_fn(|i| walked[i] + 12.8 * back[i] + 1.75 * right[i]);
            (position, back, right)
        };
        for frame in 1..60 {
            let (now, then) = (place(frame as f32), place(frame as f32 - 1.0));
            orbit.learn(Step {
                position: minus(now.0, then.0),
                back: minus(now.1, then.1),
                right: minus(now.2, then.2),
            });
        }
        let [back, right] = orbit.stands();
        assert!((back - 12.8).abs() < 0.05, "{back}");
        assert!((right - 1.75).abs() < 0.05, "{right}");
    }

    /// The rifle and hand of a game: they turn a frame late, by as much for every step
    /// until it aims, and a click begins a frame that comes to only some of its steps.
    #[test]
    fn what_a_step_turns_the_camera_by_is_known_at_once() {
        const GAIN: f32 = -1.5e-5;
        for usual in [None, Some([GAIN; 2])] {
            let mut turning = Turning::default();
            let mut readings = vec![[0u32; 2]];
            let mut given = [0u32; 2];
            let mut came_to = given;
            let mut before = given;
            for frame in 0..60 {
                for step in 0..16 {
                    let by = 300.0 * ((frame * 16 + step) as f32 * 0.021).sin();
                    given[0] = given[0].wrapping_add(by as i32 as u32);
                    given[1] = given[1].wrapping_add((by / 3.0) as i32 as u32);
                    readings.push(given);
                }
                // From the thirtieth on it aims.
                let gain = if frame < 30 { GAIN } else { GAIN / 2.0 };
                let to = match frame {
                    20 | 45 => readings[readings.len() - 9],
                    _ => before,
                };
                let kick = if frame == 50 { 0.05 } else { 0.0 };
                let went = steps(to, came_to);
                let turned = [gain * went[0], gain * went[1] + kick];
                let alone = turning.see(given, turned, usual, &readings);
                if frame > 5 && !(30..34).contains(&frame) {
                    let told = turning.gains.unwrap();
                    assert!((told[0] / gain - 1.0).abs() < 1e-3, "{frame}: {told:?}");
                    assert_eq!(turning.used, to, "{frame}");
                    assert!((alone[1] - kick).abs() < 1e-3, "{frame}: {alone:?}");
                }
                (came_to, before) = (to, given);
            }
        }
    }

    #[test]
    fn a_button_or_key_begins_a_frame_early_but_not_too_often() {
        let long = Duration::from_millis(60);
        let begun = |soonest: Duration| {
            let start = Instant::now();
            wait_until(start + long, start + soonest);
            start.elapsed()
        };
        let press = || {
            EARLY.0.lock().unwrap().asked = TO_ANSWER;
            EARLY.1.notify_all();
        };
        assert!(begun(Duration::ZERO) >= long, "nothing came");
        // While it waits, and before it does.
        let other = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(10));
            press();
        });
        let took = begun(Duration::ZERO);
        other.join().unwrap();
        assert!(
            took >= Duration::from_millis(10) && took < long / 2,
            "{took:?}"
        );
        press();
        assert!(begun(Duration::ZERO) < long / 2);
        press();
        let took = begun(Duration::from_millis(20));
        assert!(took >= Duration::from_millis(20) && took < long, "{took:?}");
        // However fast they come, so many a second and no more.
        let start = Instant::now();
        let mut early = 0;
        while start.elapsed() < Duration::from_millis(600) {
            press();
            early += u32::from(begun(Duration::ZERO) < long / 2);
        }
        let most = MOST_EARLY + 0.6 * EARLY_PER_SECOND;
        assert!(
            (most / 2.0..=most + 2.0).contains(&(early as f32)),
            "{early}"
        );

        // Turned past what was drawn, it begins at once, and so do two more.
        EARLY.0.lock().unwrap().asked = 0;
        UNSEEN_STEPS.store(100, Ordering::Relaxed);
        UNTOLD.store(0, Ordering::Relaxed);
        let mouse = |by: u32| crate::latewarp::odometer().map(|at| at.wrapping_sub(by));
        EARLY.0.lock().unwrap().mouse = mouse(50);
        assert!(begun(Duration::ZERO) >= long, "it is all drawn");
        EARLY.0.lock().unwrap().mouse = mouse(200);
        for _ in 0..3 {
            assert!(begun(Duration::ZERO) < long / 2);
        }
        assert!(begun(Duration::ZERO) >= long, "the turn is over");
        UNSEEN_STEPS.store(0, Ordering::Relaxed);
    }

    #[test]
    fn frames_come_into_step_with_the_server() {
        let hear = |spread: f64| {
            let mut beat = Beat {
                middle: [0.0; 2],
                heard: 0.0,
            };
            // Late by up to so many frames, and about one in ten at any time.
            for i in 0..300u32 {
                let any = f64::from(i * 7919 % 1000) / 1000.0;
                let late = if i % 10 == 0 { any } else { any * spread };
                beat.hear(f64::from(i) + 0.9 + late);
            }
            beat
        };
        let beat = hear(0.15);
        for from in [0.0, 0.3, 0.6, 0.97] {
            let mut at = 1000.0 + from;
            for _ in 0..20 {
                at += 1.0 + beat.off(at + 1.0, 0.15).unwrap().clamp(-0.03, 0.03);
            }
            let is = at.fract();
            assert!((is - 0.125).abs() < 0.03, "{is} from {from}");
        }
        // Nothing to be in step with.
        assert_eq!(hear(1.0).off(1000.0, 0.15), None);
        assert_eq!(
            Beat {
                middle: [3.0, 0.0],
                heard: 3.0
            }
            .off(0.0, 0.0),
            None
        );
    }

    #[test]
    fn ticks_keep_time_whenever_they_are_asked_for() {
        let refresh = Duration::from_millis(2);
        let now = Instant::now() + Duration::from_secs(1);
        let first = tick_after(now, refresh);
        assert!(first > now && first <= now + refresh);
        assert_eq!(tick_after(first, refresh), first + refresh);
        let late = first + Duration::from_micros(4700);
        assert_eq!(tick_after(late, refresh), first + refresh * 3);
    }

    /// A place turned by `yaw`.
    fn placed(yaw: f32, at: Vector) -> Place {
        let (s, c) = yaw.sin_cos();
        [c, 0.0, s, at[0], 0.0, 1.0, 0.0, at[1], -s, 0.0, c, at[2]]
    }

    /// A moment `ahead`, for bodies that are not held.
    fn at_moment(ahead: f32, off: f32, camera_yaw: f32) -> Moment {
        let camera = looking(0.0, [0.0, 100.0, 0.0]);
        Moment {
            ahead,
            easing: EASING,
            off: Easing { off, glide: 0.0 },
            quick: Easing { off, glide: 0.0 },
            camera_yaw,
            from: camera,
            to: camera,
        }
    }

    /// How each of `now` moved, `before` having been shown as it was, when the
    /// camera follows any of it that goes as it does.
    fn moves(now: &[Place], before: &[Place], went: Vector, yaw: f32) -> Vec<Motion> {
        let moment = at_moment(0.0, 1.0, 0.0);
        let then = Then {
            places: before,
            motions: &vec![Motion::default(); before.len()],
            limbs: &vec![Limb::default(); before.len()],
            moment,
            soon: moment,
        };
        let seen = Seen {
            went,
            pace: 1.0,
            hurried: false,
            yaw,
            was: looking(0.0, [0.0; 3]),
            moment,
            soon: moment,
        };
        let mut motions = vec![Motion::default(); now.len()];
        let sorted = Sorted::new(before);
        for body in moving(now, &sorted, [0.0; 3], |_| false) {
            let Some(way) = way(now, &body, &sorted, then.motions) else {
                continue;
            };
            let motion = motion(now, &way, then, &sorted, seen, went != [0.0; 3]);
            body.iter().for_each(|&i| motions[i] = motion);
        }
        motions
    }

    fn looking(yaw: f32, position: Vector) -> Camera {
        let (s, c) = yaw.sin_cos();
        Camera {
            right: [c, 0.0, -s],
            up: [0.0, 1.0, 0.0],
            back: [s, 0.0, c],
            position,
            fx: 0.8,
            fy: 1.4,
            near: 0.1,
        }
    }

    /// Run and turn as `yaw` has it at each second, as a program shows it that
    /// steps its bodies unevenly, and see how evenly it comes out: how far who
    /// runs strays on the screen, and by how much the camera's steps differ from
    /// one refresh to the next, both at most. The program may be `pressed` into
    /// beginning frames early, too soon for its bodies to have gone anywhere.
    fn run(yaw: impl Fn(f32) -> f32, pressed: bool) -> (f32, f32) {
        const GAIN: f32 = 1e-5;
        const STANDS: [f32; 2] = [12.8, 1.75];
        let start = Instant::now();
        let at = |ms: f32| start + Duration::from_secs_f32(ms / 1000.0);
        let mouse = |ms: f32| Mouse {
            reading: [(yaw(ms / 1000.0) / GAIN) as i32 as u32, 0],
            behind: [0.0; 2],
        };
        let mut centre: Vector = [100.0, 3.0, -50.0];
        let mut ms = 0.0f32;
        let mut last: Option<Before> = None;
        let mut shown: Vec<(Camera, Vector)> = Vec::new();
        let mut on = 0.0f32;
        for number in 0..240u64 {
            // Now and then a frame comes late, or early.
            let early = pressed && number % 20 == 10;
            ms += match number % 50 {
                _ if early => 5.0,
                49 => 24.0,
                _ => 16.0,
            };
            // The camera is set a little before the frame begins, from what the
            // mouse had moved by then; who runs forward went three, four or five
            // steps of a 240th of a second at 30 a second.
            let turned = yaw((ms - 3.0) / 1000.0);
            let steps = [4.0, 3.0, 5.0, 4.0, 5.0, 3.0][number as usize % 6];
            let steps = match number % 50 {
                _ if early => 0.0,
                49 => steps + 2.0,
                _ => steps,
            };
            let went = about_up([0.0, 0.0, -30.0 * steps / 240.0], turned);
            centre = std::array::from_fn(|i| centre[i] + went[i]);
            let back = about_up([STANDS[1], 1.5, STANDS[0]], turned);
            let position = std::array::from_fn(|i| centre[i] + back[i]);
            let camera = looking(turned, position);
            let part = |y: f32| placed(turned, [centre[0], centre[1] + y, centre[2]]);
            let places = vec![part(-1.5), part(0.0), part(1.5)];
            let taken = ms + 4.0;
            // The last one is drawn again until this one is.
            while let Some(frame) = last.as_ref().filter(|_| on < taken) {
                let (camera, moment) = frame.view.at(at(on), &mouse(on));
                let body = carried(&frame.places[1], &frame.motions[1], moment);
                shown.push((camera, super::position(&body)));
                on += 2.0;
            }
            last = Some(follow(
                last.as_ref(),
                number,
                (camera, mouse(ms - 3.0).reading),
                places,
                (at(ms), at(taken)),
                (&mouse(taken), Some(Some([GAIN, -GAIN]))),
                (&[], &[]),
            ));
            on = on.max(taken);
        }
        let shown = &shown[400..];
        let strayed = shown.iter().map(|(camera, body)| {
            let [back, right] = orbits(camera, *body).expect("who runs is in front");
            (back - STANDS[0]).hypot(right - STANDS[1])
        });
        let steps: Vec<Vector> = shown
            .windows(2)
            .map(|pair| minus(pair[1].0.position, pair[0].0.position))
            .collect();
        let uneven = steps.windows(2).map(|pair| length(minus(pair[1], pair[0])));
        (strayed.fold(0.0, f32::max), uneven.fold(0.0, f32::max))
    }

    #[test]
    fn running_and_turning_is_even() {
        let (strayed, uneven) = run(|_| 0.3, false);
        eprintln!("running: strayed {strayed}, uneven {uneven}");
        assert!(strayed < 0.02 && uneven < 0.003, "{strayed} {uneven}");
        let (strayed, uneven) = run(|s| 0.8 * (s * 4.0).sin(), false);
        eprintln!("and turning: strayed {strayed}, uneven {uneven}");
        assert!(strayed < 0.15 && uneven < 0.003, "{strayed} {uneven}");
        let (strayed, uneven) = run(|_| 0.3, true);
        eprintln!("running and pressing buttons: strayed {strayed}, uneven {uneven}");
        assert!(strayed < 0.02 && uneven < 0.003, "{strayed} {uneven}");
        let (strayed, uneven) = run(|s| 0.8 * (s * 4.0).sin(), true);
        eprintln!("and pressing buttons: strayed {strayed}, uneven {uneven}");
        assert!(strayed < 0.15 && uneven < 0.003, "{strayed} {uneven}");
    }

    /// A game has its camera swing about someone nobody sees, and begins its frames early as
    /// long as that goes on: how far what is drawn is from where the game has it.
    #[test]
    fn a_camera_does_not_drift_off_through_early_frames() {
        let start = Instant::now();
        let at = |ms: f32| start + Duration::from_secs_f32(ms / 1000.0);
        let mouse = Mouse {
            reading: [0; 2],
            behind: [0.0; 2],
        };
        let swung = |ms: f32| {
            let yaw = 5.0 * (ms - 480.0).max(0.0) / 1000.0;
            let from = about_up([0.0, 1.5, 12.0], yaw);
            looking(yaw, [from[0], 4.5, from[2]])
        };
        let mut last: Option<Before> = None;
        let (mut ms, mut on, mut off) = (0.0f32, 0.0f32, 0.0f32);
        for number in 0..100u64 {
            ms += if number < 30 { 16.0 } else { 4.0 };
            let taken = ms + 2.0;
            while let Some(frame) = last.as_ref().filter(|_| on < taken) {
                let drawn = frame.view.at(at(on), &mouse).0.position;
                off = off.max(length(minus(drawn, swung(ms).position)));
                on += 2.0;
            }
            last = Some(follow(
                last.as_ref(),
                number,
                (swung(ms), [0; 2]),
                Vec::new(),
                (at(ms), at(taken)),
                (&mouse, None),
                (&[], &[]),
            ));
        }
        // It goes 60 studs a second.
        eprintln!("early frames: off by at most {off}");
        assert!(off < 1.5, "{off}");
    }

    /// Who runs, turning as `yaw` has it, with arms and legs that swing twice a second:
    /// how far limbs come off where they are, and how unevenly they go from one refresh
    /// to the next, both at most, `with` their swing carried on or not.
    fn swings(yaw: impl Fn(f32) -> f32, with: bool) -> (f32, f32) {
        let start = Instant::now();
        let at = |ms: f32| start + Duration::from_secs_f32(ms / 1000.0);
        let mouse = Mouse {
            reading: [0; 2],
            behind: [0.0; 2],
        };
        let standing = |ms: f32| -> (Vector, f32) { ([0.0, 3.0, -0.016 * ms], yaw(ms / 1000.0)) };
        // Two arms, two legs, and what is rigid: torso, head and hat.
        let parts = |ms: f32| -> Vec<Place> {
            let (centre, turned) = standing(ms);
            let limb = |side: f32, top: f32, sign: f32| {
                let angle = sign * 0.9 * (ms / 1000.0 * std::f32::consts::TAU * 2.0).sin();
                let (s, c) = angle.sin_cos();
                let off = about_up([side, top - c, -s], turned);
                let mut place = placed(turned, std::array::from_fn(|i| centre[i] + off[i]));
                let body = placed(turned, [0.0; 3]);
                for row in 0..3 {
                    let (y, z) = (body[row * 4 + 1], body[row * 4 + 2]);
                    place[row * 4 + 1] = y * c + z * s;
                    place[row * 4 + 2] = z * c - y * s;
                }
                place
            };
            let rigid = |y: f32| placed(turned, [centre[0], centre[1] + y, centre[2]]);
            let limbs = [
                limb(-1.5, 1.0, 1.0),
                limb(1.5, 1.0, -1.0),
                limb(-0.5, -1.0, -1.0),
                limb(0.5, -1.0, 1.0),
            ];
            limbs
                .into_iter()
                .chain([0.0, 1.5, 2.0].map(rigid))
                .collect()
        };
        let mut last: Option<Before> = None;
        let mut on = 0.0f32;
        let mut shown: Vec<(f32, Vec<Vector>)> = Vec::new();
        for number in 0..200u64 {
            let ms = 16.0 * number as f32;
            let taken = ms + 4.0;
            while let Some(frame) = last.as_ref().filter(|_| on < taken) {
                let (_, moment) = frame.view.at(at(on), &mouse);
                let feet = (0..4).map(|i| {
                    let swing = match with {
                        true => frame.limbs[i].on,
                        false => Swing::default(),
                    };
                    let place = swing.on(&frame.places[i], moment.ahead);
                    let place = carried(&place, &frame.motions[i], moment);
                    // The far end of it.
                    std::array::from_fn(|row| place[row * 4 + 3] - place[row * 4 + 1])
                });
                shown.push((on, feet.collect()));
                on += 2.0;
            }
            // Seen by another, who stands still.
            let camera = looking(0.0, [0.0, 10.0, 40.0]);
            last = Some(follow(
                last.as_ref(),
                number,
                (camera, [0; 2]),
                parts(ms),
                (at(ms), at(taken)),
                (&mouse, None),
                (&[], &[]),
            ));
            on = on.max(taken);
        }
        let mut worst = (0.0f32, 0.0f32);
        for three in shown[400..].windows(3) {
            // Told from a quarter of a frame after it began.
            let truth = parts(three[1].0 - usual().as_secs_f32() * 250.0);
            for (i, place) in truth.iter().take(4).enumerate() {
                let is: Vector = std::array::from_fn(|row| place[row * 4 + 3] - place[row * 4 + 1]);
                let [a, b, c] = [0, 1, 2].map(|at: usize| three[at].1[i]);
                worst.0 = worst.0.max(length(minus(b, is)));
                worst.1 = worst.1.max(length(minus(minus(c, b), minus(b, a))));
            }
        }
        worst
    }

    /// The mouse swings, and a game's camera follows it bit by bit: how unevenly what is
    /// drawn between turns from one refresh to the next, against how fast it goes.
    #[test]
    fn a_camera_a_game_eases_is_even() {
        const GAIN: f32 = 2e-5;
        let start = Instant::now();
        let at = |ms: f32| start + Duration::from_secs_f32(ms / 1000.0);
        let mouse = |ms: f32| [(16000.0 * (ms * 0.005).sin()) as i32 as u32, 0u32];
        let (mut last, mut on, mut eased) = (None::<Before>, 0.0f32, 0.0f32);
        let mut shown = Vec::new();
        for number in 0..400u64 {
            let ms = 16.0 * number as f32;
            let taken = ms + 4.0;
            while let Some(frame) = last.as_ref().filter(|_| on < taken) {
                let mouse = Mouse {
                    reading: mouse(on),
                    behind: [0.0; 2],
                };
                shown.push((on, frame.view.at(at(on), &mouse).0.yaw()));
                on += 2.0;
            }
            let to = mouse(ms)[0] as i32 as f32 * GAIN;
            eased += (to - eased) * 0.16;
            let readings: Vec<_> = (0..64)
                .rev()
                .map(|ago| mouse(ms - 2.0 * ago as f32))
                .collect();
            last = Some(follow(
                last.as_ref(),
                number,
                (looking(eased, [0.0, 5.0, 0.0]), mouse(ms)),
                Vec::new(),
                (at(ms), at(taken)),
                (
                    &Mouse {
                        reading: mouse(taken),
                        behind: [0.0; 2],
                    },
                    Some(Some([GAIN, -GAIN])),
                ),
                (&readings, &[]),
            ));
            on = on.max(taken);
        }
        let turn = crate::latewarp::wrap_angle;
        let shown: Vec<_> = shown.into_iter().filter(|(ms, _)| *ms > 1500.0).collect();
        let steps: Vec<f32> = shown
            .windows(2)
            .map(|two| turn(two[1].1 - two[0].1))
            .collect();
        let fastest = steps.iter().fold(0.0f32, |most, step| most.max(step.abs()));
        let uneven = steps.windows(2).map(|two| (two[1] - two[0]).abs());
        let uneven = uneven.fold(0.0, f32::max);
        eprintln!("eased: a step of at most {fastest}, uneven by {uneven}");
        assert!(uneven < 0.001 && fastest < 0.0031, "{uneven} {fastest}");
    }

    #[test]
    fn an_eased_turn_stays_even_when_frames_come_early() {
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mouse = Mouse {
            reading: [0; 2],
            behind: [0.0; 2],
        };
        let (mut last, mut ms, mut previous) = (None::<Before>, 0, 0);
        for number in 0..40 {
            // The game turns at six radians a second, up to the frame before.
            let camera = looking(0.006 * previous as f32, [0.0; 3]);
            let mut frame = follow(
                last.as_ref(),
                number,
                (camera, mouse.reading),
                Vec::new(),
                (at(ms), at(ms + 2)),
                (&mouse, Some(None)),
                (&[], &[]),
            );
            frame.turning.eased = true;
            let every = match number % 10 {
                0..=4 => 16,
                5..=7 => 4,
                _ => 2,
            };
            if number >= 10 {
                let yaw = |t| frame.view.at(at(t), &mouse).0.yaw();
                for t in (ms + 2..ms + 2 + every).step_by(2) {
                    let step = crate::latewarp::wrap_angle(yaw(t + 2) - yaw(t));
                    assert!((step - 0.012).abs() < 0.001, "{t}: {step}");
                }
            }
            last = Some(frame);
            (previous, ms) = (ms, ms + every);
        }
    }

    /// A camera that the mouse does not turn, as a key held from a second in does, for
    /// two: how far it is from where that has it, and how unevenly it turns.
    #[test]
    fn a_camera_turned_by_other_than_the_mouse_is_even() {
        let start = Instant::now();
        let at = |ms: f32| start + Duration::from_secs_f32(ms / 1000.0);
        let mouse = Mouse {
            reading: [0; 2],
            behind: [0.0; 2],
        };
        let yaw = |ms: f32| 2.0 * (ms / 1000.0 - 1.0).clamp(0.0, 2.0);
        for gains in [None, Some(Some([1e-5, -1e-5]))] {
            let mut last: Option<Before> = None;
            let mut on = 0.0f32;
            let mut shown = Vec::new();
            for number in 0..240u64 {
                let ms = 16.0 * number as f32;
                let taken = ms + 4.0;
                while let Some(frame) = last.as_ref().filter(|_| on < taken) {
                    shown.push((on, frame.view.at(at(on), &mouse).0.yaw()));
                    on += 2.0;
                }
                let camera = looking(yaw(ms), [0.0, 5.0, 0.0]);
                last = Some(follow(
                    last.as_ref(),
                    number,
                    (camera, [0; 2]),
                    Vec::new(),
                    (at(ms), at(taken)),
                    (&mouse, gains),
                    (&[], &[]),
                ));
                on = on.max(taken);
            }
            let turn = crate::latewarp::wrap_angle;
            let (mut off, mut uneven, mut past) = (0.0f32, 0.0f32, 0.0f32);
            let ahead = looking(0.0, [0.0; 3]).yaw();
            let sign = turn(looking(0.1, [0.0; 3]).yaw() - ahead).signum();
            for three in shown.windows(3) {
                let ms = three[1].0;
                let strayed =
                    turn((three[1].1 - ahead) * sign - yaw(ms - usual().as_secs_f32() * 250.0));
                if (1200.0..2990.0).contains(&ms) {
                    off = off.max(strayed.abs());
                    let steps = [1, 2].map(|i| turn(three[i].1 - three[i - 1].1));
                    uneven = uneven.max((steps[1] - steps[0]).abs());
                } else if ms > 3000.0 {
                    past = past.max(strayed.abs());
                }
                if ms > 3300.0 || ms < 990.0 {
                    assert!(strayed.abs() < 0.001, "{strayed} at {ms}");
                }
            }
            eprintln!("turned by keys: {off} off, {uneven} uneven, {past} past its end");
            // A frame turns it by 0.033, and it goes on for less than two of them.
            assert!(off < 0.004 && uneven < 0.0005 && past < 0.064);
        }
    }

    #[test]
    fn limbs_swing_on() {
        for (what, yaw) in [
            ("straight", (|_| 0.3) as fn(f32) -> f32),
            ("turning", |s| 0.8 * (s * 4.0).sin()),
        ] {
            let (before, now) = (swings(yaw, false), swings(yaw, true));
            eprintln!("{what}: strayed and uneven {before:?} without, {now:?} with");
            assert!(
                now.0 < before.0 / 2.0 && now.1 < before.1 / 4.0,
                "{what}: {before:?} {now:?}"
            );
        }
    }

    #[test]
    fn who_stops_running_does_not_slide() {
        const A_FRAME: f32 = 30.0 * 0.016;
        let start = Instant::now();
        let at = |ms: f32| start + Duration::from_secs_f32(ms / 1000.0);
        let mouse = Mouse {
            reading: [0; 2],
            behind: [0.0; 2],
        };
        let mut last: Option<Before> = None;
        let (mut on, mut past, mut settled) = (0.0f32, 0.0f32, 0.0f32);
        for number in 0..120u64 {
            let ms = 16.0 * number as f32;
            let z = A_FRAME * number.min(60) as f32;
            let taken = ms + 4.0;
            while let Some(frame) = last.as_ref().filter(|_| on < taken) {
                let (camera, _) = frame.view.at(at(on), &mouse);
                let by = camera.position[2] - 12.0 - A_FRAME * 60.0;
                past = past.max(by);
                if by.abs() > 0.05 {
                    settled = on - 16.0 * 60.0;
                }
                on += 2.0;
            }
            last = Some(follow(
                last.as_ref(),
                number,
                (looking(0.0, [0.0, 4.5, z + 12.0]), [0; 2]),
                vec![placed(0.0, [0.0, 3.0, z])],
                (at(ms), at(taken)),
                (&mouse, Some(Some([1e-5, -1e-5]))),
                (&[], &[]),
            ));
        }
        eprintln!("stopping: {past} too far, for {settled} ms");
        assert!(past < 1.1 * A_FRAME && settled < 150.0, "{past} {settled}");
    }

    #[test]
    fn what_the_camera_orbits_is_told_from_others() {
        // It turns about who stands at the origin, twelve off, others about.
        let others = [[0.5, 3.0, -9.0], [6.0, 3.0, 0.0]];
        let mut orbit = Orbit::default();
        let stepped = |last: Option<Camera>, now: &Camera| {
            let last = last.unwrap_or(*now);
            Step {
                position: minus(now.position, last.position),
                back: minus(now.back, last.back),
                right: minus(now.right, last.right),
            }
        };
        let (mut seen, mut last) = (None, None);
        for frame in 0..20 {
            let yaw = 0.03 * frame as f32;
            let at = about_up([0.0, 1.5, 12.0], yaw);
            let camera = looking(yaw, [at[0], 4.5, at[2]]);
            let bodies = [others[0], others[1], [0.0, 3.0, 0.0]].map(|at| (at, [0.0; 3]));
            seen = orbit.see(
                &camera,
                stepped(last.replace(camera), &camera),
                &bodies,
                false,
            );
        }
        assert_eq!(seen, Some(2));
        let [back, right] = orbit.stands();
        assert!((back - 12.0).abs() < 0.01 && right.abs() < 0.01);

        // In first person whoever it looks at is not that.
        let (mut orbit, mut last) = (Orbit::default(), None);
        for frame in 0..200 {
            let yaw = 0.05 * (frame as f32 * 0.3).sin();
            let camera = looking(yaw, [0.0, 4.5, 30.0]);
            let step = stepped(last.replace(camera), &camera);
            let bodies = [([0.0, 3.0, 0.0], [0.0; 3])];
            assert_eq!(orbit.see(&camera, step, &bodies, false), None);
            assert_eq!(orbit.stands(), [0.0; 2], "it swings about who it aims at");
        }
    }

    #[test]
    fn aiming_at_someone_in_first_person_is_even() {
        const GAIN: f32 = 1e-5;
        let start = Instant::now();
        let at = |ms: f32| start + Duration::from_secs_f32(ms / 1000.0);
        let yaw = |ms: f32| 0.25 * (ms * 0.006).sin();
        let mouse = |ms: f32| Mouse {
            reading: [(yaw(ms) / GAIN) as i32 as u32, 0],
            behind: [0.0; 2],
        };
        let mut eye: Vector = [100.0, 4.5, 0.0];
        let mut last: Option<Before> = None;
        let (mut on, mut strayed, mut turned_off, mut swung) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for number in 0..240u64 {
            let ms = 16.0 * number as f32;
            let steps = [4.0, 3.0, 5.0, 4.0, 5.0, 3.0][number as usize % 6];
            eye[0] += 16.0 * steps / 240.0;
            // It turns a frame late.
            let turned = yaw(ms - 16.0);
            let camera = looking(turned, eye);
            // Two parts of a hand and what it holds, and someone thirty off.
            let hand = |v: Vector| {
                let v = about_up(v, turned);
                placed(turned, std::array::from_fn(|i| eye[i] + v[i]))
            };
            let places = vec![
                hand([0.6, -0.5, -1.2]),
                hand([0.5, -0.4, -2.4]),
                placed(0.0, [104.0 + 0.1 * number as f32, 3.0, -30.0]),
            ];
            let taken = ms + 4.0;
            while let Some(frame) = last.as_ref().filter(|_| on < taken) {
                let (camera, moment) = frame.view.at(at(on), &mouse(on));
                if number > 60 {
                    let held = carried(&frame.places[1], &frame.motions[1], moment);
                    let off = seen_by(&camera, minus(super::position(&held), camera.position));
                    strayed = strayed.max(length(minus(off, [0.5, -0.4, -2.4])));
                    turned_off = turned_off.max((facing(camera.right) - yaw(on)).abs());
                    swung = swung.max(camera.position[2].abs());
                }
                on += 2.0;
            }
            last = Some(follow(
                last.as_ref(),
                number,
                (camera, mouse(ms).reading),
                places,
                (at(ms), at(taken)),
                (&mouse(taken), Some(Some([GAIN, -GAIN]))),
                (&[], &[]),
            ));
            on = on.max(taken);
        }
        eprintln!("first person: hand {strayed}, turned {turned_off}, swung {swung}");
        assert!(strayed < 0.02, "what is held shakes: {strayed}");
        assert!(turned_off < 0.01, "it looks elsewhere: {turned_off}");
        assert!(swung < 0.1, "it swings about who it aims at: {swung}");
    }

    /// A rifle brought up to the eye again and again while turning, as the view
    /// magnifies by a tenth less of what is left in every frame.
    #[test]
    fn a_gun_comes_up_and_the_view_magnifies_evenly() {
        const GAIN: f32 = 1e-5;
        let start = Instant::now();
        let at = |ms: f32| start + Duration::from_secs_f32(ms / 1000.0);
        let yaw = |ms: f32| 0.25 * (ms * 0.006).sin();
        let mouse = |ms: f32| Mouse {
            reading: [(yaw(ms) / GAIN) as i32 as u32, 0],
            behind: [0.0; 2],
        };
        let eye: Vector = [100.0, 4.5, 0.0];
        // How far up it is, from when it began to.
        let up = |ms: f32| 1.0 - (-(ms % 640.0) / 160.0).exp();
        let raised = |ms: f32, at: Vector| [at[0] - 0.5 * up(ms), at[1] + up(ms), at[2]];
        const PARTS: [Vector; 3] = [[0.8, -1.7, -1.1], [1.0, -1.5, -2.0], [1.2, -1.3, -2.9]];
        let mut last: Option<Before> = None;
        let mut on = 0.0f32;
        let (mut strayed, mut magnified, mut step) = (Vec::new(), 0.0f32, 0.0f32);
        let mut before = None;
        for number in 0..240u64 {
            let ms = 16.0 * number as f32;
            let mut camera = looking(yaw(ms - 16.0), eye);
            let zoom = 1.0 + 0.2 * up(ms);
            (camera.fx, camera.fy) = (camera.fx * zoom, camera.fy * zoom);
            let places = PARTS
                .map(|part| {
                    let v = about_up(raised(ms, part), yaw(ms - 16.0));
                    placed(yaw(ms - 16.0), std::array::from_fn(|i| eye[i] + v[i]))
                })
                .to_vec();
            let taken = ms + 4.0;
            while let Some(frame) = last.as_ref().filter(|_| on < taken) {
                let (camera, moment) = frame.view.at(at(on), &mouse(on));
                // It is put down, and the view goes back, all at once.
                let settled = (on - 4.0) % 640.0 > 60.0;
                if number > 60 && settled {
                    for (part, at) in PARTS.iter().enumerate() {
                        let swung = frame.limbs[part].on.on(&frame.places[part], moment.ahead);
                        let held = carried(&swung, &frame.motions[part], moment);
                        let seen = seen_by(&camera, minus(super::position(&held), camera.position));
                        strayed.push(length(minus(seen, raised(on - 4.0, *at))));
                    }
                    let zoom = camera.fy / looking(0.0, eye).fy;
                    magnified = magnified.max((zoom - 1.0 - 0.2 * up(on - 4.0)).abs());
                    if let Some(before) = before.replace(zoom) {
                        step = step.max((zoom - before).abs());
                    }
                } else {
                    before = None;
                }
                on += 2.0;
            }
            last = Some(follow(
                last.as_ref(),
                number,
                (camera, mouse(ms).reading),
                places,
                (at(ms), at(taken)),
                (&mouse(taken), Some(Some([GAIN, -GAIN]))),
                (&[], &[]),
            ));
            on = on.max(taken);
        }
        let most = strayed.iter().copied().fold(0.0, f32::max);
        let strayed = strayed.iter().sum::<f32>() / strayed.len() as f32;
        eprintln!(
            "raised: strayed {strayed}, {most} at most; magnified {magnified} off, {step} a step"
        );
        assert!(strayed < 0.01 && most < 0.06, "{strayed}, {most} at most");
        assert!(
            magnified < 0.004 && step < 0.004,
            "{magnified}, {step} a step"
        );
    }

    /// Effects round the edges of the view, before a camera that orbits who
    /// runs and turns: how far each strays on its way, and who runs.
    #[test]
    fn what_goes_with_an_orbiting_camera_stays_on_the_screen() {
        const GAIN: f32 = 1e-5;
        const EDGES: [Vector; 5] = [
            [-3.0, 1.0, -4.0],
            [3.0, -1.0, -4.0],
            [6.0, -2.0, -8.0],
            [-6.0, 2.0, -8.0],
            [9.0, 3.0, -15.0],
        ];
        let start = Instant::now();
        let at = |ms: f32| start + Duration::from_secs_f32(ms / 1000.0);
        let yaw = |ms: f32| 0.6 * (ms * 0.003).sin();
        let mouse = |ms: f32| Mouse {
            reading: [(yaw(ms) / GAIN) as i32 as u32, 0],
            behind: [0.0; 2],
        };
        let mut last: Option<Before> = None;
        let mut on = 0.0f32;
        let (mut strayed, mut swayed, mut left) = ([0.0f32; EDGES.len()], 0.0f32, 0.0f32);
        for number in 0..240u64 {
            let ms = 16.0 * number as f32;
            let turned = yaw(ms);
            let head: Vector = [100.0 + 0.25 * number as f32, 4.5, 0.0];
            let behind = about_up([0.0, 0.0, 12.0], turned);
            let eye: Vector = std::array::from_fn(|i| head[i] + behind[i]);
            let camera = looking(turned, eye);
            let mut places: Vec<Place> = EDGES
                .iter()
                .map(|&v| {
                    let v = about_up(v, turned);
                    placed(turned, std::array::from_fn(|i| eye[i] + v[i]))
                })
                .collect();
            places.push(placed(1.0, head));
            places.push(placed(1.0, [head[0], 3.0, 0.0]));
            places.push(placed(1.0, [head[0], 3.0, -9.0]));
            let taken = ms + 4.0;
            while let Some(frame) = last.as_ref().filter(|_| on < taken) {
                let (camera, moment) = frame.view.at(at(on), &mouse(on));
                let seen = |i: usize| {
                    let place = carried(&frame.places[i], &frame.motions[i], moment);
                    seen_by(&camera, minus(super::position(&place), camera.position))
                };
                if number > 60 {
                    for (i, edge) in EDGES.iter().enumerate() {
                        strayed[i] = strayed[i].max(length(minus(seen(i), *edge)));
                    }
                    swayed = swayed.max(length(minus(seen(EDGES.len()), [0.0, 0.0, -12.0])));
                    // Who runs beside goes on in the world, whatever turns.
                    let beside = carried(&frame.places[7], &frame.motions[7], moment);
                    left = left.max((super::position(&beside)[2] + 9.0).abs());
                }
                on += 2.0;
            }
            last = Some(follow(
                last.as_ref(),
                number,
                (camera, mouse(ms).reading),
                places,
                (at(ms), at(taken)),
                (&mouse(taken), Some(Some([GAIN, -GAIN]))),
                (&[], &[]),
            ));
            on = on.max(taken);
        }
        eprintln!("edges {strayed:?}, who runs {swayed}, and beside {left}");
        assert!(strayed.iter().all(|&far| far < 0.05), "{strayed:?}");
        assert!(swayed < 0.3, "{swayed}");
        assert!(left < 0.05, "{left}");
    }

    /// Two people wave, each by bones of their own, and the first of them leaves.
    #[test]
    fn bones_bend_on_also_when_someone_leaves() {
        let arm = |phase: f32| {
            let angle = 0.5 * (phase * 0.25).sin();
            vec![
                placed(0.0, [0.0; 3]),
                placed(angle, [0.4, 0.5 + 0.1 * angle, 0.0]),
            ]
        };
        let other = |phase: f32| vec![placed(1.5, [0.0; 3]), arm(phase * 0.5).remove(1)];
        let mut last = Vec::new();
        let (mut ahead, mut left) = (0.0f32, 0.0f32);
        for frame in 0..40 {
            let now = frame as f32;
            let all = match frame < 20 {
                true => vec![other(now), arm(now)],
                false => vec![arm(now)],
            };
            last = super::bent(all, &last, (1.0, false));
            let arms = last.last().unwrap();
            let bone = arms.limbs[1].on.on(&arms.places[1], 0.5);
            let truth = arm(now + 0.5)[1];
            if frame > 3 {
                ahead = ahead.max(super::spun(&bone, &truth));
                left = left.max(super::spun(&arms.places[1], &truth));
            }
        }
        eprintln!("bones off by {ahead} carried on, {left} left as they were");
        assert!(ahead < left / 5.0, "{ahead} against {left}");
        // Nor does one that stays still.
        let still = vec![placed(0.3, [0.2; 3])];
        let first = super::bent(vec![still.clone()], &[], (1.0, false));
        let next = super::bent(vec![still], &first, (1.0, false));
        assert_eq!(next[0].limbs[0].on, super::Swing::default());
    }

    #[test]
    fn frames_are_made_between_those_with_room_for_them() {
        let ms = Duration::from_millis;
        assert!(super::has_room(ms(8), Some(ms(2))));
        assert!(!super::has_room(ms(2), Some(ms(2))));
        assert!(super::has_room(ms(2), None));
    }

    #[test]
    fn places_end_where_something_else_begins() {
        let mut floats = [
            placed(0.3, [10.0, 3.0, -177.0]),
            placed(1.0, [11.0, 3.0, -177.0]),
        ]
        .concat();
        floats.extend([0.25; 24]);
        let at = |floats: &[f32]| places(floats).map(|(at, _)| at).collect::<Vec<_>>();
        assert_eq!(at(&floats), [0, 12]);
        assert_eq!(at(&[0.25; 24]), []);
        // Of many drawn at once, each has more after its place.
        let instances: Vec<f32> = (0..73)
            .flat_map(|i| {
                let place = placed(0.1, [i as f32 + 2.0, 3.0, 0.0]);
                place
                    .into_iter()
                    .chain([1.0; INSTANCE_FLOATS - PLACE_FLOATS])
            })
            .collect();
        assert_eq!(instances.len() * 4, PLACES_BYTES);
        let all: Vec<_> = (0..73).map(|i| i * INSTANCE_FLOATS).collect();
        assert_eq!(at(&instances), all);
    }

    #[test]
    fn bodies_are_found_in_every_buffer_the_frame_goes_on_in() {
        use ash::vk::Handle;
        let floats = [1.0, 2.0].map(|x| placed(0.3, [x + 10.0, 3.0, 0.0]));
        let [first, second, other] = [1, 2, 3].map(super::vk::Buffer::from_raw);
        let block = |buffer, at: usize| Block {
            at: floats[at].as_ptr() as usize,
            length: size_of_val(&floats[at]),
            buffer,
            offset: 256,
            copied: false,
        };
        // At the same offset, and one where nothing says it is written anew.
        let blocks = [block(first, 0), block(second, 1), block(other, 0)];
        let found = super::placed_in(&[first, second], blocks.iter());
        let found: Vec<_> = found
            .iter()
            .map(|(at, place)| (at.buffer, place[3]))
            .collect();
        assert_eq!(found, [(first, 11.0), (second, 12.0)]);
    }

    #[test]
    fn a_body_and_all_it_wears_go_one_way() {
        // A head, and what is on it facing the same way, closer together than
        // it walks in a frame; a leg that swings; and a rock beside them.
        let body = |x: f32, swing: f32| {
            vec![
                placed(0.1, [x, 4.5, -177.0]),
                placed(0.1, [x + 0.1, 4.9, -177.0]),
                placed(0.1, [x + 0.25, 4.6, -177.0]),
                placed(0.1, [x + 0.47, 4.6, -177.0]),
                placed(0.1, [x, 3.0, -177.0]),
                placed(0.1 + swing, [x + swing, 1.0, -177.0]),
            ]
        };
        let rock = placed(0.7, [11.0, 1.0, -178.0]);
        let mut before = body(10.0, 0.0);
        before.push(rock);
        // Drawn in another order, with something new put on.
        let mut now = body(10.25, 0.2);
        now.reverse();
        now.push(placed(1.4, [10.3, 5.0, -177.0]));
        now.push(rock);
        let ways = moves(&now, &before, [0.0; 3], 0.0);
        assert_eq!(ways[7], Motion::default(), "what stands still stays");
        let went: Vec<_> = ways.iter().map(|way| way.went).collect();
        for went in &went[..7] {
            assert!((went[0] - 0.25).abs() < 1e-3, "{went:?}");
            assert!(went[1].abs() < 1e-3 && went[2].abs() < 1e-3, "{went:?}");
        }
        assert!(went[..7].iter().all(|w| *w == went[0]), "it comes apart");

        // What the camera follows goes just as it does.
        let camera = [0.26, 0.0, 0.0];
        assert_eq!(moves(&now, &before, camera, 0.0)[0].went, camera);
        // One put elsewhere, or new, is left where it is.
        let far = body(80.0, 0.0);
        let gone = moves(&far, &before, camera, 0.0);
        assert!(gone.iter().all(|way| *way == Motion::default()));

        // Many of them are told apart well within a frame.
        let crowd = |x: f32| -> Vec<Place> {
            let bodies = (0..20).flat_map(|i| {
                (0..5).flat_map(move |j| body(x + 9.0 * i as f32 + 0.07 * j as f32, 0.0))
            });
            bodies.collect()
        };
        let start = Instant::now();
        let went = moves(&crowd(10.25), &crowd(10.0), [0.0; 3], 0.0);
        eprintln!("{} places in {:?}", went.len(), start.elapsed());
        assert!(
            went.iter().all(|w| (w.went[0] - 0.25).abs() < 1e-3),
            "{went:?}"
        );
    }

    /// What goes another way right beside a body is not taken for where it goes,
    /// whichever comes first.
    #[test]
    fn a_body_goes_its_way_beside_what_goes_another() {
        const WENT: f32 = 0.27;
        let scene = |frame: i32| -> Vec<Place> {
            let x = WENT * frame as f32;
            let part = |i: i32| {
                let (up, along) = (0.5 * i as f32, 0.1 * (i * i % 7) as f32);
                placed(0.1, [x + along, up, 0.0])
            };
            // Four things near one another, each on its own way past it.
            let past = |i: i32| {
                let gone = (0.9 + 0.35 * i as f32) * frame as f32;
                placed(0.1, [x - 2.0, 0.7 * i as f32, 2.0 - gone % 3.0])
            };
            (0..9).map(part).chain((0..4).map(past)).collect()
        };
        let mut worst = 0.0f32;
        for frame in 0..40 {
            let (before, now) = (scene(frame), scene(frame + 1));
            for turned in [false, true] {
                let mut order: Vec<usize> = (0..now.len()).collect();
                if turned {
                    order.reverse();
                }
                let places: Vec<Place> = order.iter().map(|&i| now[i]).collect();
                let ways = moves(&places, &before, [0.0; 3], 0.0);
                for (way, _) in ways.iter().zip(&order).filter(|(_, at)| **at < 9) {
                    worst = worst.max(length(minus(way.went, [WENT, 0.0, 0.0])));
                }
            }
        }
        eprintln!("beside what goes another way: {worst} off its own");
        assert!(worst < 0.05, "{worst}");
    }

    #[test]
    fn a_body_turns_in_one_piece_and_with_the_camera_it_follows() {
        // A torso, a head, and a hat worn off to one side of it.
        let body = |yaw: f32, x: f32| -> Vec<Place> {
            let (s, c) = yaw.sin_cos();
            let parts = [[0.0, 3.0, 0.0], [0.0, 4.5, 0.0], [0.8, 4.9, 0.0]];
            parts
                .map(|[a, y, b]| placed(yaw, [x + c * a + s * b, y, -177.0 + c * b - s * a]))
                .to_vec()
        };
        let (before, now) = (body(0.4, 10.0), body(0.5, 10.25));
        let on = |camera_yaw: f32| at_moment(0.5, 0.0, camera_yaw);
        let near = |a: &[f32], b: &Place| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 0.02);

        // By itself it goes on turning as it did.
        let ways = moves(&now, &before, [0.0; 3], 0.0);
        for ((place, way), next) in now.iter().zip(&ways).zip(&body(0.55, 10.375)) {
            assert!((way.yaw - 0.1).abs() < 1e-3 && !way.with_camera, "{way:?}");
            let on = carried(place, way, on(9.0));
            assert!(near(&on, next), "{on:?} for {next:?}");
        }
        // Turning as the camera does, it goes where the mouse has turned that.
        let ways = moves(&now, &before, [0.25, 0.0, 0.0], 0.1);
        for ((place, way), next) in now.iter().zip(&ways).zip(&body(0.3, 10.375)) {
            assert!(way.with_camera, "{way:?}");
            let on = carried(place, way, on(-0.2));
            assert!(near(&on, next), "{on:?} for {next:?}");
        }
        // The camera orbiting it does not turn it.
        let ways = moves(&body(0.4, 10.25), &before, [0.25, 0.0, 0.0], 0.1);
        assert!(
            ways.iter()
                .all(|way| !way.with_camera && way.yaw.abs() < 1e-3)
        );

        // A camera faces about as a body does.
        let right = |yaw: f32| [yaw.cos(), 0.0, -yaw.sin()];
        assert!((facing(right(0.5)) - facing(right(0.4)) - 0.1).abs() < 1e-5);
    }

    #[test]
    fn every_copy_of_the_camera_turns_and_nothing_else_does() {
        let from = Camera {
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            back: [0.0, 0.0, 1.0],
            position: [7750.0, 6.8, -165.0],
            fx: 0.8,
            fy: 1.4,
            near: 0.1,
        };
        let to = from.turned(0.1, -0.05, 12.0);
        let block = |camera: &Camera| {
            let mut floats = vec![0.25f32; BLOCK_BYTES / 4];
            for (at, row) in camera.rows().iter().enumerate() {
                floats[at * 4..at * 4 + 4].copy_from_slice(row);
            }
            floats[8..12].copy_from_slice(&[0.0, 0.0, 0.0, camera.near]);
            floats[12..16].copy_from_slice(&camera.rows()[2]);
            for at in 0..4 {
                floats[32 + at * 4..36 + at * 4].copy_from_slice(&camera.axis(at));
            }
            // How far off a place is, to look its lights up by.
            floats[228..232].copy_from_slice(&from.rows()[2]);
            floats
        };
        let (before, expected) = (block(&from), block(&to));
        let after = turned(&before, &from, &to);
        for (at, (a, b)) in after.iter().zip(&expected).enumerate() {
            assert!((a - b).abs() < 2e-3, "float {at}: {a} for {b}");
        }
        assert_ne!(before, after);
        let bytes: Vec<_> = after.iter().flat_map(|f| f.to_le_bytes()).collect();
        assert!(Camera::recognize(&bytes).is_some(), "still a camera");
        assert_eq!(turned(&before, &from, &from), before);
    }

    /// What DLSS is told of two frames, each drawn more than once: it goes from where the
    /// first was drawn last to wherever the second is by now.
    #[test]
    fn dlss_is_told_of_the_picture_shown_before_the_frame() {
        let camera = |x: f32| Camera {
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            back: [0.0, 0.0, 1.0],
            position: [x, 0.0, 0.0],
            fx: 1.0,
            fy: 1.0,
            near: 0.1,
        };
        let place = |x: f32| [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -9.0];
        let telling = |x: f32| Telling {
            block: Block {
                at: 0,
                length: 0,
                buffer: vk::Buffer::null(),
                offset: 0,
                copied: true,
            },
            was: Some(camera(x - 1.0)),
            movers: vec![(
                Mover {
                    now: place(x),
                    was: place(x - 1.0),
                },
                Motion {
                    went: [1.0, 0.0, 0.0],
                    ..Motion::default()
                },
                Swing::default(),
            )],
        };
        let moment = |ahead: f32| Moment {
            ahead,
            easing: EASING,
            off: Easing::after(1.0, EASING),
            quick: Easing::after(1.0, QUICK_EASING),
            camera_yaw: 0.0,
            from: camera(0.0),
            to: camera(0.0),
        };
        // The cameras' places are the fourth row and the eighth, and then the body's.
        let told = |telling: &Telling, number: u64, at: f32, ahead: f32| {
            let told = telling.now(number, &camera(at), moment(ahead));
            [told[12], told[28], told[48 + 3], told[48 + 12 + 3]]
        };
        let near = |a: [f32; 4], b: [f32; 4]| {
            assert!(
                a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-3),
                "{a:?} {b:?}"
            );
        };
        let (first, second) = (telling(1.0), telling(2.0));
        // Nothing is known of the frame before but what the program had.
        near(told(&first, 100, 1.0, 0.0), [1.0, 0.0, 1.0, 0.0]);
        near(told(&first, 100, 1.6, 0.6), [1.6, 0.0, 1.6, 0.0]);
        near(told(&second, 101, 2.0, 0.0), [2.0, 1.6, 2.0, 1.6]);
        // The first may be drawn once more after that.
        near(told(&first, 100, 1.7, 0.7), [1.7, 0.0, 1.7, 0.0]);
        near(told(&second, 101, 2.5, 0.5), [2.5, 1.7, 2.5, 1.7]);
    }

    /// Who turns back is carried on by the speed that was read, where two frames tell the way
    /// it went; and what nothing was read of goes on as it did.
    #[test]
    fn who_turns_back_is_carried_on_by_the_speed_that_is_read() {
        let place = |x: f32| [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, 4.0, 0.0, 0.0, 1.0, -9.0];
        let speed = 16.0;
        let now = [place(1.0), place(50.0)];
        let back = Going {
            at: [1.0, 4.0, -9.0],
            speed: [-speed, 0.0, 0.0],
            turn: 3.0,
            body: 1,
            sent: false,
        };
        let near = |a: Option<(Vector, f32)>, b: Vector| {
            let (went, turned) = a.unwrap();
            length(minus(went, b)) < 1e-4 && (turned - 3.0 / 120.0).abs() < 1e-6
        };
        let step = speed / 120.0;
        assert!(near(
            goes(&now, (None, &[0]), &[back], 1.0 / 120.0),
            [-step, 0.0, 0.0]
        ));
        // It may have gone on since it was drawn, by a frame but not by several.
        let later = |by: f32| Going {
            at: [1.0 - by, 4.0, -9.0],
            ..back
        };
        assert!(goes(&now, (None, &[0]), &[later(step)], 1.0 / 120.0).is_some());
        assert_eq!(
            goes(&now, (None, &[0]), &[later(step * 3.0)], 1.0 / 120.0),
            None
        );
        assert_eq!(goes(&now, (None, &[1]), &[back], 1.0 / 120.0), None);
        assert_eq!(goes(&now, (None, &[0]), &[], 1.0 / 120.0), None);
        // Another's is moved by what the server says.
        let sent = Going { sent: true, ..back };
        assert_eq!(goes(&now, (None, &[0]), &[sent], 1.0 / 120.0), None);
    }

    /// Two who stand shoulder to shoulder, each with a hat that nothing is told of.
    #[test]
    fn who_stands_close_is_still_another() {
        let place = |x: f32, y: f32| [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, y, 0.0, 0.0, 1.0, 0.0];
        let now = [
            place(0.0, 3.0),
            place(2.0, 3.0),
            place(0.1, 5.0),
            place(2.1, 5.0),
        ];
        let part = |x: f32, body: u64| Going {
            at: [x, 3.0, 0.0],
            speed: [0.0; 3],
            turn: 0.0,
            body,
            sent: false,
        };
        let all = vec![0, 1, 2, 3];
        let frame = 1.0 / 60.0;
        let two = apart(&now, all.clone(), &[part(0.0, 7), part(2.0, 8)], frame);
        assert_eq!(two, [(Some(7), vec![0, 2]), (Some(8), vec![1, 3])]);
        // One in the other, and both a frame further on than they were drawn.
        let within = [place(0.0, 3.0), place(0.2, 3.0)];
        let on = |x: f32, body: u64| Going {
            speed: [18.0, 0.0, 0.0],
            ..part(x + 18.0 * frame, body)
        };
        let two = apart(&within, vec![0, 1], &[on(0.0, 7), on(0.2, 8)], frame);
        assert_eq!(two, [(Some(7), vec![0]), (Some(8), vec![1])]);
        for (of, one) in [(None, vec![]), (Some(7), vec![part(0.0, 7), part(2.0, 7)])] {
            assert_eq!(apart(&now, all.clone(), &one, frame), [(of, all.clone())]);
        }
    }
}
