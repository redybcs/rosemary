//! `ROSEMARY_TICK_FPS`: how many frames a second the program makes, for one
//! whose game goes wrong when its frames come faster. Between them its last
//! frame is drawn again, by the commands it was drawn with, from where the
//! mouse has turned the camera since, with the camera and the bodies in the
//! scene carried on as they moved between the program's last two frames.
//!
//! FIXME (ACCURACY): where things are carried to is a guess, up to one of the
//! program's frames ahead. Bodies go on and turn, but their
//! limbs do not swing. What the program left out as out of view stays left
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
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use ash::vk;
use static_init::dynamic;

use crate::encoder::Submission;
use crate::gpu::Gpu;
use crate::latewarp::{CAMERA_BYTES, Camera, Mouse};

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

pub(crate) fn on() -> bool {
    RATE.is_some()
}

/// The program answers a button or key in the frame after it came. So as not to
/// have it wait for that, a frame is let begin early for each, up to so many: a
/// game that goes wrong at more frames than it is held to would with more.
struct Early {
    /// A button or key came, and no frame has begun since.
    asked: bool,
    /// How many frames may begin early, as of when.
    left: f32,
    as_of: Option<Instant>,
}

const MOST_EARLY: f32 = 4.0;
const EARLY_PER_SECOND: f32 = 20.0;
/// No frame begins sooner than this after the last.
pub(crate) const SOONEST: Duration = Duration::from_millis(4);

static EARLY: (Mutex<Early>, Condvar) = (
    Mutex::new(Early {
        asked: false,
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
        EARLY.0.lock().unwrap_or_else(|e| e.into_inner()).asked = true;
        EARLY.1.notify_all();
    }
}

/// Wait until `due`, when the program's next frame begins, or for a button or
/// key, but until `soonest` at least.
pub(crate) fn wait_until(due: Instant, soonest: Instant) {
    let mut early = EARLY.0.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let now = Instant::now();
        let hurried = early.asked && early.affords(now);
        if now >= due {
            break;
        }
        if hurried && now >= soonest {
            early.left -= 1.0;
            crate::latewarp::note_early();
            break;
        }
        let until = if hurried { soonest.min(due) } else { due };
        early = EARLY
            .1
            .wait_timeout(early, until.saturating_duration_since(now))
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    early.asked = false;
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
}

impl Writer {
    fn new(
        gpu: &'static Gpu,
        times: vk::QueryPool,
        counts: Vec<vk::QueryPool>,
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
/// The most of a buffer searched for them.
const PLACES_BYTES: usize = 4096;
/// A body or camera that went further than this in one frame was put there.
const LEAP: f32 = 5.0;
/// A camera whose step changed by this much was put there, unless it goes on so.
const PUT: f32 = 1.0;
/// A body whose axes changed by more than this in one frame is another one.
const SPIN: f32 = 0.35;

/// How many floats at the start of `floats` are places.
fn places(floats: &[f32]) -> usize {
    let placed = |place: &&Place| {
        let rows = place.as_chunks::<4>().0;
        let along = |a: usize, b: usize| (0..3).map(|i| rows[a][i] * rows[b][i]).sum::<f32>();
        place.iter().all(|value| value.is_finite())
            && (0..3).all(|row| (along(row, row) - 1.0).abs() < 0.02)
            && [(0, 1), (0, 2), (1, 2)]
                .iter()
                .all(|&(a, b)| along(a, b).abs() < 0.02)
            && rows.iter().any(|row| row[3].abs() > 1.0)
    };
    let (all, _) = floats.as_chunks::<PLACE_FLOATS>();
    all.iter().take_while(placed).count() * PLACE_FLOATS
}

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
    /// Radians it turned by, about the world's up.
    yaw: f32,
    /// It turns with the camera, so with the mouse and not on by itself.
    with_camera: bool,
    /// How far off the frame before had it when this one took over: where it
    /// was, and its yaw.
    off: Vector,
    yaw_off: f32,
    /// How fast it went another way than this, with what makes up for that and
    /// for `off` together: see [`Moment::glide`].
    off_rate: Vector,
    yaw_rate: f32,
    /// It is held before the camera, as a hand is in first person.
    held: bool,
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
        let mut order: Vec<usize> = (0..places.len()).collect();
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
    let still = |place: &Place| {
        // Less than anyone could see from where the camera is.
        let least = (UNSEEN_STEP * length(minus(position(place), eye))).max(1e-4);
        before
            .near(position(place), least)
            .any(|at| spun(place, &before.places[at]) < least && !going(at))
    };
    let mut left: Vec<bool> = now.iter().map(|place| !still(place)).collect();
    let sorted = Sorted::new(now);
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
    (!same.is_empty()).then(|| Way {
        went: middle(same.iter().map(|(_, gone, _)| *gone)),
        centre: middle(same.iter().map(|&(part, ..)| position(&now[part]))),
        same,
    })
}

/// How a body that went this `way` among `now` goes on.
fn motion(now: &[Place], way: &Way, before: Then, camera: Seen, followed: bool) -> Motion {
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
    let turning = camera.yaw.abs() > LEAST_TURN;
    let turns_too = (yaw - camera.yaw).abs() < 0.25 * camera.yaw.abs();
    let mut motion = Motion {
        centre: way.centre,
        // Exactly as the camera, or it would shake before it.
        went: if followed { camera.went } else { went },
        yaw: turned,
        with_camera: followed && turning && turns_too,
        held: false,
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
        motion.held = match length(left) > 0.02 {
            true => length(strayed) < 0.5 * length(left) && (near || turns_too),
            false => before.motions[one].held,
        };
    } else if !followed {
        motion.held = before.motions[one].held;
    }
    // It goes on from where the frame before has it by now, and as fast.
    let off = |motion: &Motion, then: Moment, now: Moment| {
        let was = |at: usize| carried(&before.places[at], &before.motions[at], then);
        let turns = same
            .iter()
            .map(|&(part, at)| turned_by(&was(at), &carried(part, motion, now)));
        let off =
            middle(same.iter().map(|&(part, at)| {
                minus(position(&was(at)), position(&carried(part, motion, now)))
            }));
        (median(turns.collect()), off)
    };
    let (yaw_off, _) = off(&motion, before.moment, camera.moment);
    if yaw_off.abs() < MOST_TURN_EASED && !motion.held {
        let (soon, _) = off(&motion, before.soon, camera.soon);
        (motion.yaw_off, motion.yaw_rate) = (yaw_off, glide(yaw_off, soon));
    }
    let (_, is) = off(&motion, before.moment, camera.moment);
    let (_, soon) = off(&motion, before.soon, camera.soon);
    (motion.off, motion.off_rate) = eased(is, soon);
    motion
}

/// The middle of `of` along each axis.
fn middle(of: impl Iterator<Item = Vector> + Clone) -> Vector {
    std::array::from_fn(|axis| median(of.clone().map(|v| v[axis]).collect()))
}

/// `place` carried on by its body's `motion` to `moment`.
fn carried(place: &Place, motion: &Motion, moment: Moment) -> Place {
    if motion.held {
        let (from, to) = (&moment.from, &moment.to);
        let along = |v: Vector| before(to, seen_by(from, v));
        let at = along(minus(position(place), from.position));
        let mut out = *place;
        for column in 0..3 {
            let axis = along([place[column], place[4 + column], place[8 + column]]);
            (0..3).for_each(|row| out[row * 4 + column] = axis[row]);
        }
        for row in 0..3 {
            out[row * 4 + 3] = to.position[row]
                + at[row]
                + motion.off[row] * moment.off
                + motion.off_rate[row] * moment.glide;
        }
        return out;
    }
    let yaw = motion.yaw_off * moment.off
        + motion.yaw_rate * moment.glide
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
            + motion.off[row] * moment.off
            + motion.off_rate[row] * moment.glide;
    }
    out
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
    /// The scene's camera, how far the mouse was when it was set, and the
    /// drawable the frame goes into.
    pub(crate) frame: Option<(Camera, [u32; 2], vk::Image)>,
}

/// The program's last frame, to tell how things move.
struct Before {
    number: u64,
    view: View,
    orbit: Orbit,
    /// Of its yaw and pitch.
    turning: [Turning; 2],
    places: Vec<Place>,
    /// Of each of the places.
    motions: Vec<Motion>,
}

/// Seconds in which most of what a guess was wrong by is made up for.
///
/// A new frame is never quite where the last was carried to, and going there
/// at once would shake the picture at the program's own rate.
const EASING: f32 = 0.03;
/// Being wrong by more than this is not eased: it was put there.
const MOST_EASED: f32 = 3.0;
const MOST_TURN_EASED: f32 = 0.5;
/// Nor does what goes another way by more than this a second go on as it did:
/// it stopped, or set off, and would slide.
const MOST_SPEED_EASED: f32 = 8.0;
/// How much later to look, to tell how fast things go.
const SOON: Duration = Duration::from_millis(2);

/// What goes with [`Moment::glide`] for what is `off` now, and by so much
/// [`SOON`], to begin as fast as that says.
fn glide(off: f32, soon: f32) -> f32 {
    (soon - off) / SOON.as_secs_f32() + off / EASING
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
    /// How far the camera goes in a frame, but for its turning.
    moved: Vector,
    /// When the program began the frame.
    began: Instant,
    /// When it took over from the frame before, and how far off that was then:
    /// where it was, and its yaw and pitch.
    since: Instant,
    off: Vector,
    turn_off: [f32; 2],
    /// As [`Motion::off_rate`].
    off_rate: Vector,
    turn_rate: [f32; 2],
}

/// How far on from a frame it is.
#[derive(Clone, Copy)]
struct Moment {
    /// In frames.
    ahead: f32,
    /// How much of what the guess was wrong by is still to be made up for.
    off: f32,
    /// Seconds since it took over, by that much: with what is `off` by itself the
    /// speed of things would change at once, at the program's own rate.
    glide: f32,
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
            off: (-eased / EASING).exp(),
            glide: eased * (-eased / EASING).exp(),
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
        if let Some(gains) = self.gains {
            let [yaw, pitch] = std::array::from_fn(|axis| {
                let since = mouse.reading[axis].wrapping_sub(self.odometer[axis]) as i32 as f32;
                gains[axis] * (since + mouse.behind[axis] + self.unused[axis])
                    + self.turn_off[axis] * moment.off
                    + self.turn_rate[axis] * moment.glide
            });
            let [back, right] = self.stands;
            camera = camera.turned(yaw, pitch, back);
            for (i, position) in camera.position.iter_mut().enumerate() {
                *position += right * (camera.right[i] - self.camera.right[i]);
            }
        }
        for (i, position) in camera.position.iter_mut().enumerate() {
            *position += self.moved[i] * moment.ahead
                + self.off[i] * moment.off
                + self.off_rate[i] * moment.glide;
        }
        camera
    }

    /// Take over at `now` from `before`, from where that has the camera and as
    /// fast as it goes there.
    fn take_over(&mut self, before: &View, now: Instant, mouse: &Mouse) {
        self.since = now;
        let was = [now, now + SOON].map(|then| before.at(then, mouse).0);
        if self.gains.is_some() {
            let [off, soon] = [0, 1].map(|i| {
                let is = self.at(now + SOON * i as u32, mouse).0;
                [
                    crate::latewarp::wrap_angle(was[i].yaw() - is.yaw()),
                    was[i].pitch() - is.pitch(),
                ]
            });
            if off.iter().all(|off| off.abs() < MOST_TURN_EASED) {
                self.turn_off = off;
                self.turn_rate = std::array::from_fn(|axis| glide(off[axis], soon[axis]));
            }
        }
        let [off, soon] = [0, 1].map(|i| {
            let is = self.at(now + SOON * i as u32, mouse).0;
            minus(was[i].position, is.position)
        });
        (self.off, self.off_rate) = eased(off, soon);
    }
}

/// What to ease of being `off` by this much, and by so much [`SOON`].
fn eased(off: Vector, soon: Vector) -> (Vector, Vector) {
    if length(off) >= MOST_EASED {
        return ([0.0; 3], [0.0; 3]);
    }
    let soon = match length(minus(soon, off)) < MOST_SPEED_EASED * SOON.as_secs_f32() {
        true => soon,
        false => off,
    };
    (off, std::array::from_fn(|i| glide(off[i], soon[i])))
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
    fn see(&mut self, camera: &Camera, step: Step, bodies: &[(Vector, Vector)]) -> Option<usize> {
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
            self.unseen += 1;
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

/// How the program turns its camera about one axis by the mouse: so much for
/// what it was given since the frame before, and so much for what it was given
/// in the frame before that, which it had not come to yet.
///
/// Fitted over the last few frames, since a game turns less for the same motion
/// while it aims.
#[derive(Clone, Copy, Default)]
struct Turning {
    /// What it was given for the last frame.
    gave: f32,
    now_now: f64,
    last_last: f64,
    now_last: f64,
    now_turned: f64,
    last_turned: f64,
}

const TURNING_DECAY: f64 = 0.9;

impl Turning {
    /// It was given `gave` steps, and `turned` by this many radians.
    fn learn(&mut self, gave: f32, turned: f32) {
        let (now, last) = (f64::from(gave), f64::from(self.gave));
        self.gave = gave;
        if gave == 0.0 && last == 0.0 {
            return;
        }
        for (sum, sample) in [
            (&mut self.now_now, now * now),
            (&mut self.last_last, last * last),
            (&mut self.now_last, now * last),
            (&mut self.now_turned, now * f64::from(turned)),
            (&mut self.last_turned, last * f64::from(turned)),
        ] {
            *sum = *sum * TURNING_DECAY + sample;
        }
    }

    /// Radians a step turns it by, when that is `usual` over a longer while,
    /// and how many of the last steps it has yet to turn by.
    fn told(&self, usual: f32) -> (f32, f32) {
        let area = self.now_now * self.last_last - self.now_last * self.now_last;
        let all = self.now_now + 2.0 * self.now_last + self.last_last;
        if self.now_now.min(self.last_last) < 1e4 || all <= 0.0 {
            return (usual, 0.0);
        }
        let (now, last) = match area > 1e-3 * self.now_now * self.last_last {
            true => (
                (self.now_turned * self.last_last - self.last_turned * self.now_last) / area,
                (self.last_turned * self.now_now - self.now_turned * self.now_last) / area,
            ),
            // Turning so evenly, which of the two it was cannot be told.
            false => ((self.now_turned + self.last_turned) / all, 0.0),
        };
        let gain = now + last;
        let like = gain / f64::from(usual);
        if !(0.1..10.0).contains(&like) {
            return (usual, 0.0);
        }
        let late = (last / gain).clamp(0.0, 1.0) as f32;
        (gain as f32, late * self.gave)
    }
}

static BEFORE: Mutex<Option<Before>> = Mutex::new(None);

/// How long the program's frames are apart.
fn usual() -> Duration {
    interval().unwrap_or(Duration::from_millis(16))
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
    (mouse, gains): (&Mouse, Option<[f32; 2]>),
) -> Before {
    let mut orbit = before.map(|before| before.orbit).unwrap_or_default();
    let mut turning = before.map(|before| before.turning).unwrap_or_default();
    let mut view = View {
        camera,
        odometer,
        unused: [0.0; 2],
        stands: orbit.stands(),
        gains,
        moved: [0.0; 3],
        began,
        since: now,
        off: [0.0; 3],
        turn_off: [0.0; 2],
        off_rate: [0.0; 3],
        turn_rate: [0.0; 2],
    };
    let mut motions = vec![Motion::default(); places.len()];
    let before = before.filter(|before| !camera.cut_from(&before.view.camera));
    if let Some(before) = before {
        let was = &before.view.camera;
        let usual = usual();
        let every = began.saturating_duration_since(before.view.began);
        let pace = usual.as_secs_f32() / every.clamp(usual / 2, usual * 3).as_secs_f32();
        // Too soon after the last to tell how things go: they go on as they did.
        let hurried = every < usual * 3 / 4;
        // Nor may it have moved its bodies yet: its camera is carried on, and who
        // ran before it stays there.
        let going = |at: usize| hurried && before.motions[at].went != [0.0; 3];
        let sorted = Sorted::new(&before.places);
        let ways: Vec<(Vec<usize>, Way)> = moving(&places, &sorted, camera.position, going)
            .into_iter()
            .filter_map(|body| way(&places, &body, &sorted, &before.motions).map(|way| (body, way)))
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
        let followed = orbit.see(&camera, step, &bodies);
        view.stands = orbit.stands();
        let [back, right] = view.stands;
        let moved: Vector =
            std::array::from_fn(|i| step.position[i] - back * step.back[i] - right * step.right[i]);
        if length(moved) <= LEAP {
            // Who runs forward runs where the camera looks.
            let then = about_up(before.view.moved, yaw);
            let moved = moved.map(|v| v * pace);
            view.moved = match hurried || put && length(minus(moved, then)) > PUT {
                true => then,
                false => evened(moved, then),
            };
        }
        if let Some(gains) = gains {
            let turned = [
                crate::latewarp::wrap_angle(camera.yaw() - was.yaw()),
                camera.pitch() - was.pitch(),
            ];
            let mut told = gains;
            for axis in 0..2 {
                let then = before.view.odometer[axis];
                let gave = odometer[axis].wrapping_sub(then) as i32 as f32;
                turning[axis].learn(gave, turned[axis]);
                (told[axis], view.unused[axis]) = turning[axis].told(gains[axis]);
            }
            view.gains = Some(told);
        }
        view.take_over(&before.view, now, mouse);
        let then = Then {
            places: &before.places,
            motions: &before.motions,
            moment: before.view.at(now, mouse).1,
            soon: before.view.at(now + SOON, mouse).1,
        };
        let seen = Seen {
            went: view.moved,
            pace,
            hurried,
            yaw,
            moment: view.at(now, mouse).1,
            soon: view.at(now + SOON, mouse).1,
        };
        for (i, (body, way)) in ways.iter().enumerate() {
            let motion = motion(&places, way, then, seen, followed == Some(i));
            body.iter().for_each(|&part| motions[part] = motion);
        }
        crate::latewarp::note_eased(length(view.off), view.turn_off, every > usual * 5 / 4);
    }
    Before {
        number,
        view,
        orbit,
        turning,
        places,
        motions,
    }
}

impl Drawing {
    pub(crate) fn note_camera(&mut self, block: Block) {
        if self.running && !self.cameras.contains(&block) && block.camera().is_some() {
            self.cameras.push(block);
        }
    }

    pub(crate) fn note_bodies(&mut self, block: Block) {
        if self.running {
            self.bodies.insert((block.buffer, block.offset), block);
        }
    }

    /// The frame this drew, to be drawn again.
    /// `times` are its command buffer's timestamps, and `counts` the pools of
    /// queries it counts samples with.
    pub(crate) fn hold(
        self,
        gpu: &'static Gpu,
        times: vk::QueryPool,
        counts: Vec<vk::QueryPool>,
    ) -> Option<Held> {
        let (camera, odometer, image) = self.frame?;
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
        let (drawable, began) = crate::present::hold(image).or_else(|| {
            crate::gpu::report_once("Frames are not drawn again: their drawable is gone");
            None
        })?;
        let number = FRAMES.fetch_add(1, Ordering::AcqRel) + 1;
        // Only where the program writes anew for every frame, as it does the
        // camera: its next frame may already read anything else.
        let written = cameras[0].0.buffer;
        // Runs may go on into one another, so each place once.
        let mut found = BTreeMap::new();
        for block in self.bodies.values().filter(|block| block.buffer == written) {
            let floats = block.floats();
            let run = floats[..places(floats)].as_chunks::<PLACE_FLOATS>().0;
            for (at, place) in run.iter().enumerate() {
                let bytes = at * PLACE_FLOATS * 4;
                let block = Block {
                    at: block.at + bytes,
                    length: PLACE_FLOATS * 4,
                    offset: block.offset + bytes as u64,
                    ..*block
                };
                found.entry(block.offset).or_insert((block, *place));
            }
        }
        // The same body is drawn over and over, into shadows and so on.
        let mut places = Vec::new();
        let mut known = crate::hash::FastMap::default();
        let blocks: Vec<(Block, usize)> = found
            .into_values()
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
        let frame = follow(
            before.as_ref(),
            number,
            (camera, odometer),
            places,
            (began, now),
            (&mouse, gains),
        );
        let view = frame.view;
        let bodies = blocks
            .into_iter()
            .map(|(block, at)| (block, frame.places[at], frame.motions[at]))
            .filter(|(_, _, motion)| *motion != Motion::default())
            .collect();
        *last = Some(frame);
        drop(last);
        let writer = Writer::new(gpu, times, counts);
        let back = Writer::new(gpu, vk::QueryPool::null(), Vec::new());
        let held = Held {
            gpu,
            runs: self.runs,
            view,
            cameras,
            bodies,
            drawable,
            number,
            writer: std::mem::ManuallyDrop::new(writer.ok()?),
            back: std::mem::ManuallyDrop::new(back.ok()?),
        };
        held.back.write(held.as_left()).ok()?;
        // The program's own showing of it is from the newest camera too, or it
        // would step back from the last one drawn between.
        held.writer.write(held.now()).ok()?;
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
    view: View,
    /// Where the camera is, and what the program wrote there.
    cameras: Vec<(Block, Vec<f32>)>,
    /// Where bodies' places are, what the program wrote, and how each moved
    /// since the frame before.
    bodies: Vec<(Block, Place, Motion)>,
    /// Held, as [`crate::present::hold`] holds it.
    drawable: usize,
    number: u64,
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
            .map(|(block, place, _)| (block, place.to_vec()));
        cameras.chain(bodies)
    }

    /// What to write for the frame as it would be now: the camera, then what
    /// lies beside it.
    fn now(&self) -> impl Iterator<Item = (&Block, Vec<f32>)> {
        let (camera, moment) = self.view.at(Instant::now(), &crate::latewarp::mouse());
        let cameras = self
            .cameras
            .iter()
            .map(move |(block, floats)| (block, turned(floats, &self.view.camera, &camera)));
        let bodies = self
            .bodies
            .iter()
            .map(move |(block, place, motion)| (block, carried(place, motion, moment).to_vec()));
        cameras.chain(bodies)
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
        true
    }

    /// Draw it again at each refresh, until the program's next is committed.
    /// It is done with being drawn the first time.
    /// `told` is whether the program knows that.
    fn run(&mut self, told: bool) {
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
        let limited = crate::present::paced_at() > interval();
        if let (Some(refresh), Some(interval)) = (crate::latewarp::refresh_interval(), interval())
            && !limited
        {
            // It was drawn in place of a frame between, which would now be late.
            let last = *LAST_SHOWN.lock().unwrap_or_else(|e| e.into_inner());
            if last.is_none_or(|last| last.elapsed() >= refresh) {
                shown_once |= self.show(refresh / 2);
            }
            let mut next = tick_after(Instant::now(), refresh);
            let frame: Vec<_> = std::iter::once(writer.commands)
                .chain(self.runs.iter().copied())
                .collect();
            while next < deadline(interval) && current() {
                sleep_while(current, next);
                next = tick_after(next.max(Instant::now()), refresh);
                if writer.write(self.now()).is_err()
                    || !self.gpu.submit_again(&frame, writer.fence, current)
                {
                    break;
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

    #[test]
    fn what_the_camera_has_yet_to_turn_by_is_told_from_how_it_turns() {
        const GAIN: f32 = 1e-5;
        let given = |frame: i32| 4000.0 + 3000.0 * (frame as f32 * 0.7).sin();
        let mut turning = Turning::default();
        // All that it is given late turns it a frame later.
        for frame in 1..40 {
            turning.learn(given(frame), GAIN * given(frame - 1));
        }
        let (gain, unused) = turning.told(GAIN);
        assert!((gain / GAIN - 1.0).abs() < 0.01, "{gain}");
        assert!((unused / given(39) - 1.0).abs() < 0.05, "{unused}");
        // Aiming, it turns by a third as much, and at once.
        for frame in 40..70 {
            turning.learn(given(frame), GAIN / 3.0 * given(frame));
        }
        let (gain, unused) = turning.told(GAIN);
        assert!((gain * 3.0 / GAIN - 1.0).abs() < 0.1, "{gain}");
        assert!(unused.abs() < 0.1 * given(69), "{unused}");
        // With nothing to go by, it is as it was all along.
        assert_eq!(Turning::default().told(GAIN), (GAIN, 0.0));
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
            EARLY.0.lock().unwrap().asked = true;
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
        assert!((8..=17).contains(&early), "{early}");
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
            off,
            glide: 0.0,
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
            moment,
            soon: moment,
        };
        let seen = Seen {
            went,
            pace: 1.0,
            hurried: false,
            yaw,
            moment,
            soon: moment,
        };
        let mut motions = vec![Motion::default(); now.len()];
        let sorted = Sorted::new(before);
        for body in moving(now, &sorted, [0.0; 3], |_| false) {
            let Some(way) = way(now, &body, &sorted, then.motions) else {
                continue;
            };
            let motion = motion(now, &way, then, seen, went != [0.0; 3]);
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
                (&mouse(taken), Some([GAIN, -GAIN])),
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
                (&mouse, Some([1e-5, -1e-5])),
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
            seen = orbit.see(&camera, stepped(last.replace(camera), &camera), &bodies);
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
            assert_eq!(orbit.see(&camera, step, &bodies), None);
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
                (&mouse(taken), Some([GAIN, -GAIN])),
            ));
            on = on.max(taken);
        }
        eprintln!("first person: hand {strayed}, turned {turned_off}, swung {swung}");
        assert!(strayed < 0.02, "what is held shakes: {strayed}");
        assert!(turned_off < 0.01, "it looks elsewhere: {turned_off}");
        assert!(swung < 0.1, "it swings about who it aims at: {swung}");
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
                (&mouse(taken), Some([GAIN, -GAIN])),
            ));
            on = on.max(taken);
        }
        eprintln!("edges {strayed:?}, who runs {swayed}, and beside {left}");
        assert!(strayed.iter().all(|&far| far < 0.05), "{strayed:?}");
        assert!(swayed < 0.3, "{swayed}");
        assert!(left < 0.05, "{left}");
    }

    #[test]
    fn places_end_where_something_else_begins() {
        let mut floats = [
            placed(0.3, [10.0, 3.0, -177.0]),
            placed(1.0, [11.0, 3.0, -177.0]),
        ]
        .concat();
        floats.extend([0.25; 24]);
        assert_eq!(places(&floats), 24);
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
}
