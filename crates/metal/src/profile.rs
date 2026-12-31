//! `ROSEMARY_METAL_PROFILE`: device time per pipeline.
//!
//! `gpu_micros` says a frame waits on the device; it cannot say on which
//! shader. Every draw and dispatch is bracketed by two timestamps in a query
//! pool the command buffer and its parallel sub-encoders share, and the
//! retired results are totalled by the pipeline's label. Labels name the
//! source library by the hash `ROSEMARY_MSL_OUT` files it under, so a slow
//! entry is found on disk.
//!
//! `ROSEMARY_METAL_PROFILE=passes` takes turns between that and whole render
//! passes, each with how many vertices and pixels it shaded. A pass is timed
//! from when all before it was done, so passes add up to the frame.
//!
//! `ROSEMARY_GPU_OVERLAY` times whole passes just so, without counting what they
//! shaded: see [`crate::gpu_overlay`]. With both, only whole passes are timed.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ash::vk;
use static_init::dynamic;

use crate::gpu::Gpu;
use crate::gpu_overlay::{self, Part};

/// Queries per command buffer: a draw takes two. Draws past it go untimed and
/// are counted, so a total which leaves them out says so.
const QUERIES: u32 = 8192;
const REPORT_INTERVAL: Duration = Duration::from_secs(5);
const REPORT_ROWS: usize = 20;

pub fn enabled() -> bool {
    #[dynamic]
    static ON: bool = std::env::var_os("ROSEMARY_METAL_PROFILE").is_some_and(|value| value != "0");
    *ON
}

/// Whole passes timed per command buffer, and queries of their statistics.
const PASSES: u32 = 256;
const STATISTICS: vk::QueryPipelineStatisticFlags = vk::QueryPipelineStatisticFlags::from_raw(
    vk::QueryPipelineStatisticFlags::VERTEX_SHADER_INVOCATIONS.as_raw()
        | vk::QueryPipelineStatisticFlags::FRAGMENT_SHADER_INVOCATIONS.as_raw(),
);

/// Whether it is the turn of whole passes.
fn passes() -> bool {
    #[dynamic]
    static ASKED: bool =
        std::env::var("ROSEMARY_METAL_PROFILE").is_ok_and(|value| value.trim() == "passes");
    #[dynamic]
    static START: Instant = Instant::now();
    gpu_overlay::on()
        || *ASKED && (START.elapsed().as_secs() / REPORT_INTERVAL.as_secs()).is_multiple_of(2)
}

/// Labels of translated entry points, by the artifact's address.
static ENTRY_LABELS: Mutex<Option<HashMap<usize, Arc<str>>>> = Mutex::new(None);

pub fn label_entry(artifact: &metal_translate::EntryArtifact, label: String) {
    if !enabled() {
        return;
    }
    let mut labels = ENTRY_LABELS.lock().expect("profile labels");
    labels
        .get_or_insert_with(HashMap::new)
        .insert(artifact as *const _ as usize, label.into());
}

/// Label a specialization of `base` after it, numbered so that variants
/// made with different constants total apart.
pub fn label_specialized(
    specialized: &metal_translate::EntryArtifact,
    base: &metal_translate::EntryArtifact,
) {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let serial = NEXT.fetch_add(1, Ordering::Relaxed);
    let label = format!("{}~{serial}", entry_label(base));
    label_entry(specialized, label);
}

/// Drop `artifact`'s label as it goes, so a later artifact at its address
/// is not named after it.
pub fn forget_entry(artifact: &metal_translate::EntryArtifact) {
    if !enabled() {
        return;
    }
    if let Some(labels) = ENTRY_LABELS.lock().expect("profile labels").as_mut() {
        labels.remove(&(artifact as *const _ as usize));
    }
}

pub fn entry_label(artifact: &metal_translate::EntryArtifact) -> Arc<str> {
    let labels = ENTRY_LABELS.lock().expect("profile labels");
    labels
        .as_ref()
        .and_then(|labels| labels.get(&(artifact as *const _ as usize)).cloned())
        .unwrap_or_else(|| artifact.name.as_str().into())
}

/// A label for a pipeline, or `None` while profiling is off.
pub fn pipeline_label(stages: &[&metal_translate::EntryArtifact]) -> Option<Arc<str>> {
    enabled().then(|| {
        stages
            .iter()
            .map(|artifact| entry_label(artifact).to_string())
            .collect::<Vec<_>>()
            .join(" + ")
            .into()
    })
}

/// A label for work no pipeline names, made once.
pub fn named(name: &'static str) -> Arc<str> {
    static NAMED: Mutex<Option<HashMap<&'static str, Arc<str>>>> = Mutex::new(None);
    let mut named = NAMED.lock().expect("profile labels");
    Arc::clone(
        named
            .get_or_insert_with(HashMap::new)
            .entry(name)
            .or_insert_with(|| name.into()),
    )
}

/// What a pass is totalled under, for either of those who want to know.
pub(crate) type PassLabel = (Arc<str>, Part);

struct Pass {
    /// Its first timestamp.
    slot: u32,
    label: PassLabel,
    draws: u32,
    /// Whether it may be drawn again with its frame.
    again: bool,
}

pub(crate) struct Profile {
    pool: vk::QueryPool,
    next: AtomicU32,
    spans: Mutex<Vec<(u32, Arc<str>)>>,
    /// Whether this is of whole passes.
    whole: bool,
    /// And their statistics, for `ROSEMARY_METAL_PROFILE`.
    statistics: Option<vk::QueryPool>,
    draws: AtomicU32,
    passes: Mutex<Vec<Pass>>,
}

static POOLS: Mutex<Vec<vk::QueryPool>> = Mutex::new(Vec::new());
static STATISTICS_POOLS: Mutex<Vec<vk::QueryPool>> = Mutex::new(Vec::new());

fn statistics_pool(gpu: &Gpu, command: vk::CommandBuffer) -> Option<vk::QueryPool> {
    let pool = STATISTICS_POOLS.lock().expect("profile pools").pop();
    let pool = pool.or_else(|| {
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::PIPELINE_STATISTICS)
            .pipeline_statistics(STATISTICS)
            .query_count(PASSES);
        // SAFETY: a well-formed create info on this live device, which has
        // every feature it reports enabled; without this one it fails.
        unsafe { gpu.device.create_query_pool(&info, None) }.ok()
    })?;
    // SAFETY: recording into a command buffer which has just begun.
    unsafe { gpu.device.cmd_reset_query_pool(command, pool, 0, PASSES) };
    Some(pool)
}

impl Profile {
    /// A profile for a primary command buffer, reset at the start of its
    /// recording, which is outside any pass and ahead of every secondary.
    pub(crate) fn begin(gpu: &Gpu, command: vk::CommandBuffer) -> Option<Arc<Profile>> {
        if !(enabled() || gpu_overlay::on()) || gpu.timestamp_period() == 0.0 {
            return None;
        }
        let pool = POOLS.lock().expect("profile pools").pop().or_else(|| {
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(QUERIES);
            // SAFETY: a well-formed create info on this live device.
            unsafe { gpu.device.create_query_pool(&info, None) }.ok()
        })?;
        let statistics = (enabled() && passes()).then(|| statistics_pool(gpu, command));
        let statistics = statistics.flatten();
        let whole = gpu_overlay::on() || statistics.is_some();
        let used = if whole { PASSES * 2 } else { QUERIES };
        // SAFETY: recording into a command buffer which has just begun.
        unsafe { gpu.device.cmd_reset_query_pool(command, pool, 0, used) };
        Some(Arc::new(Profile {
            pool,
            next: AtomicU32::new(0),
            spans: Mutex::new(Vec::new()),
            whole,
            statistics,
            draws: AtomicU32::new(0),
            passes: Mutex::new(Vec::new()),
        }))
    }

    /// A render pass is about to begin in `command`, outside any other, which may
    /// run `again`.
    pub(crate) fn begin_pass(
        &self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        label: &PassLabel,
        again: bool,
    ) {
        if !self.whole {
            return;
        }
        let mut passes = self.passes.lock().expect("profile passes");
        let query = passes.len() as u32;
        if query == PASSES {
            return;
        }
        let slot = query * 2;
        // SAFETY: both queries were reset as the recording began, and are
        // used once: a pool of timestamps has two for each pass.
        unsafe {
            let done = vk::PipelineStageFlags::BOTTOM_OF_PIPE;
            device.cmd_write_timestamp(command, done, self.pool, slot);
            if let Some(statistics) = self.statistics {
                let flags = vk::QueryControlFlags::empty();
                device.cmd_begin_query(command, statistics, query, flags);
            }
        }
        self.draws.store(0, Ordering::Relaxed);
        self.next.store(slot, Ordering::Relaxed);
        passes.push(Pass {
            slot,
            label: label.clone(),
            draws: 0,
            again,
        });
    }

    /// The pool, and the first of the two timestamps of each pass which may be
    /// drawn again: they are to be reset before it is.
    pub(crate) fn again(&self) -> (vk::QueryPool, Vec<u32>) {
        let passes = self.passes.lock().expect("profile passes");
        let again = passes.iter().filter(|pass| pass.again);
        (self.pool, again.map(|pass| pass.slot).collect())
    }

    /// The pass that [`Self::begin_pass`] began last has ended.
    pub(crate) fn end_pass(&self, device: &ash::Device, command: vk::CommandBuffer) {
        if !self.whole {
            return;
        }
        let mut passes = self.passes.lock().expect("profile passes");
        let query = passes.len() as u32;
        let Some(pass) = passes.last_mut() else {
            return;
        };
        // Past the last query, passes begin none.
        if self.next.swap(pass.slot + 2, Ordering::Relaxed) != pass.slot {
            return;
        }
        pass.draws = self.draws.load(Ordering::Relaxed);
        // SAFETY: as when it began, in the same command buffer.
        unsafe {
            if let Some(statistics) = self.statistics {
                device.cmd_end_query(command, statistics, query - 1);
            }
            let done = vk::PipelineStageFlags::BOTTOM_OF_PIPE;
            device.cmd_write_timestamp(command, done, self.pool, pass.slot + 1);
        }
    }

    /// Total the passes, and what the device did between them, once: what is
    /// drawn again after that is not counted. The submission has completed.
    pub(crate) fn read_passes(&self, gpu: &Gpu) {
        let passes = std::mem::take(&mut *self.passes.lock().expect("profile passes"));
        if passes.is_empty() {
            return;
        }
        let mut ticks = vec![0u64; passes.len() * 2];
        let mut counts = vec![[0u64; 2]; passes.len()];
        let flags = vk::QueryResultFlags::TYPE_64;
        let device = &gpu.device;
        // SAFETY: the submission completed, so every pass's queries have
        // results.
        let read = unsafe {
            device
                .get_query_pool_results(self.pool, 0, &mut ticks, flags)
                .and_then(|()| match self.statistics {
                    Some(pool) => device.get_query_pool_results(pool, 0, &mut counts, flags),
                    None => Ok(()),
                })
        };
        if read.is_err() {
            return;
        }
        let bits = gpu.timestamp_valid_bits();
        let nanos = |from, to| {
            crate::encoder::timestamp_delta(ticks[from], ticks[to], bits) as f64
                * gpu.timestamp_period()
        };
        if gpu_overlay::on() {
            let mut parts = gpu_overlay::Times::default();
            for pass in &passes {
                let slot = pass.slot as usize;
                if slot > 0 {
                    parts[Part::Effects as usize] += nanos(slot - 1, slot);
                }
                parts[pass.label.1 as usize] += nanos(slot, slot + 1);
            }
            gpu_overlay::add(parts);
        }
        if !enabled() {
            return;
        }
        let mut totals = PASS_TOTALS.lock().expect("profile totals");
        let totals = totals.get_or_insert_with(HashMap::new);
        for (pass, counts) in passes.into_iter().zip(counts) {
            let slot = pass.slot as usize;
            if slot > 0 {
                let entry = totals.entry(named("(between passes)")).or_default();
                entry.nanos += nanos(slot - 1, slot);
                entry.count += 1;
            }
            let entry = totals.entry(pass.label.0).or_default();
            entry.nanos += nanos(slot, slot + 1);
            entry.count += 1;
            entry.draws += u64::from(pass.draws);
            entry.vertices += counts[0];
            entry.pixels += counts[1];
        }
    }

    /// Time `body`, recorded into `command`, under `label`.
    pub(crate) fn span(
        &self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        label: &Arc<str>,
        body: impl FnOnce(),
    ) {
        if self.whole {
            self.draws.fetch_add(1, Ordering::Relaxed);
            return body();
        }
        let slot = self.next.fetch_add(2, Ordering::Relaxed);
        if slot + 2 > QUERIES {
            body();
            *UNTIMED.lock().expect("profile totals") += 1;
            return;
        }
        // SAFETY: recording into `command`; the slots were reset when the
        // primary command buffer began and are written once.
        unsafe {
            device.cmd_write_timestamp(
                command,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                self.pool,
                slot,
            )
        };
        body();
        unsafe {
            device.cmd_write_timestamp(
                command,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                self.pool,
                slot + 1,
            )
        };
        self.spans
            .lock()
            .expect("profile spans")
            .push((slot, Arc::clone(label)));
    }

    /// Total the retired spans and give the pool back.
    pub(crate) fn finish(&self, gpu: &Gpu, completed: bool) {
        if self.whole {
            if completed {
                self.read_passes(gpu);
            }
            STATISTICS_POOLS
                .lock()
                .expect("profile pools")
                .extend(self.statistics);
            POOLS.lock().expect("profile pools").push(self.pool);
            if enabled() {
                report();
            }
            return;
        }
        let spans = std::mem::take(&mut *self.spans.lock().expect("profile spans"));
        let used = self.next.load(Ordering::Relaxed).min(QUERIES);
        if completed && used > 0 {
            let mut ticks = vec![0u64; used as usize];
            // SAFETY: the submission completed, so every written query has
            // a result; the slots read were all written.
            let read = unsafe {
                gpu.device.get_query_pool_results(
                    self.pool,
                    0,
                    &mut ticks,
                    vk::QueryResultFlags::TYPE_64,
                )
            };
            if let Err(error) = read {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| eprintln!("rosemary: Metal: profile query read failed: {error:?} ({used} queries, {} spans)", spans.len()));
            }
            if read.is_ok() {
                let mask = match gpu.timestamp_valid_bits() {
                    64.. => u64::MAX,
                    bits => (1u64 << bits) - 1,
                };
                let mut totals = TOTALS.lock().expect("profile totals");
                let totals = totals.get_or_insert_with(HashMap::new);
                for (slot, label) in spans {
                    let start = ticks[slot as usize];
                    let end = ticks[slot as usize + 1];
                    let nanos = (end.wrapping_sub(start) & mask) as f64 * gpu.timestamp_period();
                    let entry = totals.entry(label).or_default();
                    entry.0 += nanos;
                    entry.1 += 1;
                }
            }
        }
        POOLS.lock().expect("profile pools").push(self.pool);
        report();
    }
}

/// Nanoseconds and spans per label since the last report.
type Totals = HashMap<Arc<str>, (f64, u64)>;
static TOTALS: Mutex<Option<Totals>> = Mutex::new(None);

#[derive(Default)]
struct PassTotal {
    nanos: f64,
    count: u64,
    draws: u64,
    vertices: u64,
    pixels: u64,
}
static PASS_TOTALS: Mutex<Option<HashMap<Arc<str>, PassTotal>>> = Mutex::new(None);
static UNTIMED: Mutex<u64> = Mutex::new(0);
static SINCE: Mutex<Option<Instant>> = Mutex::new(None);

fn report() {
    let mut since = SINCE.lock().expect("profile interval");
    let start = *since.get_or_insert_with(Instant::now);
    let elapsed = start.elapsed();
    if elapsed < REPORT_INTERVAL {
        return;
    }
    *since = Some(Instant::now());
    drop(since);
    report_passes(elapsed.as_secs_f64());
    let Some(totals) = TOTALS.lock().expect("profile totals").take() else {
        return;
    };
    let untimed = std::mem::take(&mut *UNTIMED.lock().expect("profile totals"));
    let seconds = elapsed.as_secs_f64();
    let mut rows = totals.into_iter().collect::<Vec<_>>();
    rows.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
    let sum: f64 = rows.iter().map(|row| row.1.0).sum();
    eprintln!(
        "rosemary: Metal: profile over {seconds:.1}s: {:.0} us/s device time in {} pipelines, {untimed} untimed",
        sum / 1e3 / seconds,
        rows.len(),
    );
    for (label, (nanos, count)) in rows.into_iter().take(REPORT_ROWS) {
        eprintln!(
            "rosemary: Metal: profile {:>8.0} us/s {:>5.1}% {:>7.0}/s {:>8.1} us each  {label}",
            nanos / 1e3 / seconds,
            nanos * 100.0 / sum.max(1.0),
            count as f64 / seconds,
            nanos / 1e3 / count as f64,
        );
    }
}

fn report_passes(seconds: f64) {
    let Some(totals) = PASS_TOTALS.lock().expect("profile totals").take() else {
        return;
    };
    let mut rows = totals.into_iter().collect::<Vec<_>>();
    rows.sort_by(|a, b| b.1.nanos.total_cmp(&a.1.nanos));
    let sum: f64 = rows.iter().map(|row| row.1.nanos).sum();
    eprintln!(
        "rosemary: Metal: passes over {seconds:.1}s: {:.0} us/s device time",
        sum / 1e3 / seconds
    );
    for (label, total) in rows.into_iter().take(REPORT_ROWS * 2) {
        let each = |sum: u64| sum as f64 / total.count as f64;
        eprintln!(
            "rosemary: Metal: pass {:>5.1}% {:>6.0}/s {:>8.1} us each, {:>6.0} draws, {:>9.0} vertices, {:>10.0} pixels  {label}",
            total.nanos * 100.0 / sum.max(1.0),
            total.count as f64 / seconds,
            total.nanos / 1e3 / total.count as f64,
            each(total.draws),
            each(total.vertices),
            each(total.pixels),
        );
    }
}
