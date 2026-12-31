//! `ROSEMARY_DLSS5=<directory>`, experimental: put each finished 3D scene through NVIDIA's
//! neural rendering, DLSS 5, which has a model paint its light and materials over.
//!
//! There is only a Windows library of that. What runs it is `tools/dlss5/helper.c`, under
//! Wine: `start` in the directory, which `tools/dlss5/install.sh` puts there. It shares four
//! pictures with this process in memory both of their devices see: colour, motion and depth
//! as [`crate::dlss`] has them, and what is painted. The frame's own commands are cut in
//! two there, and the device waits between them until the helper is done, which nothing of
//! the program's does.
//!
//! It is done to all of the scene, and last, so that nothing of the HUD goes through it.

use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak, mpsc};
use std::time::Duration;

use ash::vk;
use static_init::dynamic;

use crate::compute_pass::{barrier, initialize, texture};
use crate::encoder::CommandBuffer;
use crate::gpu::{self, Between, Gpu, GpuImage, Guard};
use crate::latewarp::Scene;

#[dynamic]
static DIRECTORY: Option<std::path::PathBuf> = std::env::var_os("ROSEMARY_DLSS5")
    .filter(|directory| !directory.is_empty() && directory != "0")
    .map(Into::into);

pub(crate) fn requested() -> bool {
    DIRECTORY.is_some()
}

/// The device waits no longer than this for a picture: whoever paints it may have died.
const PATIENCE: Duration = Duration::from_millis(500);

/// The pictures sent, one after another, and how each is kept: four bytes a pixel.
const SENT: [vk::Format; 3] = [
    vk::Format::A2B10G10R10_UNORM_PACK32,
    vk::Format::R16G16_SFLOAT,
    vk::Format::R32_SFLOAT,
];
const PAINTED: vk::Format = SENT[0];
const PLANES: u64 = SENT.len() as u64 + 1;
const PIXEL: u64 = 4;

/// How far the helper is.
const STARTING: u8 = 0;
const READY: u8 = 1;
const GONE: u8 = 2;

/// Memory another process has as well: a file no one else can open, that is gone with both.
struct Shared {
    at: *mut u8,
    size: usize,
    file: std::fs::File,
}

impl Shared {
    fn new(size: usize) -> Result<Self, String> {
        let fail = || format!("shared memory: {}", std::io::Error::last_os_error());
        // SAFETY: a fresh file of this process's, mapped whole.
        unsafe {
            let file = libc::memfd_create(c"rosemary-dlss5".as_ptr(), libc::MFD_CLOEXEC);
            if file < 0 {
                return Err(fail());
            }
            let file = <std::fs::File as std::os::fd::FromRawFd>::from_raw_fd(file);
            file.set_len(size as u64).map_err(|_| fail())?;
            let both = libc::PROT_READ | libc::PROT_WRITE;
            let shared = libc::MAP_SHARED;
            let at = libc::mmap(
                std::ptr::null_mut(),
                size,
                both,
                shared,
                file.as_raw_fd(),
                0,
            );
            match at == libc::MAP_FAILED {
                true => Err(fail()),
                false => Ok(Self {
                    at: at.cast(),
                    size,
                    file,
                }),
            }
        }
    }

    /// By which another process of the user's opens it.
    fn path(&self) -> String {
        format!("/proc/{}/fd/{}", std::process::id(), self.file.as_raw_fd())
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        // SAFETY: the import was freed before the mapping.
        unsafe { libc::munmap(self.at.cast(), self.size) };
    }
}

// SAFETY: the device and child access the mapping, never Rust.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

/// One size. Recordings and replays keep it until the last submission retires.
struct Painter {
    gpu: &'static Gpu,
    size: (u32, u32),
    shared: Shared,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    sent: [GpuImage; 3],
    painted: GpuImage,
    asked: vk::Semaphore,
    done: vk::Semaphore,
    serial: AtomicU64,
    jobs: mpsc::Sender<(u64, bool)>,
    state: AtomicU8,
}

#[derive(Clone)]
pub(crate) struct Replay(Arc<Painter>);

impl Replay {
    /// Called only with the queue held, including for a redraw.
    pub(crate) fn again(&self) -> Between<'_> {
        Between {
            raise: self.0.asked,
            wait: self.0.done,
            value: self.0.serial.fetch_add(1, Ordering::Relaxed) + 1,
            replay: self,
        }
    }

    pub(crate) fn submitted(&self, value: u64, reset: bool) {
        let _ = self.0.jobs.send((value, reset));
    }
}

/// The two batches may gain others between them before submission.
pub(crate) struct Painting {
    replay: Replay,
    send: vk::CommandBuffer,
    fetch: vk::CommandBuffer,
    reset: bool,
    value: u64,
}

impl Painting {
    pub(crate) fn prepare(&mut self, batches: &mut [gpu::Batch]) {
        // Even a failed split must keep the images the first half names.
        if self.send == self.fetch {
            return;
        }
        let between = self.replay.again();
        self.value = between.value;
        for batch in batches {
            if batch.command_buffer == self.send {
                batch.signals[0].value = self.value;
            } else if batch.command_buffer == self.fetch {
                batch.waits[0].1 = self.value;
                break;
            }
        }
    }

    pub(crate) fn submitted(&self) {
        if self.value != 0 {
            self.replay.submitted(self.value, self.reset);
        }
    }
}

struct Helper(Child);

/// Have a picture painted, and say whether it was.
fn ask(to: &mut ChildStdin, from: &mut ChildStdout, reset: bool) -> std::io::Result<bool> {
    to.write_all(&[u8::from(reset)])?;
    to.flush()?;
    reply(from, || false)
}

/// Startup may take longer than a frame, but not outlive a resize.
fn reply(from: &mut ChildStdout, keep_waiting: impl Fn() -> bool) -> std::io::Result<bool> {
    let mut told = [libc::pollfd {
        fd: from.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    }];
    loop {
        // SAFETY: one live descriptor.
        match unsafe { libc::poll(told.as_mut_ptr(), 1, PATIENCE.as_millis() as i32) } {
            1 => break,
            0 if keep_waiting() => continue,
            _ => return Ok(false),
        }
    }
    let mut answer = [0];
    from.read_exact(&mut answer)?;
    Ok(answer == [1])
}

impl Helper {
    fn run(mut self, painter: Weak<Painter>, jobs: mpsc::Receiver<(u64, bool)>) {
        let mut to = self.0.stdin.take().expect("a pipe");
        let mut from = self.0.stdout.take().expect("a pipe");
        let began = reply(&mut from, || painter.strong_count() != 0).unwrap_or(false);
        let Some(owner) = painter.upgrade() else {
            return;
        };
        owner
            .state
            .store(if began { READY } else { GONE }, Ordering::Release);
        drop(owner);
        if !began {
            return gpu::report("DLSS 5 off: its helper could not start; see above");
        }
        gpu::report("DLSS 5 on: experimental");
        let mut first = true;
        while let Ok((serial, reset)) = jobs.recv() {
            let Some(owner) = painter.upgrade() else {
                break;
            };
            let device = &owner.gpu.device;
            let (semaphores, values) = ([owner.asked], [serial]);
            let info = vk::SemaphoreWaitInfo::default()
                .semaphores(&semaphores)
                .values(&values);
            // SAFETY: owner keeps the timeline alive.
            let sent = unsafe { device.wait_semaphores(&info, PATIENCE.as_nanos() as u64) };
            if sent.is_ok() && owner.state.load(Ordering::Acquire) == READY {
                let painted = ask(&mut to, &mut from, reset || first).unwrap_or(false);
                first = false;
                if !painted {
                    owner.state.store(GONE, Ordering::Release);
                    // One that is only slow would write to what is read from here on.
                    let _ = self.0.kill();
                    let _ = self.0.wait();
                    gpu::report("DLSS 5 off: its helper is gone");
                }
            }
            let info = vk::SemaphoreSignalInfo::default()
                .semaphore(owner.done)
                .value(serial);
            // SAFETY: as above, raised in order by this thread alone.
            if let Err(error) = unsafe { device.signal_semaphore(&info) } {
                gpu::trace(format!("vkSignalSemaphore failed with {error:?}"));
            }
        }
    }
}

impl Drop for Helper {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl Drop for Painter {
    fn drop(&mut self) {
        // SAFETY: no recording, submission, redraw or helper job uses these any more.
        unsafe {
            let device = &self.gpu.device;
            device.destroy_semaphore(self.asked, None);
            device.destroy_semaphore(self.done, None);
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
        for image in self.sent.iter_mut().chain([&mut self.painted]) {
            self.gpu
                .destroy_image(std::mem::replace(image, GpuImage::none()));
        }
    }
}

impl Painter {
    fn new(gpu: &'static Gpu, size: (u32, u32)) -> Result<Arc<Self>, String> {
        let directory = DIRECTORY.as_ref().ok_or("not asked for")?;
        let (painter, jobs) = Self::allocate(gpu, size)?;
        let start = directory.join("start");
        let child = Command::new(&start)
            .arg(painter.shared.path())
            .args([size.0.to_string(), size.1.to_string()])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|error| format!("{}: {error}", start.display()))?;
        let helper = Helper(child);
        let owner = Arc::downgrade(&painter);
        std::thread::Builder::new()
            .name("metal:dlss5".into())
            .spawn(move || helper.run(owner, jobs))
            .map_err(|error| format!("a thread: {error}"))?;
        Ok(painter)
    }

    fn allocate(
        gpu: &'static Gpu,
        size: (u32, u32),
    ) -> Result<(Arc<Self>, mpsc::Receiver<(u64, bool)>), String> {
        if !gpu.timeline_semaphores {
            return Err("the device has no timeline semaphores".into());
        }
        let page = starnix::system::page_size() as u64;
        let bytes = u64::from(size.0) * u64::from(size.1) * PIXEL * PLANES;
        let shared = Shared::new(bytes.next_multiple_of(page) as usize)?;
        let mut kind =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        let semaphore = || {
            // SAFETY: a well-formed create info on a device with timeline semaphores.
            let sem = unsafe { gpu.device.create_semaphore(&info, None) }
                .map_err(|error| format!("a semaphore: {error:?}"))?;
            Ok::<_, String>(Guard::new(sem, |sem| {
                // SAFETY: never submitted.
                unsafe { gpu.device.destroy_semaphore(sem, None) }
            }))
        };
        let (asked, done) = (semaphore()?, semaphore()?);
        let image = |format| {
            texture(gpu, format, size.0, size.1)
                .map(|image| Guard::new(image, |i| gpu.destroy_image(i)))
        };
        let (color, motion, depth) = (image(SENT[0])?, image(SENT[1])?, image(SENT[2])?);
        let painted = image(PAINTED)?;
        let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        // SAFETY: Painter frees the import before dropping shared.
        let (buffer, memory) =
            unsafe { gpu.import_host_memory(shared.at, shared.size as u64, usage)? };
        let (jobs, received) = mpsc::channel();
        Ok((
            Arc::new(Self {
                gpu,
                size,
                shared,
                buffer,
                memory,
                sent: [color.take(), motion.take(), depth.take()],
                painted: painted.take(),
                asked: asked.take(),
                done: done.take(),
                serial: AtomicU64::new(0),
                jobs,
                state: AtomicU8::new(STARTING),
            }),
            received,
        ))
    }

    fn region(&self, plane: u64) -> [vk::BufferImageCopy; 1] {
        let (width, height) = self.size;
        let layers = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1);
        [vk::BufferImageCopy::default()
            .buffer_offset(plane * u64::from(width) * u64::from(height) * PIXEL)
            .image_subresource(layers)
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })]
    }

    /// `from`, of this size, to all of `to`, which may be of another.
    fn blit(&self, cb: vk::CommandBuffer, (from, size): (vk::Image, (u32, u32)), to: vk::Image) {
        let layers = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1);
        let whole = |(width, height): (u32, u32)| {
            [
                vk::Offset3D::default(),
                vk::Offset3D {
                    x: width as i32,
                    y: height as i32,
                    z: 1,
                },
            ]
        };
        let region = [vk::ImageBlit::default()
            .src_subresource(layers)
            .src_offsets(whole(size))
            .dst_subresource(layers)
            .dst_offsets(whole(self.size))];
        let (general, nearest) = (vk::ImageLayout::GENERAL, vk::Filter::NEAREST);
        // SAFETY: live images in the general layout, outside a render pass.
        unsafe {
            let device = &self.gpu.device;
            device.cmd_blit_image(cb, from, general, to, general, &region, nearest);
        }
    }

    /// Record the sending of `color`, of this size, and its `motion` and `depth`.
    fn send(&self, cb: vk::CommandBuffer, color: vk::Image, motion: &GpuImage, depth: &GpuImage) {
        let device = &self.gpu.device;
        // Any recording may be submitted first. Every plane is overwritten.
        barrier(device, cb);
        let [a, b, c] = &self.sent;
        initialize(device, cb, &[a, b, c, &self.painted]);
        let small = (motion.width, motion.height);
        self.blit(cb, (color, self.size), self.sent[0].image);
        self.blit(cb, (motion.image, small), self.sent[1].image);
        self.blit(cb, (depth.image, small), self.sent[2].image);
        barrier(device, cb);
        let general = vk::ImageLayout::GENERAL;
        for (plane, image) in self.sent.iter().enumerate() {
            let region = self.region(plane as u64);
            // SAFETY: a live image, and a buffer with room for it there.
            unsafe {
                device.cmd_copy_image_to_buffer(cb, image.image, general, self.buffer, &region)
            };
        }
        // As it is, in case it is not painted.
        let region = self.region(PLANES - 1);
        // SAFETY: as above.
        unsafe {
            let color = self.sent[0].image;
            device.cmd_copy_image_to_buffer(cb, color, general, self.buffer, &region);
        }
        barrier(device, cb);
    }

    /// Record the fetching of what was painted into `color`.
    fn fetch(&self, cb: vk::CommandBuffer, color: vk::Image) {
        let device = &self.gpu.device;
        let general = vk::ImageLayout::GENERAL;
        barrier(device, cb);
        // SAFETY: as above.
        unsafe {
            let (to, region) = (self.painted.image, self.region(PLANES - 1));
            device.cmd_copy_buffer_to_image(cb, self.buffer, to, general, &region)
        };
        barrier(device, cb);
        self.blit(cb, (self.painted.image, self.size), color);
        barrier(device, cb);
    }
}

/// `None` once it failed.
static PAINTER: Mutex<Option<Option<Arc<Painter>>>> = Mutex::new(None);

/// Have all of `scene` painted over, on which nothing of the HUD is drawn yet: `motion` and
/// `depth` are its own, and `reset` whether it has nothing to do with the last.
pub(crate) fn paint(
    command: &mut CommandBuffer,
    scene: &Scene,
    (motion, depth): (&GpuImage, &GpuImage),
    reset: bool,
) {
    let mut painter = PAINTER.lock().unwrap_or_else(|e| e.into_inner());
    let size = (scene.width, scene.height);
    painter.take_if(|p| p.as_ref().is_some_and(|p| p.size != size));
    let made = painter.get_or_insert_with(|| {
        Painter::new(command.gpu, size)
            .inspect_err(|reason| gpu::report(format!("DLSS 5 off: {reason}")))
            .ok()
    });
    let Some(owner) = made
        .as_ref()
        .filter(|p| p.state.load(Ordering::Acquire) == READY)
    else {
        return;
    };
    let replay = Replay(Arc::clone(owner));
    drop(painter);
    let send = command.command_buffer;
    replay.0.send(send, scene.color, motion, depth);
    if command.wait_for_host(replay.0.asked, replay.0.done, &replay) {
        replay.0.fetch(command.command_buffer, scene.color);
    }
    command.paintings.push(Painting {
        replay,
        send,
        fetch: command.command_buffer,
        reset,
        value: 0,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute_pass::image;
    use crate::compute_pass::testing::{TestScene, gpu};

    #[test]
    fn a_resize_keeps_the_old_recordings_in_submission_order() {
        if !sdl3::isolated::run_here_with_env(&[("ROSEMARY_DLSS5", "test")]) {
            return;
        }
        let Some(gpu) = gpu() else {
            return;
        };
        let (old, jobs) = match Painter::allocate(gpu, (64, 64)) {
            Ok(made) => made,
            Err(reason) if !gpu.timeline_semaphores || reason == "no host memory import" => return,
            Err(reason) => panic!("{reason}"),
        };
        let path = old.shared.path();
        let inode =
            std::os::unix::fs::MetadataExt::ino(&old.shared.file.metadata().unwrap()).to_string();
        let mapped = || {
            std::fs::read_to_string("/proc/self/maps")
                .unwrap()
                .lines()
                .any(|line| {
                    line.contains("memfd:rosemary-dlss5")
                        && line.split_whitespace().nth(4) == Some(&inode)
                })
        };
        assert!(mapped());
        let record = |reset| {
            let contexts = [(); 2].map(|_| gpu.acquire_context().unwrap());
            let [send, fetch] = contexts.each_ref().map(|context| {
                let cb = context.command_buffer;
                // SAFETY: fresh buffers, recorded once before submission.
                unsafe {
                    gpu.device
                        .begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())
                        .unwrap();
                    gpu.device.end_command_buffer(cb).unwrap();
                }
                cb
            });
            let mut batches = vec![gpu::Batch::plain(send), gpu::Batch::plain(fetch)];
            batches[0].signals.push(gpu::EventSignal {
                semaphore: old.asked,
                value: 0,
                submitted_value: None,
            });
            batches[1].waits.push((old.done, 0));
            let painting = Painting {
                replay: Replay(Arc::clone(&old)),
                send,
                fetch,
                reset,
                value: 0,
            };
            (contexts, batches, painting)
        };
        let first = record(false);
        let second = record(true);
        let (_new, _jobs) = Painter::allocate(gpu, (128, 64)).unwrap();
        drop(old);
        assert!(jobs.try_recv().is_err());
        for (expected, (contexts, batches, painting)) in [second, first].into_iter().enumerate() {
            let (keep, retired) = mpsc::channel();
            let fence = contexts[0].fence;
            let (asked, done) = (painting.replay.0.asked, painting.replay.0.done);
            gpu.commit(gpu::Commit {
                batches,
                fence,
                paintings: vec![painting],
                submitted: Box::new(move |_, result, _, paintings| {
                    result.unwrap();
                    keep.send(paintings).unwrap();
                }),
                frame: false,
                waiters: Arc::default(),
            });
            let (value, reset) = jobs.recv_timeout(Duration::from_secs(2)).unwrap();
            assert_eq!((value, reset), (expected as u64 + 1, expected == 0));
            assert!(std::path::Path::new(&path).exists());
            let (semaphores, values) = ([asked], [value]);
            let wait = vk::SemaphoreWaitInfo::default()
                .semaphores(&semaphores)
                .values(&values);
            let signal = vk::SemaphoreSignalInfo::default()
                .semaphore(done)
                .value(value);
            // SAFETY: the retained paintings keep the old timelines until the fence.
            unsafe {
                gpu.device.wait_semaphores(&wait, 1_000_000_000).unwrap();
                assert!(!gpu.fence_signaled(fence).unwrap());
                gpu.device.signal_semaphore(&signal).unwrap();
            }
            gpu.wait(fence).unwrap();
            drop(retired.recv().unwrap());
            for context in contexts {
                gpu.release_context(context);
            }
        }
        assert!(!std::path::Path::new(&path).exists());
        assert!(!mapped());
        assert!(matches!(
            jobs.try_recv(),
            Err(mpsc::TryRecvError::Disconnected)
        ));
    }

    /// Through the helper and back, with nothing of NVIDIA's in the tree: only with
    /// `ROSEMARY_DLSS5`.
    #[test]
    fn a_picture_comes_back_painted_and_still_the_same_one() {
        if !requested() || !sdl3::isolated::run_here() {
            return;
        }
        let gpu = gpu().expect("a GPU");
        const SIZE: (u32, u32) = (1280, 720);
        let painter = Painter::new(gpu, SIZE).unwrap();
        let replay = Replay(Arc::clone(&painter));
        while painter.state.load(Ordering::Acquire) == STARTING {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(painter.state.load(Ordering::Acquire), READY);
        let format = vk::Format::R16G16B16A16_SFLOAT;
        let motion = image(gpu, format, SIZE.0, SIZE.1).unwrap();
        let depth = image(gpu, vk::Format::R32_SFLOAT, SIZE.0, SIZE.1).unwrap();
        // A ball before a wall, both lit from above.
        let colors: Vec<_> = (0..SIZE.0 * SIZE.1)
            .map(|i| {
                let [x, y] = [i % SIZE.0, i / SIZE.0].map(|at| at as f32 / SIZE.1 as f32);
                let (dx, dy) = (x - 0.9, y - 0.45);
                let up = 0.6 - 0.5 * y;
                match dx * dx + dy * dy < 0.06 {
                    true => [0.55 - dy, 0.4 - dy, 0.3 - dy, 1.0],
                    false => [up * 0.6, up * 0.8, up, 1.0],
                }
            })
            .collect();
        let depths = vec![0.01; colors.len()];
        let scene = TestScene::new(gpu, SIZE.0, SIZE.1);
        let mut took = Duration::ZERO;
        let mut fresh = true;
        let mut painted = Vec::new();
        const FRAMES: u64 = 12;
        for serial in 1..=FRAMES {
            scene.run(&colors, &depths, |cb, scene| {
                if std::mem::take(&mut fresh) {
                    initialize(&gpu.device, cb, &[&motion, &depth]);
                    let (zero, all) = (vk::ClearColorValue::default(), [WHOLE]);
                    for image in [&motion, &depth] {
                        let general = vk::ImageLayout::GENERAL;
                        // SAFETY: a live image in that layout.
                        unsafe {
                            let device = &gpu.device;
                            device.cmd_clear_color_image(cb, image.image, general, &zero, &all)
                        };
                    }
                }
                painter.send(cb, scene.color, &motion, &depth);
            });
            // As the device does and waits for between the two halves of a frame, of which
            // some are drawn again.
            let next = replay.again();
            replay.submitted(next.value, serial == 1);
            let raise = vk::SemaphoreSignalInfo::default()
                .semaphore(next.raise)
                .value(next.value);
            let (semaphores, values) = ([next.wait], [next.value]);
            let wait = vk::SemaphoreWaitInfo::default()
                .semaphores(&semaphores)
                .values(&values);
            let began = std::time::Instant::now();
            // SAFETY: timeline semaphores of this device's.
            unsafe {
                gpu.device.signal_semaphore(&raise).unwrap();
                gpu.device.wait_semaphores(&wait, 1_000_000_000).unwrap();
            }
            took = began.elapsed();
            painted = scene.run(&colors, &depths, |cb, scene| painter.fetch(cb, scene.color));
        }
        assert_eq!(painter.state.load(Ordering::Acquire), READY);
        let off =
            |a: &[f32; 4], b: &[f32; 4]| (0..3).map(|i| (a[i] - b[i]).abs()).sum::<f32>() / 3.0;
        let all = painted.iter().zip(&colors).map(|(a, b)| off(a, b));
        let (mean, most) = (
            all.clone().sum::<f32>() / colors.len() as f32,
            all.fold(0.0, f32::max),
        );
        eprintln!("painted in {took:?}: changed by {mean} on average, {most} at most");
        assert!(mean < 0.05, "it is another picture: {mean}");
        assert!(most > 0.01, "nothing was painted: {most}");
    }

    /// A helper that starts, and then never answers.
    #[test]
    fn one_that_hangs_is_given_up() {
        let mut child = Command::new("sleep")
            .arg("30")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let began = std::time::Instant::now();
        let (to, from) = (child.stdin.as_mut(), child.stdout.as_mut());
        assert!(!ask(to.unwrap(), from.unwrap(), true).unwrap());
        assert!(began.elapsed() < PATIENCE * 3);
        child.kill().unwrap();
        child.wait().unwrap();
    }

    const WHOLE: vk::ImageSubresourceRange = crate::compute_pass::WHOLE_COLOR;
}
