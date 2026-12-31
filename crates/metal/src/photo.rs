//! `ROSEMARY_PHOTO=<directory>`: `Ctrl` + `F12` saves the next finished 3D scene, without the
//! HUD, as a PNG of 16 bits a colour named by date and time in that directory.
//!
//! Roblox lays the scene over the drawable with the first draw of its last pass, adding bloom
//! and its colours, and draws the HUD after it. The picture is taken between the two, or, if
//! that draw is something else, is the scene as it was before the pass.
//!
//! While the camera stands still it is the average of [`FRAMES`] frames, each drawn moved by
//! a part of a pixel, so edges come out smoother than on the screen. What moves by itself is
//! held to what was near it in the first of them. If the camera moves it is the first alone,
//! as it is with DLSS, which does all this for each frame.
//!
//! FIXME (ACCURACY): frames that are averaged are shown moved by up to half a pixel, and
//! `ROSEMARY_TICK_FPS` does not draw them again.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, Once};

use ash::vk;
use static_init::dynamic;

use crate::capture::Capture;
use crate::compute_pass::barrier;
use crate::gpu::{self, GpuBuffer, GpuImage};
use crate::latewarp::{Camera, Scene};

#[dynamic]
static DIRECTORY: Option<PathBuf> = std::env::var_os("ROSEMARY_PHOTO")
    .filter(|value| !value.is_empty())
    .map(PathBuf::from);

pub(crate) fn on() -> bool {
    DIRECTORY.is_some()
}

/// How many frames are averaged.
pub(crate) const FRAMES: u32 = 16;
/// Of all formats known here.
const TEXEL_BYTES: u64 = 4;

/// Whether the key was pressed and no frame taken for it yet.
static ASKED: AtomicBool = AtomicBool::new(false);

pub(crate) fn ask() {
    ASKED.store(true, Ordering::Relaxed);
}

/// Frames being taken for one picture.
struct Series {
    camera: Camera,
    size: (u32, u32),
    taken: u32,
}

static SERIES: Mutex<Option<Series>> = Mutex::new(None);

fn series() -> MutexGuard<'static, Option<Series>> {
    SERIES.lock().unwrap_or_else(|e| e.into_inner())
}

/// How far to move the scene being drawn, in pixels, if it is one of several to average.
pub(crate) fn offset() -> Option<[f32; 2]> {
    if !on() {
        return None;
    }
    Some(offset_of(series().as_ref()?.taken))
}

/// The first is not moved: it may be all there is.
fn offset_of(frame: u32) -> [f32; 2] {
    match frame {
        0 => [0.0; 2],
        _ => crate::dlss::jitter(frame, FRAMES),
    }
}

/// Which frame of a picture one is.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Turn {
    Only,
    First,
    Next,
    Last,
    /// The camera moved, so it is none of it, and the first is the picture.
    Moved,
}

/// What this frame is to be taken as, if at all.
fn turn(scene: &Scene, camera: &Camera) -> Option<Turn> {
    let size = (scene.width, scene.height);
    let mut series = series();
    let Some(running) = &mut *series else {
        if !ASKED.swap(false, Ordering::Relaxed) {
            return None;
        }
        if crate::dlss::requested() {
            return Some(Turn::Only);
        }
        *series = Some(Series {
            camera: *camera,
            size,
            taken: 1,
        });
        return Some(Turn::First);
    };
    if running.size != size || !running.camera.sees_as(camera) {
        *series = None;
        return Some(Turn::Moved);
    }
    // One that began before the last was taken was moved as that was.
    if scene.jitter != offset_of(running.taken) {
        return None;
    }
    running.taken += 1;
    if running.taken < FRAMES {
        return Some(Turn::Next);
    }
    *series = None;
    Some(Turn::Last)
}

/// A frame's picture, on its way to the host.
pub(crate) struct Shot {
    turn: Turn,
    size: (u32, u32),
    /// `None` until something was copied.
    format: Option<vk::Format>,
    /// Until the first draw after it, which may finish the picture.
    pub(crate) finishing: Option<Finishing>,
}

/// The scene, and the drawable it is about to be laid over.
pub(crate) struct Finishing {
    pub(crate) scene: vk::Image,
    pub(crate) drawable: vk::Image,
    format: vk::Format,
}

/// Everything done to `scene` before the pass into `drawable` begins is recorded: take it,
/// if a picture was asked for.
pub(crate) fn expose(
    command: &mut crate::encoder::CommandBuffer,
    scene: &Scene,
    camera: &Camera,
    drawable: &GpuImage,
) {
    static LISTENING: Once = Once::new();
    LISTENING.call_once(|| {
        sdl3::input_map::keep_with_control(sdl3::keycodes::scancode::F12, ask);
    });
    let Some(turn) = turn(scene, camera) else {
        return;
    };
    let size = (scene.width, scene.height);
    let length = u64::from(size.0) * u64::from(size.1) * TEXEL_BYTES;
    let buffer = match command.gpu.create_staging_buffer(length) {
        Ok(buffer) => buffer,
        Err(reason) => {
            *series() = None;
            return gpu::report(format!("No photo: {reason}"));
        }
    };
    let format =
        (scene.one_sample && channels(scene.color_format).is_some()).then_some(scene.color_format);
    if format.is_some() {
        copy(command, scene.color, &buffer, size);
    }
    let finishing = channels(drawable.format).map(|_| Finishing {
        scene: scene.color,
        drawable: drawable.image,
        format: drawable.format,
    });
    command.captures.push(Capture {
        buffer,
        name: String::new(),
        photo: Some(Shot {
            turn,
            size,
            format,
            finishing,
        }),
    });
}

/// The scene was laid over the drawable: take that instead, outside any render pass.
pub(crate) fn retake(command: &mut crate::encoder::CommandBuffer, finishing: &Finishing) {
    let Some(mut capture) = command.captures.pop() else {
        return;
    };
    if let Some(shot) = &mut capture.photo {
        copy(command, finishing.drawable, &capture.buffer, shot.size);
        shot.format = Some(finishing.format);
    }
    command.captures.push(capture);
}

fn copy(
    command: &crate::encoder::CommandBuffer,
    from: vk::Image,
    to: &GpuBuffer,
    (width, height): (u32, u32),
) {
    let (device, cb) = (&command.gpu.device, command.command_buffer);
    let region = vk::BufferImageCopy::default()
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(1),
        )
        .image_extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        });
    barrier(device, cb);
    // SAFETY: the image is live and in the general layout, and the buffer holds a texel of
    // `TEXEL_BYTES` for each of its pixels.
    unsafe {
        device.cmd_copy_image_to_buffer(cb, from, vk::ImageLayout::GENERAL, to.buffer, &[region])
    };
    barrier(device, cb);
}

type Color = [u16; 3];

/// Where red, green and blue begin in a texel of `format`, and how many bits each has.
fn channels(format: vk::Format) -> Option<([u32; 3], u32)> {
    Some(match format {
        vk::Format::A2B10G10R10_UNORM_PACK32 => ([0, 10, 20], 10),
        vk::Format::A2R10G10B10_UNORM_PACK32 => ([20, 10, 0], 10),
        vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB => ([0, 8, 16], 8),
        vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => ([16, 8, 0], 8),
        _ => return None,
    })
}

/// The colours of `texels`, each spread over 16 bits so that none is lost.
fn colors(texels: &[u8], format: vk::Format) -> Option<Vec<Color>> {
    let (from, bits) = channels(format)?;
    let color = |texel: &[u8; 4]| {
        let texel = u32::from_le_bytes(*texel);
        from.map(|from| {
            let value = texel >> from & ((1 << bits) - 1);
            (value << (16 - bits) | value >> (2 * bits - 16)) as u16
        })
    };
    Some(texels.as_chunks::<4>().0.iter().map(color).collect())
}

/// Frames added up.
struct Pile {
    size: (u32, u32),
    first: Vec<Color>,
    /// The least and the most of each colour in and around each pixel of the first.
    near: Vec<[Color; 2]>,
    sum: Vec<[u32; 3]>,
    frames: u32,
}

impl Pile {
    fn new(first: Vec<Color>, size: (u32, u32)) -> Self {
        let (width, height) = (size.0 as usize, size.1 as usize);
        // Along the rows, then down the columns of that.
        let spread = |of: &[[Color; 2]], at: usize, around: [Option<usize>; 2]| {
            around.into_iter().flatten().fold(of[at], |near, other| {
                std::array::from_fn(|end| {
                    std::array::from_fn(|i| match end {
                        0 => near[0][i].min(of[other][0][i]),
                        _ => near[1][i].max(of[other][1][i]),
                    })
                })
            })
        };
        let own: Vec<_> = first.iter().map(|color| [*color; 2]).collect();
        let along = |at: usize| {
            let x = at % width;
            let around = [(x > 0).then(|| at - 1), (x + 1 < width).then(|| at + 1)];
            spread(&own, at, around)
        };
        let rows: Vec<_> = (0..own.len()).map(along).collect();
        let down = |at: usize| {
            let y = at / width;
            let above = (y > 0).then(|| at - width);
            spread(&rows, at, [above, (y + 1 < height).then(|| at + width)])
        };
        let near = (0..own.len()).map(down).collect();
        let sum = first.iter().map(|color| color.map(u32::from)).collect();
        Self {
            size,
            first,
            near,
            sum,
            frames: 1,
        }
    }

    fn add(&mut self, frame: &[Color]) {
        for ((sum, color), [least, most]) in self.sum.iter_mut().zip(frame).zip(&self.near) {
            for i in 0..3 {
                sum[i] += u32::from(color[i].clamp(least[i], most[i]));
            }
        }
        self.frames += 1;
    }

    fn average(&self) -> Vec<Color> {
        let of = |sum: u32| ((sum + self.frames / 2) / self.frames) as u16;
        self.sum.iter().map(|sum| sum.map(of)).collect()
    }
}

/// The device is done with a frame and `texels` holds it: add it to the picture, and save
/// that with the last of its frames. For the thread that writes captures.
pub(crate) fn develop<'a>(shot: &Shot, texels: impl FnOnce() -> &'a [u8]) {
    static PILE: Mutex<Option<Pile>> = Mutex::new(None);
    let mut pile = PILE.lock().unwrap_or_else(|e| e.into_inner());
    let frame = shot.format.and_then(|format| colors(texels(), format));
    match (shot.turn, frame) {
        (Turn::Moved, _) => {
            if let Some(pile) = pile.take() {
                save(&pile.first, pile.size);
            }
        }
        (_, None) => {
            *pile = None;
            gpu::report_once("No photo: the picture has a format that is not known");
        }
        (Turn::Only, Some(frame)) => save(&frame, shot.size),
        (Turn::First, Some(frame)) => *pile = Some(Pile::new(frame, shot.size)),
        (Turn::Next | Turn::Last, Some(frame)) => {
            if let Some(pile) = &mut *pile {
                pile.add(&frame);
            }
            if shot.turn == Turn::Last
                && let Some(pile) = pile.take()
            {
                save(&pile.average(), pile.size);
            }
        }
    }
}

fn save(picture: &[Color], size: (u32, u32)) {
    let Some(directory) = &*DIRECTORY else {
        return;
    };
    let path = directory.join(name());
    let written = std::fs::create_dir_all(directory).and_then(|()| write(&path, picture, size));
    gpu::report(match written {
        Ok(()) => format!("Photo saved: {}", path.display()),
        Err(error) => format!("No photo: {}: {error}", path.display()),
    });
}

/// By the local date and time.
fn name() -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let seconds = now.as_secs() as libc::time_t;
    let mut text = [0u8; 32];
    // SAFETY: plain old data, for which zeroes are a value, and a buffer of the length told.
    let length = unsafe {
        let mut local: libc::tm = std::mem::zeroed();
        libc::localtime_r(&seconds, &mut local);
        let format = c"%Y-%m-%d_%H-%M-%S".as_ptr();
        libc::strftime(text.as_mut_ptr().cast(), text.len(), format, &local)
    };
    let text = String::from_utf8_lossy(&text[..length]);
    format!("{text}-{:03}.png", now.subsec_millis())
}

/// Write a PNG of 16 bits a colour.
fn write(path: &Path, picture: &[Color], (width, height): (u32, u32)) -> std::io::Result<()> {
    // Each row as what it adds to the pixel to its left, which packs better.
    const FROM_LEFT: u8 = 1;
    let mut rows = Vec::with_capacity(picture.len() * 6 + height as usize);
    for row in picture.chunks_exact(width as usize) {
        rows.push(FROM_LEFT);
        let mut left = [0u8; 6];
        for [red, green, blue] in row {
            let [r, g, b] = [red, green, blue].map(|value| value.to_be_bytes());
            let pixel = [r[0], r[1], g[0], g[1], b[0], b[1]];
            rows.extend((0..6).map(|i| pixel[i].wrapping_sub(left[i])));
            left = pixel;
        }
    }
    let mut packed = vec![0; zlib_rs::compress_bound(rows.len())];
    let (packed, _) =
        zlib_rs::compress_slice(&mut packed, &rows, zlib_rs::DeflateConfig::default());
    let mut header = [width.to_be_bytes(), height.to_be_bytes()].concat();
    // 16 bits, red, green and blue, and the only ways there are to pack and filter.
    header.extend([16, 2, 0, 0, 0]);
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    for (kind, data) in [
        (b"IHDR", &header[..]),
        (b"IDAT", &packed[..]),
        (b"IEND", &[]),
    ] {
        out.extend((data.len() as u32).to_be_bytes());
        let from = out.len();
        out.extend(kind);
        out.extend(data);
        let sum = zlib_rs::crc32::crc32(0, &out[from..]);
        out.extend(sum.to_be_bytes());
    }
    std::fs::write(path, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_is_looked_at_without_a_directory() {
        if !sdl3::isolated::run_here() {
            return;
        }
        assert!(!on() && offset().is_none() && !crate::latewarp::watching());
    }

    #[test]
    fn every_shade_of_a_texel_is_kept() {
        for (format, bits) in [
            (vk::Format::A2B10G10R10_UNORM_PACK32, 10),
            (vk::Format::R8G8B8A8_UNORM, 8),
        ] {
            let most = (1u32 << bits) - 1;
            for value in 0..=most {
                let texel = value | (most - value) << bits;
                let [red, green, blue] = colors(&texel.to_le_bytes(), format).unwrap()[0];
                let shade = |of: u16| (f64::from(of) / 65535.0 * f64::from(most)).round() as u32;
                assert_eq!([red, green, blue].map(shade), [value, most - value, 0]);
            }
            assert_eq!(
                colors(&u32::MAX.to_le_bytes(), format).unwrap(),
                [[u16::MAX; 3]]
            );
        }
        let (red, blue) = ([u16::MAX, 0, 0], [0, 0, u16::MAX]);
        let first = [0, 0, 255, 255];
        assert_eq!(colors(&first, vk::Format::B8G8R8A8_UNORM), Some(vec![red]));
        assert_eq!(colors(&first, vk::Format::R8G8B8A8_UNORM), Some(vec![blue]));
    }

    /// Something bright crosses a dark wall while the frames are taken.
    #[test]
    fn what_moves_leaves_no_trail() {
        let (width, height) = (40u32, 5u32);
        let frame = |at: u32| -> Vec<Color> {
            let bright = |i: u32| (at..at + 3).contains(&(i % width));
            let color = |i| [if bright(i) { 60000 } else { 1000 }; 3];
            (0..width * height).map(color).collect()
        };
        let mut pile = Pile::new(frame(0), (width, height));
        for at in 1..FRAMES {
            pile.add(&frame(at * 2));
        }
        let average = pile.average();
        for (i, color) in average.iter().enumerate() {
            // Next to where it was first either may be seen.
            if i % width as usize > 3 {
                assert_eq!(*color, [1000; 3], "at {i}");
            }
        }
    }
}
