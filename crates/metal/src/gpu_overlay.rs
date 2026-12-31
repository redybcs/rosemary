//! `ROSEMARY_GPU_OVERLAY=1`: a small panel at the bottom left of the window, with how long
//! the device takes for each part of one of the program's frames, the costliest first,
//! told anew every second.
//!
//! Whole passes are timed, as `ROSEMARY_METAL_PROFILE=passes` does, and what lies between
//! two of a command buffer counts as Rosemary's own. A frame that is drawn again counts as
//! it was drawn first, so the panel tells what one drawing of it takes. What copies a frame
//! to its window is not timed.
//!
//! FIXME (ACCURACY): a pass is told by its shape, for the one renderer these were measured
//! in, Roblox's. Copies and compute work of the program's own between its passes count as
//! Rosemary's too.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, Once};
use std::time::Duration;

use ash::vk;
use chrome::{Canvas, Color, Font, Point, Rect};
use static_init::dynamic;

use crate::swapchain::overlay::Badge;

#[dynamic]
static ON: bool = std::env::var("ROSEMARY_GPU_OVERLAY").is_ok_and(|value| value == "1");

pub(crate) fn on() -> bool {
    *ON
}

/// A part of a frame, by its place in [`NAMES`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Part {
    Scene,
    Hud,
    Shadows,
    Reflections,
    Blur,
    Effects,
    Other,
}

const NAMES: [&str; 7] = [
    "3D scene",
    "HUD",
    "shadows",
    "reflection map",
    "bloom and blur",
    "Rosemary effects",
    "other",
];

/// Of each part, in the order of [`NAMES`].
pub(crate) type Times = [f64; NAMES.len()];

/// What a pass is told by.
#[derive(Clone, Copy)]
pub(crate) struct Shape {
    pub size: (u32, u32),
    /// The size of the picture, once it is known.
    pub frame: Option<(u32, u32)>,
    pub color: Option<vk::Format>,
    pub depth: Option<vk::Format>,
    /// Whether it draws into what the window shows.
    pub shown: bool,
}

impl Part {
    pub(crate) fn of(pass: Shape) -> Self {
        let (width, height) = pass.size;
        let square = width == height;
        let whole = pass.frame == Some(pass.size);
        let within = pass.frame.is_some_and(|(w, h)| width <= w && height <= h);
        match (pass.color, pass.depth) {
            (Some(_), Some(vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT)) if whole => {
                Part::Scene
            }
            (Some(_), None) if whole && pass.shown => Part::Hud,
            (None, Some(vk::Format::D16_UNORM)) if square => Part::Shadows,
            _ if whole => Part::Other,
            (Some(vk::Format::R16G16B16A16_SFLOAT), _) if square || height >= 2048 => Part::Shadows,
            (Some(vk::Format::B10G11R11_UFLOAT_PACK32), _) if square && width <= 128 => {
                Part::Reflections
            }
            (Some(_), _) if within => Part::Blur,
            _ => Part::Other,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        NAMES[self as usize]
    }
}

/// How often the panel is made anew.
const EVERY: Duration = Duration::from_secs(1);

/// Nanoseconds since the panel was made last, and the frames they are of.
static TIMES: Mutex<Times> = Mutex::new([0.0; NAMES.len()]);
static FRAMES: AtomicU32 = AtomicU32::new(0);
static PANEL: Mutex<Option<Arc<Badge>>> = Mutex::new(None);

/// The program shows a frame of its own.
pub(crate) fn note_frame() {
    if on() {
        FRAMES.fetch_add(1, Ordering::Relaxed);
    }
}

/// The nanoseconds a command buffer took for each part.
pub(crate) fn add(nanos: Times) {
    static WORKER: Once = Once::new();
    // On a thread of its own: finding a font may take longer than a frame.
    WORKER.call_once(|| {
        std::thread::Builder::new()
            .name("metal:gpu-overlay".to_string())
            .spawn(worker)
            .expect("a thread for the GPU overlay");
    });
    let mut times = TIMES.lock().unwrap_or_else(|e| e.into_inner());
    for (sum, nanos) in times.iter_mut().zip(nanos) {
        *sum += nanos;
    }
}

fn worker() {
    for generation in 1.. {
        std::thread::sleep(EVERY);
        let nanos = std::mem::take(&mut *TIMES.lock().unwrap_or_else(|e| e.into_inner()));
        let frames = FRAMES.swap(0, Ordering::Relaxed);
        if frames == 0 {
            continue;
        }
        let millis = nanos.map(|nanos| nanos / 1e6 / f64::from(frames));
        #[cfg(test)]
        {
            *LAST.lock().unwrap() = millis;
        }
        let Some(badge) = picture(&rows(&millis), generation) else {
            crate::gpu::report_once("GPU overlay: no font to draw it with");
            return;
        };
        *PANEL.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(badge));
    }
}

/// Milliseconds a frame, as the panel shows them.
#[cfg(test)]
pub(crate) static LAST: Mutex<Times> = Mutex::new([0.0; NAMES.len()]);

/// The panel to show now, if any.
pub(crate) fn panel() -> Option<Arc<Badge>> {
    if !on() {
        return None;
    }
    PANEL.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The parts that took any time, the costliest first, and all of them together.
fn rows(millis: &Times) -> Vec<(&'static str, f64)> {
    let mut rows: Vec<_> = NAMES.into_iter().zip(*millis).collect();
    rows.retain(|row| row.1 > 0.0);
    rows.sort_by(|a, b| b.1.total_cmp(&a.1));
    rows.push(("total", millis.iter().sum()));
    rows
}

/// In pixels.
const WIDTH: u32 = 240;
const ROW: u32 = 20;
const PADDING: u32 = 8;
const TEXT: f32 = 14.0;
const GROUND: Color = Color::rgb(20, 20, 24);
const INK: Color = Color::rgb(235, 235, 235);

/// `rows` as a picture, or `None` on a host with no fonts.
fn picture(rows: &[(&str, f64)], generation: u64) -> Option<Badge> {
    let font = Font::system(400)?;
    let height = rows.len() as u32 * ROW + 2 * PADDING;
    let stride = WIDTH as usize * 4;
    let mut pixels = vec![0; stride * height as usize];
    let mut canvas = Canvas::new(&mut pixels, WIDTH as usize, height as usize, stride, 1.0);
    canvas.clear(GROUND);
    let (left, right) = (PADDING as f32, (WIDTH - PADDING) as f32);
    for (at, (name, millis)) in rows.iter().enumerate() {
        let top = (PADDING + at as u32 * ROW) as f32;
        if at + 1 == rows.len() {
            canvas.fill_rect(Rect::new(left, top, right - left, 1.0), INK);
        }
        let baseline = font.centered_baseline(TEXT, top, ROW as f32);
        canvas.draw_text(name, &font, TEXT, Point::new(left, baseline), INK);
        let millis = format!("{millis:.2} ms");
        let from = right - font.measure(&millis, TEXT);
        canvas.draw_text(&millis, &font, TEXT, Point::new(from, baseline), INK);
    }
    // The canvas has blue first.
    for pixel in pixels.as_chunks_mut::<4>().0 {
        pixel.swap(0, 2);
    }
    Some(Badge {
        generation,
        width: WIDTH,
        height,
        rgba: pixels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pass_is_told_by_its_shape() {
        use vk::Format as F;
        let frame = (2560, 1440);
        let of = |size, color, depth, shown| {
            Part::of(Shape {
                size,
                frame: Some(frame),
                color,
                depth,
                shown,
            })
        };
        let (bgra, half, small) = (
            Some(F::B8G8R8A8_UNORM),
            Some(F::R16G16B16A16_SFLOAT),
            Some(F::B10G11R11_UFLOAT_PACK32),
        );
        let (d16, d32) = (Some(F::D16_UNORM), Some(F::D32_SFLOAT));
        for (size, color, depth, shown, part) in [
            (frame, bgra, d32, false, Part::Scene),
            (frame, half, Some(F::D32_SFLOAT_S8_UINT), false, Part::Scene),
            (frame, bgra, d32, true, Part::Scene),
            (frame, bgra, None, true, Part::Hud),
            ((2048, 2048), None, d16, false, Part::Shadows),
            ((1024, 1024), half, None, false, Part::Shadows),
            ((1024, 2048), half, None, false, Part::Shadows),
            ((128, 128), small, None, false, Part::Reflections),
            ((64, 64), small, d32, false, Part::Reflections),
            ((256, 256), small, None, false, Part::Blur),
            ((1280, 720), small, None, false, Part::Blur),
            ((640, 360), half, None, false, Part::Blur),
            (frame, bgra, None, false, Part::Other),
            (frame, None, d32, false, Part::Other),
            ((2048, 1024), None, d16, false, Part::Other),
            ((4096, 4096), bgra, None, false, Part::Other),
        ] {
            let told = of(size, color, depth, shown);
            assert_eq!(told, part, "{size:?} {color:?} {depth:?} {shown}");
        }
        // A picture so high is not taken for shadows by that.
        let high = Shape {
            size: (3840, 2160),
            frame: Some((3840, 2160)),
            color: half,
            depth: None,
            shown: false,
        };
        assert_eq!(Part::of(high), Part::Other);
        // Nor is anything the picture's size before that is known.
        let first = Shape {
            frame: None,
            color: bgra,
            depth: d32,
            ..high
        };
        assert_eq!(Part::of(first), Part::Other);
    }

    #[test]
    fn the_costliest_part_is_first_and_the_total_last() {
        let mut millis = [0.0; NAMES.len()];
        millis[Part::Scene as usize] = 2.0;
        millis[Part::Shadows as usize] = 3.0;
        millis[Part::Effects as usize] = 0.5;
        let expected = [
            ("shadows", 3.0),
            ("3D scene", 2.0),
            ("Rosemary effects", 0.5),
            ("total", 5.5),
        ];
        assert_eq!(rows(&millis), expected);
    }

    #[test]
    fn the_panel_has_a_line_of_text_for_each_row() {
        let rows = rows(&[4.0, 1.0, 3.0, 0.1, 0.7, 12.5, 100.25]);
        assert_eq!(rows.len(), NAMES.len() + 1);
        let Some(badge) = picture(&rows, 1) else {
            eprintln!("skipped: this host has no fonts");
            return;
        };
        assert_eq!((badge.width, badge.height), (WIDTH, 8 * ROW + 2 * PADDING));
        assert_eq!(badge.rgba.len(), (badge.width * badge.height * 4) as usize);
        let pixels = badge.rgba.as_chunks::<4>().0;
        assert!(pixels.iter().all(|pixel| pixel[3] == u8::MAX));
        let line = |from: u32, to: u32| &pixels[(from * WIDTH) as usize..(to * WIDTH) as usize];
        let lit = |pixel: &&[u8; 4]| pixel[0] > 150;
        for at in 0..rows.len() as u32 {
            let top = PADDING + at * ROW;
            // Below the rule over the total, a name at the left and a time at the right.
            let text = line(top + 1, top + ROW).chunks(WIDTH as usize);
            let (names, times): (Vec<_>, Vec<_>) =
                text.map(|row| row.split_at(WIDTH as usize * 5 / 8)).unzip();
            assert!(names.concat().iter().filter(lit).count() > 20, "name {at}");
            assert!(times.concat().iter().filter(lit).count() > 20, "time {at}");
        }
        for (from, to) in [(0, PADDING), (badge.height - PADDING, badge.height)] {
            assert_eq!(line(from, to).iter().filter(lit).count(), 0);
        }
    }

    #[test]
    fn nothing_is_timed_or_shown_unasked() {
        assert!(!on());
        note_frame();
        assert_eq!(FRAMES.load(Ordering::Relaxed), 0);
        assert!(panel().is_none());
    }
}
