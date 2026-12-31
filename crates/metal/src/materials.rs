//! `ROSEMARY_MATERIALS=<directory>`: pictures of the user's own in place of textures the
//! program uploads. `ROSEMARY_MATERIALS_DUMP=<directory>` writes each texture there once,
//! as it was uploaded, to see what there is to replace.
//!
//! A picture is a PAM (`P7`, `TUPLTYPE RGB_ALPHA`, maxval 255) called `<16 hex digits>.pam`.
//! The digits are a hash of the size, the Metal pixel format and the bytes of the largest
//! level of the texture, or of one slice of an array or face of a cube.
//!
//! What is uploaded is only known once the texture is made and may be in use, so that keeps
//! its format, and a picture is compressed as the texture is. All its levels are made from
//! the picture, and what the program uploads to the smaller ones afterwards is left out.
//!
//! FIXME (ACCURACY): this is a deliberate change to what the program drew. What a blit
//! copies from a buffer is looked at as the blit is recorded, where Metal lets the program
//! write it until the commit. Texels the device wrote, a level uploaded in pieces, 3D
//! textures and formats [`packing`] does not know are left alone, and a level copied from
//! another texture is not left out.

use std::collections::{HashMap, HashSet};
use std::hash::Hasher;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, mpsc};

use ash::vk::{self, Handle};
use static_init::dynamic;

use crate::compute_pass::{barrier, copy_color, initialize, texture as new_image};
use crate::gpu::{self, CheckedRegion, Gpu, GpuImage};
use crate::hash::FastHasher;
use crate::resource::Texture;

#[dynamic]
static PICTURES: Option<PathBuf> = directory("ROSEMARY_MATERIALS");
#[dynamic]
static DUMP: Option<PathBuf> = directory("ROSEMARY_MATERIALS_DUMP");

fn directory(variable: &str) -> Option<PathBuf> {
    let path = std::env::var_os(variable).filter(|path| !path.is_empty())?;
    Some(path.into())
}

pub(crate) fn on() -> bool {
    PICTURES.is_some() || DUMP.is_some()
}

type Texel = [u8; 4];

/// The pictures there were at the first upload, without those found to be none.
static FILES: LazyLock<Mutex<HashMap<u64, PathBuf>>> = LazyLock::new(|| {
    let mut files = HashMap::new();
    let Some(directory) = &*PICTURES else {
        return Mutex::new(files);
    };
    let entries = match std::fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(reason) => {
            gpu::report(format!("Materials off: {}: {reason}", directory.display()));
            return Mutex::new(files);
        }
    };
    let mut others = 0;
    for path in entries.flatten().map(|entry| entry.path()) {
        match path.file_name().and_then(|name| hash_in(name.to_str()?)) {
            Some(hash) => _ = files.insert(hash, path),
            None => others += 1,
        }
    }
    let count = files.len();
    gpu::report(format!(
        "Materials: {count} pictures, and {others} files not named like one"
    ));
    Mutex::new(files)
});

fn hash_in(name: &str) -> Option<u64> {
    let digits = name.strip_suffix(".pam")?;
    let all = digits.len() == 16 && digits.bytes().all(|digit| digit.is_ascii_hexdigit());
    all.then(|| u64::from_str_radix(digits, 16).ok())?
}

/// The slices of images, by handle, that hold a picture.
static REPLACED: LazyLock<Mutex<HashMap<u64, Vec<u32>>>> = LazyLock::new(Mutex::default);

/// `image` is about to be destroyed, and another may get its handle.
pub(crate) fn forget(image: vk::Image) {
    if on() {
        let mut replaced = REPLACED.lock().unwrap_or_else(|e| e.into_inner());
        replaced.remove(&image.as_raw());
    }
}

/// What to copy to a texture instead of what the program would, if anything.
#[derive(Default)]
pub(crate) struct Upload {
    pub bytes: Vec<u8>,
    /// Each level's, from where `bytes` begin.
    pub copies: Vec<vk::BufferImageCopy>,
}

/// The program uploads `bytes`, in rows `row` bytes apart, or close together if that is 0,
/// to `region` of `texture`. `None` leaves that as it is.
pub(crate) fn uploaded(
    texture: &Texture,
    region: &CheckedRegion,
    bytes: &[u8],
    row: u64,
) -> Option<Upload> {
    let image = &texture.image;
    let packing = packing(image.format)?;
    if !texture.parent.is_null() || image.depth != 1 {
        return None;
    }
    let lock = || REPLACED.lock().unwrap_or_else(|e| e.into_inner());
    let (handle, slice) = (image.image.as_raw(), region.slice);
    if region.level != 0 {
        let replaced = lock();
        let slices = replaced.get(&handle)?;
        return slices.contains(&slice).then(Upload::default);
    }
    let whole = region.origin == [0; 3] && region.size == [image.width, image.height, 1];
    let upload = whole
        .then(|| tight(image, bytes, row as usize))
        .flatten()
        .and_then(|rows| {
            let hash = hash(texture.descriptor.pixel_format, image, &rows);
            if let Some(directory) = &*DUMP {
                dump(texture.gpu, directory, hash, image, &rows);
            }
            let picture = picture(hash)?;
            Some(levels(image, slice, &packing, picture))
        });
    let mut replaced = lock();
    let slices = replaced.entry(handle).or_default();
    slices.retain(|other| *other != slice);
    if upload.is_some() {
        slices.push(slice);
    } else if slices.is_empty() {
        replaced.remove(&handle);
    }
    upload
}

/// The rows of the largest level of `image`, without what is between them.
fn tight<'a>(image: &GpuImage, bytes: &'a [u8], row: usize) -> Option<Vec<&'a [u8]>> {
    let (width, height) = gpu::block_extent(image.format);
    let length = (image.width.div_ceil(width) * gpu::texel_size(image.format)) as usize;
    let row = if row == 0 { length } else { row };
    (0..image.height.div_ceil(height) as usize)
        .map(|at| bytes.get(at * row..at * row + length))
        .collect()
}

/// What a texture is called by. Pictures are named after it, so it must never change.
fn hash(pixel_format: u64, image: &GpuImage, rows: &[&[u8]]) -> u64 {
    let mut hasher = FastHasher::default();
    hasher.write_u64(pixel_format);
    hasher.write_u64(u64::from(image.width));
    hasher.write_u64(u64::from(image.height));
    for row in rows {
        hasher.write(row);
    }
    hasher.finish()
}

struct Picture {
    size: (u32, u32),
    texels: Vec<Texel>,
}

fn picture(hash: u64) -> Option<Picture> {
    /// What no texture is wider or higher than.
    const MOST: u32 = 16384;
    let mut files = FILES.lock().unwrap_or_else(|e| e.into_inner());
    let path = files.get(&hash)?;
    let read = std::fs::read(path)
        .map_err(|reason| reason.to_string())
        .and_then(|bytes| {
            let (width, height, rgba) = crate::swapchain::parse_pam(&bytes)
                .filter(|(width, height, _)| *width <= MOST && *height <= MOST)
                .ok_or("not a PAM of RGB_ALPHA with maxval 255")?;
            Ok(Picture {
                size: (width, height),
                texels: rgba.as_chunks().0.to_vec(),
            })
        });
    match read {
        Ok(picture) => Some(picture),
        Err(reason) => {
            gpu::report(format!("Material left out: {}: {reason}", path.display()));
            files.remove(&hash);
            None
        }
    }
}

/// `picture` as every level of a `slice` of `image`.
fn levels(image: &GpuImage, slice: u32, packing: &Packing, picture: Picture) -> Upload {
    let srgb = gpu::is_srgb(image.format);
    let mut upload = Upload::default();
    let Picture {
        mut size,
        mut texels,
    } = picture;
    for level in 0..image.levels {
        let [width, height, _] = image.level_extent(level);
        if size != (width, height) {
            texels = resized(&texels, size, (width, height), srgb);
            size = (width, height);
        }
        upload.copies.push(
            vk::BufferImageCopy::default()
                .buffer_offset(upload.bytes.len() as u64)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: level,
                    base_array_layer: slice,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                }),
        );
        pack(packing, &texels, size, &mut upload.bytes);
    }
    upload
}

/// For each of `to` texels in a line, which of `from` there are in it, and how much of each:
/// all it covers of a longer line, or the two nearest of a shorter one.
fn shares(from: u32, to: u32) -> Vec<Vec<(usize, f32)>> {
    let step = f64::from(from) / f64::from(to);
    let of = |at: u32| {
        let at = f64::from(at);
        if to > from {
            let place = ((at + 0.5) * step - 0.5).clamp(0.0, f64::from(from - 1));
            let (low, part) = (place as usize, place.fract() as f32);
            let high = (low + 1).min(from as usize - 1);
            return vec![(low, 1.0 - part), (high, part)];
        }
        let (begin, end) = (at * step, (at + 1.0) * step);
        let last = (end.ceil() as usize).min(from as usize);
        let inside = |texel: usize| end.min(texel as f64 + 1.0) - begin.max(texel as f64);
        (begin as usize..last)
            .map(|texel| (texel, (inside(texel) / step) as f32))
            .collect()
    };
    (0..to).map(of).collect()
}

/// `texels` averaged to another size, by how bright they are if they are `srgb`.
fn resized(texels: &[Texel], from: (u32, u32), to: (u32, u32), srgb: bool) -> Vec<Texel> {
    let light: [f32; 256] = std::array::from_fn(|byte| {
        let value = byte as f32 / 255.0;
        match srgb {
            true if value <= 0.04045 => value / 12.92,
            true => ((value + 0.055) / 1.055).powf(2.4),
            false => value,
        }
    });
    // Halfway from each byte to the next.
    let between: [f32; 255] = std::array::from_fn(|byte| (light[byte] + light[byte + 1]) / 2.0);
    let byte = |value: f32| between.partition_point(|&next| next < value) as u8;
    let columns = shares(from.0, to.0);
    let mut row = vec![[0f32; 4]; from.0 as usize];
    let mut out = Vec::with_capacity(to.0 as usize * to.1 as usize);
    for rows in shares(from.1, to.1) {
        row.fill([0.0; 4]);
        for (at, share) in rows {
            let line = &texels[at * row.len()..][..row.len()];
            for (sum, texel) in row.iter_mut().zip(line) {
                for part in 0..3 {
                    sum[part] += share * light[usize::from(texel[part])];
                }
                sum[3] += share * f32::from(texel[3]);
            }
        }
        out.extend(columns.iter().map(|columns| {
            let mut sum = [0f32; 4];
            for &(at, share) in columns {
                for (sum, value) in sum.iter_mut().zip(row[at]) {
                    *sum += share * value;
                }
            }
            let [red, green, blue, alpha] = sum;
            // Rust's casts stop at the ends.
            [byte(red), byte(green), byte(blue), (alpha + 0.5) as u8]
        }));
    }
    out
}

type Block = [Texel; 16];

/// How texels are written in a format.
enum Packing {
    Texels(fn(Texel, &mut Vec<u8>)),
    Blocks(fn(&Block, &mut Vec<u8>)),
}

fn packing(format: vk::Format) -> Option<Packing> {
    use vk::Format as F;
    Some(match format {
        F::R8_UNORM | F::R8_SRGB => Packing::Texels(|texel, out| out.push(texel[0])),
        F::R8G8_UNORM | F::R8G8_SRGB => {
            Packing::Texels(|texel, out| out.extend_from_slice(&texel[..2]))
        }
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB => {
            Packing::Texels(|texel, out| out.extend_from_slice(&texel))
        }
        F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => {
            Packing::Texels(|[r, g, b, a], out| out.extend_from_slice(&[b, g, r, a]))
        }
        F::BC1_RGBA_UNORM_BLOCK | F::BC1_RGBA_SRGB_BLOCK => Packing::Blocks(bc1),
        F::BC3_UNORM_BLOCK | F::BC3_SRGB_BLOCK => Packing::Blocks(|block, out| {
            bc4(block.map(|texel| texel[3]), out);
            bc1(&block.map(|[r, g, b, _]| [r, g, b, 255]), out);
        }),
        F::BC4_UNORM_BLOCK => Packing::Blocks(|block, out| bc4(block.map(|texel| texel[0]), out)),
        F::BC5_UNORM_BLOCK => Packing::Blocks(|block, out| {
            bc4(block.map(|texel| texel[0]), out);
            bc4(block.map(|texel| texel[1]), out);
        }),
        F::BC7_UNORM_BLOCK | F::BC7_SRGB_BLOCK => Packing::Blocks(bc7),
        _ => return None,
    })
}

fn pack(packing: &Packing, texels: &[Texel], (width, height): (u32, u32), out: &mut Vec<u8>) {
    match packing {
        Packing::Texels(write) => texels.iter().for_each(|texel| write(*texel, out)),
        Packing::Blocks(write) => {
            let (width, height) = (width as usize, height as usize);
            for y in (0..height).step_by(4) {
                for x in (0..width).step_by(4) {
                    // Past an edge is what is at the edge.
                    let block = std::array::from_fn(|at| {
                        let (x, y) = (x + at % 4, y + at / 4);
                        texels[y.min(height - 1) * width + x.min(width - 1)]
                    });
                    write(&block, out);
                }
            }
        }
    }
}

type Point = [i32; 4];

fn dot(a: Point, b: Point) -> i32 {
    (0..4).map(|part| a[part] * b[part]).sum()
}

fn minus(a: Point, b: Point) -> Point {
    std::array::from_fn(|part| a[part] - b[part])
}

/// Two points of a block that lie about as far apart as any.
fn ends(points: &[Point; 16]) -> [Point; 2] {
    let middle = std::array::from_fn(|part| points.iter().map(|at| at[part]).sum::<i32>() / 16);
    let farthest = |from: Point| {
        let distance = |at: &&Point| dot(minus(**at, from), minus(**at, from));
        *points.iter().max_by_key(distance).expect("sixteen points")
    };
    let first = farthest(middle);
    [first, farthest(first)]
}

/// Which of `steps` from the first of `ends` to the second is nearest to `point`.
fn step(point: Point, ends: [Point; 2], steps: i32) -> usize {
    let line = minus(ends[1], ends[0]);
    let length = dot(line, line).max(1);
    let along = dot(minus(point, ends[0]), line);
    ((2 * along * steps + length) / (2 * length)).clamp(0, steps) as usize
}

/// Two colours of 5, 6 and 5 bits, and which mix of them each texel is.
fn bc1(block: &Block, out: &mut Vec<u8>) {
    let is_hole = |texel: &Texel| texel[3] < 128;
    let holes = block.iter().any(is_hole);
    let solid = block.iter().find(|texel| !is_hole(texel));
    let solid = solid.copied().unwrap_or_default();
    let points = block.map(|texel| {
        let [r, g, b, _] = if is_hole(&texel) { solid } else { texel };
        [r, g, b, 0].map(i32::from)
    });
    let mut colors = ends(&points).map(|[r, g, b, _]| {
        let bits = |value: i32, most: i32| ((value * most + 127) / 255) as u16;
        bits(r, 31) << 11 | bits(g, 63) << 5 | bits(b, 31)
    });
    // Their order tells whether there are holes.
    colors.sort_unstable();
    if !holes {
        colors.reverse();
    }
    let ends = colors.map(|color| {
        let [r, g, b] = [color >> 11, color >> 5 & 63, color & 31].map(i32::from);
        [r << 3 | r >> 2, g << 2 | g >> 4, b << 3 | b >> 2, 0]
    });
    let places: &[u32] = if holes { &[0, 2, 1] } else { &[0, 2, 3, 1] };
    let mut indices = 0;
    for (at, point) in points.iter().enumerate() {
        let index = match is_hole(&block[at]) {
            true => 3,
            false => places[step(*point, ends, places.len() as i32 - 1)],
        };
        indices |= index << (2 * at);
    }
    out.extend(colors.iter().flat_map(|color| color.to_le_bytes()));
    out.extend(indices.to_le_bytes());
}

/// The largest and smallest value, and which of eight steps between them each is.
fn bc4(values: [u8; 16], out: &mut Vec<u8>) {
    let least = values.into_iter().min().expect("sixteen values");
    let most = values.into_iter().max().expect("sixteen values");
    let ends = [most, least].map(|end| [i32::from(end), 0, 0, 0]);
    let mut indices = 0u64;
    for (at, value) in values.into_iter().enumerate() {
        let index = match step([i32::from(value), 0, 0, 0], ends, 7) {
            0 => 0,
            7 => 1,
            step => step + 1,
        };
        indices |= (index as u64) << (3 * at);
    }
    out.extend([most, least]);
    out.extend(&indices.to_le_bytes()[..6]);
}

/// Mode 6: two colours with alpha, of 7 bits and a lowest one for all four parts, and which
/// of sixteen steps between them each texel is.
fn bc7(block: &Block, out: &mut Vec<u8>) {
    let points = block.map(|texel| texel.map(i32::from));
    let mut ends = ends(&points).map(|end| {
        let with = |low: i32| end.map(|value| ((value - low + 1) >> 1).clamp(0, 127) << 1 | low);
        let off = |rounded: &Point| {
            // What is solid stays so.
            let alpha = i32::from(end[3] == 255 && rounded[3] != 255) * 1000;
            dot(minus(*rounded, end), minus(*rounded, end)) + alpha
        };
        std::cmp::min_by_key(with(1), with(0), off)
    });
    // The first texel's index has no room for its highest bit.
    if step(points[0], ends, 15) > 7 {
        ends.reverse();
    }
    let (mut bits, mut used) = (1u128 << 6, 7);
    let mut put = |value: i32, length: u32| {
        bits |= (value as u128) << used;
        used += length;
    };
    for part in 0..4 {
        ends.iter().for_each(|end| put(end[part] >> 1, 7));
    }
    ends.iter().for_each(|end| put(end[0] & 1, 1));
    for (at, point) in points.iter().enumerate() {
        let most = if at == 0 { 7 } else { 15 };
        let index = step(*point, ends, 15).min(most);
        put(index as i32, if at == 0 { 3 } else { 4 });
    }
    out.extend(bits.to_le_bytes());
}

type Job = Box<dyn FnOnce() + Send>;

/// A queued Metal event may wait for the thread uploading the texture.
static DUMPS: LazyLock<std::io::Result<mpsc::Sender<Job>>> = LazyLock::new(|| {
    let (send, jobs) = mpsc::channel::<Job>();
    std::thread::Builder::new()
        .name("metal:materials".into())
        .spawn(move || {
            crate::enter_darwin_thread();
            for job in jobs {
                job();
            }
        })?;
    Ok(send)
});

#[cfg(test)]
pub(crate) fn finish_dumps() {
    let (send, done) = mpsc::channel();
    DUMPS
        .as_ref()
        .unwrap()
        .send(Box::new(move || send.send(()).unwrap()))
        .unwrap();
    done.recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
}

/// Write what `rows` show to a file, unless there is one.
fn dump(gpu: &'static Gpu, directory: &Path, hash: u64, image: &GpuImage, rows: &[&[u8]]) {
    static SEEN: LazyLock<Mutex<HashSet<u64>>> = LazyLock::new(Mutex::default);
    let seen = || SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen().insert(hash) {
        return;
    }
    let path = directory.join(format!("{hash:016x}.pam"));
    if path.exists() {
        return;
    }
    let (format, size, bytes) = (image.format, (image.width, image.height), rows.concat());
    let failed = move |reason: String| {
        seen().remove(&hash);
        gpu::report_once(format!("A texture was not dumped: {reason}"));
    };
    let job = move || {
        let result = decoded(gpu, format, size, &bytes).and_then(|rgba| {
            write_dump(&path, size, &rgba).map_err(|error| format!("{}: {error}", path.display()))
        });
        if let Err(reason) = result {
            failed(reason);
        }
    };
    match &*DUMPS {
        Ok(send) => {
            if let Err(error) = send.send(Box::new(job)) {
                failed(error.to_string());
            }
        }
        Err(error) => failed(error.to_string()),
    }
}

fn write_dump(path: &Path, (width, height): (u32, u32), rgba: &[u8]) -> std::io::Result<()> {
    std::fs::create_dir_all(path.parent().expect("a dump directory"))?;
    let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
    let mut file = std::fs::File::create_new(&temporary)?;
    let _remove = gpu::Guard::new(&temporary, |path| {
        let _ = std::fs::remove_file(path);
    });
    write!(
        file,
        "P7\nWIDTH {width}\nHEIGHT {height}\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n"
    )?;
    file.write_all(rgba)?;
    drop(file);
    // Publish the complete file without replacing a picture made meanwhile.
    match std::fs::hard_link(&temporary, path) {
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        result => result,
    }
}

/// What texels of `format` look like, as the device has it. Waits for the device.
fn decoded(
    gpu: &'static Gpu,
    format: vk::Format,
    (width, height): (u32, u32),
    bytes: &[u8],
) -> Result<Vec<u8>, String> {
    let to = match gpu::is_srgb(format) {
        true => vk::Format::R8G8B8A8_SRGB,
        false => vk::Format::R8G8B8A8_UNORM,
    };
    let length = width as usize * height as usize * 4;
    let image = |format| {
        new_image(gpu, format, width, height)
            .map(|image| gpu::Guard::new(image, move |i| gpu.destroy_image(i)))
    };
    let packed = image(format)?;
    let plain = image(to)?;
    let buffer = gpu::Guard::new(
        gpu.acquire_staging_buffer(length.max(bytes.len()) as u64)?,
        move |b| gpu.release_staging_buffer(b),
    );
    // SAFETY: mapped memory of at least this size, which nothing uses yet.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer.contents, bytes.len()) };
    let buffer = Arc::new(Mutex::new(buffer));
    let region = [vk::BufferImageCopy::default()
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(1),
        )
        .image_extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })];
    let general = vk::ImageLayout::GENERAL;
    // A failed fence wait keeps all three until the device is done.
    gpu.one_shot_owned(
        (packed, plain, Arc::clone(&buffer)),
        |device, cb, (packed, plain, buffer)| {
            let buffer = buffer.lock().expect("texture readback");
            initialize(device, cb, &[packed, plain]);
            // SAFETY: live images of this size, and a buffer large enough for either.
            unsafe {
                device.cmd_copy_buffer_to_image(cb, buffer.buffer, packed.image, general, &region);
                barrier(device, cb);
                copy_color(device, cb, packed.image, plain.image, width, height);
                barrier(device, cb);
                device.cmd_copy_image_to_buffer(cb, plain.image, general, buffer.buffer, &region);
            }
            barrier(device, cb);
        },
    )?;
    let buffer = buffer.lock().expect("texture readback");
    // SAFETY: the work is done, and wrote this much.
    Ok(unsafe { std::slice::from_raw_parts(buffer.contents, length) }.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::Format as F;

    #[test]
    fn only_sixteen_digits_name_a_picture() {
        assert_eq!(hash_in("00000000000000ff.pam"), Some(255));
        for not in ["ff.pam", "00000000000000ff.png", "+0000000000000ff.pam"] {
            assert_eq!(hash_in(not), None, "{not}");
        }
    }

    #[test]
    fn another_size_keeps_what_a_picture_shows() {
        let grey = |values: &[u8]| values.iter().map(|v| [*v; 4]).collect::<Vec<_>>();
        let line = grey(&[0, 100, 200, 60]);
        assert_eq!(resized(&line, (4, 1), (2, 1), false), grey(&[50, 130]));
        assert_eq!(resized(&line, (4, 1), (4, 1), true), line);
        let wider = resized(&grey(&[0, 200]), (2, 1), (4, 1), false);
        assert_eq!(wider, grey(&[0, 50, 150, 200]));
        // Half the light of white is not half its byte; alpha is no light.
        let half = resized(&grey(&[0, 255]), (2, 1), (1, 1), true);
        assert_eq!(half, [[188, 188, 188, 128]]);
    }

    #[test]
    fn a_dump_does_not_wait_for_the_uploading_thread() {
        if !sdl3::isolated::run_here() {
            return;
        }
        let Some(gpu) = crate::compute_pass::testing::gpu() else {
            return;
        };
        let directory = std::env::temp_dir().join(format!("rosemary-dump-{}", std::process::id()));
        let path = directory.join("0000000000000001.pam");
        let image = new_image(gpu, F::R8G8B8A8_UNORM, 1, 1).unwrap();
        let (sent, returned) = mpsc::channel();
        std::thread::scope(|scope| {
            gpu.with_queue_locked_for_test(|| {
                scope.spawn(|| {
                    dump(gpu, &directory, 1, &image, &[&[1, 2, 3, 4]]);
                    sent.send(()).unwrap();
                });
                returned
                    .recv_timeout(std::time::Duration::from_secs(2))
                    .unwrap();
            });
        });
        gpu.destroy_image(image);
        finish_dumps();
        // A picture written by someone else while the job ran wins.
        write_dump(&path, (1, 1), &[5, 6, 7, 8]).unwrap();
        assert!(std::fs::read(&path).unwrap().ends_with(&[1, 2, 3, 4]));
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(directory).unwrap();
    }

    /// Each format, packed here and read by the device.
    #[test]
    fn the_device_reads_what_was_packed() {
        if !sdl3::isolated::run_here() {
            return;
        }
        let Some(gpu) = crate::compute_pass::testing::gpu() else {
            return;
        };
        // Smooth, with a hard edge and holes, and no whole number of blocks.
        let size = (62u32, 34u32);
        let texels: Vec<Texel> = (0..size.1)
            .flat_map(|y| (0..size.0).map(move |x| (x, y)))
            .map(|(x, y)| {
                let alpha = if x > 40 && y > 20 { 0 } else { 255 };
                match x + y > 50 {
                    true => [(x * 3) as u8, 60, (y * 5) as u8, alpha],
                    false => [200, (y * 4 + x) as u8, 30, alpha],
                }
            })
            .collect();
        for (format, parts, most) in [
            (F::R8_UNORM, 1, 0.0),
            (F::R8G8_UNORM, 2, 0.0),
            (F::B8G8R8A8_SRGB, 4, 0.0),
            (F::R8G8B8A8_UNORM, 4, 0.0),
            (F::BC1_RGBA_UNORM_BLOCK, 4, 5.0),
            (F::BC3_SRGB_BLOCK, 4, 5.0),
            (F::BC4_UNORM_BLOCK, 1, 1.0),
            (F::BC5_UNORM_BLOCK, 2, 1.0),
            (F::BC7_UNORM_BLOCK, 4, 3.0),
        ] {
            let mut bytes = Vec::new();
            pack(&packing(format).unwrap(), &texels, size, &mut bytes);
            let read = decoded(gpu, format, size, &bytes).unwrap();
            let mut squares = 0.0;
            for (at, (read, texel)) in read.as_chunks::<4>().0.iter().zip(&texels).enumerate() {
                if parts == 4 {
                    // One step of BC7's sixteen.
                    let off = read[3].abs_diff(texel[3]);
                    assert!(off <= 17, "alpha of {format:?} is off by {off} at {at}");
                    // BC1 has no colour in its holes.
                    if texel[3] == 0 {
                        continue;
                    }
                }
                for part in 0..parts {
                    squares += (f64::from(read[part]) - f64::from(texel[part])).powi(2);
                }
            }
            let off = (squares / (texels.len() * parts) as f64).sqrt();
            println!("took {format:?}: off by {off:.2}");
            assert!(off <= most, "{format:?} is off by {off}");
        }
    }
}
