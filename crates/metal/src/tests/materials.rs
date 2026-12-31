//! `ROSEMARY_MATERIALS` and `ROSEMARY_MATERIALS_DUMP`, through a program's uploads.

use super::*;
use sdl3::isolated::run_here_with_env;
use std::path::{Path, PathBuf};

const RGBA8: u64 = 70;
const BC7: u64 = 152;
const SIZE: u64 = 8;

struct Directory(PathBuf);

impl Directory {
    fn new(name: &str) -> Self {
        let name = format!("rosemary-materials-{name}-{}", std::process::id());
        Self(std::env::temp_dir().join(name))
    }

    fn as_str(&self) -> &str {
        self.0.to_str().unwrap()
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        // The child does not make its own.
        _ = std::fs::remove_dir_all(&self.0);
    }
}

fn texture(device: Id, pixel_format: u64, slices: u64) -> Id {
    let texture = resource::new_texture(
        gpu_of(device).unwrap(),
        resource::TextureDescriptor {
            texture_type: if slices > 1 { 3 } else { 2 },
            pixel_format,
            width: SIZE,
            height: SIZE,
            depth: 1,
            mipmap_level_count: 2,
            sample_count: 1,
            array_length: slices,
            storage_mode: 0,
            usage: gpu::USAGE_SHADER_READ,
            swizzle: Default::default(),
        },
    );
    assert!(!texture.is_null());
    texture
}

fn method(receiver: Id, selector: &str) -> (Sel, *const std::ffi::c_void) {
    let sel = objc::sel::get(selector);
    // SAFETY: an object the runtime allocated.
    let method = unsafe { objc::object::class_of(receiver) }
        .and_then(|class| class.method(sel))
        .expect("the selector is registered");
    (sel, method.implementation() as *const std::ffi::c_void)
}

fn upload(texture: Id, level: u64, slice: u64, bytes: &[u8], row: u64) {
    let (sel, implementation) = method(
        texture,
        "replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:",
    );
    let size = SIZE >> level;
    // SAFETY: the registered signature, and bytes of the whole level.
    unsafe {
        let call: unsafe extern "C" fn(Id, Sel, resource::Region, u64, u64, *const u8, u64, u64) =
            std::mem::transmute(implementation);
        let region = resource::Region {
            origin: [0; 3],
            size: [size, size, 1],
        };
        call(texture, sel, region, level, slice, bytes.as_ptr(), row, 0);
    }
}

fn read(texture: Id, level: u64, slice: u64, length: usize, row: u64) -> Vec<u8> {
    let (sel, implementation) = method(
        texture,
        "getBytes:bytesPerRow:bytesPerImage:fromRegion:mipmapLevel:slice:",
    );
    let size = SIZE >> level;
    let mut bytes = vec![0; length];
    // SAFETY: as above.
    unsafe {
        let call: unsafe extern "C" fn(Id, Sel, *mut u8, u64, u64, resource::Region, u64, u64) =
            std::mem::transmute(implementation);
        let region = resource::Region {
            origin: [0; 3],
            size: [size, size, 1],
        };
        let to = bytes.as_mut_ptr();
        call(texture, sel, to, row, 0, region, level, slice);
    }
    bytes
}

/// Read a level of an RGBA8 texture.
fn seen(texture: Id, level: u64, slice: u64) -> Vec<[u8; 4]> {
    let size = SIZE >> level;
    let bytes = read(texture, level, slice, (size * size * 4) as usize, size * 4);
    bytes.as_chunks().0.to_vec()
}

fn pam(size: usize, texels: &[[u8; 4]]) -> Vec<u8> {
    let header = format!(
        "P7\nWIDTH {size}\nHEIGHT {size}\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n"
    );
    [header.as_bytes(), texels.as_flattened()].concat()
}

/// What the program uploads: `which` tells one from another.
fn original(which: u8) -> Vec<u8> {
    (0..SIZE * SIZE)
        .flat_map(|at| [at as u8, which, 7, 255])
        .collect()
}

/// What `original(which)` is called. These may not change, or the user's packs are lost.
const NAMES: [&str; 4] = [
    "edbc372dbf2f6504.pam",
    "6267dfc0e3364531.pam",
    "0e73dff4fa21fa98.pam",
    "84e2551f67367821.pam",
];

/// Columns of black and white, whose average is grey.
fn striped() -> Vec<[u8; 4]> {
    (0..SIZE * SIZE)
        .map(|at| {
            if at % 2 == 0 {
                [0, 0, 0, 255]
            } else {
                [200, 100, 50, 255]
            }
        })
        .collect()
}

const BETWEEN: [u8; 4] = [100, 50, 25, 255];

/// The test's own directory: `Directory` is another in the child.
fn pictures() -> PathBuf {
    let directory = PathBuf::from(std::env::var_os("ROSEMARY_MATERIALS").unwrap());
    std::fs::create_dir_all(&directory).unwrap();
    directory
}

fn write(name: &str, bytes: &[u8]) {
    std::fs::write(pictures().join(name), bytes).unwrap();
}

#[test]
fn an_uploaded_texture_shows_the_picture_named_after_it() {
    let directory = Directory::new("replace");
    if !run_here_with_env(&[("ROSEMARY_MATERIALS", directory.as_str())]) {
        return;
    }
    let Some(device) = gpu_device() else {
        return;
    };
    write(NAMES[0], &pam(SIZE as usize, &striped()));
    write(NAMES[1], &pam(1, &[[9, 8, 7, 6]]));
    let row = SIZE * 4;
    let smaller = [1u8; 64];

    let replaced = texture(device, RGBA8, 2);
    upload(replaced, 0, 0, &original(0), row);
    upload(replaced, 1, 0, &smaller, row / 2);
    assert_eq!(seen(replaced, 0, 0), striped());
    assert_eq!(seen(replaced, 1, 0), [BETWEEN; 16]);

    // Another slice, whose picture has another size.
    upload(replaced, 0, 1, &original(1), row);
    assert_eq!(seen(replaced, 0, 1), [[9, 8, 7, 6]; 64]);
    assert_eq!(seen(replaced, 1, 1), [[9, 8, 7, 6]; 16]);

    // One without a picture, also over one that had one.
    let untouched = texture(device, RGBA8, 1);
    for texture in [untouched, replaced] {
        upload(texture, 0, 0, &original(2), row);
        upload(texture, 1, 0, &smaller, row / 2);
        assert_eq!(seen(texture, 0, 0).as_flattened(), original(2));
        assert_eq!(seen(texture, 1, 0).as_flattened(), smaller);
    }
    objc::arc::release(untouched);
    objc::arc::release(replaced);
}

/// Smaller levels copied before and after the largest are both replaced.
#[test]
fn a_texture_copied_from_a_buffer_shows_its_picture() {
    let directory = Directory::new("blit");
    if !run_here_with_env(&[("ROSEMARY_MATERIALS", directory.as_str())]) {
        return;
    }
    let Some(device) = gpu_device() else {
        return;
    };
    write(NAMES[0], &pam(SIZE as usize, &striped()));
    let (replaced, untouched) = (texture(device, RGBA8, 1), texture(device, RGBA8, 1));
    upload(replaced, 1, 0, &[1; 64], SIZE * 2);
    // SAFETY: objects this test made, sent the selectors they implement.
    unsafe {
        let queue = new_command_queue(device, std::ptr::null());
        let command = send(queue, "commandBuffer");
        let blit = send(command, "blitCommandEncoder");
        for (which, texture) in [(0, replaced), (2, untouched)] {
            let bytes = original(which);
            let whole = new_buffer_with_bytes(
                device,
                std::ptr::null(),
                bytes.as_ptr().cast(),
                bytes.len(),
                0,
            );
            copy_buffer_to_texture(blit, whole, texture, SIZE);
        }
        send_void(blit, "endEncoding");
        send_void(command, "commit");
        send_void(command, "waitUntilCompleted");
    }
    upload(replaced, 1, 0, &[1; 64], SIZE * 2);
    assert_eq!(seen(replaced, 0, 0), striped());
    assert_eq!(seen(replaced, 1, 0), [BETWEEN; 16]);
    assert_eq!(seen(untouched, 0, 0).as_flattened(), original(2));
}

/// A block of mode 6 of one colour, whose last bits are all set.
fn block(color: [u8; 4]) -> [u8; 16] {
    let (mut bits, mut at) = (1u128 << 6, 7);
    for part in color {
        for _ in 0..2 {
            bits |= u128::from(part >> 1) << at;
            at += 7;
        }
    }
    (bits | 3 << at).to_le_bytes()
}

/// Of a compressed texture and a plain one: what is written is what they looked like, and
/// brought back it changes nothing; painted over, it is what is seen.
#[test]
fn a_dumped_texture_can_be_brought_back() {
    let directory = Directory::new("dump");
    let path = directory.as_str();
    let dumps = run_here_with_env(&[("ROSEMARY_MATERIALS_DUMP", path)]);
    if !dumps {
        run_here_with_env(&[("ROSEMARY_MATERIALS", path)]);
        return;
    }
    let Some(device) = gpu_device() else {
        return;
    };
    let (red, blue) = ([201, 21, 41, 255], [11, 31, 221, 255]);
    let blocks = [block(red), block(blue), block(blue), block(red)].concat();
    let packed = texture(device, BC7, 1);
    let plain = texture(device, RGBA8, 1);

    if let Some(directory) = std::env::var_os("ROSEMARY_MATERIALS_DUMP") {
        for _ in 0..2 {
            upload(packed, 0, 0, &blocks, 32);
            upload(plain, 0, 0, &original(3), SIZE * 4);
        }
        assert_eq!(read(packed, 0, 0, 64, 32), blocks, "a dump changes nothing");
        crate::materials::finish_dumps();
        let files: Vec<_> = std::fs::read_dir(&directory)
            .unwrap()
            .map(|file| file.unwrap().path())
            .collect();
        assert_eq!(files.len(), 2, "{files:?}");
        let shown: Vec<_> = (0..SIZE * SIZE)
            .map(|at| {
                if (at % 8 < 4) == (at / 8 < 4) {
                    red
                } else {
                    blue
                }
            })
            .collect();
        let plain = Path::new(&directory).join(NAMES[3]);
        for file in files {
            let expected = match file == plain {
                true => original(3).as_chunks().0.to_vec(),
                false => shown.clone(),
            };
            let bytes = std::fs::read(&file).unwrap();
            assert_eq!(bytes, pam(SIZE as usize, &expected), "{file:?}");
        }
        return;
    }
    write(NAMES[3], &pam(SIZE as usize, &striped()));
    upload(packed, 0, 0, &blocks, 32);
    upload(plain, 0, 0, &original(3), SIZE * 4);
    assert_eq!(read(packed, 0, 0, 64, 32), blocks);
    // Only a picture fills the level the program left empty.
    assert_ne!(read(packed, 1, 0, 16, 16), [0; 16]);
    assert_eq!(seen(plain, 0, 0), striped());
}

#[test]
fn a_file_that_is_no_picture_is_left_out_for_good() {
    let directory = Directory::new("odd");
    if !run_here_with_env(&[("ROSEMARY_MATERIALS", directory.as_str())]) {
        return;
    }
    let Some(device) = gpu_device() else {
        return;
    };
    let whole = pam(SIZE as usize, &striped());
    write(NAMES[0], &whole[..whole.len() - 1]);
    write(NAMES[1], b"P7\nWIDTH 2147483648\nHEIGHT 2147483648\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n");
    write("notes.txt", b"not a picture");
    // Not a file at all.
    std::fs::create_dir(pictures().join(NAMES[2])).unwrap();
    for which in 0..3 {
        let texture = texture(device, RGBA8, 1);
        upload(texture, 0, 0, &original(which), SIZE * 4);
        assert_eq!(seen(texture, 0, 0).as_flattened(), original(which));
    }
    // It is not read, nor told of, once more.
    write(NAMES[0], &whole);
    let texture = texture(device, RGBA8, 1);
    upload(texture, 0, 0, &original(0), SIZE * 4);
    assert_eq!(seen(texture, 0, 0).as_flattened(), original(0));
}
