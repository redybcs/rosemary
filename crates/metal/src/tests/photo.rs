use super::*;

/// The side of the pictures.
const SIZE: u64 = 64;
/// Set in the process each of these tests runs in.
const DIRECTORY: &str = "ROSEMARY_PHOTO";

fn run_here(name: &str) -> bool {
    let _serial = GPU_TEST_SUBPROCESS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let directory = std::env::temp_dir().join(format!("rosemary-{name}-{}", std::process::id()));
    let directory = directory.to_str().expect("a plain path");
    let here = sdl3::isolated::run_here_with_env(&[(DIRECTORY, directory)]);
    if !here {
        let _ = std::fs::remove_dir_all(directory);
    }
    here
}

/// Slanted stripes of two shades, over what a pass covers.
const WORLD_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct VertexIn { float4 position [[attribute(0)]]; };
struct VertexOut { float4 position [[position]]; float2 at; };
vertex VertexOut world_vertex(VertexIn in [[stage_in]]) {
    VertexOut out;
    out.position = in.position;
    out.at = in.position.xy;
    return out;
}
fragment float4 world_fragment(VertexOut in [[stage_in]]) {
    float shade = fract(in.at.x * 3.1 + in.at.y * 1.3) < 0.5 ? 0.9 : 0.4;
    return float4(shade, shade, shade, 1);
}
"#;

fn world(x: f32, y: f32) -> f32 {
    let along = x * 3.1 + y * 1.3;
    if along - along.floor() < 0.5 {
        0.9
    } else {
        0.4
    }
}

/// A renderer of Roblox's shape: a scene seen by a camera, and a pass that lays it over the
/// drawable, squaring its colours, and covers all of that with a red HUD.
struct Game {
    draws: SamplingDraw,
    world: Id,
    scene: Id,
    depth: Id,
    drawable: Id,
    red: Id,
    /// Where the scene's picture is sampled, and how that covers the drawable.
    corners: Id,
    transform: Id,
    offset: Id,
}

type Picture = Vec<[u8; 4]>;

impl Game {
    fn new(device: Id) -> Self {
        let gpu = gpu_of(device).expect("a Vulkan device");
        let texture = |pixel_format| {
            resource::new_texture(
                gpu,
                resource::TextureDescriptor {
                    texture_type: 2,
                    pixel_format,
                    width: SIZE,
                    height: SIZE,
                    depth: 1,
                    mipmap_level_count: 1,
                    sample_count: 1,
                    array_length: 1,
                    storage_mode: 2,
                    usage: gpu::USAGE_RENDER_TARGET | gpu::USAGE_SHADER_READ,
                    swizzle: Default::default(),
                },
            )
        };
        let floats = |values: &[f32]| {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
            buffer_with_bytes(device, &bytes)
        };
        let library = source_library(device, WORLD_SOURCE);
        let descriptor = triangle_pipeline_descriptor(device);
        // SAFETY: objects this test made.
        let world = unsafe {
            let function = |name: &str| {
                new_function_with_name(
                    library,
                    std::ptr::null(),
                    foundation::string::from_str(name),
                )
            };
            let body = object::body::<pipeline::RenderPipelineDescriptor>(descriptor);
            body.vertex_function = function("world_vertex");
            body.fragment_function = function("world_fragment");
            body.depth_format = MTL_PIXEL_FORMAT_DEPTH32_FLOAT;
            let mut error = std::ptr::null_mut();
            new_render_pipeline(device, std::ptr::null(), descriptor, &mut error)
        };
        assert!(!world.is_null());
        let draws = SamplingDraw::new(device);
        let red = draws.filled(RED);
        let drawable = texture(BGRA8);
        // SAFETY: a texture of this crate's.
        let image = &unsafe { object::body_ref::<resource::Texture>(drawable) }.image;
        crate::latewarp::note_drawable(image.image);
        let mut transform = [0f32; 20];
        (transform[0], transform[5], transform[10], transform[15]) = (2.0, -2.0, 1.0, 1.0);
        Self {
            draws,
            world,
            scene: texture(BGRA8),
            depth: texture(MTL_PIXEL_FORMAT_DEPTH32_FLOAT),
            drawable,
            red,
            corners: floats(&[0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 1.0]),
            transform: floats(&transform),
            offset: floats(&[-1.0, 1.0, 0.0, 0.0]),
        }
    }

    /// Draw a frame seen from `x`, and answer the scene and what the drawable shows.
    fn frame(&self, x: f32) -> [Picture; 2] {
        let mut camera = [0f32; 48];
        for (at, value) in [
            (0, 1.0),
            (3, -x),
            (5, 1.0),
            (11, 0.1),
            (14, -1.0),
            (32, 1.0),
            (37, 1.0),
            (42, 1.0),
            (44, x),
            (47, 1.0),
        ] {
            camera[at] = value;
        }
        let camera: Vec<u8> = camera.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let camera = buffer_with_bytes(self.draws.device, &camera);
        let bytes = (SIZE * SIZE * 4) as usize;
        const VERTICES: &str = "setVertexBuffer:offset:atIndex:";
        // SAFETY: objects this test made, sent the selectors they implement.
        unsafe {
            let command = send(self.draws.queue, "commandBuffer");
            let pass = single_target_pass(self.scene, LOAD_CLEAR, BLUE);
            let depth = send(pass, "depthAttachment");
            send_with_object(depth, "setTexture:", self.depth);
            send_number(depth, "setLoadAction:", LOAD_CLEAR);
            let scene = render_encoder(command, pass);
            set_buffer_named(scene, VERTICES, camera, 0, 0);
            send_with_object(scene, "setRenderPipelineState:", self.world);
            set_buffer_named(scene, VERTICES, self.draws.vertices, 0, 0);
            draw(scene, 3);
            send_void(scene, "endEncoding");

            let pass = single_target_pass(self.drawable, LOAD_CLEAR, BLUE);
            let last = render_encoder(command, pass);
            self.draws.prepare(last, self.scene);
            set_buffer_named(last, VERTICES, self.corners, 0, 0);
            set_buffer_named(last, VERTICES, self.transform, 0, 1);
            set_buffer_named(last, VERTICES, self.offset, 0, 2);
            draw(last, 3);
            self.draws.bind(last, self.red);
            draw(last, 3);
            send_void(last, "endEncoding");

            let blit = send(command, "blitCommandEncoder");
            let read = [self.scene, self.drawable].map(|texture| {
                let readback = new_buffer(self.draws.device, std::ptr::null(), bytes, 0);
                copy_texture_to_buffer(blit, texture, readback, SIZE);
                readback
            });
            send_void(blit, "endEncoding");
            send_void(command, "commit");
            send_void(command, "waitUntilCompleted");
            assert_eq!(send_number_result(command, "status"), 4);
            read.map(|readback| buffer_bytes(readback, bytes).as_chunks::<4>().0.to_vec())
        }
    }
}

/// The photos there are, once there is one or this has waited long enough for it.
fn photos(wait: std::time::Duration) -> Vec<Vec<[u16; 3]>> {
    let directory = std::env::var_os(DIRECTORY).expect("a directory");
    let until = std::time::Instant::now() + wait;
    loop {
        let files = std::fs::read_dir(&directory).into_iter().flatten();
        let photos: Vec<_> = files
            .filter_map(|file| decode(&std::fs::read(file.ok()?.path()).ok()?))
            .collect();
        if !photos.is_empty() || std::time::Instant::now() >= until {
            return photos;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// The pixels of a whole PNG as they are written here.
fn decode(png: &[u8]) -> Option<Vec<[u16; 3]>> {
    let mut rest = png.strip_prefix(b"\x89PNG\r\n\x1a\n")?;
    let mut rows = vec![0; (SIZE * SIZE * 6 + SIZE) as usize];
    loop {
        let length = u32::from_be_bytes(*rest.first_chunk()?) as usize;
        let chunk = rest.get(4..8 + length)?;
        let sum = u32::from_be_bytes(*rest.get(8 + length..)?.first_chunk()?);
        assert_eq!(sum, zlib_rs::crc32::crc32(0, chunk));
        rest = &rest[12 + length..];
        let (kind, data) = chunk.split_at(4);
        let size = (SIZE as u32).to_be_bytes();
        match kind {
            b"IHDR" => assert_eq!(data, [&size[..], &size, &[16, 2, 0, 0, 0]].concat()),
            b"IDAT" => {
                let whole = rows.len();
                let config = zlib_rs::InflateConfig::default();
                let (rows, _) = zlib_rs::decompress_slice(&mut rows, data, config);
                assert_eq!(rows.len(), whole);
            }
            _ => break,
        }
    }
    let mut pixels = Vec::new();
    for row in rows.chunks_exact(1 + SIZE as usize * 6) {
        assert_eq!(row[0], 1, "each row is from the left");
        let mut bytes = [0u8; 6];
        for pixel in row[1..].as_chunks::<6>().0 {
            bytes = std::array::from_fn(|i| bytes[i].wrapping_add(pixel[i]));
            pixels.push([0, 2, 4].map(|at| u16::from_be_bytes([bytes[at], bytes[at + 1]])));
        }
    }
    Some(pixels)
}

const SOON: std::time::Duration = std::time::Duration::from_secs(10);

#[test]
fn a_photo_is_the_finished_scene_without_the_hud() {
    if !run_here("photo") {
        return;
    }
    let Some(device) = gpu_device() else {
        return;
    };
    let game = Game::new(device);
    // The first tells how large frames are.
    for _ in 0..2 {
        game.frame(0.0);
    }
    let nothing = photos(std::time::Duration::from_millis(200));
    assert!(nothing.is_empty(), "nobody asked");
    crate::photo::ask();
    let [scene, shown] = game.frame(0.0);
    assert_all(&shown, RED_PIXEL, "the HUD covers what is shown");
    // The camera moves, so the frame before is all there is.
    game.frame(5.0);
    let photos = photos(SOON);
    assert_eq!(photos.len(), 1);
    let squared = |value: u8| {
        let value = f32::from(value) / 255.0;
        (value * value * 255.0).round() as u16 * 257
    };
    let shades: std::collections::BTreeSet<_> = scene.iter().map(|pixel| pixel[0]).collect();
    assert_eq!(shades.len(), 2, "two shades: {shades:?}");
    let wrong = scene
        .iter()
        .zip(&photos[0])
        .filter(|(scene, photo)| [2, 1, 0].map(|at| squared(scene[at])) != **photo)
        .count();
    eprintln!("photo: {wrong} of {} pixels differ", scene.len());
    assert_eq!((wrong, photos[0].len()), (0, scene.len()));
}

#[test]
fn a_photo_from_a_still_camera_is_nearer_the_truth_than_a_frame() {
    if !run_here("photo-still") {
        return;
    }
    let Some(device) = gpu_device() else {
        return;
    };
    let game = Game::new(device);
    game.frame(0.0);
    crate::photo::ask();
    let frames: Vec<_> = (0..crate::photo::FRAMES).map(|_| game.frame(0.0)).collect();
    assert_ne!(frames[0][0], frames[1][0], "the second is moved");
    assert_eq!(game.frame(0.0)[0], frames[0][0], "and none after the last");
    let photos = photos(SOON);
    assert_eq!(photos.len(), 1);
    const FINER: u64 = 16;
    let truth = |at: usize| {
        let (x, y) = (at as u64 % SIZE, at as u64 / SIZE);
        let along = |pixel: u64, part: u64| {
            let finer = (pixel * FINER + part) as f32 + 0.5;
            finer / (SIZE * FINER) as f32 * 2.0 - 1.0
        };
        let samples = (0..FINER * FINER)
            .map(|part| world(along(x, part % FINER), -along(y, part / FINER)).powi(2));
        samples.sum::<f32>() / (FINER * FINER) as f32
    };
    let error = |of: &dyn Fn(usize) -> f32| {
        let pixels = (SIZE * SIZE) as usize;
        let sum: f32 = (0..pixels).map(|at| (of(at) - truth(at)).powi(2)).sum();
        (sum / pixels as f32).sqrt()
    };
    let frame = error(&|at| (f32::from(frames[0][0][at][2]) / 255.0).powi(2));
    let photo = error(&|at| f32::from(photos[0][at][0]) / 65535.0);
    eprintln!("photo off by {photo:.4}, one frame by {frame:.4}");
    assert!(photo < frame / 3.0, "{photo} {frame}");
}
