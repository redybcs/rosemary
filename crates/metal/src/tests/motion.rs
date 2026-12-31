//! Compare the installed game's motion pass with the previous-corner lookup in lamps.comp.
//! `cargo test --release -p metal --lib -- --ignored --nocapture tests::motion::`

use super::*;
use std::array::from_fn;
use std::path::PathBuf;

const WIDTH: usize = 640;
const HEIGHT: usize = 360;
const RGBA32: u64 = 125; // Measuring less than the rounding error of half floats.
const DEPTH: u64 = MTL_PIXEL_FORMAT_DEPTH32_FLOAT;
const CUTOFF: f32 = 0.5;
const NAMES: [&str; 3] = ["wall", "box", "limb"];
type Row = [f32; 4];
type Camera = [Row; 4];
type Bone = [Row; 3];

fn functions(device: Id) -> [Id; 3] {
    let app = std::env::var_os("ROSEMARY_ROBLOX_APP")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::home_dir()
                .unwrap()
                .join(".local/share/quadra/roblox/RobloxPlayer.app")
        });
    let pack =
        std::fs::read(app.join("Contents/Resources/shaders/shaders_metal_osx.pack")).unwrap();
    // FastClusterVS, FastClusterSmoothSkinnedVS and the shared FastClusterPS.
    let hashes = [0x16d69c589e091af8, 0x8baf2745ecb4ce51, 0xde2748027e8fdcb5];
    let mut found = [std::ptr::null_mut(); 3];
    for (start, _) in pack
        .windows(4)
        .enumerate()
        .filter(|(_, tag)| *tag == b"MTLB")
    {
        let Some(size) = pack.get(start + 16..start + 24) else {
            continue;
        };
        let size = u64::from_le_bytes(size.try_into().unwrap()) as usize;
        let Some(data) = pack[start..].get(..size) else {
            continue;
        };
        let hash = fnv1a64(data);
        let Some(i) = hashes.iter().position(|&h| h == hash) else {
            continue;
        };
        // SAFETY: dispatch copies this complete library. The function retains the library.
        unsafe {
            let bytes = darwin::dispatch::data::create(data.as_ptr().cast(), size, 0, 0);
            let mut error = std::ptr::null_mut();
            let lib = new_library_with_data(device, std::ptr::null(), bytes, &mut error);
            darwin::dispatch::object::release(bytes);
            assert!(!lib.is_null() && error.is_null(), "library {hash:016x}");
            found[i] = new_function_with_name(
                lib,
                std::ptr::null(),
                foundation::string::from_str("main0"),
            );
            assert!(!found[i].is_null(), "main0 in {hash:016x}");
            objc::arc::release(lib);
        }
        if found.iter().all(|f| !f.is_null()) {
            return found;
        }
    }
    panic!("Roblox motion metallibs changed: expected {hashes:x?}");
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Vertex {
    position: Row,
    bones: [u8; 4],
    weights: [u8; 4],
}

fn pipeline(device: Id, vertex: Id, fragment: Id, skinned: bool) -> Id {
    // SAFETY: test-owned Metal objects and their registered selectors.
    unsafe {
        let descriptor = send(
            objc::class::ptr(objc::class::lookup(c"MTLRenderPipelineDescriptor").unwrap()) as Id,
            "new",
        );
        send_with_object(descriptor, "setVertexFunction:", vertex);
        send_with_object(descriptor, "setFragmentFunction:", fragment);
        send_number(descriptor, "setDepthAttachmentPixelFormat:", DEPTH);
        send_number(
            element_at(send(descriptor, "colorAttachments"), 0),
            "setPixelFormat:",
            RGBA32,
        );
        let layout = send(descriptor, "vertexDescriptor");
        send_number(
            element_at(send(layout, "layouts"), 0),
            "setStride:",
            size_of::<Vertex>() as u64,
        );
        let attr = |index, format, offset| {
            let a = element_at(send(layout, "attributes"), index);
            send_number(a, "setFormat:", format);
            send_number(a, "setOffset:", offset);
            send_number(a, "setBufferIndex:", 0);
        };
        attr(0, 31, 0); // Float4 position and unnormalized UChar4 indices and weights.
        if skinned {
            attr(8, 3, 16);
            attr(9, 3, 20);
        } else {
            attr(3, 3, 16);
        }
        let mut error = std::ptr::null_mut();
        let state = new_render_pipeline(device, std::ptr::null(), descriptor, &mut error);
        assert!(
            !state.is_null() && error.is_null(),
            "motion pipeline, skinned={skinned}"
        );
        state
    }
}

fn camera(yaw: f32, [x, y, z]: [f32; 3]) -> Camera {
    let (s, c) = yaw.sin_cos();
    let d = -s * x - c * z;
    [
        [0.9 * c, 0.0, -0.9 * s, 0.9 * (s * z - c * x)],
        [0.0, 1.6, 0.0, -1.6 * y],
        [s, 0.0, c, d - 0.5],
        [s, 0.0, c, d],
    ]
}

fn bones(yaw: f32, [x, y, z]: [f32; 3], bend: f32) -> [Bone; 6] {
    let (s, c) = yaw.sin_cos();
    let mut rows = [[[0.0; 4]; 3]; 6];
    rows[0] = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 10.]];
    rows[1] = [[c, 0., s, x], [0., 1., 0., y], [-s, 0., c, z]];
    for (joint, bone) in rows[2..].iter_mut().enumerate() {
        let (s, c) = (bend * joint as f32 / 3.).sin_cos();
        *bone = [
            [c, -s, 0., 1.6],
            [s, c, 0., 0.],
            [0., 0., 1., 4.2 + 0.35 * joint as f32],
        ];
    }
    rows
}

fn scene() -> [Vec<Vertex>; 3] {
    let mut objects = [vec![], vec![], vec![]];
    let mut quad = |id: usize, vertices: [Vertex; 4]| {
        objects[id].extend([0, 1, 2, 0, 2, 3].map(|i| vertices[i]));
    };
    let rigid = |x, y, z, bone| Vertex {
        position: [x, y, z, 1.],
        bones: [bone, 0, 0, 0],
        weights: [255, 0, 0, 0],
    };
    quad(
        0,
        [
            rigid(-9., -5., 0., 0),
            rigid(9., -5., 0., 0),
            rigid(9., 5., 0., 0),
            rigid(-9., 5., 0., 0),
        ],
    );
    for face in [
        [0, 1, 3, 2],
        [4, 6, 7, 5],
        [0, 4, 5, 1],
        [2, 3, 7, 6],
        [0, 2, 6, 4],
        [1, 5, 7, 3],
    ] {
        quad(
            1,
            face.map(|i| {
                let side = |bit| if i & bit == 0 { -0.85 } else { 0.85 };
                rigid(side(1), side(2), side(4), 1)
            }),
        );
    }
    let weights = [
        [224, 24, 6, 1],
        [80, 150, 23, 2],
        [8, 120, 119, 8],
        [2, 23, 150, 80],
        [1, 6, 24, 224],
    ];
    let limb = |i: usize, x| Vertex {
        position: [x, i as f32 * 0.75 - 1.5, 0., 1.],
        bones: [2, 3, 4, 5],
        weights: weights[i],
    };
    for i in 0..4 {
        quad(
            2,
            [
                limb(i, -0.3),
                limb(i, 0.3),
                limb(i + 1, 0.3),
                limb(i + 1, -0.3),
            ],
        );
    }
    objects
}

fn dot(a: Row, b: Row) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

fn clip(v: Vertex, camera: Camera, bones: &[Bone; 6]) -> Row {
    let mut p = [0., 0., 0., 1.];
    for (index, weight) in v.bones.into_iter().zip(v.weights) {
        for (coord, row) in p.iter_mut().zip(bones[index as usize]) {
            *coord += dot(row, v.position) * (weight as f32 / 255.);
        }
    }
    camera.map(|row| dot(row, p))
}

// Intersect the pixel ray with the current triangles. The barycentrics are on the
// triangle, not in the image. As in came_from, divide only after interpolating.
fn reference(
    scene: &[Vec<Vertex>; 3],
    cameras: [Camera; 2],
    poses: &[[Bone; 6]; 2],
) -> Vec<(usize, f32, f32, f32)> {
    let mut pixels = vec![(usize::MAX, f32::INFINITY, 0., 0.); WIDTH * HEIGHT];
    for (id, vertices) in scene.iter().enumerate() {
        for tri in vertices.as_chunks::<3>().0 {
            let [now, old] = [0, 1].map(|i| tri.map(|v| clip(v, cameras[i], &poses[i])));
            for (i, pixel) in pixels.iter_mut().enumerate() {
                let x = (i % WIDTH) as f32 / 320. + 0.5 / 320. - 1.;
                let y = 1. - ((i / WIDTH) as f32 + 0.5) / 180.;
                let q = now.map(|p| [p[0] - x * p[3], p[1] - y * p[3]]);
                let cross = |i: usize, j: usize| q[i][0] * q[j][1] - q[i][1] * q[j][0];
                let b = [cross(1, 2), cross(2, 0), cross(0, 1)];
                let area = b.iter().sum::<f32>();
                if area == 0. || b.iter().any(|v| v * area < 0.) {
                    continue;
                }
                let at = |p: &[Row; 3], k: usize| {
                    (b[0] * p[0][k] + b[1] * p[1][k] + b[2] * p[2][k]) / area
                };
                let depth = at(&now, 3);
                if depth < pixel.1 {
                    let w = at(&old, 3);
                    *pixel = (id, depth, x - at(&old, 0) / w, y - at(&old, 1) / w);
                }
            }
        }
    }
    pixels
}

#[test]
#[ignore = "requires the installed RobloxPlayer.app shaders and Vulkan"]
fn motion_matches_previous_corners() {
    let device = gpu_device().expect("a Vulkan device");
    let [fast, skin, ps] = functions(device);
    let rigid = pipeline(device, fast, ps, false);
    let states = [rigid, rigid, pipeline(device, skin, ps, true)];
    let cameras = [camera(0.05, [0.18, 0.12, -0.1]), camera(-0.04, [0.; 3])];
    let poses = [
        bones(0.35, [-1.25, -0.42, 4.8], 0.58),
        bones(-0.38, [0.5, -0.2, 4.2], -0.35),
    ];
    let objects = scene();
    let expected = reference(&objects, cameras, &poses);
    let mut rows = [[0.; 4]; 576];
    for (i, pair) in rows.chunks_exact_mut(6).take(6).enumerate() {
        pair[..3].copy_from_slice(&poses[0][i]);
        pair[3..].copy_from_slice(&poses[1][i]);
    }
    let texture = |pixel_format| {
        let image = resource::new_texture(
            gpu_of(device).unwrap(),
            resource::TextureDescriptor {
                texture_type: 2,
                pixel_format,
                width: WIDTH as u64,
                height: HEIGHT as u64,
                depth: 1,
                mipmap_level_count: 1,
                sample_count: 1,
                array_length: 1,
                storage_mode: 0,
                usage: gpu::USAGE_RENDER_TARGET,
                swizzle: Default::default(),
            },
        );
        assert!(!image.is_null());
        image
    };
    let color = texture(RGBA32);
    let depth = texture(DEPTH);
    let depth_state = |write| {
        resource::new_depth_stencil_state(resource::DepthStencilState {
            depth_compare: if write {
                MTL_COMPARE_FUNCTION_LESS_EQUAL
            } else {
                2
            }, // Equal
            depth_write: write,
            ..resource::DepthStencilState::default()
        })
    };
    let fill = depth_state(true);
    let visible = depth_state(false);
    // SAFETY: Vertex has no padding (16 + 4 + 4 bytes); the buffers copy these bytes.
    let vertices: [Id; 3] = from_fn(|i| unsafe {
        let vs = objects[i].as_slice();
        buffer_with_bytes(
            device,
            std::slice::from_raw_parts(vs.as_ptr().cast(), std::mem::size_of_val(vs)),
        )
    });
    let constants = |rows: &[Row]| {
        // SAFETY: contiguous initialized arrays of floats.
        unsafe {
            buffer_with_bytes(
                device,
                std::slice::from_raw_parts(rows.as_ptr().cast(), std::mem::size_of_val(rows)),
            )
        }
    };
    let transforms = constants(&rows);
    let params = [10., CUTOFF].map(|cutoff| {
        let mut params = [[0.; 4]; 17];
        params[..4].copy_from_slice(&cameras[0]);
        params[8..12].copy_from_slice(&cameras[1]);
        params[16][1] = cutoff;
        constants(&params)
    });
    // SAFETY: only this fixture uses the queue and these attachments, and waits before readback.
    let render = unsafe {
        let queue = new_command_queue(device, std::ptr::null());
        move |which: Option<usize>, params: Id, pixels: &mut [u8]| {
            let pass = object::make(
                c"MTLRenderPassDescriptor",
                encoder::RenderPassDescriptor::default(),
            );
            let a = element_at(send(pass, "colorAttachments"), 0);
            send_with_object(a, "setTexture:", color);
            send_number(a, "setLoadAction:", 2);
            send_number(a, "setStoreAction:", 1);
            // The PS writes zero alpha, including where motion itself is zero.
            object::body::<encoder::RenderPassDescriptor>(pass).colors[0].clear_color =
                [0., 0., 0., 1.];
            let d = send(pass, "depthAttachment");
            send_with_object(d, "setTexture:", depth);
            send_number(d, "setLoadAction:", if which.is_none() { 2 } else { 1 });
            send_number(d, "setStoreAction:", 1);
            let command = send(queue, "commandBuffer");
            let enc = render_encoder(command, pass);
            send_with_object(
                enc,
                "setDepthStencilState:",
                if which.is_none() { fill } else { visible },
            );
            for (i, vs) in objects.iter().enumerate() {
                if which.is_some_and(|id| id != i) {
                    continue;
                }
                send_with_object(enc, "setRenderPipelineState:", states[i]);
                for (slot, buffer) in [vertices[i], params, transforms].into_iter().enumerate() {
                    set_buffer_named(
                        enc,
                        "setVertexBuffer:offset:atIndex:",
                        buffer,
                        0,
                        slot as u64,
                    );
                }
                set_buffer_named(enc, "setFragmentBuffer:offset:atIndex:", params, 0, 1);
                draw(enc, vs.len() as u64);
            }
            send_void(enc, "endEncoding");
            send_void(command, "commit");
            send_void(command, "waitUntilCompleted");
            assert_eq!(send_number_result(command, "status"), 4);
            if which.is_some() {
                get_bytes(
                    color,
                    [0, 0, WIDTH as u64, HEIGHT as u64],
                    pixels,
                    (WIDTH * 16) as u64,
                );
            }
        }
    };
    // First keep the nearest depth across all objects. Replay separately at equal
    // depth so a discarded foreground pixel can't become a sample of the wall.
    render(None, params[0], &mut []);
    let mut all = vec![0; WIDTH * HEIGHT * 16];
    let mut limited = vec![0; all.len()];
    let mut largest = 0.0_f32;
    let mut discarded = 0;
    for (id, name) in NAMES.iter().enumerate() {
        render(Some(id), params[0], &mut all);
        render(Some(id), params[1], &mut limited);
        let (mut common, mut gpu_only, mut cpu_only, mut dropped) = (0, 0, 0, 0);
        let (mut sum, mut max) = (0.0_f64, 0.0_f32);
        for (i, &(object, _, dx, dy)) in expected.iter().enumerate() {
            let read = |data: &[u8], k: usize| {
                let offset = 16 * i + 4 * k;
                f32::from_ne_bytes(data[offset..offset + 4].try_into().unwrap())
            };
            let covered = read(&all, 3) == 0.;
            let kept = read(&limited, 3) == 0.;
            assert!(!kept || covered);
            if covered && !kept {
                dropped += 1;
            }
            match (covered, object == id) {
                (false, true) => cpu_only += 1,
                (true, false) => gpu_only += 1,
                (false, false) => (),
                (true, true) => {
                    let error = ((read(&all, 0) - dx) * 1280.).hypot((read(&all, 1) - dy) * 720.);
                    assert!(error.is_finite());
                    common += 1;
                    sum += f64::from(error);
                    max = max.max(error);
                }
            }
        }
        eprintln!(
            "{name}: {common} shared, mean {:.7} max {max:.7} px at 2560x1440, Roblox only {gpu_only}, Rosemary only {cpu_only}, cutoff dropped {dropped}",
            sum / common as f64
        );
        assert!(common > 0 && gpu_only + cpu_only < common / 100);
        largest = largest.max(max);
        discarded += dropped;
    }
    assert!(discarded > 0, "scene must exercise motionMagnitudeCutoff");
    assert!(largest < 0.05, "maximum difference was {largest} px");
}
