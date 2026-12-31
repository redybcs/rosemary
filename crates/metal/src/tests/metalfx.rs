use super::*;

const W: u64 = 160;
const H: u64 = 90;

fn class(name: &str) -> Id {
    let symbol = format!("_OBJC_CLASS_$_MTLFX{name}Descriptor");
    metalfx_data_symbols()
        .into_iter()
        .find(|(s, _)| s == &symbol)
        .unwrap()
        .1 as Id
}

fn supports(class: Id, device: Id) -> bool {
    // SAFETY: the class method declared in the MetalFX headers.
    unsafe {
        let (call, sel) =
            method::<unsafe extern "C" fn(Id, Sel, Id) -> bool>(class, "supportsDevice:");
        call(class, sel, device)
    }
}

unsafe fn set_float(id: Id, name: &str, value: f32) {
    // SAFETY: only used for float properties.
    unsafe {
        let (call, sel) = method::<unsafe extern "C" fn(Id, Sel, f32)>(id, name);
        call(id, sel, value);
    }
}

unsafe fn set_bool(id: Id, name: &str, value: bool) {
    // SAFETY: only used for BOOL properties.
    unsafe {
        let (call, sel) = method::<unsafe extern "C" fn(Id, Sel, bool)>(id, name);
        call(id, sel, value);
    }
}

fn picture(device: Id, name: &str, frames: u32) {
    let spatial = name == "SpatialScaler";
    let interpolating = name == "FrameInterpolator";
    let denoising = name == "TemporalDenoisedScaler";
    let class = class(name);
    let pool = objc::arc::pool_push();
    assert!(supports(class, device));
    // SAFETY: the selectors have their SDK signatures. The textures and the
    // slices used to transfer them cover the specified regions.
    unsafe {
        let desc = send(class, "new");
        for (setter, value) in [
            ("setInputWidth:", W),
            ("setInputHeight:", H),
            ("setOutputWidth:", W * 2),
            ("setOutputHeight:", H * 2),
            ("setColorTextureFormat:", 70),
            ("setOutputTextureFormat:", 70),
        ] {
            send_number(desc, setter, value);
        }
        if !spatial {
            send_number(desc, "setDepthTextureFormat:", 252);
            send_number(desc, "setMotionTextureFormat:", 65);
        }
        let guides = [
            ("DiffuseAlbedo", 70),
            ("SpecularAlbedo", 70),
            ("Normal", 115),
            ("Roughness", 25),
        ];
        if denoising {
            for (guide, format) in guides {
                send_number(desc, &format!("set{guide}TextureFormat:"), format);
            }
        }
        let copy = send(desc, "copy");
        send_number(desc, "setInputWidth:", 1);
        objc::arc::release(desc);
        let (create, sel) = method::<unsafe extern "C" fn(Id, Sel, Id) -> Id>(
            copy,
            &format!("new{name}WithDevice:"),
        );
        let effect = create(copy, sel, device);
        objc::arc::release(copy);
        assert!(!effect.is_null());
        assert_eq!(send_number_result(effect, "inputWidth"), W);
        let texture = |selector: &str, format, width, height, usage| {
            let class = objc::class::lookup(c"MTLTextureDescriptor").unwrap();
            let descriptor = send(objc::class::ptr(class) as Id, "new");
            send_number(descriptor, "setPixelFormat:", format);
            send_number(descriptor, "setWidth:", width);
            send_number(descriptor, "setHeight:", height);
            send_number(descriptor, "setUsage:", usage);
            let private = selector == "setOutputTexture:";
            send_number(descriptor, "setStorageMode:", if private { 2 } else { 0 });
            let (create, sel) = method::<unsafe extern "C" fn(Id, Sel, Id) -> Id>(
                device,
                "newTextureWithDescriptor:",
            );
            let texture = create(device, sel, descriptor);
            objc::arc::release(descriptor);
            assert!(!texture.is_null());
            send_with_object(effect, selector, texture);
            objc::arc::release(texture);
            texture
        };
        let (w, h) = if interpolating {
            (2 * W, 2 * H)
        } else {
            (W, H)
        };
        let color = texture(
            "setColorTexture:",
            70,
            w,
            h,
            send_number_result(effect, "colorTextureUsage"),
        );
        let output = texture(
            "setOutputTexture:",
            70,
            2 * W,
            2 * H,
            send_number_result(effect, "outputTextureUsage"),
        );
        if !spatial {
            assert!(send_bool(effect, "isDepthReversed"));
            texture(
                "setMotionTexture:",
                65,
                W,
                H,
                send_number_result(effect, "motionTextureUsage"),
            );
            let depth = texture(
                "setDepthTexture:",
                252,
                W,
                H,
                send_number_result(effect, "depthTextureUsage"),
            );
            let data = 0.5f32.to_ne_bytes().repeat((W * H) as usize);
            replace_region(depth, [0, 0, W, H], &data, W * 4);
            set_float(effect, "setMotionVectorScaleX:", W as f32);
            set_float(effect, "setMotionVectorScaleY:", H as f32);
            if !interpolating {
                let exposure = texture("setExposureTexture:", 25, 1, 1, 1);
                replace_region(exposure, [0, 0, 1, 1], &half::f16::ONE.to_ne_bytes(), 2);
                set_float(effect, "setPreExposure:", 1.0);
            } else {
                send_with_object(effect, "setPrevColorTexture:", color);
                set_float(effect, "setNearPlane:", 0.1);
                set_float(effect, "setFarPlane:", 1000.0);
                set_float(effect, "setFieldOfView:", 60.0);
                set_float(effect, "setAspectRatio:", W as f32 / H as f32);
                set_float(effect, "setDeltaTime:", 1.0 / 60.0);
            }
        }
        if denoising {
            for (guide, format) in guides {
                let t = texture(&format!("set{guide}Texture:"), format, W, H, 1);
                let pixel: &[u8] = match guide {
                    "DiffuseAlbedo" => &[180, 180, 180, 255],
                    "SpecularAlbedo" => &[10, 10, 10, 255],
                    "Normal" => &[0, 0, 0, 0, 0, 60, 0, 0],
                    _ => &[0, 56],
                };
                replace_region(
                    t,
                    [0, 0, W, H],
                    &pixel.repeat((W * H) as usize),
                    W * pixel.len() as u64,
                );
            }
            for selector in ["setWorldToViewMatrix:", "setViewToClipMatrix:"] {
                let (call, sel) =
                    method::<unsafe extern "C" fn(Id, Sel, [[f32; 4]; 4])>(effect, selector);
                call(
                    effect,
                    sel,
                    std::array::from_fn(|i| std::array::from_fn(|j| f32::from(i == j))),
                );
            }
        }
        let queue = send(device, "newCommandQueue");
        let sample = |x: f32, y: f32| -> u8 {
            if spatial {
                if x >= 43.0 && y < 61.0 { 220 } else { 25 }
            } else {
                (128.0 + 80.0 * (x * 0.37 + y * 0.25).sin()) as u8
            }
        };
        let mut bytes = vec![0; (w * h * 4) as usize];
        for frame in 0..frames {
            let jitter = if spatial || interpolating {
                [0.0; 2]
            } else if frames == 1 {
                [0.42, 0.37]
            } else {
                dlss::jitter(frame, 32)
            };
            if !spatial {
                set_float(effect, "setJitterOffsetX:", jitter[0]);
                set_float(effect, "setJitterOffsetY:", jitter[1]);
                let reset = if denoising || interpolating {
                    "setShouldResetHistory:"
                } else {
                    "setReset:"
                };
                set_bool(effect, reset, frame == 0);
            }
            for (i, pixel) in bytes.chunks_exact_mut(4).enumerate() {
                let x = ((i as u64 % w) as f32 + 0.5 - jitter[0]) * W as f32 / w as f32;
                let y = ((i as u64 / w) as f32 + 0.5 - jitter[1]) * H as f32 / h as f32;
                let v = sample(x, y);
                pixel.copy_from_slice(&[v, v, v, 255]);
            }
            replace_region(color, [0, 0, w, h], &bytes, w * 4);
            let command = send(queue, "commandBuffer");
            send_with_object(effect, "encodeToCommandBuffer:", command);
            send_void(command, "commit");
            send_void(command, "waitUntilCompleted");
        }
        let mut result = vec![0; (W * H * 16) as usize];
        get_bytes(output, [0, 0, W * 2, H * 2], &mut result, W * 8);
        let mut error = 0u64;
        for (i, pixel) in result.chunks_exact(4).enumerate() {
            let x = ((i as u64 % (2 * W)) as f32 + 0.5) * 0.5;
            let y = ((i as u64 / (2 * W)) as f32 + 0.5) * 0.5;
            let expected = sample(x, y);
            if spatial {
                assert_eq!(pixel[0] > 122, expected > 122, "edge at {x},{y}: {pixel:?}");
            }
            error += u64::from(expected.abs_diff(pixel[0]));
        }
        let mean = error as f32 / (4 * W * H) as f32;
        eprintln!("{name} mean error {mean}/255");
        assert!(mean < 6.0, "{name} error {mean}");
        if !spatial
            && std::env::var("ROSEMARY_TEST_DLSS").as_deref() == Ok("1")
            && dlss::requested()
        {
            assert!(
                dlss::metalfx::used_dlss(effect),
                "{name} did not evaluate DLSS"
            );
        }
        objc::arc::release(effect);
        objc::arc::release(queue);
    }
    objc::arc::pool_pop(pool);
}

#[test]
fn spatial_scaling_keeps_edges_in_place() {
    isolate_metal_fixture!();
    if let Some(device) = gpu_device() {
        picture(device, "SpatialScaler", 1);
    }
}

#[test]
fn temporal_fallback_removes_jitter() {
    if sdl3::isolated::run_here_with_env(&[("ROSEMARY_DLSS", "0")])
        && let Some(device) = gpu_device()
    {
        picture(device, "TemporalScaler", 1);
    }
}

#[test]
fn temporal_dlss_reconstructs_a_still_picture() {
    if std::env::var("ROSEMARY_TEST_DLSS").as_deref() != Ok("1") {
        return;
    }
    isolate_metal_fixture!();
    assert!(dlss::requested());
    picture(gpu_device().unwrap(), "TemporalScaler", 32);
}

#[test]
fn optional_effects_require_their_own_ngx_features() {
    isolate_metal_fixture!();
    let Some(device) = gpu_device() else { return };
    for name in ["TemporalDenoisedScaler", "FrameInterpolator"] {
        let available = supports(class(name), device);
        if !dlss::requested() {
            assert!(!available);
        } else if std::env::var("ROSEMARY_TEST_DLSS").as_deref() == Ok("1") {
            eprintln!("{name} supported: {available}");
            if available {
                picture(device, name, 4);
            }
        }
    }
}
