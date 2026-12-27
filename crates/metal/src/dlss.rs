//! `ROSEMARY_DLSS=<directory>`: antialias each finished 3D scene with NVIDIA's
//! DLSS at its own resolution (DLAA), before the HUD is drawn over it. The
//! directory holds NVIDIA's `libnvidia-ngx-dlss.so.*`, which is not shipped.
//!
//! FIXME (ACCURACY): this is a deliberate change to what the program drew, for
//! the one shape of renderer [`crate::latewarp`] knows. The scene's viewport is
//! moved by less than a pixel each frame, and motion comes from the camera
//! alone, so what moves by itself can leave a faint trail.
//!
//! Never at a lower resolution: such a renderer's shaders look their lighting
//! up by window position, which a smaller viewport would send to the wrong place.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use ash::vk;
use static_init::dynamic;

use crate::compute_pass::{self, Binding, ComputePass, barrier, copy_color, copy_depth, image};
use crate::gpu::{self, Gpu, GpuBuffer, GpuImage};
use crate::latewarp::{Camera, Scene};

mod data {
    include!(concat!(env!("OUT_DIR"), "/camera_motion.rs"));
}

#[dynamic]
static LIBRARY: Option<String> = std::env::var("ROSEMARY_DLSS")
    .ok()
    .filter(|directory| !directory.is_empty() && directory != "0");

pub(crate) fn requested() -> bool {
    LIBRARY.is_some()
}

/// The device extensions DLSS runs its network through, besides
/// `VK_KHR_push_descriptor`, and buffer device addresses from Vulkan 1.2.
pub(crate) const EXTENSIONS: [&CStr; 2] = [
    ash::nvx::binary_import::NAME,
    ash::nvx::image_view_handle::NAME,
];

/// Set once a frame went through DLSS: until then nothing would hide the jitter.
static RUNNING: AtomicBool = AtomicBool::new(false);
const JITTER_PHASES: u32 = 8;

/// How far to move the next scene's viewport, in pixels.
pub(crate) fn next_jitter() -> [f32; 2] {
    static FRAME: AtomicU32 = AtomicU32::new(0);
    if !RUNNING.load(Ordering::Acquire) {
        return [0.0; 2];
    }
    jitter(FRAME.fetch_add(1, Ordering::Relaxed))
}

fn jitter(frame: u32) -> [f32; 2] {
    let halton = |base: u32| {
        let (mut index, mut scale, mut value) = (frame % JITTER_PHASES + 1, 1.0, 0.0);
        while index > 0 {
            scale /= base as f32;
            value += scale * (index % base) as f32;
            index /= base;
        }
        value - 0.5
    };
    [halton(2), halton(3)]
}

type NgxResult = u32;
type Parameters = *mut c_void;

const SDK_VERSION: c_int = 0x15;
const SUPER_SAMPLING: c_int = 1;
const ENGINE_CUSTOM: c_int = 0;
const QUALITY_DLAA: c_int = 5;
/// Motion at the render resolution, and reversed depth.
const FEATURE_FLAGS: c_int = 1 << 1 | 1 << 3;
/// Names this integration to NGX; any fixed UUID.
const PROJECT: &CStr = c"6f0c3b1e-5d0f-4c7e-9a58-2b7de1c4a913";

fn check(what: &str, result: NgxResult) -> Result<(), String> {
    match result & 0xfff0_0000 == 0xbad0_0000 {
        true => Err(format!("{what} failed with {result:#x}")),
        false => Ok(()),
    }
}

/// `NVSDK_NGX_FeatureCommonInfo`.
#[repr(C)]
struct CommonInfo {
    paths: *const *const i32,
    path_count: u32,
    internal: *mut c_void,
    log: *const c_void,
    log_level: c_int,
    only_log: bool,
}

/// `NVSDK_NGX_Resource_VK` around an image view.
#[repr(C)]
struct Resource {
    view: vk::ImageView,
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    format: vk::Format,
    width: u32,
    height: u32,
    kind: c_int,
    writable: bool,
}

impl Resource {
    fn new(image: &GpuImage, writable: bool) -> Self {
        Self {
            view: image.view,
            image: image.image,
            range: vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1),
            format: image.format,
            width: image.width,
            height: image.height,
            kind: 0,
            writable,
        }
    }
}

type InitFn = unsafe extern "C" fn(
    *const c_char,
    c_int,
    *const c_char,
    *const i32,
    vk::Instance,
    vk::PhysicalDevice,
    vk::Device,
    vk::PFN_vkGetInstanceProcAddr,
    vk::PFN_vkGetDeviceProcAddr,
    c_int,
    *const CommonInfo,
) -> NgxResult;
type CreateFn = unsafe extern "C" fn(
    vk::Device,
    vk::CommandBuffer,
    c_int,
    Parameters,
    *mut *mut c_void,
) -> NgxResult;
type EvaluateFn =
    unsafe extern "C" fn(vk::CommandBuffer, *const c_void, Parameters, *const c_void) -> NgxResult;

/// The driver's NGX, which loads DLSS itself.
struct Ngx {
    create: CreateFn,
    evaluate: EvaluateFn,
    release: unsafe extern "C" fn(*mut c_void) -> NgxResult,
    parameters: Parameters,
}

impl Ngx {
    fn new(gpu: &Gpu) -> Result<Self, String> {
        let library = crate::vulkan::driver_library(c"libnvidia-ngx.so.1");
        if library.is_null() {
            return Err("the driver has no libnvidia-ngx.so.1".into());
        }
        // DLSS opens this by its bare name, and crashes where that fails.
        if crate::vulkan::driver_library(c"libnvidia-ml.so.1").is_null() {
            return Err("the driver has no libnvidia-ml.so.1".into());
        }
        let symbol = |name: &CStr| {
            // SAFETY: a live library and a NUL-terminated name.
            let found = unsafe { libc::dlsym(library, name.as_ptr()) };
            match found.is_null() {
                true => Err(format!("libnvidia-ngx.so.1 has no {name:?}")),
                false => Ok(found),
            }
        };
        // SAFETY: each is the prototype nvsdk_ngx_vk.h declares; the first is
        // the one NVIDIA's own static library calls through.
        let (init, capabilities, create, evaluate, release) = unsafe {
            (
                std::mem::transmute::<*mut c_void, InitFn>(symbol(
                    c"NVSDK_NGX_VULKAN_Init_ProjectID_Ext",
                )?),
                std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(*mut Parameters) -> NgxResult,
                >(symbol(c"NVSDK_NGX_VULKAN_GetCapabilityParameters")?),
                std::mem::transmute::<*mut c_void, CreateFn>(symbol(
                    c"NVSDK_NGX_VULKAN_CreateFeature1",
                )?),
                std::mem::transmute::<*mut c_void, EvaluateFn>(symbol(
                    c"NVSDK_NGX_VULKAN_EvaluateFeature",
                )?),
                std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void) -> NgxResult>(
                    symbol(c"NVSDK_NGX_VULKAN_ReleaseFeature")?,
                ),
            )
        };
        let wide = |text: &str| -> Vec<i32> { text.chars().map(|c| c as i32).chain([0]).collect() };
        let directory = wide(LIBRARY.as_deref().unwrap_or_default());
        let scratch = wide(&std::env::temp_dir().to_string_lossy());
        let paths = [directory.as_ptr()];
        let info = CommonInfo {
            paths: paths.as_ptr(),
            path_count: 1,
            internal: std::ptr::null_mut(),
            log: std::ptr::null(),
            log_level: 0,
            only_log: false,
        };
        let (instance, instance_proc, device_proc) =
            crate::vulkan::loader().ok_or("there is no Vulkan instance")?;
        let mut parameters = std::ptr::null_mut();
        // SAFETY: live Vulkan handles, and structures which outlive the calls.
        unsafe {
            check(
                "NGX initialization",
                init(
                    PROJECT.as_ptr(),
                    ENGINE_CUSTOM,
                    c"1.0".as_ptr(),
                    scratch.as_ptr(),
                    instance,
                    gpu.physical,
                    gpu.device.handle(),
                    instance_proc,
                    device_proc,
                    SDK_VERSION,
                    &info,
                ),
            )?;
            check("NGX capability query", capabilities(&mut parameters))?;
        }
        let ngx = Self {
            create,
            evaluate,
            release,
            parameters,
        };
        match ngx.get(c"SuperSampling.Available") {
            Some(available) if available != 0 => Ok(ngx),
            _ => Err(format!(
                "no usable libnvidia-ngx-dlss.so.* in {} (NGX says {:#x})",
                LIBRARY.as_deref().unwrap_or_default(),
                ngx.get(c"SuperSampling.FeatureInitResult").unwrap_or(0)
            )),
        }
    }

    /// Entry `index` of the parameter object's C++ virtual table, which holds
    /// its overloads in the order nvsdk_ngx_params.h declares them.
    unsafe fn method(&self, index: usize) -> *const c_void {
        // SAFETY: a live object, which starts with its table's address.
        unsafe { *(*self.parameters.cast::<*const *const c_void>()).add(index) }
    }

    fn set_float(&self, name: &CStr, value: f32) {
        // SAFETY: `Set(const char *, float)`.
        unsafe {
            std::mem::transmute::<*const c_void, unsafe extern "C" fn(Parameters, *const c_char, f32)>(
                self.method(1),
            )(self.parameters, name.as_ptr(), value)
        };
    }

    fn set_unsigned(&self, name: &CStr, value: u32) {
        // SAFETY: `Set(const char *, unsigned int)`.
        unsafe {
            std::mem::transmute::<*const c_void, unsafe extern "C" fn(Parameters, *const c_char, u32)>(
                self.method(3),
            )(self.parameters, name.as_ptr(), value)
        };
    }

    fn set_int(&self, name: &CStr, value: c_int) {
        // SAFETY: `Set(const char *, int)`.
        unsafe {
            std::mem::transmute::<
                *const c_void,
                unsafe extern "C" fn(Parameters, *const c_char, c_int),
            >(self.method(4))(self.parameters, name.as_ptr(), value)
        };
    }

    fn set_resource(&self, name: &CStr, value: &Resource) {
        // SAFETY: `Set(const char *, void *)`; read only while evaluating.
        unsafe {
            std::mem::transmute::<
                *const c_void,
                unsafe extern "C" fn(Parameters, *const c_char, *const Resource),
            >(self.method(7))(self.parameters, name.as_ptr(), value)
        };
    }

    fn get(&self, name: &CStr) -> Option<c_int> {
        let mut value = 0;
        // SAFETY: `Get(const char *, int *) const`.
        let result = unsafe {
            std::mem::transmute::<
                *const c_void,
                unsafe extern "C" fn(Parameters, *const c_char, *mut c_int) -> NgxResult,
            >(self.method(12))(self.parameters, name.as_ptr(), &mut value)
        };
        check("", result).ok().map(|()| value)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Motion {
    x: [f32; 4],
    y: [f32; 4],
    w: [f32; 4],
    size: [u32; 4],
}

impl Motion {
    /// Where `now` sees a point, to where `before` saw it.
    fn between(now: &Camera, before: &Camera, width: u32, height: u32) -> Self {
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let shift: [f32; 3] = std::array::from_fn(|i| now.position[i] - before.position[i]);
        // A point over its distance is a sum of these by x, y, 1 and depth.
        let row = |axis: [f32; 3], scale: f32| {
            [
                dot(now.right, axis) / now.fx * scale,
                dot(now.up, axis) / now.fy * scale,
                -dot(now.back, axis) * scale,
                dot(shift, axis) / now.near * scale,
            ]
        };
        Self {
            x: row(before.right, before.fx),
            y: row(before.up, before.fy),
            w: row(before.back, -1.0),
            size: [width, height, 0, 0],
        }
    }
}

const FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

struct Target {
    width: u32,
    height: u32,
    color: GpuImage,
    output: GpuImage,
    depth: GpuBuffer,
    depth_image: GpuImage,
    motion: GpuImage,
    pass: ComputePass<Motion>,
    feature: *mut c_void,
}

struct Dlss {
    gpu: &'static Gpu,
    ngx: Ngx,
    target: Option<Target>,
    before: Option<Camera>,
}

// SAFETY: the handles are the device's and NGX's, and only used under a lock.
unsafe impl Send for Dlss {}

impl Dlss {
    fn new(gpu: &'static Gpu) -> Result<Self, String> {
        if !gpu.dlss {
            return Err("the device lacks the Vulkan extensions DLSS needs".into());
        }
        Ok(Self {
            gpu,
            ngx: Ngx::new(gpu)?,
            target: None,
            before: None,
        })
    }

    fn make_target(
        &mut self,
        cb: vk::CommandBuffer,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        let gpu = self.gpu;
        self.before = None;
        if let Some(old) = self.target.take() {
            // A resize, never a frame.
            gpu.wait_queue_idle();
            // SAFETY: this module's feature, which no work uses any more.
            unsafe { (self.ngx.release)(old.feature) };
            for image in [old.color, old.output, old.depth_image, old.motion] {
                gpu.destroy_image(image);
            }
            gpu.destroy_buffer(old.depth);
        }
        let color = image(gpu, FORMAT, width, height)?;
        let output = image(gpu, FORMAT, width, height)?;
        let motion = image(gpu, FORMAT, width, height)?;
        let depth_image = image(gpu, vk::Format::R32_SFLOAT, width, height)?;
        let texels = u64::from(width) * u64::from(height);
        let depth = gpu.create_private_buffer(texels * 4, gpu::Fill::Overwritten)?;
        let pass = ComputePass::new(
            gpu,
            data::CAMERA_MOTION,
            &[
                Binding::Buffer(&depth),
                Binding::Image(&depth_image),
                Binding::Image(&motion),
            ],
        )?;
        compute_pass::initialize(&gpu.device, cb, &[&color, &output, &motion, &depth_image]);
        let ngx = &self.ngx;
        for (name, value) in [
            (c"CreationNodeMask", 1),
            (c"VisibilityNodeMask", 1),
            (c"Width", width),
            (c"Height", height),
            (c"OutWidth", width),
            (c"OutHeight", height),
        ] {
            ngx.set_unsigned(name, value);
        }
        ngx.set_int(c"PerfQualityValue", QUALITY_DLAA);
        ngx.set_int(c"DLSS.Feature.Create.Flags", FEATURE_FLAGS);
        let mut feature = std::ptr::null_mut();
        // SAFETY: a live device and a command buffer being recorded.
        check("creating DLSS", unsafe {
            (ngx.create)(
                gpu.device.handle(),
                cb,
                SUPER_SAMPLING,
                ngx.parameters,
                &mut feature,
            )
        })?;
        self.target = Some(Target {
            width,
            height,
            color,
            output,
            depth,
            depth_image,
            motion,
            pass,
            feature,
        });
        Ok(())
    }

    fn record(
        &mut self,
        cb: vk::CommandBuffer,
        scene: &Scene,
        camera: Camera,
    ) -> Result<(), String> {
        let (width, height) = (scene.width, scene.height);
        let device = &self.gpu.device;
        barrier(device, cb);
        if self
            .target
            .as_ref()
            .is_none_or(|t| (t.width, t.height) != (width, height))
        {
            self.make_target(cb, width, height)?;
        }
        let (ngx, target) = (&self.ngx, self.target.as_ref().expect("a target"));
        copy_color(device, cb, scene.color, target.color.image, width, height);
        copy_depth(device, cb, scene.depth, &target.depth, width, height);
        barrier(device, cb);
        let before = self.before.replace(camera).filter(|b| !camera.cut_from(b));
        let motion = Motion::between(&camera, &before.unwrap_or(camera), width, height);
        target.pass.dispatch(cb, motion, width, height);
        barrier(device, cb);
        let color = Resource::new(&target.color, false);
        let output = Resource::new(&target.output, true);
        let depth = Resource::new(&target.depth_image, false);
        let moved = Resource::new(&target.motion, false);
        ngx.set_resource(c"Color", &color);
        ngx.set_resource(c"Output", &output);
        ngx.set_resource(c"Depth", &depth);
        ngx.set_resource(c"MotionVectors", &moved);
        // As the viewport moved, not the sample: the test below measured it.
        ngx.set_float(c"Jitter.Offset.X", scene.jitter[0]);
        ngx.set_float(c"Jitter.Offset.Y", scene.jitter[1]);
        ngx.set_float(c"MV.Scale.X", 1.0);
        ngx.set_float(c"MV.Scale.Y", 1.0);
        ngx.set_int(c"Reset", c_int::from(before.is_none()));
        ngx.set_unsigned(c"DLSS.Render.Subrect.Dimensions.Width", width);
        ngx.set_unsigned(c"DLSS.Render.Subrect.Dimensions.Height", height);
        // SAFETY: a live feature, and resources which outlive the call.
        check("evaluating DLSS", unsafe {
            (ngx.evaluate)(cb, target.feature, ngx.parameters, std::ptr::null())
        })?;
        barrier(device, cb);
        copy_color(device, cb, target.output.image, scene.color, width, height);
        barrier(device, cb);
        Ok(())
    }
}

/// Antialias `scene`, which `camera` saw, outside any render pass.
pub(crate) fn record(gpu: &'static Gpu, cb: vk::CommandBuffer, scene: &Scene, camera: Camera) {
    /// `None` before the first scene, `Some(None)` once DLSS failed.
    static DLSS: Mutex<Option<Option<Dlss>>> = Mutex::new(None);
    let mut dlss = DLSS.lock().unwrap_or_else(|e| e.into_inner());
    let slot = dlss.get_or_insert_with(|| {
        Dlss::new(gpu)
            .inspect_err(|reason| gpu::report(format!("DLSS off: {reason}")))
            .ok()
    });
    let Some(running) = slot else {
        return;
    };
    match running.record(cb, scene, camera) {
        Ok(()) => {
            if !RUNNING.swap(true, Ordering::AcqRel) {
                gpu::report(format!("DLSS on: DLAA at {}x{}", scene.width, scene.height));
            }
        }
        Err(reason) => {
            RUNNING.store(false, Ordering::Release);
            gpu::report(format!("DLSS off: {reason}"));
            // Work already submitted may still use what it holds.
            std::mem::forget(slot.take());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute_pass::testing::{TestScene, gpu};

    /// Fine stripes far away, which one sample a pixel cannot draw: with the
    /// jitter and the motion the right way round, frames add up to the truth.
    /// Needs `ROSEMARY_DLSS`, as nothing of NVIDIA's is in the tree.
    #[test]
    fn frames_of_a_scene_add_up_to_an_antialiased_one() {
        if !requested() || !sdl3::isolated::run_here() {
            return;
        }
        let gpu = gpu().expect("a GPU");
        const SIZE: (u32, u32) = (320, 180);
        const FRAMES: u32 = 48;
        let (width, height) = SIZE;
        for turn in [0.0f32, 0.004] {
            let mut dlss = Dlss::new(gpu).unwrap();
            let scene = TestScene::new(gpu, width, height);
            let camera = |frame: u32| {
                let (s, c) = (turn * frame as f32).sin_cos();
                Camera {
                    right: [c, 0.0, -s],
                    up: [0.0, 1.0, 0.0],
                    back: [s, 0.0, c],
                    position: [0.0; 3],
                    fx: 1.0,
                    fy: 16.0 / 9.0,
                    near: 0.1,
                }
            };
            let sample = |camera: &Camera, x: f32, y: f32| {
                let ndc = [x / width as f32 * 2.0 - 1.0, 1.0 - y / height as f32 * 2.0];
                let dir: [f32; 3] = std::array::from_fn(|i| {
                    camera.right[i] * ndc[0] / camera.fx + camera.up[i] * ndc[1] / camera.fy
                        - camera.back[i]
                });
                let across = dir[0].atan2(-dir[2]) + 0.37 * dir[1] / dir[0].hypot(dir[2]);
                f32::from((across * 210.0).sin() > 0.0) * 0.8 + 0.1
            };
            let texels = || (0..height).flat_map(|y| (0..width).map(move |x| (x, y)));
            let depths = vec![0.0; (width * height) as usize];
            let (mut raw, mut picture) = (Vec::new(), Vec::new());
            for frame in 0..FRAMES {
                let (camera, offset) = (camera(frame), jitter(frame));
                raw = texels()
                    .map(|(x, y)| {
                        let at = [x as f32 + 0.5 - offset[0], y as f32 + 0.5 - offset[1]];
                        let value = sample(&camera, at[0], at[1]);
                        [value, value, value, 1.0]
                    })
                    .collect::<Vec<_>>();
                picture = scene.run(&raw, &depths, |cb, mut scene| {
                    scene.jitter = offset;
                    dlss.record(cb, &scene, camera).unwrap();
                });
            }
            let last = camera(FRAMES - 1);
            let error = |picture: &[[f32; 4]]| {
                const GRID: u32 = 6;
                let sum: f32 = texels()
                    .zip(picture)
                    .map(|((x, y), pixel)| {
                        let step = |i: u32| (i as f32 + 0.5) / GRID as f32;
                        let truth: f32 = (0..GRID * GRID)
                            .map(|i| {
                                let at = [x as f32 + step(i % GRID), y as f32 + step(i / GRID)];
                                sample(&last, at[0], at[1])
                            })
                            .sum::<f32>()
                            / (GRID * GRID) as f32;
                        (pixel[0] - truth).powi(2)
                    })
                    .sum();
                (sum / (width * height) as f32).sqrt()
            };
            let (before, after) = (error(&raw), error(&picture));
            eprintln!("turning {turn}: error {before:.4} drawn, {after:.4} antialiased");
            assert!(after < 0.6 * before, "{after} against {before}");
        }
    }
}
