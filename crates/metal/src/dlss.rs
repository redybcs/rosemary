//! `ROSEMARY_DLSS=<directory>`: antialias each finished 3D scene with NVIDIA's
//! DLSS at its own resolution (DLAA), before the HUD is drawn over it, or enlarge
//! one that `ROSEMARY_WORLD_SCALE` had drawn smaller. The
//! directory holds NVIDIA's `libnvidia-ngx-dlss.so.*`, which is not shipped.
//!
//! FIXME (ACCURACY): this is a deliberate change to what the program drew, for
//! the one shape of renderer [`crate::latewarp`] knows. The scene's viewport is
//! moved by less than a pixel each frame, and motion comes from the camera
//! and of the bodies [`crate::redraw`] finds in the scene; what else moves by itself can
//! leave a faint trail.
//!
//! `ROSEMARY_DLSS5` goes on from there: see [`crate::neural`].

use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use ash::vk;
use static_init::dynamic;

use crate::compute_pass::{self, Binding, ComputePass, barrier, copy_color, copy_depth, image};
use crate::gpu::{self, Gpu, GpuBuffer, GpuImage};
use crate::latewarp::{Camera, Scene};
use crate::redraw::{MOVERS, Mover};
use crate::shade::Guides;

pub(crate) mod metalfx;

mod data {
    include!(concat!(env!("OUT_DIR"), "/camera_motion.rs"));
    include!(concat!(env!("OUT_DIR"), "/path_motion.rs"));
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
/// For each pixel shown: a smaller scene needs more, to have been everywhere in one.
const JITTER_PHASES: f32 = 8.0;

/// How far to move the next scene's viewport, in pixels.
pub(crate) fn next_jitter() -> [f32; 2] {
    static FRAME: AtomicU32 = AtomicU32::new(0);
    if !RUNNING.load(Ordering::Acquire) {
        return [0.0; 2];
    }
    let scale = crate::world::by();
    let phases = (JITTER_PHASES / (scale * scale)).ceil() as u32;
    jitter(FRAME.fetch_add(1, Ordering::Relaxed), phases)
}

pub(crate) fn jitter(frame: u32, phases: u32) -> [f32; 2] {
    let halton = |base: u32| {
        let (mut index, mut scale, mut value) = (frame % phases + 1, 1.0, 0.0);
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
const RAY_RECONSTRUCTION: c_int = 13;
const ENGINE_CUSTOM: c_int = 0;
const QUALITY_DLAA: c_int = 5;

/// What NVIDIA calls drawing this much of the width: performance, balanced or quality.
fn quality(of: f32) -> c_int {
    match of {
        ..0.54 => 0,
        ..0.62 => 1,
        ..1.0 => 2,
        _ => QUALITY_DLAA,
    }
}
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
                .aspect_mask(image.aspect & !vk::ImageAspectFlags::STENCIL)
                .base_mip_level(image.base_level)
                .base_array_layer(image.base_layer)
                .level_count(1)
                .layer_count(1),
            format: image.format,
            width: image.level_extent(image.base_level)[0],
            height: image.level_extent(image.base_level)[1],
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
pub(crate) struct Driver {
    create: CreateFn,
    evaluate: EvaluateFn,
    release: unsafe extern "C" fn(*mut c_void) -> NgxResult,
    destroy: unsafe extern "C" fn(Parameters) -> NgxResult,
    capabilities: unsafe extern "C" fn(*mut Parameters) -> NgxResult,
    effects: std::sync::OnceLock<(bool, bool)>,
}

struct Ngx {
    driver: &'static Driver,
    parameters: Parameters,
}

impl Drop for Ngx {
    fn drop(&mut self) {
        // SAFETY: this is our capability parameter object, not a shared one.
        unsafe { (self.driver.destroy)(self.parameters) };
    }
}

impl Ngx {
    fn new(gpu: &'static Gpu) -> Result<Self, String> {
        let ngx = Self::open(gpu)?;
        match ngx.get(c"SuperSampling.Available") {
            Some(available) if available != 0 => Ok(ngx),
            _ => Err(format!(
                "no usable libnvidia-ngx-dlss.so.* in {} (NGX says {:#x})",
                LIBRARY.as_deref().unwrap_or_default(),
                ngx.get(c"SuperSampling.FeatureInitResult").unwrap_or(0)
            )),
        }
    }

    fn open(gpu: &'static Gpu) -> Result<Self, String> {
        Driver::get(gpu)?.parameters()
    }
}

impl Driver {
    fn get(gpu: &'static Gpu) -> Result<&'static Self, String> {
        gpu.ngx
            .get_or_init(|| Self::load(gpu))
            .as_ref()
            .map_err(Clone::clone)
    }

    fn effects(&'static self) -> (bool, bool) {
        *self.effects.get_or_init(|| {
            let Ok(ngx) = self.parameters() else {
                return (false, false);
            };
            (
                ngx.get(c"SuperSamplingDenoising.Available").unwrap_or(0) != 0,
                ngx.get(c"FrameGeneration.Available").unwrap_or(0) != 0,
            )
        })
    }

    fn parameters(&'static self) -> Result<Ngx, String> {
        let mut parameters = std::ptr::null_mut();
        // SAFETY: this device has successfully initialized NGX.
        check("NGX capability query", unsafe {
            (self.capabilities)(&mut parameters)
        })?;
        Ok(Ngx {
            driver: self,
            parameters,
        })
    }

    fn load(gpu: &Gpu) -> Result<Self, String> {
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
        let (init, capabilities, create, evaluate, release, destroy) = unsafe {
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
                std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Parameters) -> NgxResult>(
                    symbol(c"NVSDK_NGX_VULKAN_DestroyParameters")?,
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
        }
        Ok(Self {
            create,
            evaluate,
            release,
            destroy,
            capabilities,
            effects: std::sync::OnceLock::new(),
        })
    }
}

impl Ngx {
    /// Entry `index` of the parameter object's C++ virtual table, which holds
    /// its overloads in the order nvsdk_ngx_params.h declares them.
    unsafe fn method(&self, index: usize) -> *const c_void {
        // SAFETY: a live object, which starts with its table's address.
        unsafe { *(*self.parameters.cast::<*const *const c_void>()).add(index) }
    }

    fn reconstruct(&self, packed: bool) -> c_int {
        self.set_int(c"DLSS.Denoise.Mode", 1);
        self.set_unsigned(c"DLSS.Roughness.Mode", u32::from(packed));
        self.set_unsigned(c"DLSS.Use.HW.Depth", 1);
        RAY_RECONSTRUCTION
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
        self.set_pointer(name, std::ptr::from_ref(value).cast());
    }

    fn set_pointer(&self, name: &CStr, value: *const c_void) {
        // SAFETY: `Set(const char *, void *)`; read only while evaluating.
        unsafe {
            std::mem::transmute::<
                *const c_void,
                unsafe extern "C" fn(Parameters, *const c_char, *const c_void),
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

/// Rows taking a pixel and its depth, where `now` sees a point, to where `before` saw it:
/// clip x, y and w.
fn between(now: &Camera, before: &Camera) -> [[f32; 4]; 3] {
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
    [
        row(before.right, before.fx),
        row(before.up, before.fy),
        row(before.back, -1.0),
    ]
}

/// What the shader reads of both cameras, ahead of the movers: see `camera_motion.comp`.
const SEEN_FLOATS: usize = 12 * 4;
pub(crate) const MOVED_BYTES: usize = SEEN_FLOATS * 4 + MOVERS * size_of::<Mover>();

/// Since how many pictures motion is told: see [`Moving`].
fn told_of() -> usize {
    1 + usize::from(crate::neural::requested())
}

/// What the shader reads: the camera `now`, what it `was` when the picture before was
/// drawn so many `seconds` ago, and what moved since.
pub(crate) fn told(now: &Camera, was: &Camera, movers: &[Mover], seconds: f32) -> Vec<f32> {
    let row = |v: [f32; 3], by: f32, last: f32| [v[0] * by, v[1] * by, v[2] * by, last];
    let movers = &movers[..movers.len().min(MOVERS)];
    let seen = [
        row(now.right, 1.0 / now.fx, 0.0),
        row(now.up, 1.0 / now.fy, 0.0),
        row(now.back, 1.0, 0.0),
        row(now.position, 1.0, now.near),
        row(was.right, was.fx, 0.0),
        row(was.up, was.fy, 0.0),
        row(was.back, 1.0, 0.0),
        row(was.position, 1.0, was.near),
    ];
    let count = [f32::from_bits(movers.len() as u32), seconds, 0.0, 0.0];
    let rows = seen.into_iter().chain(between(now, was)).chain([count]);
    let movers = movers.iter().flat_map(|m| m.now.into_iter().chain(m.was));
    rows.flatten().chain(movers).collect()
}

/// Of a frame that is drawn again: what [`told`] says is written here each time.
pub(crate) struct Told {
    pub(crate) buffer: GpuBuffer,
    /// The camera of the program's frame before, unless this has nothing to do with it.
    pub(crate) was: Option<Camera>,
    pub(crate) movers: Vec<Mover>,
}

/// What became of the last scene that went through [`record`], for its command buffer.
#[derive(Default)]
pub(crate) struct Recorded {
    pub(crate) told: Option<Told>,
    /// Its commands made what the next ones use, so they are not to run again.
    pub(crate) once: bool,
}

static RECORDED: Mutex<Option<Recorded>> = Mutex::new(None);

pub(crate) fn recorded() -> Option<Recorded> {
    RECORDED.lock().unwrap_or_else(|e| e.into_inner()).take()
}

pub(crate) fn note_recorded(recorded: Recorded) {
    *RECORDED.lock().unwrap_or_else(|e| e.into_inner()) = Some(recorded);
}

/// What [`Moving::record`] is to be told by each time, of a frame that may be drawn again.
pub(crate) fn told_later(gpu: &Gpu, once: bool) -> Result<Option<GpuBuffer>, String> {
    let bytes = (told_of() * MOVED_BYTES) as u64;
    let later = crate::redraw::on() && !once;
    later.then(|| gpu.create_staging_buffer(bytes)).transpose()
}

const FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

/// Tells how far each pixel of a scene moved since the frame before.
pub(crate) struct Moving {
    pub(crate) size: (u32, u32),
    /// What was drawn, and what was a frame ago, in turns: a frame that is drawn again
    /// finds the one before as it was.
    pub(crate) pictures: [GpuImage; 2],
    /// Which of them is the newest.
    pub(crate) newest: usize,
    depth: GpuBuffer,
    pub(crate) depth_image: GpuImage,
    /// Since the frame before, and for `ROSEMARY_DLSS5` since what was drawn last, which
    /// may be the same frame.
    pub(crate) since: Vec<Since>,
}

/// How far each pixel moved since some picture.
pub(crate) struct Since {
    /// Both cameras, and how bodies moved: see [`told`].
    pub(crate) moved: GpuBuffer,
    pub(crate) motion: GpuImage,
    /// For each picture as the newest.
    passes: [ComputePass<[u32; 4]>; 2],
}

impl Moving {
    pub(crate) fn new(gpu: &Gpu, size: (u32, u32)) -> Result<Self, String> {
        Self::for_scene(gpu, size, None)
    }

    fn for_scene(
        gpu: &Gpu,
        (width, height): (u32, u32),
        guides: Option<&Guides>,
    ) -> Result<Self, String> {
        let picture = || image(gpu, FORMAT, width, height);
        let pictures = [picture()?, picture()?];
        let depth_image = image(gpu, vk::Format::R32_SFLOAT, width, height)?;
        let texels = u64::from(width) * u64::from(height);
        let depth = gpu.create_private_buffer(texels * 4, gpu::Fill::Overwritten)?;
        let since = |i| {
            let motion = image(gpu, FORMAT, width, height)?;
            let moved = gpu.create_private_buffer(MOVED_BYTES as u64, gpu::Fill::Overwritten)?;
            let pass = |newest: usize| {
                let bindings = [
                    Binding::Buffer(&depth),
                    Binding::Image(&depth_image),
                    Binding::Image(&motion),
                    Binding::Buffer(&moved),
                    Binding::Image(&pictures[newest]),
                    Binding::Image(&pictures[1 - newest]),
                ];
                if let Some(g) = guides.filter(|_| i == 0) {
                    let mut bindings = Vec::from(bindings);
                    bindings.extend([
                        Binding::Texture(g.went),
                        Binding::Image(&g.noisy),
                        Binding::Image(&g.responsive),
                    ]);
                    ComputePass::new(gpu, data::PATH_MOTION, &bindings)
                } else {
                    ComputePass::new(gpu, data::CAMERA_MOTION, &bindings)
                }
            };
            let passes = [pass(0)?, pass(1)?];
            Ok::<_, String>(Since {
                moved,
                motion,
                passes,
            })
        };
        let since = (0..told_of()).map(since).collect::<Result<_, _>>()?;
        Ok(Self {
            size: (width, height),
            pictures,
            newest: 0,
            depth,
            depth_image,
            since,
        })
    }

    pub(crate) fn images(&self) -> Vec<&GpuImage> {
        let motions = self.since.iter().map(|since| &since.motion);
        let all = self.pictures.iter().chain([&self.depth_image]);
        all.chain(motions).collect()
    }

    /// Once nothing uses it any more.
    pub(crate) fn destroy(self, gpu: &Gpu) {
        let [a, b] = self.pictures;
        for image in [a, b, self.depth_image] {
            gpu.destroy_image(image);
        }
        for since in self.since {
            gpu.destroy_image(since.motion);
            gpu.destroy_buffer(since.moved);
        }
        gpu.destroy_buffer(self.depth);
    }

    /// Record it for `scene`, seen by the first camera and so many seconds ago by the other,
    /// outside any render pass. `later` is what tells of both each time this runs.
    pub(crate) fn record(
        &mut self,
        gpu: &Gpu,
        cb: vk::CommandBuffer,
        scene: &Scene,
        (now, was, seconds): (&Camera, &Camera, f32),
        movers: &[Mover],
        later: Option<&GpuBuffer>,
    ) {
        let (device, (width, height)) = (&gpu.device, self.size);
        self.newest = 1 - self.newest;
        let color = self.pictures[self.newest].image;
        copy_color(device, cb, scene.color, color, width, height);
        copy_depth(device, cb, scene.depth, &self.depth, width, height);
        let told = told(now, was, movers, seconds);
        for (i, since) in self.since.iter().enumerate() {
            let at = i * MOVED_BYTES;
            // SAFETY: plain old data, and buffers with room for it all, outside a pass.
            unsafe {
                let all: &[u8] = std::slice::from_raw_parts(told.as_ptr().cast(), told.len() * 4);
                match later {
                    Some(later) => {
                        let to = later.contents.add(at);
                        to.copy_from_nonoverlapping(all.as_ptr(), all.len());
                        let whole = [vk::BufferCopy::default()
                            .src_offset(at as u64)
                            .size(MOVED_BYTES as u64)];
                        device.cmd_copy_buffer(cb, later.buffer, since.moved.buffer, &whole);
                    }
                    None => device.cmd_update_buffer(cb, since.moved.buffer, 0, all),
                }
            }
        }
        barrier(device, cb);
        for since in &self.since {
            since.passes[self.newest].dispatch(cb, [width, height, 0, 0], width, height);
        }
        barrier(device, cb);
    }
}

/// NGX takes the matrices on the CPU. A replay patches the camera on the GPU
/// after the call has been recorded, so it keeps the ordinary filter and DLSS.
pub(crate) fn can_reconstruct(gpu: &'static Gpu) -> bool {
    gpu.dlss
        && requested()
        && !crate::redraw::on()
        && !FAILED.load(Ordering::Acquire)
        && Driver::get(gpu).is_ok_and(|driver| driver.effects().0)
}

static FAILED: AtomicBool = AtomicBool::new(false);

struct Target {
    /// What is made of what is drawn, which `moving` has the size of.
    size: (u32, u32),
    moving: Moving,
    output: GpuImage,
    feature: *mut c_void,
    guides: Option<u32>,
    /// Whether what it was given last has nothing to do with the frame before.
    reset: bool,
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
        small: (u32, u32),
        size: (u32, u32),
        guides: Option<&Guides>,
    ) -> Result<(), String> {
        let gpu = self.gpu;
        let (width, height) = small;
        self.before = None;
        if let Some(old) = self.target.take() {
            // A resize, never a frame.
            gpu.wait_queue_idle();
            // SAFETY: this module's feature, which no work uses any more.
            unsafe { (self.ngx.driver.release)(old.feature) };
            old.moving.destroy(gpu);
            gpu.destroy_image(old.output);
            // No guide pointers from the previous feature may carry over.
            self.ngx = self.ngx.driver.parameters()?;
        }
        let output = image(gpu, FORMAT, size.0, size.1)?;
        let moving = Moving::for_scene(gpu, small, guides)?;
        compute_pass::initialize(&gpu.device, cb, &moving.images());
        compute_pass::initialize(&gpu.device, cb, &[&output]);
        let ngx = &self.ngx;
        for (name, value) in [
            (c"CreationNodeMask", 1),
            (c"VisibilityNodeMask", 1),
            (c"Width", width),
            (c"Height", height),
            (c"OutWidth", size.0),
            (c"OutHeight", size.1),
        ] {
            ngx.set_unsigned(name, value);
        }
        ngx.set_int(c"PerfQualityValue", quality(width as f32 / size.0 as f32));
        ngx.set_int(c"DLSS.Feature.Create.Flags", FEATURE_FLAGS);
        let effect = if guides.is_some() {
            ngx.reconstruct(true)
        } else {
            SUPER_SAMPLING
        };
        let mut feature = std::ptr::null_mut();
        // SAFETY: a live device and a command buffer being recorded.
        check("creating DLSS", unsafe {
            (ngx.driver.create)(
                gpu.device.handle(),
                cb,
                effect,
                ngx.parameters,
                &mut feature,
            )
        })?;
        self.target = Some(Target {
            size,
            moving,
            output,
            feature,
            guides: guides.map(|g| g.id),
            reset: true,
        });
        Ok(())
    }

    fn record(
        &mut self,
        cb: vk::CommandBuffer,
        scene: &Scene,
        small: (u32, u32),
        camera: Camera,
        movers: &[Mover],
        guides: Option<&Guides>,
    ) -> Result<(), String> {
        let (width, height) = small;
        let size = (scene.width, scene.height);
        let device = &self.gpu.device;
        barrier(device, cb);
        let other = |t: &Target| {
            (t.moving.size, t.size) != (small, size) || t.guides != guides.map(|g| g.id)
        };
        let once = self.target.as_ref().is_none_or(other);
        if once {
            self.make_target(cb, small, size, guides)?;
        }
        let (ngx, target) = (&self.ngx, self.target.as_mut().expect("a target"));
        let before = self.before.replace(camera).filter(|b| !camera.cut_from(b));
        target.reset = before.is_none();
        let cameras = (&camera, &before.unwrap_or(camera), 0.0);
        // With nothing to tell it from, all goes with the camera.
        let movers = if before.is_some() && (guides.is_none() || told_of() > 1) {
            movers
        } else {
            &[]
        };
        let moving = &mut target.moving;
        let later = told_later(self.gpu, once)?;
        moving.record(self.gpu, cb, scene, cameras, movers, later.as_ref());
        let told = later.map(|buffer| Told {
            buffer,
            was: before,
            movers: movers.to_vec(),
        });
        note_recorded(Recorded { told, once });
        let color = Resource::new(&moving.pictures[moving.newest], false);
        let output = Resource::new(&target.output, true);
        let depth = Resource::new(&moving.depth_image, false);
        let moved = Resource::new(&moving.since[0].motion, false);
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
        let (mut view, projection, diffuse, specular, normals, mask);
        if let Some(g) = guides {
            // Columns of the two transforms whose product is Camera::rows.
            let [x, y, z] = camera.rows();
            let axis = |i: usize| [x[i] / camera.fx, y[i] / camera.fy, z[i], 0.0];
            view = [axis(0), axis(1), axis(2), axis(3)];
            view[3][3] = 1.0;
            projection = [
                [camera.fx, 0., 0., 0.],
                [0., camera.fy, 0., 0.],
                [0., 0., 0., 1.],
                [0., 0., camera.near, 0.],
            ];
            ngx.set_pointer(c"WorldToViewMatrix", view.as_ptr().cast());
            ngx.set_pointer(c"ViewToClipMatrix", projection.as_ptr().cast());
            diffuse = Resource::new(&g.diffuse, false);
            specular = Resource::new(&g.specular, false);
            normals = Resource::new(&g.normals, false);
            mask = Resource::new(&g.responsive, false);
            ngx.set_resource(c"DLSS.Input.DiffuseAlbedo", &diffuse);
            ngx.set_resource(c"DLSS.Input.SpecularAlbedo", &specular);
            ngx.set_resource(c"GBuffer.Normals", &normals);
            ngx.set_resource(c"DLSSD.ResponsivityMask", &mask);
            ngx.set_float(c"DLSS.Pre.Exposure", 1.0);
            ngx.set_float(c"DLSS.Exposure.Scale", 1.0);
        }
        // SAFETY: a live feature, and resources which outlive the call.
        check("evaluating DLSS", unsafe {
            (ngx.driver.evaluate)(cb, target.feature, ngx.parameters, std::ptr::null())
        })?;
        barrier(device, cb);
        copy_color(device, cb, target.output.image, scene.color, size.0, size.1);
        barrier(device, cb);
        Ok(())
    }
}

/// `None` before the first scene, `Some(None)` once DLSS failed.
static DLSS: Mutex<Option<Option<Dlss>>> = Mutex::new(None);

/// `ROSEMARY_DLSS5`: have all of `scene`, which went through [`record`], painted over, now
/// that only the HUD is still to be drawn.
pub(crate) fn paint(command: &mut crate::encoder::CommandBuffer, scene: &Scene) {
    if !crate::neural::requested() {
        return;
    }
    let dlss = DLSS.lock().unwrap_or_else(|e| e.into_inner());
    let size = (scene.width, scene.height);
    if let Some(Some(running)) = dlss.as_ref()
        && let Some(target) = running.target.as_ref().filter(|target| target.size == size)
    {
        let pictures = (
            &target.moving.since[told_of() - 1].motion,
            &target.moving.depth_image,
        );
        crate::neural::paint(command, scene, pictures, target.reset);
    }
}

/// Antialias `scene`, which `camera` saw and of which only a `small` part may be drawn,
/// outside any render pass; and say whether that came to anything. `movers` moved in it.
pub(crate) fn record(
    gpu: &'static Gpu,
    cb: vk::CommandBuffer,
    scene: &Scene,
    small: (u32, u32),
    camera: Camera,
    movers: &[Mover],
) -> bool {
    let mut dlss = DLSS.lock().unwrap_or_else(|e| e.into_inner());
    let slot = dlss.get_or_insert_with(|| {
        Dlss::new(gpu)
            .inspect_err(|reason| {
                FAILED.store(true, Ordering::Release);
                gpu::report(format!("DLSS off: {reason}"));
            })
            .ok()
    });
    let Some(running) = slot else {
        return false;
    };
    let result = crate::shade::with_guides(scene, small, |guides| {
        running.record(cb, scene, small, camera, movers, guides)
    });
    match result {
        Ok(()) => {
            if !RUNNING.swap(true, Ordering::AcqRel) {
                gpu::report(format!(
                    "DLSS on: {}x{} from {}x{}",
                    scene.width, scene.height, small.0, small.1
                ));
            }
            true
        }
        Err(reason) => {
            RUNNING.store(false, Ordering::Release);
            FAILED.store(true, Ordering::Release);
            gpu::report(format!("DLSS off: {reason}"));
            // Work already submitted may still use what it holds.
            std::mem::forget(slot.take());
            false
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
        // The last draws it at two thirds, for DLSS to enlarge.
        for (turn, small) in [(0.0f32, SIZE), (0.004, SIZE), (0.0, (214, 120))] {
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
                let (camera, offset) = (camera(frame), jitter(frame, 18));
                raw = texels()
                    .map(|(x, y)| {
                        if x >= small.0 || y >= small.1 {
                            return [0.0, 1.0, 0.0, 1.0];
                        }
                        let at = [
                            (x as f32 + 0.5 - offset[0]) * width as f32 / small.0 as f32,
                            (y as f32 + 0.5 - offset[1]) * height as f32 / small.1 as f32,
                        ];
                        let value = sample(&camera, at[0], at[1]);
                        [value, value, value, 1.0]
                    })
                    .collect::<Vec<_>>();
                picture = scene.run(&raw, &depths, |cb, mut scene| {
                    scene.jitter = offset;
                    dlss.record(cb, &scene, small, camera, &[], None).unwrap();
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
            // What was drawn, by the nearest pixel of it.
            let drawn: Vec<_> = texels()
                .map(|(x, y)| raw[(y * small.1 / height * width + x * small.0 / width) as usize])
                .collect();
            let (before, after) = (error(&drawn), error(&picture));
            eprintln!("turning {turn}, {small:?}: error {before:.4} drawn, {after:.4} antialiased");
            assert!(after < 0.6 * before, "{after} against {before}");
        }
    }

    /// A patterned square goes across a patterned wall: each pixel is told to have moved
    /// as what it shows did, also where the wall is as near to the square.
    #[test]
    fn a_body_moves_by_itself_and_the_wall_behind_it_does_not() {
        if !sdl3::isolated::run_here() {
            return;
        }
        let Some(gpu) = gpu() else {
            return;
        };
        const SIZE: u32 = 128;
        const AWAY: f32 = 10.0;
        // Pixels it goes in a frame, and studs, of which 20 are seen across.
        const STEP: u32 = 4;
        let went = STEP as f32 * 20.0 / SIZE as f32;
        let camera = Camera {
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            back: [0.0, 0.0, 1.0],
            position: [0.0; 3],
            fx: 1.0,
            fy: 1.0,
            near: 0.1,
        };
        let is_body = |x: u32, y: u32, moved: u32| {
            (56 + moved..72 + moved).contains(&x) && (56..72).contains(&y)
        };
        let noise = |x: u32, y: u32| (x * 37 + y * 91 + x * y * 13) % 17;
        let frame = |moved: u32| -> Vec<[f32; 4]> {
            (0..SIZE * SIZE)
                .map(|i| (i % SIZE, i / SIZE))
                .map(|(x, y)| match is_body(x, y, moved) {
                    true => [0.5 + noise(x - moved, y) as f32 / 40.0, 0.1, 0.1, 1.0],
                    false => [0.1, 0.1, 0.5 + noise(x, y) as f32 / 40.0, 1.0],
                })
                .collect()
        };
        let depths = vec![camera.near / AWAY; (SIZE * SIZE) as usize];
        let place = |x: f32| [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -AWAY];
        let mover = Mover {
            now: place(went),
            was: place(0.0),
        };
        let scene = TestScene::new(gpu, SIZE, SIZE);
        // Kept until the work is done.
        let mut moving = None;
        for moved in [0, STEP] {
            let told = scene.run(&frame(moved), &depths, |cb, scene| {
                let fresh = moving.is_none();
                let moving = moving.get_or_insert_with(|| Moving::new(gpu, (SIZE, SIZE)).unwrap());
                if fresh {
                    compute_pass::initialize(&gpu.device, cb, &moving.images());
                }
                let movers = &[mover][..usize::from(moved > 0)];
                moving.record(gpu, cb, &scene, (&camera, &camera, 0.0), movers, None);
                copy_color(
                    &gpu.device,
                    cb,
                    moving.since[0].motion.image,
                    scene.color,
                    SIZE,
                    SIZE,
                );
            });
            if moved == 0 {
                continue;
            }
            for (i, moved) in told.iter().enumerate() {
                let (x, y) = (i as u32 % SIZE, i as u32 / SIZE);
                // Its very edge is told from three by three of both.
                let inside = is_body(x - 1, y - 1, STEP) && is_body(x + 1, y + 1, STEP);
                let outside = !(is_body(x + 1, y + 1, STEP)
                    || is_body(x.wrapping_sub(1), y.wrapping_sub(1), STEP)
                    || is_body(x, y, 0)
                    || (50..82).contains(&x) && (54..74).contains(&y));
                if inside {
                    assert!((moved[0] + STEP as f32).abs() < 0.1, "{moved:?} at {x} {y}");
                } else if outside {
                    assert!(moved[0].abs() < 0.1, "{moved:?} at {x} {y}");
                }
            }
        }
    }

    /// A frame that is drawn again, from a camera that turned on since, moved from where
    /// the picture before the frame was seen, and that however often it is.
    #[test]
    fn a_frame_drawn_again_moved_from_the_one_before_it() {
        if !sdl3::isolated::run_here() {
            return;
        }
        let Some(gpu) = gpu() else {
            return;
        };
        const SIZE: u32 = 64;
        let camera = |yaw: f32| {
            let (s, c) = yaw.sin_cos();
            Camera {
                right: [c, 0.0, -s],
                up: [0.0, 1.0, 0.0],
                back: [s, 0.0, c],
                position: [0.0; 3],
                fx: 1.0,
                fy: 1.0,
                near: 0.1,
            }
        };
        let scene = TestScene::new(gpu, SIZE, SIZE);
        let colors = vec![[0.5; 4]; (SIZE * SIZE) as usize];
        let depths = vec![0.01; colors.len()];
        let mut moving = Moving::new(gpu, (SIZE, SIZE)).unwrap();
        let later = gpu
            .create_staging_buffer((told_of() * MOVED_BYTES) as u64)
            .unwrap();
        // In the middle, a turn shifts the picture by as many half widths.
        let expected = |yaw: f32| yaw * SIZE as f32 / 2.0;
        for (turned, again) in [(0.02f32, None), (0.02, Some(0.05f32)), (0.02, Some(0.08))] {
            let told = scene.run(&colors, &depths, |cb, scene| {
                let device = &gpu.device;
                compute_pass::initialize(device, cb, &moving.images());
                if let Some(again) = again {
                    let floats = told(&camera(again), &camera(0.0), &[], 0.0);
                    // SAFETY: plain old data.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(floats.as_ptr().cast::<u8>(), floats.len() * 4)
                    };
                    let whole = vk::BufferCopy::default().size(MOVED_BYTES as u64);
                    // SAFETY: as a frame that is drawn again has it, and what it copies.
                    unsafe {
                        device.cmd_update_buffer(cb, later.buffer, 0, bytes);
                        barrier(device, cb);
                        device.cmd_copy_buffer(
                            cb,
                            later.buffer,
                            moving.since[0].moved.buffer,
                            &[whole],
                        );
                    }
                    barrier(device, cb);
                    copy_depth(device, cb, scene.depth, &moving.depth, SIZE, SIZE);
                    barrier(device, cb);
                    let pass = &moving.since[0].passes[moving.newest];
                    pass.dispatch(cb, [SIZE, SIZE, 0, 0], SIZE, SIZE);
                    barrier(device, cb);
                } else {
                    let cameras = (&camera(turned), &camera(0.0), 0.0);
                    moving.record(gpu, cb, &scene, cameras, &[], Some(&later));
                }
                let motion = moving.since[0].motion.image;
                copy_color(device, cb, motion, scene.color, SIZE, SIZE);
            });
            let middle = told[(SIZE * SIZE / 2 + SIZE / 2) as usize][0].abs();
            let expected = expected(again.unwrap_or(turned));
            assert!(
                (middle - expected).abs() < 0.1,
                "{middle} against {expected}"
            );
        }
        gpu.destroy_buffer(later);
    }
}
