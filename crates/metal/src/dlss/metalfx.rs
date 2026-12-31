//! MetalFX.framework. The descriptors are classes; the effects are protocols.
//! https://developer.apple.com/documentation/metalfx
//! Apple's MetalFX.framework/Headers/MTLFX*.h in the 26 SDK, and the 17.5
//! temporal header for the reversed depth default.

use std::ffi::{CStr, c_void};
use std::ptr;

use objc::class::{self, Class};
use objc::object::Id;
use objc::sel::Sel;

use super::{Gpu, Ngx, gpu, vk};
use crate::object::{self, methods};

mod encode;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Spatial,
    Temporal,
    Denoised,
    Interpolated,
}
use Kind::*;

const EFFECTS: [(Kind, &CStr, &CStr); 4] = [
    (
        Spatial,
        c"MTLFXSpatialScalerDescriptor",
        c"MTLFXSpatialScaler",
    ),
    (
        Temporal,
        c"MTLFXTemporalScalerDescriptor",
        c"MTLFXTemporalScaler",
    ),
    (
        Denoised,
        c"MTLFXTemporalDenoisedScalerDescriptor",
        c"MTLFXTemporalDenoisedScaler",
    ),
    (
        Interpolated,
        c"MTLFXFrameInterpolatorDescriptor",
        c"MTLFXFrameInterpolator",
    ),
];

pub fn metalfx_data_symbols() -> Vec<(String, u64)> {
    crate::bootstrap();
    EFFECTS
        .into_iter()
        .flat_map(|(_, name, _)| {
            let class = class::lookup(name).expect("MetalFX descriptor");
            let name = class.name_str();
            [
                (format!("_OBJC_CLASS_$_{name}"), class::ptr(class) as u64),
                (
                    format!("_OBJC_METACLASS_$_{name}"),
                    class::ptr(class.metaclass()) as u64,
                ),
            ]
        })
        .collect()
}

#[derive(Default)]
struct Held(Id);

impl Clone for Held {
    fn clone(&self) -> Self {
        Self(objc::arc::retain(self.0))
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        objc::arc::release(self.0);
    }
}

#[derive(Clone, Default)]
struct Properties {
    width: u64,
    height: u64,
    out_width: u64,
    out_height: u64,
    content_width: u64,
    content_height: u64,
    mode: i64,
    color_format: u64,
    output_format: u64,
    depth_format: u64,
    motion_format: u64,
    reactive_format: u64,
    diffuse_format: u64,
    specular_format: u64,
    normal_format: u64,
    roughness_format: u64,
    distance_format: u64,
    strength_format: u64,
    overlay_format: u64,
    ui_format: u64,
    auto_exposure: bool,
    synchronous: bool,
    dynamic: bool,
    reactive_enabled: bool,
    distance_enabled: bool,
    strength_enabled: bool,
    overlay_enabled: bool,
    min_scale: f32,
    max_scale: f32,
    jitter_x: f32,
    jitter_y: f32,
    scale_x: f32,
    scale_y: f32,
    pre_exposure: f32,
    reset: bool,
    reversed: bool,
    composited: bool,
    delta_time: f32,
    near: f32,
    far: f32,
    fov: f32,
    aspect: f32,
    world_to_view: Matrix,
    view_to_clip: Matrix,
    fence: Held,
    color: Held,
    output: Held,
    depth: Held,
    motion: Held,
    exposure: Held,
    reactive: Held,
    diffuse: Held,
    specular: Held,
    normal: Held,
    roughness: Held,
    distance: Held,
    strength: Held,
    overlay: Held,
    ui: Held,
    previous: Held,
    scaler: Held,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Matrix([[f32; 4]; 4]);

#[derive(Default)]
struct Effect {
    props: Properties,
    state: Option<Box<encode::State>>,
}

unsafe extern "C" fn init(receiver: Id, _: Sel) -> Id {
    // SAFETY: allocated by the runtime with this layout.
    unsafe { object::init(receiver, Effect::default()) };
    receiver
}

unsafe extern "C" fn copy(receiver: Id, _: Sel, _: *mut c_void) -> Id {
    // SAFETY: a live descriptor; its copy has no GPU history.
    unsafe {
        let class = objc::object::class_of(receiver).expect("MetalFX descriptor");
        let props = object::body_ref::<Effect>(receiver).props.clone();
        let copy = objc::object::create_instance(class, 0);
        object::init(copy, Effect { props, state: None });
        copy
    }
}

unsafe extern "C" fn dealloc(receiver: Id, _: Sel) {
    // SAFETY: the last release of this descriptor or effect.
    unsafe { ptr::drop_in_place(object::body_ptr::<Effect>(receiver)) };
    objc::arc::finalize(receiver);
}

fn protocol(name: &CStr) -> &'static objc::protocol::Protocol {
    if let Some(proto) = objc::protocol::allocate(name) {
        objc::protocol::register(proto);
        proto
    } else {
        objc::protocol::lookup(name).expect("registered protocol")
    }
}

fn descriptor(class: &'static Class) -> (Kind, &'static CStr) {
    class
        .chain()
        .find_map(|base| {
            EFFECTS.iter().find_map(|&(kind, name, protocol)| {
                (base.name_str().as_bytes() == name.to_bytes()).then_some((kind, protocol))
            })
        })
        .expect("MetalFX descriptor")
}

impl Kind {
    fn ngx(self, gpu: &'static Gpu) -> Result<Ngx, String> {
        if !gpu.dlss {
            return Err("DLSS not enabled on this device".into());
        }
        let ngx = Ngx::open(gpu)?;
        let flag = match self {
            Temporal => c"SuperSampling.Available",
            Denoised => c"SuperSamplingDenoising.Available",
            Interpolated => c"FrameGeneration.Available",
            Spatial => unreachable!(),
        };
        if ngx.get(flag).unwrap_or(0) == 0 {
            return Err(format!("NGX reports {flag:?} is false"));
        }
        Ok(ngx)
    }
}

unsafe extern "C" fn supports(receiver: Id, _: Sel, device: Id) -> bool {
    let Some(gpu) = crate::gpu_of_device(device) else {
        return false;
    };
    // SAFETY: class method of a registered descriptor.
    let class = unsafe { class::from_ptr(receiver.cast()) }.expect("MetalFX class");
    let (kind, _) = descriptor(class);
    if matches!(kind, Spatial | Temporal) {
        return true;
    }
    if !gpu.dlss {
        return false;
    }
    let Ok(driver) = super::Driver::get(gpu) else {
        return false;
    };
    let (denoised, interpolated) = driver.effects();
    if kind == Denoised {
        denoised
    } else {
        interpolated
    }
}

unsafe extern "C" fn new_effect(receiver: Id, _: Sel, device: Id) -> Id {
    let Some(gpu) = crate::gpu_of_device(device) else {
        return ptr::null_mut();
    };
    // SAFETY: a live descriptor, not the effect we are about to create.
    let class = unsafe { objc::object::class_of(receiver) }.expect("MetalFX descriptor");
    let (kind, name) = descriptor(class);
    let mut p = unsafe { object::body_ref::<Effect>(receiver) }
        .props
        .clone();
    let limit = u64::from(gpu.limits.max_image_dimension2_d);
    let color = |f| matches!(f, 70 | 71 | 80 | 81 | 90 | 92 | 94 | 115 | 125);
    if !(1..=limit).contains(&p.out_width)
        || !(1..=limit).contains(&p.out_height)
        || !(1..=p.out_width).contains(&p.width)
        || !(1..=p.out_height).contains(&p.height)
        || !matches!(p.mode, 0..=2)
        || !color(p.color_format)
        || !color(p.output_format)
        || (kind != Spatial && (p.depth_format == 0 || p.motion_format == 0))
        || (kind == Denoised
            && [
                p.diffuse_format,
                p.specular_format,
                p.normal_format,
                p.roughness_format,
            ]
            .contains(&0))
        || (p.reactive_enabled && p.reactive_format == 0)
        || (p.distance_enabled && p.distance_format == 0)
        || (p.strength_enabled && p.strength_format == 0)
        || (p.overlay_enabled && p.overlay_format == 0)
    {
        return ptr::null_mut();
    }
    p.content_width = p.width;
    p.content_height = p.height;
    p.scale_x = 1.0;
    p.scale_y = 1.0;
    p.pre_exposure = 1.0;
    p.reversed = true;
    if !p.dynamic {
        p.min_scale = p.out_width as f32 / p.width as f32;
        p.max_scale = p.min_scale;
    }
    match encode::State::new(gpu, kind, &p) {
        Ok(state) => object::make(
            name,
            Effect {
                props: p,
                state: Some(Box::new(state)),
            },
        ),
        Err(reason) => {
            gpu::report(format!("MetalFX {name:?}: {reason}"));
            ptr::null_mut()
        }
    }
}

unsafe extern "C" fn encode(receiver: Id, _: Sel, buffer: Id) {
    if !object::is_kind(buffer, c"RosemaryMTLCommandBuffer") {
        return;
    }
    // SAFETY: only installed on effects, and the command buffer class was checked.
    let command = unsafe { crate::encoder::here(buffer) };
    let effect = unsafe { object::body::<Effect>(receiver) };
    let Some(state) = &mut effect.state else {
        return;
    };
    command.retain(receiver);
    if let Err(reason) = state.record(command, &effect.props) {
        gpu::report(format!("MetalFX: {reason}"));
    }
}

unsafe extern "C" fn min_scale(_: Id, _: Sel, _: Id) -> f32 {
    1.0
}
unsafe extern "C" fn max_scale(_: Id, _: Sel, _: Id) -> f32 {
    3.0
}
unsafe extern "C" fn read_usage(_: Id, _: Sel) -> u64 {
    gpu::USAGE_SHADER_READ
}
unsafe extern "C" fn output_usage(receiver: Id, _: Sel) -> u64 {
    // SAFETY: a scaler with a fixed output format.
    let format = unsafe { object::body_ref::<Effect>(receiver) }
        .props
        .output_format;
    if format == 115 {
        gpu::USAGE_SHADER_WRITE
    } else {
        gpu::USAGE_RENDER_TARGET
    }
}

// Rosemary has MTLCommandBuffer, not the separate Metal 4 command API.
unsafe extern "C" fn supports_metal4(_: Id, _: Sel, _: Id) -> bool {
    false
}
unsafe extern "C" fn new_metal4(_: Id, _: Sel, _: Id, _: Id) -> Id {
    ptr::null_mut()
}

// Keep each property's type, selectors and mutability together. A descriptor's
// writable configuration becomes read-only on the effect it creates.
macro_rules! property {
    ($class:expr, $field:ident, $get:literal, $put:literal, $ty:ty, $read:literal, $write:literal $(, $also:expr)?) => {{
        unsafe extern "C" fn get(receiver: Id, _: Sel) -> $ty {
            // SAFETY: descriptor and effect have the same property layout.
            unsafe { object::body_ref::<Effect>(receiver) }.props.$field
        }
        unsafe extern "C" fn put(receiver: Id, _: Sel, value: $ty) {
            // SAFETY: only registered for this writable property.
            unsafe { object::body::<Effect>(receiver) }.props.$field = value;
        }
        methods!($class, { $get => get, $read; $put => put, $write; });
        $(methods!($also, { $get => get, $read; });)?
    }};
}

macro_rules! retained {
    ($class:expr, $field:ident, $get:literal, $put:literal) => {{
        unsafe extern "C" fn get(receiver: Id, _: Sel) -> Id {
            // SAFETY: only registered on a MetalFX object.
            unsafe { object::body_ref::<Effect>(receiver) }.props.$field.0
        }
        unsafe extern "C" fn put(receiver: Id, _: Sel, value: Id) {
            // SAFETY: retain before dropping the old value, even on self-assignment.
            unsafe { object::body::<Effect>(receiver) }.props.$field = Held(objc::arc::retain(value));
        }
        methods!($class, { $get => get, c"@16@0:8"; $put => put, c"v24@0:8@16"; });
    }};
}

pub(crate) fn install() {
    for (kind, name, effect) in EFFECTS {
        let d = object::register::<Effect>(name);
        d.add_protocol(protocol(c"NSCopying"));
        let e = object::register::<Effect>(effect);
        let base = match kind {
            Spatial => c"MTLFXSpatialScalerBase",
            Temporal => c"MTLFXTemporalScalerBase",
            Denoised => c"MTLFXTemporalDenoisedScalerBase",
            Interpolated => c"MTLFXFrameInterpolatorBase",
        };
        let base = protocol(base);
        if matches!(kind, Temporal | Denoised) {
            base.add_protocol(protocol(c"MTLFXFrameInterpolatableScaler"));
        }
        let proto = protocol(effect);
        proto.add_protocol(base);
        e.add_protocol(proto);
        methods!(d.metaclass(), {
            "supportsDevice:" => supports, c"B24@0:8@16";
            "supportsMetal4FX:" => supports_metal4, c"B24@0:8@16";
        });
        methods!(d, {
            "init" => init, c"@16@0:8";
            "copyWithZone:" => copy, c"@24@0:8^{_NSZone=}16";
            "dealloc" => dealloc, c"v16@0:8";
        });
        methods!(e, {
            "dealloc" => dealloc, c"v16@0:8";
            "encodeToCommandBuffer:" => encode, c"v24@0:8@16";
            "colorTextureUsage" => read_usage, c"Q16@0:8";
            "outputTextureUsage" => output_usage, c"Q16@0:8";
        });
        macro_rules! number {
            ($field:ident, $get:literal, $put:literal) => {
                property!(d, $field, $get, $put, u64, c"Q16@0:8", c"v24@0:8Q16", e)
            };
        }
        macro_rules! flag {
            ($class:expr, $field:ident, $get:literal, $put:literal) => {
                property!($class, $field, $get, $put, bool, c"B16@0:8", c"v20@0:8B16")
            };
        }
        macro_rules! float {
            ($field:ident, $get:literal, $put:literal) => {
                property!(e, $field, $get, $put, f32, c"f16@0:8", c"v20@0:8f16")
            };
        }
        number!(width, "inputWidth", "setInputWidth:");
        number!(height, "inputHeight", "setInputHeight:");
        number!(out_width, "outputWidth", "setOutputWidth:");
        number!(out_height, "outputHeight", "setOutputHeight:");
        number!(color_format, "colorTextureFormat", "setColorTextureFormat:");
        number!(
            output_format,
            "outputTextureFormat",
            "setOutputTextureFormat:"
        );
        retained!(e, color, "colorTexture", "setColorTexture:");
        retained!(e, output, "outputTexture", "setOutputTexture:");
        retained!(e, fence, "fence", "setFence:");
        if matches!(kind, Spatial | Temporal) {
            property!(
                e,
                content_width,
                "inputContentWidth",
                "setInputContentWidth:",
                u64,
                c"Q16@0:8",
                c"v24@0:8Q16"
            );
            property!(
                e,
                content_height,
                "inputContentHeight",
                "setInputContentHeight:",
                u64,
                c"Q16@0:8",
                c"v24@0:8Q16"
            );
        }
        if kind == Spatial {
            property!(
                d,
                mode,
                "colorProcessingMode",
                "setColorProcessingMode:",
                i64,
                c"q16@0:8",
                c"v24@0:8q16",
                e
            );
            methods!(d, {
                "newSpatialScalerWithDevice:" => new_effect, c"@24@0:8@16";
                "newSpatialScalerWithDevice:compiler:" => new_metal4, c"@32@0:8@16@24";
            });
            continue;
        }
        number!(depth_format, "depthTextureFormat", "setDepthTextureFormat:");
        number!(
            motion_format,
            "motionTextureFormat",
            "setMotionTextureFormat:"
        );
        retained!(e, depth, "depthTexture", "setDepthTexture:");
        retained!(e, motion, "motionTexture", "setMotionTexture:");
        methods!(e, {
            "depthTextureUsage" => read_usage, c"Q16@0:8";
            "motionTextureUsage" => read_usage, c"Q16@0:8";
        });
        float!(scale_x, "motionVectorScaleX", "setMotionVectorScaleX:");
        float!(scale_y, "motionVectorScaleY", "setMotionVectorScaleY:");
        float!(jitter_x, "jitterOffsetX", "setJitterOffsetX:");
        float!(jitter_y, "jitterOffsetY", "setJitterOffsetY:");
        flag!(e, reversed, "isDepthReversed", "setDepthReversed:");
        if kind == Temporal {
            flag!(e, reset, "reset", "setReset:");
        } else {
            flag!(e, reset, "shouldResetHistory", "setShouldResetHistory:");
        }
        if kind == Interpolated {
            methods!(d, {
                "newFrameInterpolatorWithDevice:" => new_effect, c"@24@0:8@16";
                "newFrameInterpolatorWithDevice:compiler:" => new_metal4, c"@32@0:8@16@24";
            });
            number!(ui_format, "uiTextureFormat", "setUITextureFormat:");
            retained!(d, scaler, "scaler", "setScaler:");
            retained!(e, previous, "prevColorTexture", "setPrevColorTexture:");
            retained!(e, ui, "uiTexture", "setUITexture:");
            methods!(e, { "uiTextureUsage" => read_usage, c"Q16@0:8"; });
            flag!(
                e,
                composited,
                "isUITextureComposited",
                "setIsUITextureComposited:"
            );
            float!(delta_time, "deltaTime", "setDeltaTime:");
            float!(near, "nearPlane", "setNearPlane:");
            float!(far, "farPlane", "setFarPlane:");
            float!(fov, "fieldOfView", "setFieldOfView:");
            float!(aspect, "aspectRatio", "setAspectRatio:");
            continue;
        }
        methods!(d.metaclass(), {
            "supportedInputContentMinScaleForDevice:" => min_scale, c"f24@0:8@16";
            "supportedInputContentMaxScaleForDevice:" => max_scale, c"f24@0:8@16";
        });
        flag!(
            d,
            auto_exposure,
            "isAutoExposureEnabled",
            "setAutoExposureEnabled:"
        );
        flag!(
            d,
            synchronous,
            "requiresSynchronousInitialization",
            "setRequiresSynchronousInitialization:"
        );
        flag!(
            d,
            reactive_enabled,
            "isReactiveMaskTextureEnabled",
            "setReactiveMaskTextureEnabled:"
        );
        number!(
            reactive_format,
            "reactiveMaskTextureFormat",
            "setReactiveMaskTextureFormat:"
        );
        retained!(
            e,
            reactive,
            "reactiveMaskTexture",
            "setReactiveMaskTexture:"
        );
        methods!(e, { "reactiveTextureUsage" => read_usage, c"Q16@0:8"; });
        retained!(e, exposure, "exposureTexture", "setExposureTexture:");
        float!(pre_exposure, "preExposure", "setPreExposure:");
        if kind == Temporal {
            methods!(d, {
                "newTemporalScalerWithDevice:" => new_effect, c"@24@0:8@16";
                "newTemporalScalerWithDevice:compiler:" => new_metal4, c"@32@0:8@16@24";
            });
            flag!(
                d,
                dynamic,
                "isInputContentPropertiesEnabled",
                "setInputContentPropertiesEnabled:"
            );
            property!(
                d,
                min_scale,
                "inputContentMinScale",
                "setInputContentMinScale:",
                f32,
                c"f16@0:8",
                c"v20@0:8f16",
                e
            );
            property!(
                d,
                max_scale,
                "inputContentMaxScale",
                "setInputContentMaxScale:",
                f32,
                c"f16@0:8",
                c"v20@0:8f16",
                e
            );
            continue;
        }
        methods!(d, {
            "newTemporalDenoisedScalerWithDevice:" => new_effect, c"@24@0:8@16";
            "newTemporalDenoisedScalerWithDevice:compiler:" => new_metal4, c"@32@0:8@16@24";
        });
        methods!(e, {
            "inputContentMinScale" => fixed_scale, c"f16@0:8";
            "inputContentMaxScale" => fixed_scale, c"f16@0:8";
            "diffuseAlbedoTextureUsage" => read_usage, c"Q16@0:8";
            "specularAlbedoTextureUsage" => read_usage, c"Q16@0:8";
            "normalTextureUsage" => read_usage, c"Q16@0:8";
            "roughnessTextureUsage" => read_usage, c"Q16@0:8";
            "specularHitDistanceTextureUsage" => read_usage, c"Q16@0:8";
            "denoiseStrengthMaskTextureUsage" => read_usage, c"Q16@0:8";
            "transparencyOverlayTextureUsage" => read_usage, c"Q16@0:8";
        });
        number!(
            diffuse_format,
            "diffuseAlbedoTextureFormat",
            "setDiffuseAlbedoTextureFormat:"
        );
        number!(
            specular_format,
            "specularAlbedoTextureFormat",
            "setSpecularAlbedoTextureFormat:"
        );
        number!(
            normal_format,
            "normalTextureFormat",
            "setNormalTextureFormat:"
        );
        number!(
            roughness_format,
            "roughnessTextureFormat",
            "setRoughnessTextureFormat:"
        );
        number!(
            distance_format,
            "specularHitDistanceTextureFormat",
            "setSpecularHitDistanceTextureFormat:"
        );
        number!(
            strength_format,
            "denoiseStrengthMaskTextureFormat",
            "setDenoiseStrengthMaskTextureFormat:"
        );
        number!(
            overlay_format,
            "transparencyOverlayTextureFormat",
            "setTransparencyOverlayTextureFormat:"
        );
        flag!(
            d,
            distance_enabled,
            "isSpecularHitDistanceTextureEnabled",
            "setSpecularHitDistanceTextureEnabled:"
        );
        flag!(
            d,
            strength_enabled,
            "isDenoiseStrengthMaskTextureEnabled",
            "setDenoiseStrengthMaskTextureEnabled:"
        );
        flag!(
            d,
            overlay_enabled,
            "isTransparencyOverlayTextureEnabled",
            "setTransparencyOverlayTextureEnabled:"
        );
        retained!(
            e,
            diffuse,
            "diffuseAlbedoTexture",
            "setDiffuseAlbedoTexture:"
        );
        retained!(
            e,
            specular,
            "specularAlbedoTexture",
            "setSpecularAlbedoTexture:"
        );
        retained!(e, normal, "normalTexture", "setNormalTexture:");
        retained!(e, roughness, "roughnessTexture", "setRoughnessTexture:");
        retained!(
            e,
            distance,
            "specularHitDistanceTexture",
            "setSpecularHitDistanceTexture:"
        );
        retained!(
            e,
            strength,
            "denoiseStrengthMaskTexture",
            "setDenoiseStrengthMaskTexture:"
        );
        retained!(
            e,
            overlay,
            "transparencyOverlayTexture",
            "setTransparencyOverlayTexture:"
        );
        // Spell each SIMD column as four floats for the guest ABI decoder.
        property!(
            e,
            world_to_view,
            "worldToViewMatrix",
            "setWorldToViewMatrix:",
            Matrix,
            c"{simd_float4x4=[4[4f]]}16@0:8",
            c"v80@0:8{simd_float4x4=[4[4f]]}16"
        );
        property!(
            e,
            view_to_clip,
            "viewToClipMatrix",
            "setViewToClipMatrix:",
            Matrix,
            c"{simd_float4x4=[4[4f]]}16@0:8",
            c"v80@0:8{simd_float4x4=[4[4f]]}16"
        );
    }
}

#[cfg(test)]
pub(crate) unsafe fn used_dlss(effect: Id) -> bool {
    // SAFETY: the test holds a scaler through GPU completion.
    let effect = unsafe { object::body_ref::<Effect>(effect) };
    effect
        .state
        .as_ref()
        .is_some_and(|s| s.previous_depth.is_some() && !s.failed)
}

unsafe extern "C" fn fixed_scale(receiver: Id, _: Sel) -> f32 {
    // SAFETY: denoised scalers have a single scale.
    unsafe { object::body_ref::<Effect>(receiver) }
        .props
        .min_scale
}
