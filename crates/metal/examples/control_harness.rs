//! A window that renders through `CAMetalLayer` and prints the input it is
//! sent, to try `ROSEMARY_CONTROL_SOCKET` without a guest. Each frame is one
//! solid colour whose green and blue count frames. `HARNESS_SIZE=WxH` sizes
//! it, and `HARNESS_FRAME_MS` sets the time between frames. L locks the pointer
//! and frees it. Before each comes a scene of the same size whose camera
//! stands at x = the frame's number.

use std::ptr;

use foundation::geometry::{NSPoint, NSRect, NSSize};
use objc::object::Id;
use objc::sel::Sel;

const TITLED: usize = 1;
const RESIZABLE: usize = 1 << 3;
const LOAD_CLEAR: u64 = 2;
const STORE: u64 = 1;
const DEPTH32_FLOAT: u64 = 252;
const BGRA8_UNORM: u64 = 80;
const RENDER_TARGET: u64 = 4;
const PRIVATE: u64 = 2;
const CAMERA_FLOATS: usize = 48;
const NEAR: f32 = 0.1;
const KEY_DOWN: u64 = 10;
const L_KEY: u16 = 37;

#[repr(C)]
#[derive(Clone, Copy)]
struct ClearColor([f64; 4]);

/// A camera at (x, 5, -7) looking down -z with a 90 degree view, as the late
/// warp recognizes one.
fn camera(x: f32, aspect: f32) -> [f32; CAMERA_FLOATS] {
    let mut floats = [0.0; CAMERA_FLOATS];
    let position = [x, 5.0, -7.0];
    floats[0] = 1.0 / aspect;
    floats[5] = 1.0;
    floats[11] = NEAR;
    floats[14] = -1.0;
    floats[15] = position[2];
    floats[32] = 1.0;
    floats[37] = 1.0;
    floats[42] = 1.0;
    floats[44..47].copy_from_slice(&position);
    floats[47] = 1.0;
    floats
}

macro_rules! send {
    ($receiver:expr, $selector:literal $(, $argument:expr => $kind:ty)* ; $result:ty) => {{
        // SAFETY: each call below names the method's own signature.
        unsafe {
            let call: unsafe extern "C" fn(Id, Sel $(, $kind)*) -> $result =
                std::mem::transmute(objc::msg::entry());
            call($receiver, objc::sel::get($selector) $(, $argument)*)
        }
    }};
}

fn class(name: &std::ffi::CStr) -> Id {
    objc::class::ptr(objc::class::lookup(name).expect("a class")) as Id
}

fn setting(name: &str, default: (f64, f64)) -> (f64, f64) {
    std::env::var(name)
        .ok()
        .and_then(|value| {
            let (a, b) = value.split_once('x')?;
            Some((a.parse().ok()?, b.parse().ok()?))
        })
        .unwrap_or(default)
}

fn main() {
    metal::bootstrap();
    let _pool = objc::arc::pool_push();
    let (width, height) = setting("HARNESS_SIZE", (800.0, 500.0));
    let pause: u64 = std::env::var("HARNESS_FRAME_MS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(4);
    let rect = NSRect {
        origin: NSPoint { x: 0.0, y: 0.0 },
        size: NSSize { width, height },
    };
    let window = objc::object::create_instance(
        objc::class::lookup(c"NSWindow").expect("NSWindow"),
        appkit::window::INSTANCE_SIZE,
    );
    let window = send!(window, "initWithContentRect:styleMask:backing:defer:",
        rect => NSRect, TITLED | RESIZABLE => usize, 0 => usize, 0 => u8; Id);
    let view = objc::object::create_instance(objc::class::lookup(c"NSView").expect("NSView"), 0);
    let view = send!(view, "initWithFrame:", rect => NSRect; Id);
    send!(window, "setContentView:", view => Id; ());
    send!(window, "setAcceptsMouseMovedEvents:", 1 => u8; ());
    let layer = send!(class(c"CAMetalLayer"), "layer"; Id);
    send!(view, "setLayer:", layer => Id; ());
    // SAFETY: no arguments.
    let device = unsafe { metal::MTLCreateSystemDefaultDevice() };
    assert!(!device.is_null(), "a Metal device");
    send!(layer, "setDevice:", device => Id; ());
    send!(window, "makeKeyAndOrderFront:", ptr::null_mut() => Id; ());
    let queue = send!(device, "newCommandQueue"; Id);

    let texture = |format: u64| {
        let descriptor = send!(class(c"MTLTextureDescriptor"),
            "texture2DDescriptorWithPixelFormat:width:height:mipmapped:",
            format => u64, width as u64 => u64, height as u64 => u64, 0 => u8; Id);
        send!(descriptor, "setUsage:", RENDER_TARGET => u64; ());
        send!(descriptor, "setStorageMode:", PRIVATE => u64; ());
        send!(device, "newTextureWithDescriptor:", descriptor => Id; Id)
    };
    let (scene_color, scene_depth) = (texture(BGRA8_UNORM), texture(DEPTH32_FLOAT));

    let app = send!(class(c"NSApplication"), "sharedApplication"; Id);
    let mut frame: u32 = 0;
    let mut locked = false;
    loop {
        let pool = objc::arc::pool_push();
        appkit::event::pump(ptr::null_mut());
        loop {
            let event = send!(app,
                "nextEventMatchingMask:untilDate:inMode:dequeue:",
                u64::MAX => u64, ptr::null_mut() => Id, ptr::null_mut() => Id, 1 => u8; Id);
            if event.is_null() {
                break;
            }
            let kind = send!(event, "type"; u64);
            let at = send!(event, "locationInWindow"; NSPoint);
            let (code, dx, dy) = match kind {
                10..=12 => (send!(event, "keyCode"; u16), 0.0, 0.0),
                1..=7 | 25..=27 => (0, send!(event, "deltaX"; f64), send!(event, "deltaY"; f64)),
                _ => (0, 0.0, 0.0),
            };
            if kind == KEY_DOWN && code == L_KEY {
                locked = !locked;
                // SAFETY: no pointers.
                unsafe {
                    appkit::screen::CGAssociateMouseAndMouseCursorPosition(u32::from(!locked))
                };
            }
            println!(
                "event type={kind} code={code} at={:.1},{:.1} delta={dx:.1},{dy:.1}",
                at.x, at.y
            );
        }
        let size = send!(layer, "drawableSize"; NSSize);
        if size.width != width || size.height != height {
            send!(layer, "setDrawableSize:", NSSize { width, height } => NSSize; ());
        }
        let drawable = send!(layer, "nextDrawable"; Id);
        if !drawable.is_null() {
            frame += 1;
            let pass = send!(class(c"MTLRenderPassDescriptor"), "renderPassDescriptor"; Id);
            let colors = send!(pass, "colorAttachments"; Id);
            let color = send!(colors, "objectAtIndexedSubscript:", 0 => u64; Id);
            let byte = |value: u32| f64::from(value & 0xff) / 255.0;
            let texture = send!(drawable, "texture"; Id);
            send!(color, "setTexture:", texture => Id; ());
            send!(color, "setLoadAction:", LOAD_CLEAR => u64; ());
            send!(color, "setStoreAction:", STORE => u64; ());
            send!(color, "setClearColor:",
                ClearColor([1.0, byte(frame >> 8), byte(frame), 1.0]) => ClearColor; ());
            let command = send!(queue, "commandBuffer"; Id);
            let constants = camera(frame as f32, (width / height) as f32);
            let constants = send!(device, "newBufferWithBytes:length:options:",
                constants.as_ptr().cast() => *const std::ffi::c_void,
                size_of_val(&constants) as u64 => u64, 0 => u64; Id);
            let scene = send!(class(c"MTLRenderPassDescriptor"), "renderPassDescriptor"; Id);
            let colors = send!(scene, "colorAttachments"; Id);
            let attachment = send!(colors, "objectAtIndexedSubscript:", 0 => u64; Id);
            for (attachment, texture) in [
                (attachment, scene_color),
                (send!(scene, "depthAttachment"; Id), scene_depth),
            ] {
                send!(attachment, "setTexture:", texture => Id; ());
                send!(attachment, "setLoadAction:", LOAD_CLEAR => u64; ());
                send!(attachment, "setStoreAction:", STORE => u64; ());
            }
            let encoder = send!(command, "renderCommandEncoderWithDescriptor:", scene => Id; Id);
            send!(encoder, "setVertexBuffer:offset:atIndex:",
                constants => Id, 0 => u64, 0 => u64; ());
            send!(encoder, "endEncoding"; ());
            send!(constants, "release"; ());
            let encoder = send!(command, "renderCommandEncoderWithDescriptor:", pass => Id; Id);
            send!(encoder, "endEncoding"; ());
            send!(command, "presentDrawable:", drawable => Id; ());
            send!(command, "commit"; ());
        }
        objc::arc::pool_pop(pool);
        std::thread::sleep(std::time::Duration::from_millis(pause));
    }
}
