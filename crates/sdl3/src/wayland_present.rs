//! A Wayland sub-surface of Rosemary's own for a window's Vulkan presents.
//!
//! On SDL's own surface a present must not be split by an SDL commit, so presents and
//! the event pump shared one lock, and input waited out every present that blocked for a
//! refresh slot. SDL never commits this child, so its presents need no lock. A
//! sub-surface shows only while its parent has content, hence the parent's transparent
//! buffer, committed here as the window is shown and resized.

use crate::wayland_mask::{DESTROY, Proxy, client};
use crate::{Window, video};
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::Mutex;

#[repr(C)]
struct Message {
    name: *const c_char,
    signature: *const c_char,
    types: *const *const Interface,
}

#[repr(C)]
struct Interface {
    name: *const c_char,
    version: c_int,
    method_count: c_int,
    methods: *const Message,
    event_count: c_int,
    events: *const Message,
}

#[repr(transparent)]
struct Types<const N: usize>([*const Interface; N]);

unsafe impl Sync for Message {}
unsafe impl Sync for Interface {}
unsafe impl<const N: usize> Sync for Types<N> {}

const NO_TYPES: *const *const Interface = std::ptr::null();

static VIEWPORTER_INTERFACE: Interface = Interface {
    name: c"wp_viewporter".as_ptr(),
    version: 1,
    method_count: 2,
    methods: (&raw const VIEWPORTER_REQUESTS).cast(),
    event_count: 0,
    events: std::ptr::null(),
};
static VIEWPORTER_REQUESTS: [Message; 2] = [
    Message {
        name: c"destroy".as_ptr(),
        signature: c"".as_ptr(),
        types: NO_TYPES,
    },
    Message {
        name: c"get_viewport".as_ptr(),
        signature: c"no".as_ptr(),
        types: (&raw const GET_VIEWPORT_TYPES).cast(),
    },
];
// The second type is wl_surface's; an untyped object argument is accepted for it.
static GET_VIEWPORT_TYPES: Types<2> = Types([&raw const VIEWPORT_INTERFACE, std::ptr::null()]);
static VIEWPORT_INTERFACE: Interface = Interface {
    name: c"wp_viewport".as_ptr(),
    version: 1,
    method_count: 3,
    methods: (&raw const VIEWPORT_REQUESTS).cast(),
    event_count: 0,
    events: std::ptr::null(),
};
static VIEWPORT_REQUESTS: [Message; 3] = [
    Message {
        name: c"destroy".as_ptr(),
        signature: c"".as_ptr(),
        types: NO_TYPES,
    },
    Message {
        name: c"set_source".as_ptr(),
        signature: c"ffff".as_ptr(),
        types: NO_TYPES,
    },
    Message {
        name: c"set_destination".as_ptr(),
        signature: c"ii".as_ptr(),
        types: NO_TYPES,
    },
];

// Request opcodes, as each interface's XML numbers them.
const COMPOSITOR_CREATE_SURFACE: u32 = 0;
const COMPOSITOR_CREATE_REGION: u32 = 1;
const SUBCOMPOSITOR_GET_SUBSURFACE: u32 = 1;
const SUBSURFACE_SET_POSITION: u32 = 1;
const SUBSURFACE_SET_DESYNC: u32 = 5;
const SURFACE_ATTACH: u32 = 1;
const SURFACE_DAMAGE: u32 = 2;
const SURFACE_SET_OPAQUE_REGION: u32 = 4;
const SURFACE_SET_INPUT_REGION: u32 = 5;
const SURFACE_COMMIT: u32 = 6;
const REGION_ADD: u32 = 1;
const SHM_CREATE_POOL: u32 = 0;
const POOL_CREATE_BUFFER: u32 = 0;
const VIEWPORTER_GET_VIEWPORT: u32 = 1;
const VIEWPORT_SET_DESTINATION: u32 = 2;
const SHM_FORMAT_ARGB8888: u32 = 0;

#[derive(Default)]
struct Globals {
    compositor: u32,
    shm: u32,
    subcompositor: u32,
    viewporter: u32,
}

#[repr(C)]
struct RegistryListener {
    global: unsafe extern "C" fn(*mut c_void, Proxy, u32, *const c_char, u32),
    global_remove: unsafe extern "C" fn(*mut c_void, Proxy, u32),
}

unsafe extern "C" fn global(
    data: *mut c_void,
    _: Proxy,
    name: u32,
    interface: *const c_char,
    _: u32,
) {
    if data.is_null() || interface.is_null() {
        return;
    }
    // SAFETY: `data` is the `Globals` the registry listener was added with.
    let globals = unsafe { &mut *data.cast::<Globals>() };
    // SAFETY: libwayland passes a NUL-terminated interface name.
    match unsafe { CStr::from_ptr(interface) }.to_bytes() {
        b"wl_compositor" => globals.compositor = name,
        b"wl_shm" => globals.shm = name,
        b"wl_subcompositor" => globals.subcompositor = name,
        b"wp_viewporter" => globals.viewporter = name,
        _ => {}
    }
}

unsafe extern "C" fn global_remove(_: *mut c_void, _: Proxy, _: u32) {}

static REGISTRY_LISTENER: RegistryListener = RegistryListener {
    global,
    global_remove,
};

/// The globals this module binds, on an event queue of its own.
#[derive(Clone, Copy)]
struct Runtime {
    display: usize,
    queue: usize,
    compositor: usize,
    shm: usize,
    subcompositor: usize,
    viewporter: usize,
}

impl Runtime {
    unsafe fn bind(display: Proxy) -> Option<Self> {
        let c = client()?;
        // SAFETY: every call below is libwayland's own, on proxies it handed out.
        unsafe {
            let queue = (c.create_queue)(display);
            if queue.is_null() {
                return None;
            }
            let wrapper = (c.create_wrapper)(display);
            if wrapper.is_null() {
                (c.queue_destroy)(queue);
                return None;
            }
            (c.set_queue)(wrapper, queue);
            let registry = (c.marshal)(
                wrapper,
                1,
                c.registry as *const c_void,
                1,
                0,
                std::ptr::null_mut::<c_void>(),
            );
            (c.wrapper_destroy)(wrapper);
            if registry.is_null() {
                (c.queue_destroy)(queue);
                return None;
            }
            let mut globals = Globals::default();
            let listened = (c.add_listener)(
                registry,
                (&raw const REGISTRY_LISTENER).cast(),
                (&raw mut globals).cast(),
            ) == 0;
            let found = listened
                && (c.roundtrip_queue)(display, queue) >= 0
                && globals.compositor != 0
                && globals.shm != 0
                && globals.subcompositor != 0
                && globals.viewporter != 0;
            if !found {
                (c.proxy_destroy)(registry);
                (c.queue_destroy)(queue);
                return None;
            }
            let bind = |name: u32, interface: *const c_void| {
                let interface_name = *(interface as *const *const c_char);
                (c.marshal)(
                    registry,
                    0,
                    interface,
                    1,
                    0,
                    name,
                    interface_name,
                    1u32,
                    std::ptr::null_mut::<c_void>(),
                )
            };
            let compositor = bind(globals.compositor, c.compositor as *const c_void);
            let shm = bind(globals.shm, c.shm as *const c_void);
            let subcompositor = bind(globals.subcompositor, c.subcompositor as *const c_void);
            let viewporter = bind(globals.viewporter, (&raw const VIEWPORTER_INTERFACE).cast());
            (c.proxy_destroy)(registry);
            if compositor.is_null()
                || shm.is_null()
                || subcompositor.is_null()
                || viewporter.is_null()
            {
                return None;
            }
            Some(Self {
                display: display as usize,
                queue: queue as usize,
                compositor: compositor as usize,
                shm: shm as usize,
                subcompositor: subcompositor as usize,
                viewporter: viewporter as usize,
            })
        }
    }
}

/// One window's present surface.
struct Present {
    display: usize,
    parent: usize,
    surface: usize,
    subsurface: usize,
    viewport: usize,
    /// The transparent buffer on SDL's surface, and the size it was made for.
    parent_buffer: usize,
    /// Whether every pixel presented is solid; see [`set_opaque`].
    opaque: bool,
    /// The logical and pixel size, and `opaque`, last applied while the window is shown.
    applied: Option<((i32, i32), (i32, i32), bool)>,
    /// The Vulkan surface made on it, which owns it.
    vulkan: u64,
    /// SDL's `xdg_toplevel`, whose configures commit the parent.
    toplevel: usize,
    /// Whether a frame has been presented. The parent gets its placeholder only then,
    /// so the window is not mapped empty and seen through before the first frame.
    framed: bool,
}

/// Presents that have not shown their first frame, so [`presented`] costs nothing after.
static UNFRAMED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[derive(Default)]
struct State {
    runtime: Option<Runtime>,
    presents: HashMap<usize, Present>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Makes a present surface for `window` and returns the Wayland display and surface to
/// make a Vulkan surface on, or `None` to keep SDL's own. Video thread only.
pub(crate) fn create(window: Window) -> Option<(*mut c_void, *mut c_void)> {
    if !video::is_video_thread() {
        return None;
    }
    let (display, parent) = video::wayland_surface(window)?;
    let c = client()?;
    let mut locked = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = locked.get_or_insert_with(State::default);
    if state.presents.contains_key(&(window as usize)) {
        return None;
    }
    if state.runtime.is_none() {
        // SAFETY: `display` is SDL's live wl_display.
        state.runtime = unsafe { Runtime::bind(display) };
    }
    let rt = *state.runtime.as_ref()?;
    if rt.display != display as usize {
        return None;
    }
    // Never hold this module's lock while waiting for the commit lock.
    drop(locked);
    let _commits = crate::compositor::guard();
    // SAFETY: libwayland requests on proxies this module bound, and SDL's live surface.
    let present = unsafe {
        let surface = (c.marshal)(
            rt.compositor as Proxy,
            COMPOSITOR_CREATE_SURFACE,
            c.surface as *const c_void,
            1,
            0,
            std::ptr::null_mut::<c_void>(),
        );
        if surface.is_null() {
            return None;
        }
        let subsurface = (c.marshal)(
            rt.subcompositor as Proxy,
            SUBCOMPOSITOR_GET_SUBSURFACE,
            c.subsurface as *const c_void,
            1,
            0,
            std::ptr::null_mut::<c_void>(),
            surface,
            parent,
        );
        let viewport = (c.marshal)(
            rt.viewporter as Proxy,
            VIEWPORTER_GET_VIEWPORT,
            (&raw const VIEWPORT_INTERFACE).cast(),
            1,
            0,
            std::ptr::null_mut::<c_void>(),
            surface,
        );
        let region = (c.marshal)(
            rt.compositor as Proxy,
            COMPOSITOR_CREATE_REGION,
            c.region as *const c_void,
            1,
            0,
            std::ptr::null_mut::<c_void>(),
        );
        if subsurface.is_null() || viewport.is_null() || region.is_null() {
            for proxy in [viewport, subsurface, surface] {
                if !proxy.is_null() {
                    (c.marshal)(proxy, 0, std::ptr::null(), 1, DESTROY);
                }
            }
            if !region.is_null() {
                (c.marshal)(region, 0, std::ptr::null(), 1, DESTROY);
            }
            return None;
        }
        (c.marshal)(
            subsurface,
            SUBSURFACE_SET_POSITION,
            std::ptr::null(),
            1,
            0,
            0i32,
            0i32,
        );
        (c.marshal)(subsurface, SUBSURFACE_SET_DESYNC, std::ptr::null(), 1, 0);
        // An empty input region: the pointer passes through to SDL's surface.
        (c.marshal)(
            surface,
            SURFACE_SET_INPUT_REGION,
            std::ptr::null(),
            1,
            0,
            region,
        );
        (c.marshal)(region, 0, std::ptr::null(), 1, DESTROY);
        (c.marshal)(surface, SURFACE_COMMIT, std::ptr::null(), 1, 0);
        Present {
            display: display as usize,
            parent: parent as usize,
            surface: surface as usize,
            subsurface: subsurface as usize,
            viewport: viewport as usize,
            parent_buffer: 0,
            opaque: false,
            applied: None,
            vulkan: 0,
            toplevel: video::wayland_xdg(window).map_or(0, |(_, toplevel)| toplevel as usize),
            framed: false,
        }
    };
    if present.toplevel != 0 {
        // SAFETY: SDL's live toplevel; the watch forwards every event to SDL.
        unsafe { crate::wayland_frame::watch_configure(c, present.toplevel as Proxy) };
    }
    drop(_commits);
    UNFRAMED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let made = (display, present.surface as *mut c_void);
    STATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(State::default)
        .presents
        .insert(window as usize, present);
    service_window(window);
    Some(made)
}

/// Records the Vulkan surface made on `window`'s present surface, which then lives and
/// dies with it.
pub(crate) fn adopt(window: Window, vulkan: u64) {
    let mut locked = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(present) = locked
        .as_mut()
        .and_then(|state| state.presents.get_mut(&(window as usize)))
    {
        present.vulkan = vulkan;
    }
}

/// Undoes [`create`] when no Vulkan surface could be made on the result.
pub(crate) fn abandon(window: Window) {
    let removed = STATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|state| state.presents.remove(&(window as usize)));
    if let Some(present) = removed {
        destroy(present);
    }
}

/// Destroys the present surface a destroyed Vulkan surface was made on.
pub(crate) fn forget_vulkan(vulkan: u64) {
    let removed = {
        let mut locked = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(state) = locked.as_mut() else {
            return;
        };
        let key = state
            .presents
            .iter()
            .find(|(_, present)| present.vulkan == vulkan && vulkan != 0)
            .map(|(key, _)| *key);
        key.and_then(|key| state.presents.remove(&key))
    };
    if let Some(present) = removed {
        destroy(present);
    }
}

/// Whether `window` presents to a surface of Rosemary's own, so that its presents
/// need no commit lock.
pub fn owns(window: Window) -> bool {
    STATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|state| state.presents.contains_key(&(window as usize)))
}

/// Keeps every present surface's size, and its parent's buffer, in step with its window.
/// Called from the event pump, on the video thread.
/// A frame was presented to `window`: from now on its parent carries the placeholder
/// that maps the window. Called from the presenting thread; the next service does it.
pub fn presented(window: Window) {
    if UNFRAMED.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return;
    }
    let mut locked = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(present) = locked
        .as_mut()
        .and_then(|state| state.presents.get_mut(&(window as usize)))
        && !present.framed
    {
        present.framed = true;
        UNFRAMED.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Whether every pixel `window` presents is solid. The desktop then has nothing behind it to
/// draw or blend, and may show the picture as it is. The next service applies it; returns
/// whether the desktop treats the window as solid already, whatever its alpha.
pub fn set_opaque(window: Window, opaque: bool) -> bool {
    let mut locked = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(present) = locked
        .as_mut()
        .and_then(|state| state.presents.get_mut(&(window as usize)))
    else {
        return false;
    };
    present.opaque = opaque;
    opaque && present.applied.is_some_and(|(_, _, applied)| applied)
}

/// SDL acknowledged a configure of `toplevel`. SDL applies a new size only in the frame
/// callback that follows a commit of its surface, and with frames presented elsewhere
/// nothing else commits it: without this, a window un-maximized by the desktop kept its
/// maximized size. The caller holds the commit lock.
pub(crate) fn configured(toplevel: usize) {
    let Some(c) = client() else {
        return;
    };
    let parents: Vec<usize> = STATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|state| {
            state
                .presents
                .values()
                .filter(|present| present.toplevel == toplevel && present.parent_buffer != 0)
                .map(|present| present.parent)
                .collect()
        })
        .unwrap_or_default();
    for parent in parents {
        // SAFETY: SDL's live surface, which already holds this module's placeholder.
        unsafe { (c.marshal)(parent as Proxy, SURFACE_COMMIT, std::ptr::null(), 1, 0) };
    }
}

pub fn service() {
    if !video::is_video_thread() {
        return;
    }
    let windows: Vec<usize> = STATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|state| state.presents.keys().copied().collect())
        .unwrap_or_default();
    for window in windows {
        service_window(window as Window);
    }
}

fn service_window(window: Window) {
    let Some(c) = client() else {
        return;
    };
    // Shown windows only: a buffer on a surface whose role has not been configured yet,
    // or was taken away by hiding it, is a protocol error.
    let shown = video::window_flags(window) & video::flags::HIDDEN == 0;
    let sizes = video::window_size(window).zip(video::window_size_in_pixels(window));
    let (rt, viewport, child, parent, display, old_buffer, logical, pixels, opaque) = {
        let mut locked = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(state) = locked.as_mut() else {
            return;
        };
        let Some(rt) = state.runtime else {
            return;
        };
        let Some(present) = state.presents.get_mut(&(window as usize)) else {
            return;
        };
        if !present.framed {
            return;
        }
        if !shown {
            present.applied = None;
            return;
        }
        let Some((logical, pixels)) = sizes else {
            return;
        };
        let valid = logical.0 > 0 && logical.1 > 0 && pixels.0 > 0 && pixels.1 > 0;
        if !valid || present.applied == Some((logical, pixels, present.opaque)) {
            return;
        }
        (
            rt,
            present.viewport,
            present.surface,
            present.parent,
            present.display,
            present.parent_buffer,
            logical,
            pixels,
            present.opaque,
        )
    };
    // SAFETY: requests on this module's live proxies.
    let Some(buffer) = (unsafe { transparent_buffer(&rt, pixels) }) else {
        return;
    };
    {
        let _commits = crate::compositor::guard();
        // SAFETY: requests on this module's live proxies and SDL's live surface.
        unsafe {
            // Committed at once, not left to the child's next present: while the desktop
            // resizes the window nothing is presented, and the child would hold the
            // window at its old size, which the desktop then puts it back to. The last
            // frame is stretched to the new size meanwhile.
            (c.marshal)(
                viewport as Proxy,
                VIEWPORT_SET_DESTINATION,
                std::ptr::null(),
                1,
                0,
                logical.0,
                logical.1,
            );
            set_opaque_region(&rt, child as Proxy, opaque.then_some(logical));
            (c.marshal)(child as Proxy, SURFACE_COMMIT, std::ptr::null(), 1, 0);
            (c.marshal)(
                parent as Proxy,
                SURFACE_ATTACH,
                std::ptr::null(),
                1,
                0,
                buffer,
                0i32,
                0i32,
            );
            (c.marshal)(
                parent as Proxy,
                SURFACE_DAMAGE,
                std::ptr::null(),
                1,
                0,
                0i32,
                0i32,
                i32::MAX,
                i32::MAX,
            );
            (c.marshal)(parent as Proxy, SURFACE_COMMIT, std::ptr::null(), 1, 0);
            if old_buffer != 0 {
                (c.marshal)(old_buffer as Proxy, 0, std::ptr::null(), 1, DESTROY);
            }
            (c.dispatch_queue_pending)(display as Proxy, rt.queue as *mut c_void);
            (c.flush)(display as Proxy);
        }
    }
    let mut locked = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(present) = locked
        .as_mut()
        .and_then(|state| state.presents.get_mut(&(window as usize)))
    {
        present.parent_buffer = buffer as usize;
        present.applied = Some((logical, pixels, opaque));
    }
}

/// Tell the desktop `surface` is solid over `size`, or nowhere. The next commit applies it.
unsafe fn set_opaque_region(rt: &Runtime, surface: Proxy, size: Option<(i32, i32)>) {
    let Some(c) = client() else {
        return;
    };
    // SAFETY: requests on the caller's live proxies; the surface keeps a copy of the region.
    unsafe {
        let region = (c.marshal)(
            rt.compositor as Proxy,
            COMPOSITOR_CREATE_REGION,
            c.region as *const c_void,
            1,
            0,
            std::ptr::null_mut::<c_void>(),
        );
        if region.is_null() {
            return;
        }
        if let Some((width, height)) = size {
            (c.marshal)(
                region,
                REGION_ADD,
                std::ptr::null(),
                1,
                0,
                0i32,
                0i32,
                width,
                height,
            );
        }
        (c.marshal)(
            surface,
            SURFACE_SET_OPAQUE_REGION,
            std::ptr::null(),
            1,
            0,
            region,
        );
        (c.marshal)(region, 0, std::ptr::null(), 1, DESTROY);
    }
}

/// A fully transparent ARGB buffer of `size` pixels.
unsafe fn transparent_buffer(rt: &Runtime, size: (i32, i32)) -> Option<Proxy> {
    let c = client()?;
    let bytes = usize::try_from(size.0)
        .ok()?
        .checked_mul(usize::try_from(size.1).ok()?)?
        .checked_mul(4)?;
    // SAFETY: an anonymous memfd, sized and handed to the compositor; zeroed by ftruncate,
    // which is transparent black in premultiplied ARGB.
    unsafe {
        let fd = libc::memfd_create(c"rosemary-wl-parent".as_ptr(), libc::MFD_CLOEXEC);
        if fd < 0 {
            return None;
        }
        if libc::ftruncate(fd, bytes as libc::off_t) != 0 {
            libc::close(fd);
            return None;
        }
        let pool = (c.marshal)(
            rt.shm as Proxy,
            SHM_CREATE_POOL,
            c.pool as *const c_void,
            1,
            0,
            std::ptr::null_mut::<c_void>(),
            fd,
            bytes as c_int,
        );
        libc::close(fd);
        if pool.is_null() {
            return None;
        }
        let buffer = (c.marshal)(
            pool,
            POOL_CREATE_BUFFER,
            c.buffer as *const c_void,
            1,
            0,
            std::ptr::null_mut::<c_void>(),
            0i32,
            size.0,
            size.1,
            size.0 * 4,
            SHM_FORMAT_ARGB8888,
        );
        (c.marshal)(pool, 1, std::ptr::null(), 1, DESTROY);
        (!buffer.is_null()).then_some(buffer)
    }
}

fn destroy(present: Present) {
    if !present.framed {
        UNFRAMED.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
    let Some(c) = client() else {
        return;
    };
    let _commits = crate::compositor::guard();
    // SAFETY: this module's own live proxies, destroyed once each.
    unsafe {
        for proxy in [
            present.viewport,
            present.subsurface,
            present.surface,
            present.parent_buffer,
        ] {
            if proxy != 0 {
                (c.marshal)(proxy as Proxy, 0, std::ptr::null(), 1, DESTROY);
            }
        }
        (c.flush)(present.display as Proxy);
    }
}
