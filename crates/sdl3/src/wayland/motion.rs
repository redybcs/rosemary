//! Relative pointer motion, and that a button or key went down or up, as the
//! compositor sends it, without waiting for the program to pump SDL's events.
//!
//! A second `zwp_relative_pointer_v1`, pointer and keyboard for the seat, on an
//! event queue of their own that a thread dispatches. SDL still gets and
//! delivers the same input.

use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

static MANAGER_INTERFACE: Interface = Interface {
    name: c"zwp_relative_pointer_manager_v1".as_ptr(),
    version: 1,
    method_count: 2,
    methods: (&raw const MANAGER_REQUESTS).cast(),
    event_count: 0,
    events: std::ptr::null(),
};
static MANAGER_REQUESTS: [Message; 2] = [
    Message {
        name: c"destroy".as_ptr(),
        signature: c"".as_ptr(),
        types: NO_TYPES,
    },
    Message {
        name: c"get_relative_pointer".as_ptr(),
        signature: c"no".as_ptr(),
        types: (&raw const GET_TYPES).cast(),
    },
];
static GET_TYPES: Types<2> = Types([&raw const RELATIVE_INTERFACE, std::ptr::null()]);
static RELATIVE_INTERFACE: Interface = Interface {
    name: c"zwp_relative_pointer_v1".as_ptr(),
    version: 1,
    method_count: 1,
    methods: (&raw const RELATIVE_REQUESTS).cast(),
    event_count: 1,
    events: (&raw const RELATIVE_EVENTS).cast(),
};
static RELATIVE_REQUESTS: [Message; 1] = [Message {
    name: c"destroy".as_ptr(),
    signature: c"".as_ptr(),
    types: NO_TYPES,
}];
static RELATIVE_EVENTS: [Message; 1] = [Message {
    name: c"relative_motion".as_ptr(),
    signature: c"uuffff".as_ptr(),
    types: (&raw const UNTYPED_SIX).cast(),
}];
static UNTYPED_SIX: Types<6> = Types([std::ptr::null(); 6]);

const GET_RELATIVE_POINTER: u32 = 1;
const RELATIVE_DESTROY: u32 = 0;

#[repr(C)]
struct RelativeListener {
    relative_motion: unsafe extern "C" fn(*mut c_void, Proxy, u32, u32, i32, i32, i32, i32),
}

static RELATIVE_LISTENER: RelativeListener = RelativeListener { relative_motion };
static REGISTRY_LISTENER: super::RegistryListener = super::RegistryListener {
    global,
    global_remove,
};
static SEAT_LISTENER: super::SeatListener = super::SeatListener { capabilities };

/// `wl_keyboard_listener`, as far as version 1.
#[repr(C)]
struct KeyboardListener {
    keymap: unsafe extern "C" fn(*mut c_void, Proxy, u32, i32, u32),
    enter: unsafe extern "C" fn(*mut c_void, Proxy, u32, Proxy, *mut c_void),
    leave: unsafe extern "C" fn(*mut c_void, Proxy, u32, Proxy),
    key: unsafe extern "C" fn(*mut c_void, Proxy, u32, u32, u32, u32),
    modifiers: unsafe extern "C" fn(*mut c_void, Proxy, u32, u32, u32, u32, u32),
}

static KEYBOARD_LISTENER: KeyboardListener = KeyboardListener {
    keymap,
    enter: keyboard_enter,
    leave,
    key: button_or_key,
    modifiers,
};
static POINTER_LISTENER: super::PointerListener = super::PointerListener {
    enter: pointer_enter,
    leave,
    motion: pointer_motion,
    button: button_or_key,
    axis,
};

unsafe extern "C" fn keymap(_: *mut c_void, _: Proxy, _: u32, fd: i32, _: u32) {
    // SAFETY: the descriptor comes with the event, and is this listener's.
    unsafe { libc::close(fd) };
}
unsafe extern "C" fn keyboard_enter(_: *mut c_void, _: Proxy, _: u32, _: Proxy, _: *mut c_void) {}
unsafe extern "C" fn leave(_: *mut c_void, _: Proxy, _: u32, _: Proxy) {}
unsafe extern "C" fn modifiers(_: *mut c_void, _: Proxy, _: u32, _: u32, _: u32, _: u32, _: u32) {}
unsafe extern "C" fn pointer_enter(_: *mut c_void, _: Proxy, _: u32, _: Proxy, _: i32, _: i32) {}
unsafe extern "C" fn pointer_motion(_: *mut c_void, _: Proxy, _: u32, _: i32, _: i32) {}
unsafe extern "C" fn axis(_: *mut c_void, _: Proxy, _: u32, _: u32, _: i32) {}

/// Which one, and whether down or up, is the program's business alone.
unsafe extern "C" fn button_or_key(_: *mut c_void, _: Proxy, _: u32, _: u32, _: u32, _: u32) {
    if let Some((_, pressed)) = OBSERVER.get() {
        pressed();
    }
}

/// Who is told of motion, and of a button or key going down or up.
static OBSERVER: OnceLock<(fn(f32, f32), fn())> = OnceLock::new();
static MANAGER: AtomicUsize = AtomicUsize::new(0);
/// The display and the queue, once the listener runs. Its lock is held while
/// the queue is dispatched, so whoever has dispatched it has seen every motion
/// read so far.
static QUEUE: Mutex<Option<(usize, usize)>> = Mutex::new(None);

/// Have `moved` told of every relative motion of `display`'s pointers as it
/// arrives, and `pressed` of every button or key that goes down or up in a
/// window of this program's, from a thread of its own. False when the
/// compositor cannot.
pub fn observe(display: *mut c_void, moved: fn(f32, f32), pressed: fn()) -> bool {
    let Some(client) = client() else {
        return false;
    };
    if display.is_null() || OBSERVER.set((moved, pressed)).is_err() {
        return false;
    }
    // SAFETY: SDL's live display. Each request is spelled as the header's
    // inline wrapper spells it, and every object made here is on this queue.
    let queue = unsafe {
        let queue = (client.wl_display_create_queue)(display);
        let wrapper = (client.wl_proxy_create_wrapper)(display);
        if queue.is_null() || wrapper.is_null() {
            return false;
        }
        (client.wl_proxy_set_queue)(wrapper, queue);
        let registry = (client.wl_proxy_marshal_flags)(
            wrapper,
            WL_DISPLAY_GET_REGISTRY,
            client.wl_registry_interface,
            (client.wl_proxy_get_version)(wrapper),
            0,
            std::ptr::null_mut::<c_void>(),
        );
        (client.wl_proxy_wrapper_destroy)(wrapper);
        if registry.is_null() {
            return false;
        }
        (client.wl_proxy_add_listener)(
            registry,
            (&raw const REGISTRY_LISTENER).cast(),
            std::ptr::null_mut(),
        );
        // Every global comes before the roundtrip's end, and a seat's
        // capabilities after it: the manager is known by then.
        if (client.wl_display_roundtrip_queue)(display, queue) < 0
            || MANAGER.load(Ordering::Acquire) == 0
        {
            return false;
        }
        queue
    };
    let (display, queue) = (display as usize, queue as usize);
    *QUEUE.lock().unwrap_or_else(|e| e.into_inner()) = Some((display, queue));
    std::thread::Builder::new()
        .name("pointer-motion".into())
        .spawn(move || listen(client, display, queue))
        .is_ok()
}

/// Tell the observer of every motion already read from the compositor, so it
/// knows of any that SDL has just delivered.
pub fn catch_up() {
    let queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let (Some((display, queue)), Some(client)) = (*queue, client()) {
        // SAFETY: the live display and this module's queue, which only a
        // holder of its lock dispatches.
        unsafe { (client.wl_display_dispatch_queue_pending)(display as Proxy, queue as Proxy) };
    }
}

fn listen(client: &Client, display: usize, queue: usize) {
    let (display, queue) = (display as Proxy, queue as Proxy);
    // SAFETY: SDL's display outlives the process's use of its windows.
    let fd = unsafe { (client.wl_display_get_fd)(display) };
    let ready = |timeout: c_int| {
        let mut poll = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: one writable pollfd.
        let count = unsafe { libc::poll(&mut poll, 1, timeout) };
        (count, poll.revents)
    };
    loop {
        catch_up();
        // SAFETY: as above. What the dispatch asked for has to be sent.
        unsafe { (client.wl_display_flush)(display) };
        // Sleep before announcing a read: libwayland has every other reader
        // wait for one that is announced.
        let (_, events) = ready(-1);
        if events & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL) != 0 {
            return;
        }
        // SAFETY: the announced read is made or cancelled, as libwayland asks.
        unsafe {
            if (client.wl_display_prepare_read_queue)(display, queue) != 0 {
                continue;
            }
            if ready(0).0 > 0 {
                if (client.wl_display_read_events)(display) < 0 {
                    return;
                }
            } else {
                (client.wl_display_cancel_read)(display);
            }
        }
    }
}

unsafe extern "C" fn global(
    _data: *mut c_void,
    registry: Proxy,
    name: u32,
    interface: *const c_char,
    _version: u32,
) {
    let Some(client) = client() else {
        return;
    };
    // SAFETY: libwayland passes the interface's NUL-terminated name.
    let advertised = unsafe { CStr::from_ptr(interface) };
    let wanted = if advertised == c"wl_seat" {
        client.wl_seat_interface
    } else if advertised == MANAGER_NAME {
        (&raw const MANAGER_INTERFACE).cast()
    } else {
        return;
    };
    // SAFETY: `wl_registry_bind` as the header's inline wrapper spells it; an
    // interface's first field is its name.
    unsafe {
        let bound = (client.wl_proxy_marshal_flags)(
            registry,
            WL_REGISTRY_BIND,
            wanted,
            1,
            0,
            name,
            *(wanted as *const *const c_char),
            1u32,
            std::ptr::null_mut::<c_void>(),
        );
        if bound.is_null() {
            return;
        }
        if advertised == MANAGER_NAME {
            MANAGER.store(bound as usize, Ordering::Release);
        } else {
            (client.wl_proxy_add_listener)(
                bound,
                (&raw const SEAT_LISTENER).cast(),
                std::ptr::null_mut(),
            );
        }
    }
}

const MANAGER_NAME: &CStr = c"zwp_relative_pointer_manager_v1";

unsafe extern "C" fn global_remove(_: *mut c_void, _: Proxy, _: u32) {}

/// A seat's pointer and its relative pointer, while the seat has one.
struct Listening {
    seat: usize,
    pointer: usize,
    relative: usize,
}

unsafe extern "C" fn capabilities(_: *mut c_void, seat: Proxy, capabilities: u32) {
    static LISTENING: Mutex<Vec<Listening>> = Mutex::new(Vec::new());
    let mut listening = LISTENING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(client) = client() else {
        return;
    };
    listen_to_keyboard(
        client,
        seat,
        capabilities & WL_SEAT_CAPABILITY_KEYBOARD != 0,
    );
    let known = listening.iter().position(|l| l.seat == seat as usize);
    if capabilities & WL_SEAT_CAPABILITY_POINTER == 0 {
        // The pointer may stay silent once the seat has one again.
        if let Some(gone) = known.map(|at| listening.swap_remove(at)) {
            // SAFETY: this module's proxies, on the queue being dispatched, so
            // no listener of theirs is running. A pointer of version 1 has no
            // release request.
            unsafe {
                (client.wl_proxy_marshal_flags)(
                    gone.relative as Proxy,
                    RELATIVE_DESTROY,
                    std::ptr::null(),
                    1,
                    WL_MARSHAL_FLAG_DESTROY,
                );
                (client.wl_proxy_destroy)(gone.pointer as Proxy);
            }
        }
        return;
    }
    if known.is_some() {
        return;
    }
    // SAFETY: both requests as the headers' inline wrappers spell them.
    unsafe {
        let pointer = (client.wl_proxy_marshal_flags)(
            seat,
            WL_SEAT_GET_POINTER,
            client.wl_pointer_interface,
            1,
            0,
            std::ptr::null_mut::<c_void>(),
        );
        if pointer.is_null() {
            return;
        }
        (client.wl_proxy_add_listener)(
            pointer,
            (&raw const POINTER_LISTENER).cast(),
            std::ptr::null_mut(),
        );
        let relative = (client.wl_proxy_marshal_flags)(
            MANAGER.load(Ordering::Acquire) as Proxy,
            GET_RELATIVE_POINTER,
            (&raw const RELATIVE_INTERFACE).cast(),
            1,
            0,
            std::ptr::null_mut::<c_void>(),
            pointer,
        );
        if relative.is_null() {
            (client.wl_proxy_destroy)(pointer);
            return;
        }
        (client.wl_proxy_add_listener)(
            relative,
            (&raw const RELATIVE_LISTENER).cast(),
            std::ptr::null_mut(),
        );
        listening.push(Listening {
            seat: seat as usize,
            pointer: pointer as usize,
            relative: relative as usize,
        });
    }
}

/// Hear `seat`'s keyboard while it `has` one.
fn listen_to_keyboard(client: &Client, seat: Proxy, has: bool) {
    /// Seats, and the keyboard of each.
    static KEYBOARDS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
    let mut keyboards = KEYBOARDS.lock().unwrap_or_else(|e| e.into_inner());
    let known = keyboards.iter().position(|(of, _)| *of == seat as usize);
    match (known, has) {
        (Some(at), false) => {
            let (_, keyboard) = keyboards.swap_remove(at);
            // SAFETY: as for the pointer: version 1 has no release request.
            unsafe { (client.wl_proxy_destroy)(keyboard as Proxy) };
        }
        (None, true) => {
            // SAFETY: the request as the header's inline wrapper spells it.
            let keyboard = unsafe {
                (client.wl_proxy_marshal_flags)(
                    seat,
                    WL_SEAT_GET_KEYBOARD,
                    client.wl_keyboard_interface,
                    1,
                    0,
                    std::ptr::null_mut::<c_void>(),
                )
            };
            if !keyboard.is_null() {
                // SAFETY: a fresh proxy, and version 1's whole listener.
                unsafe {
                    (client.wl_proxy_add_listener)(
                        keyboard,
                        (&raw const KEYBOARD_LISTENER).cast(),
                        std::ptr::null_mut(),
                    )
                };
                keyboards.push((seat as usize, keyboard as usize));
            }
        }
        _ => {}
    }
}

unsafe extern "C" fn relative_motion(
    _: *mut c_void,
    _: Proxy,
    _time_high: u32,
    _time_low: u32,
    _dx: i32,
    _dy: i32,
    dx: i32,
    dy: i32,
) {
    // The unaccelerated motion, which is what SDL's relative mode reports.
    if let Some((moved, _)) = OBSERVER.get() {
        moved(fixed(dx), fixed(dy));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::os::fd::IntoRawFd;
    use std::os::unix::net::UnixStream;

    static SEEN: Mutex<Vec<(f32, f32)>> = Mutex::new(Vec::new());
    static PRESSED: AtomicUsize = AtomicUsize::new(0);

    fn event(object: u32, opcode: u32, body: &[u8]) -> Vec<u8> {
        let size = 8 + body.len() as u32;
        let mut bytes = [object.to_ne_bytes(), (size << 16 | opcode).to_ne_bytes()].concat();
        bytes.extend_from_slice(body);
        bytes
    }

    fn words(words: &[i32]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_ne_bytes()).collect()
    }

    fn advertise(registry: u32, name: i32, interface: &str) -> Vec<u8> {
        let mut text = interface.as_bytes().to_vec();
        text.push(0);
        let length = text.len() as i32;
        text.resize(text.len().next_multiple_of(4), 0);
        let body = [words(&[name, length]), text, words(&[1])].concat();
        event(registry, 0, &body)
    }

    /// A compositor with one seat, which moves its pointer once asked to tell,
    /// then loses it and gets another.
    fn compositor(mut client: UnixStream) {
        let (mut registry, mut seat, mut manager) = (0, 0, 0);
        let mut unplugged = None;
        loop {
            let mut header = [0; 8];
            if client.read_exact(&mut header).is_err() {
                return;
            }
            let word = |bytes: &[u8], at: usize| {
                u32::from_ne_bytes(bytes[at * 4..at * 4 + 4].try_into().unwrap())
            };
            let (object, packed) = (word(&header, 0), word(&header, 1));
            let mut body = vec![0; (packed >> 16) as usize - 8];
            client.read_exact(&mut body).unwrap();
            let last = |body: &[u8]| word(body, body.len() / 4 - 1);
            let reply = match (object, packed & 0xffff) {
                // wl_display.sync, then wl_display.get_registry.
                (1, 0) => event(word(&body, 0), 0, &words(&[0])),
                (1, 1) => {
                    registry = word(&body, 0);
                    let seat = advertise(registry, 1, "wl_seat");
                    let manager = advertise(registry, 2, "zwp_relative_pointer_manager_v1");
                    [seat, manager].concat()
                }
                (of, 0) if of == registry && word(&body, 0) == 1 => {
                    seat = last(&body);
                    let both = WL_SEAT_CAPABILITY_POINTER | WL_SEAT_CAPABILITY_KEYBOARD;
                    event(seat, 0, &words(&[both as i32]))
                }
                // wl_seat.get_keyboard: a key goes down, and up.
                (of, 1) if of == seat => {
                    let key = |state| event(last(&body), 3, &words(&[0, 0, 30, state]));
                    [key(1), key(0)].concat()
                }
                (of, 0) if of == registry => {
                    manager = last(&body);
                    continue;
                }
                (of, 1) if of == manager => {
                    let relative = word(&body, 0);
                    let motion = |dx: f32, dy: f32| {
                        let (dx, dy) = (to_fixed(dx), to_fixed(dy));
                        event(relative, 0, &words(&[0, 0, 7 * 256, 7 * 256, dx, dy]))
                    };
                    if unplugged.is_some() {
                        motion(4.0, 5.0)
                    } else {
                        unplugged = Some(relative);
                        let gone = event(seat, 0, &words(&[0]));
                        [motion(1.5, -2.0), motion(-0.25, 3.0), gone].concat()
                    }
                }
                // The old pointer is let go of before there is a new one.
                (of, RELATIVE_DESTROY) if Some(of) == unplugged => {
                    event(seat, 0, &words(&[WL_SEAT_CAPABILITY_POINTER as i32]))
                }
                // wl_seat.get_pointer: a button goes down.
                (of, 0) if of == seat => event(last(&body), 3, &words(&[0, 0, BTN_LEFT as i32, 1])),
                request => panic!("unexpected request {request:?}"),
            };
            client.write_all(&reply).unwrap();
        }
    }

    #[test]
    fn motion_arrives_without_anyone_pumping_events_and_after_a_replug() {
        // SAFETY: the library `client` opens too, and its declared prototype.
        let connect = unsafe {
            let library = libc::dlopen(c"libwayland-client.so.0".as_ptr(), libc::RTLD_NOW);
            if library.is_null() {
                return;
            }
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(c_int) -> *mut c_void>(
                libc::dlsym(library, c"wl_display_connect_to_fd".as_ptr()),
            )
        };
        let (ours, theirs) = UnixStream::pair().unwrap();
        std::thread::spawn(move || compositor(theirs));
        // SAFETY: a connected socket, which the display now owns.
        let display = unsafe { connect(ours.into_raw_fd()) };
        assert!(observe(
            display,
            |dx, dy| SEEN.lock().unwrap().push((dx, dy)),
            || {
                PRESSED.fetch_add(1, Ordering::Relaxed);
            },
        ));
        let started = std::time::Instant::now();
        while SEEN.lock().unwrap().len() < 3 {
            assert!(started.elapsed().as_secs() < 5, "no motion arrived");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let seen = [(1.5, -2.0), (-0.25, 3.0), (4.0, 5.0)];
        assert_eq!(*SEEN.lock().unwrap(), seen);
        // A key down and up, and a button of each of the two pointers.
        assert_eq!(PRESSED.load(Ordering::Relaxed), 4);
    }
}
