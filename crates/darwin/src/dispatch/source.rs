//! `dispatch_source_t`, on this crate's own `kqueue`.
//!
//! One monitor thread waits on one kqueue for every armed source and hands
//! each event to the source's target queue. The kqueue's `udata` is an id
//! rather than the source's address: a cancelled source may still have an
//! event in flight, and an id that is no longer registered is dropped where a
//! freed address would be read.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use super::block;
use super::object::{self, Function, Header, Kind};
use super::queue;
use super::time;
use crate::kqueue::Kevent;

const EVFILT_READ: i16 = -1;
const EVFILT_WRITE: i16 = -2;
const EVFILT_VNODE: i16 = -4;
const EVFILT_PROC: i16 = -5;
const EVFILT_SIGNAL: i16 = -6;
const EVFILT_MACHPORT: i16 = -8;
const EVFILT_USER: i16 = -10;

const EV_ADD: u16 = 0x0001;
const EV_DELETE: u16 = 0x0002;
const EV_ENABLE: u16 = 0x0004;
const EV_CLEAR: u16 = 0x0020;
const EV_DISPATCH: u16 = 0x0080;

const NOTE_TRIGGER: u32 = 0x0100_0000;
/// `DISPATCH_PROC_EXIT`, the one process note the kqueue reports.
const NOTE_EXIT: u32 = 0x8000_0000;

/// The `_dispatch_source_type_*` a guest passes, which are compared by address.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
enum Type {
    DataAdd,
    DataOr,
    DataReplace,
    Read,
    Write,
    Signal,
    Vnode,
    Timer,
    MachRecv,
    Proc,
    MemoryPressure,
}

const TYPES: [Type; 11] = [
    Type::DataAdd,
    Type::DataOr,
    Type::DataReplace,
    Type::Read,
    Type::Write,
    Type::Signal,
    Type::Vnode,
    Type::Timer,
    Type::MachRecv,
    Type::Proc,
    Type::MemoryPressure,
];

/// One word per type; only the addresses matter.
static TYPE_OBJECTS: [u64; TYPES.len()] = [0; TYPES.len()];

fn type_object(t: Type) -> u64 {
    &TYPE_OBJECTS[t as usize] as *const u64 as u64
}

fn type_of(address: u64) -> Option<Type> {
    TYPES.into_iter().find(|t| type_object(*t) == address)
}

pub fn type_data_add() -> u64 {
    type_object(Type::DataAdd)
}
pub fn type_data_or() -> u64 {
    type_object(Type::DataOr)
}
pub fn type_data_replace() -> u64 {
    type_object(Type::DataReplace)
}
pub fn type_read() -> u64 {
    type_object(Type::Read)
}
pub fn type_write() -> u64 {
    type_object(Type::Write)
}
pub fn type_signal() -> u64 {
    type_object(Type::Signal)
}
pub fn type_vnode() -> u64 {
    type_object(Type::Vnode)
}
pub fn type_timer() -> u64 {
    type_object(Type::Timer)
}
pub fn type_mach_recv() -> u64 {
    type_object(Type::MachRecv)
}
pub fn type_proc() -> u64 {
    type_object(Type::Proc)
}
pub fn type_memorypressure() -> u64 {
    type_object(Type::MemoryPressure)
}

enum Handler {
    /// A copy this source owns.
    Block(u64),
    /// Called with the source's context, as the `_f` setters promise.
    Function(Function),
}

impl Handler {
    /// # Safety
    ///
    /// Guest code whose pointers are thunks already.
    unsafe fn run(&self, context: u64) {
        match self {
            Handler::Block(b) => unsafe { block::invoke(*b) },
            Handler::Function(f) => unsafe { f(context as *mut c_void) },
        }
    }
}

impl Drop for Handler {
    fn drop(&mut self) {
        if let Handler::Block(b) = self {
            block::release(*b);
        }
    }
}

struct State {
    event: Option<Arc<Handler>>,
    cancel: Option<Handler>,
    /// Starts at one: a source does nothing until its first resume.
    suspended: u32,
    /// Never resumed or activated, which is all `dispatch_activate` acts on.
    inactive: bool,
    /// Merged but not yet delivered.
    pending: u64,
    /// The monitor's id for this source, once armed.
    id: Option<u64>,
    /// A delivery is queued or running. A source's handler never runs
    /// alongside itself, even on a concurrent queue.
    scheduled: bool,
    cancelled: bool,
    cancel_queued: bool,
    /// Timer sources: the next expiry on [`time::now`]'s clock, and the period
    /// after it (zero for a one-shot).
    deadline: u64,
    interval: u64,
    /// A timer thread is running for this source.
    timer_running: bool,
}

impl Default for State {
    fn default() -> Self {
        State {
            event: None,
            cancel: None,
            suspended: 0,
            inactive: false,
            pending: 0,
            id: None,
            scheduled: false,
            cancelled: false,
            cancel_queued: false,
            deadline: time::FOREVER,
            interval: 0,
            timer_running: false,
        }
    }
}

/// `#[repr(C)]` with the header first, for the same reason as
/// [`super::queue::Queue`].
#[repr(C)]
pub struct Source {
    #[allow(dead_code)]
    header: Header,
    /// What keeps the memory: one for all the guest's references, which the
    /// header counts, and one for each use inside this module. Apart, so that
    /// a timer or a registration cannot keep a source the guest let go of.
    uses: AtomicUsize,
    kind: Type,
    handle: u64,
    mask: u64,
    queue: u64,
    /// What `dispatch_source_get_data` answers inside the handler.
    data: AtomicU64,
    state: Mutex<State>,
    /// Wakes a timer thread when its deadline, suspension or cancellation changes.
    timer_changed: Condvar,
}

impl Drop for Source {
    fn drop(&mut self) {
        // SAFETY: the reference `create` took.
        unsafe { object::release(self.queue) };
    }
}

/// # Safety
///
/// `handle` is null or an object this module's crate allocated.
unsafe fn source<'a>(handle: u64) -> Option<&'a Source> {
    // SAFETY: the kind check makes the cast sound.
    unsafe { object::typed(handle, Kind::Source) }
        .map(|h| unsafe { &*(h as *const Header as *const Source) })
}

impl Source {
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn self_handle(&self) -> u64 {
        self as *const Source as u64
    }

    /// Keep the source in memory until a matching [`end_use`].
    fn begin_use(&self) {
        self.uses.fetch_add(1, Ordering::Relaxed);
    }

    fn merge(&self, value: u64) {
        let mut state = self.lock();
        state.pending = match self.kind {
            Type::DataAdd | Type::Signal | Type::Timer => state.pending.wrapping_add(value),
            Type::DataOr | Type::Vnode | Type::Proc | Type::MemoryPressure => state.pending | value,
            // Readiness reports the current amount, not a sum.
            Type::DataReplace | Type::Read | Type::Write | Type::MachRecv => value,
        };
        self.schedule(&mut state);
    }

    /// Queue a delivery if one is owed and none is in flight.
    fn schedule(&self, state: &mut State) {
        if state.scheduled || state.suspended > 0 || state.cancelled || state.pending == 0 {
            return;
        }
        state.scheduled = true;
        self.begin_use();
        // SAFETY: `deliver` is a `dispatch_function_t` taking the handle,
        // which the use just begun keeps in memory.
        unsafe { queue::async_f(self.queue, self.self_handle(), deliver as *const () as u64) };
    }

    /// Queue the cancel handler, once, when nothing else is in flight.
    ///
    /// Answers with the event handler, to be dropped without the state's lock:
    /// what it captured may hold the last reference to this source.
    #[must_use]
    fn finish_cancel(&self, state: &mut State) -> Option<Arc<Handler>> {
        if !state.cancelled || state.scheduled || state.cancel_queued || state.suspended > 0 {
            return None;
        }
        state.cancel_queued = true;
        let event = state.event.take();
        if let Some(handler) = state.cancel.take() {
            self.begin_use();
            let work = Box::into_raw(Box::new((handler, self.self_handle())));
            // SAFETY: `run_cancel` takes ownership of the box.
            unsafe { queue::async_f(self.queue, work as u64, run_cancel as *const () as u64) };
        }
        event
    }

    fn context(&self) -> u64 {
        // SAFETY: a live object.
        unsafe { object::get_context(self.self_handle()) as u64 }
    }
}

/// End a use of a source, freeing it after the last.
///
/// # Safety
///
/// `handle` is a source, and the caller ends a use it holds.
unsafe fn end_use(handle: u64) {
    // SAFETY: the caller's use keeps the source in memory; after the last one
    // nothing refers to it.
    unsafe {
        if let Some(s) = source(handle)
            && s.uses.fetch_sub(1, Ordering::AcqRel) == 1
        {
            object::dispose(handle);
        }
    }
}

/// The guest's last reference has gone. As in libdispatch, the source stops as
/// if cancelled, but a cancel handler is only called for a real cancel.
///
/// FIXME (ACCURACY): libdispatch crashes the program if the source is
/// suspended; here it stops like any other.
///
/// # Safety
///
/// `handle` is a source, whose guest references this ends the use of.
pub(super) unsafe fn released(handle: u64) {
    // SAFETY: the guest's use is ended only below.
    let Some(s) = (unsafe { source(handle) }) else {
        return;
    };
    let mut state = s.lock();
    let id = state.id.take();
    // Freed here rather than with the source, whose last use may end on a
    // thread that cannot run guest code.
    let handlers = match std::mem::replace(&mut state.cancelled, true) {
        true => None,
        false => Some((state.event.take(), state.cancel.take())),
    };
    s.timer_changed.notify_all();
    drop(state);
    if let Some(id) = id {
        monitor().disarm(s, id);
    }
    drop(handlers);
    // SAFETY: the use `create` began for the guest.
    unsafe { end_use(handle) };
}

unsafe extern "C" fn run_cancel(work: *mut c_void) {
    // SAFETY: boxed by `finish_cancel` and run once.
    let (handler, handle) = *unsafe { Box::from_raw(work as *mut (Handler, u64)) };
    // SAFETY: the use `finish_cancel` began, ended once the handler is done with
    // the source and its context.
    unsafe {
        handler.run(object::get_context(handle) as u64);
        drop(handler);
        end_use(handle);
    }
}

/// The queue a source's handlers run on, and so its finalizer.
///
/// # Safety
///
/// `handle` is a live source.
pub(super) unsafe fn target(handle: u64) -> u64 {
    // SAFETY: the caller's guarantee.
    unsafe { source(handle) }.map_or(0, |s| s.queue)
}

/// Run one delivery on the target queue.
unsafe extern "C" fn deliver(context: *mut c_void) {
    let handle = context as u64;
    // SAFETY: `schedule` began a use for this call.
    let Some(s) = (unsafe { source(handle) }) else {
        return;
    };
    let handler = {
        let mut state = s.lock();
        let data = std::mem::take(&mut state.pending);
        s.data.store(data, Ordering::Release);
        if state.cancelled || data == 0 {
            None
        } else {
            state.event.clone()
        }
    };
    if let Some(handler) = handler {
        // SAFETY: guest code, as the setter received it.
        unsafe { handler.run(s.context()) };
    }
    let finished = {
        let mut state = s.lock();
        state.scheduled = false;
        if state.cancelled {
            s.finish_cancel(&mut state)
        } else {
            // Level-triggered readiness was disabled when it fired, so the
            // handler had the chance to consume it first.
            if matches!(s.kind, Type::Read | Type::Write | Type::MachRecv)
                && let Some(id) = state.id
            {
                monitor().change(s, id, EV_ENABLE);
            }
            s.schedule(&mut state);
            None
        }
    };
    drop(finished);
    // SAFETY: the use `schedule` began.
    unsafe { end_use(handle) };
}

// A kqueue has one EVFILT_PROC registration per pid. The id distinguishes
// events already in flight from a later watch on the same pid.
struct ProcessWatch {
    id: u64,
    subscribers: Vec<u64>,
}

struct Monitor {
    kq: c_int,
    /// Armed sources by id, each a use of the source. Held across the changes
    /// to the kqueue that go with it.
    sources: Mutex<HashMap<u64, u64>>,
    processes: Mutex<HashMap<u64, ProcessWatch>>,
    next: AtomicU64,
}

/// The wake-up `EVFILT_USER` ident; ids start above it.
const WAKE: u64 = 0;

fn monitor() -> &'static Monitor {
    static MONITOR: OnceLock<Monitor> = OnceLock::new();
    MONITOR.get_or_init(|| {
        let kq = crate::kqueue::kqueue();
        let monitor = Monitor {
            kq,
            sources: Mutex::new(HashMap::new()),
            processes: Mutex::default(),
            next: AtomicU64::new(WAKE + 1),
        };
        monitor.submit(&Kevent {
            ident: WAKE as usize,
            filter: EVFILT_USER,
            flags: EV_ADD | EV_CLEAR,
            ..Kevent::default()
        });
        let _ = std::thread::Builder::new()
            .name("dispatch-sources".into())
            .spawn(move || run_monitor(kq));
        monitor
    })
}

impl Monitor {
    fn submit(&self, change: &Kevent) -> bool {
        // SAFETY: one change, no events, from this crate's own kqueue.
        let r = unsafe {
            crate::kqueue::kevent(
                self.kq,
                change,
                1,
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
            )
        };
        r == 0
    }

    /// End the monitor's current wait, so it waits again on what changed.
    fn wake(&self) {
        self.submit(&Kevent {
            ident: WAKE as usize,
            filter: EVFILT_USER,
            fflags: NOTE_TRIGGER,
            ..Kevent::default()
        });
    }

    fn filter(kind: Type) -> Option<i16> {
        match kind {
            Type::Read => Some(EVFILT_READ),
            Type::Write => Some(EVFILT_WRITE),
            Type::Signal => Some(EVFILT_SIGNAL),
            Type::Vnode => Some(EVFILT_VNODE),
            Type::Proc => Some(EVFILT_PROC),
            Type::MachRecv => Some(EVFILT_MACHPORT),
            _ => None,
        }
    }

    /// The `NOTE_*` conditions `s` watches for: its mask, which shares their
    /// values, for the kinds that have conditions.
    fn conditions(s: &Source) -> u32 {
        match s.kind {
            Type::Vnode => s.mask as u32,
            _ => 0,
        }
    }

    fn change(&self, s: &Source, id: u64, flags: u16) {
        let Some(filter) = Self::filter(s.kind) else {
            return;
        };
        self.submit(&Kevent {
            ident: s.handle as usize,
            filter,
            flags,
            udata: id as usize,
            ..Kevent::default()
        });
        self.wake();
    }

    fn watch_process(&self, s: &Source) -> Option<u64> {
        // Only exit watches can share the one-shot registration.
        if s.mask != u64::from(NOTE_EXIT) {
            return None;
        }
        let mut processes = self.processes.lock().unwrap_or_else(|e| e.into_inner());
        let watch = match processes.entry(s.handle) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let id = self.next.fetch_add(1, Ordering::Relaxed);
                if !self.submit(&Kevent {
                    ident: s.handle as usize,
                    filter: EVFILT_PROC,
                    flags: EV_ADD,
                    fflags: NOTE_EXIT,
                    udata: id as usize,
                    ..Kevent::default()
                }) {
                    if crate::errno::get() != libc::ESRCH {
                        return None;
                    }
                    // A process gone before resume still owes one exit.
                    drop(processes);
                    s.merge(NOTE_EXIT.into());
                    return Some(id);
                }
                self.wake();
                entry.insert(ProcessWatch {
                    id,
                    subscribers: Vec::new(),
                })
            }
        };
        s.begin_use();
        watch.subscribers.push(s.self_handle());
        Some(watch.id)
    }

    fn unwatch_process(&self, s: &Source, id: u64) {
        let mut processes = self.processes.lock().unwrap_or_else(|e| e.into_inner());
        let Some(watch) = processes.get_mut(&s.handle).filter(|watch| watch.id == id) else {
            return;
        };
        let Some(index) = watch.subscribers.iter().position(|&h| h == s.self_handle()) else {
            return;
        };
        let handle = watch.subscribers.swap_remove(index);
        if watch.subscribers.is_empty() {
            processes.remove(&s.handle);
            self.submit(&Kevent {
                ident: s.handle as usize,
                filter: EVFILT_PROC,
                flags: EV_DELETE,
                ..Kevent::default()
            });
        }
        drop(processes);
        // SAFETY: the use `watch_process` began.
        unsafe { end_use(handle) };
    }

    fn process_exited(&self, event: &Kevent) {
        let mut processes = self.processes.lock().unwrap_or_else(|e| e.into_inner());
        let pid = event.ident as u64;
        let watch = match processes.entry(pid) {
            Entry::Occupied(entry) if entry.get().id == event.udata as u64 => entry.remove(),
            _ => return,
        };
        drop(processes);
        // EVFILT_PROC is one-shot, so its uses end with this delivery.
        for handle in watch.subscribers {
            // SAFETY: `watch_process` began a use of each subscriber.
            unsafe {
                if let Some(s) = source(handle) {
                    s.merge(event.fflags.into());
                }
                end_use(handle);
            }
        }
    }

    /// Start watching `s`, answering with its id.
    fn arm(&self, s: &Source) -> Option<u64> {
        if s.kind == Type::Proc {
            return self.watch_process(s);
        }
        let filter = Self::filter(s.kind)?;
        let mut sources = self.sources.lock().unwrap_or_else(|e| e.into_inner());
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let flags = match filter {
            EVFILT_SIGNAL => EV_ADD,
            EVFILT_VNODE => EV_ADD | EV_CLEAR,
            _ => EV_ADD | EV_DISPATCH,
        };
        let added = self.submit(&Kevent {
            ident: s.handle as usize,
            filter,
            flags,
            fflags: Self::conditions(s),
            udata: id as usize,
            ..Kevent::default()
        });
        if !added {
            return None;
        }
        s.begin_use();
        sources.insert(id, s.self_handle());
        drop(sources);
        self.wake();
        Some(id)
    }

    fn disarm(&self, s: &Source, id: u64) {
        if s.kind == Type::Proc {
            self.unwatch_process(s, id);
            return;
        }
        let mut sources = self.sources.lock().unwrap_or_else(|e| e.into_inner());
        let removed = sources.remove(&id);
        // A source armed later on the same thing took the registration over,
        // as when a guest stores a new source and so releases the old one.
        let taken_over = sources.iter().any(|(other, handle)| {
            // SAFETY: a source in the table is in use.
            *other > id
                && unsafe { source(*handle) }
                    .is_some_and(|other| other.kind == s.kind && other.handle == s.handle)
        });
        if let Some(filter) = Self::filter(s.kind)
            && !taken_over
        {
            self.submit(&Kevent {
                ident: s.handle as usize,
                filter,
                flags: EV_DELETE,
                ..Kevent::default()
            });
        }
        drop(sources);
        if let Some(handle) = removed {
            // SAFETY: the use `arm` began.
            unsafe { end_use(handle) };
        }
    }
}

fn run_monitor(kq: c_int) {
    crate::pthread::apply_start_qos(crate::pthread::QOS_CLASS_UNSPECIFIED, 0);
    let mut events = [Kevent::default(); 16];
    loop {
        // SAFETY: room for `events.len()` events and no timeout.
        let n = unsafe {
            crate::kqueue::kevent(
                kq,
                std::ptr::null(),
                0,
                events.as_mut_ptr(),
                events.len() as c_int,
                std::ptr::null(),
            )
        };
        if n < 0 {
            if crate::errno::get() == libc::EINTR {
                continue;
            }
            return;
        }
        for event in &events[..n as usize] {
            if event.filter == EVFILT_USER {
                continue;
            }
            if event.filter == EVFILT_PROC {
                monitor().process_exited(event);
                continue;
            }
            let id = event.udata as u64;
            let monitor = monitor();
            let handle = {
                let sources = monitor.sources.lock().unwrap_or_else(|e| e.into_inner());
                let handle = sources.get(&id).copied();
                // SAFETY: a source in the table is in use.
                if let Some(s) = handle.and_then(|handle| unsafe { source(handle) }) {
                    s.begin_use();
                }
                handle
            };
            let Some(handle) = handle else {
                continue;
            };
            // SAFETY: the use just begun.
            if let Some(s) = unsafe { source(handle) } {
                // Zero readable bytes at end of file is still an event.
                let value = match s.kind {
                    Type::Signal => event.data.max(1) as u64,
                    Type::Vnode => u64::from(event.fflags),
                    // Mach receive sources report no data.
                    Type::MachRecv => 1,
                    _ => (event.data as u64).max(1),
                };
                s.merge(value);
            }
            // SAFETY: as above.
            unsafe { end_use(handle) };
        }
    }
}

/// `dispatch_source_t dispatch_source_create(dispatch_source_type_t,
/// uintptr_t handle, uintptr_t mask, dispatch_queue_t)`.
pub unsafe extern "C" fn create(kind: u64, handle: u64, mask: u64, target: u64) -> u64 {
    let Some(kind) = type_of(kind) else {
        return 0;
    };
    if kind == Type::MemoryPressure {
        static ONCE: std::sync::Once = std::sync::Once::new();
        // FIXME (ACCURACY): the host's memory pressure is not observed, so a
        // memory pressure source is accepted but never fires.
        ONCE.call_once(|| eprintln!("rosemary: dispatch: memory pressure sources never fire"));
    }
    let target = match target {
        // SAFETY: no flags, a valid identifier.
        0 => unsafe { queue::get_global_queue(0, 0) },
        q => q,
    };
    object::retain(target);
    let source = Box::new(Source {
        header: Header::new(Kind::Source),
        uses: AtomicUsize::new(1),
        kind,
        handle,
        mask,
        queue: target,
        data: AtomicU64::new(0),
        state: Mutex::new(State {
            suspended: 1,
            inactive: true,
            ..State::default()
        }),
        timer_changed: Condvar::new(),
    });
    Box::into_raw(source) as u64
}

fn set_handler(handle: u64, handler: Option<Handler>, cancel: bool) {
    // SAFETY: the guest holds a reference for the call.
    let Some(s) = (unsafe { source(handle) }) else {
        return;
    };
    // The one replaced is dropped after the lock, as in `finish_cancel`.
    let mut state = s.lock();
    if cancel {
        let _replaced = std::mem::replace(&mut state.cancel, handler);
        drop(state);
    } else {
        let _replaced = std::mem::replace(&mut state.event, handler.map(Arc::new));
        drop(state);
    }
}

fn block_handler(block: u64) -> Option<Handler> {
    block::copy(block).map(Handler::Block)
}

fn function_handler(function: u64) -> Option<Handler> {
    // SAFETY: a `dispatch_function_t`.
    (function != 0)
        .then(|| Handler::Function(unsafe { std::mem::transmute::<u64, Function>(function) }))
}

/// `void dispatch_source_set_event_handler(dispatch_source_t, dispatch_block_t)`.
pub unsafe extern "C" fn set_event_handler(handle: u64, block: u64) {
    set_handler(handle, block_handler(block), false);
}

/// `void dispatch_source_set_event_handler_f(dispatch_source_t, dispatch_function_t)`.
pub unsafe extern "C" fn set_event_handler_f(handle: u64, function: u64) {
    set_handler(handle, function_handler(function), false);
}

/// `void dispatch_source_set_cancel_handler(dispatch_source_t, dispatch_block_t)`.
pub unsafe extern "C" fn set_cancel_handler(handle: u64, block: u64) {
    set_handler(handle, block_handler(block), true);
}

/// `void dispatch_source_set_cancel_handler_f(dispatch_source_t, dispatch_function_t)`.
pub unsafe extern "C" fn set_cancel_handler_f(handle: u64, function: u64) {
    set_handler(handle, function_handler(function), true);
}

/// `void dispatch_source_cancel(dispatch_source_t)`.
pub unsafe extern "C" fn cancel(handle: u64) {
    // SAFETY: the guest holds a reference for the call.
    let Some(s) = (unsafe { source(handle) }) else {
        return;
    };
    let id = {
        let mut state = s.lock();
        if state.cancelled {
            return;
        }
        state.cancelled = true;
        s.timer_changed.notify_all();
        state.id.take()
    };
    if let Some(id) = id {
        monitor().disarm(s, id);
    }
    let mut state = s.lock();
    let _finished = s.finish_cancel(&mut state);
    drop(state);
}

/// `long dispatch_source_testcancel(dispatch_source_t)`.
pub unsafe extern "C" fn testcancel(handle: u64) -> i64 {
    // SAFETY: the guest holds a reference for the call.
    unsafe { source(handle) }.map_or(0, |s| s.lock().cancelled as i64)
}

/// `unsigned long dispatch_source_get_data(dispatch_source_t)`.
pub unsafe extern "C" fn get_data(handle: u64) -> u64 {
    // SAFETY: the guest holds a reference for the call.
    unsafe { source(handle) }.map_or(0, |s| s.data.load(Ordering::Acquire))
}

/// `uintptr_t dispatch_source_get_handle(dispatch_source_t)`.
pub unsafe extern "C" fn get_handle(handle: u64) -> u64 {
    // SAFETY: the guest holds a reference for the call.
    unsafe { source(handle) }.map_or(0, |s| s.handle)
}

/// `unsigned long dispatch_source_get_mask(dispatch_source_t)`.
pub unsafe extern "C" fn get_mask(handle: u64) -> u64 {
    // SAFETY: the guest holds a reference for the call.
    unsafe { source(handle) }.map_or(0, |s| s.mask)
}

/// `void dispatch_source_merge_data(dispatch_source_t, unsigned long)`.
pub unsafe extern "C" fn merge_data(handle: u64, value: u64) {
    // SAFETY: the guest holds a reference for the call.
    let Some(s) = (unsafe { source(handle) }) else {
        return;
    };
    if matches!(s.kind, Type::DataAdd | Type::DataOr | Type::DataReplace) && value != 0 {
        s.merge(value);
    }
}

/// `dispatch_activate` for a source: its first resume, and nothing after.
pub(crate) fn activate(handle: u64) {
    // SAFETY: the guest holds a reference for the call.
    if let Some(s) = unsafe { source(handle) }
        && std::mem::take(&mut s.lock().inactive)
    {
        resume(handle);
    }
}

/// `dispatch_resume` for a source: the first one arms it.
pub(crate) fn resume(handle: u64) -> bool {
    // SAFETY: the guest holds a reference for the call.
    let Some(s) = (unsafe { source(handle) }) else {
        return false;
    };
    let mut state = s.lock();
    state.inactive = false;
    if state.suspended == 0 {
        return true;
    }
    state.suspended -= 1;
    if state.suspended > 0 {
        return true;
    }
    if s.kind == Type::Timer {
        s.timer_changed.notify_all();
        if !state.timer_running && !state.cancelled {
            state.timer_running = true;
            start_timer(s);
        }
    } else if state.id.is_none() && !state.cancelled {
        drop(state);
        let id = monitor().arm(s);
        state = s.lock();
        if state.cancelled {
            drop(state);
            if let Some(id) = id {
                monitor().disarm(s, id);
            }
            return true;
        }
        state.id = id;
    }
    s.schedule(&mut state);
    let _finished = s.finish_cancel(&mut state);
    drop(state);
    true
}

/// Run `s`'s timer on a thread of its own, until cancelled or released.
///
/// The monitor's kqueue has no `EVFILT_TIMER`, and a thread blocked on a condition
/// variable is what lets a changed deadline take effect at once.
fn start_timer(s: &Source) {
    let handle = s.self_handle();
    s.begin_use();
    let spawned = std::thread::Builder::new()
        .name("dispatch-timer".into())
        .spawn(move || {
            crate::pthread::apply_start_qos(crate::pthread::QOS_CLASS_UNSPECIFIED, 0);
            // SAFETY: the use begun above lasts until this thread ends.
            if let Some(s) = unsafe { source(handle) } {
                run_timer(s);
            }
            // SAFETY: as above.
            unsafe { end_use(handle) };
        });
    if spawned.is_err() {
        // SAFETY: the use begun above.
        unsafe { end_use(handle) };
    }
}

fn run_timer(s: &Source) {
    let mut state = s.lock();
    loop {
        if state.cancelled {
            return;
        }
        let wait = match time::remaining(state.deadline) {
            _ if state.suspended > 0 => None,
            Some(0) => {
                let now = time::now();
                // Expiries missed while busy coalesce into one delivery's count.
                let elapsed = match state.interval {
                    0 => 1,
                    interval => 1 + now.saturating_sub(state.deadline) / interval,
                };
                state.deadline = match state.interval {
                    0 => time::FOREVER,
                    interval => state
                        .deadline
                        .saturating_add(elapsed.saturating_mul(interval)),
                };
                state.pending = state.pending.wrapping_add(elapsed);
                s.schedule(&mut state);
                continue;
            }
            remaining => remaining.map(std::time::Duration::from_nanos),
        };
        state = match wait {
            Some(wait) => {
                s.timer_changed
                    .wait_timeout(state, wait)
                    .unwrap_or_else(|e| e.into_inner())
                    .0
            }
            None => s
                .timer_changed
                .wait(state)
                .unwrap_or_else(|e| e.into_inner()),
        };
    }
}

/// `void dispatch_source_set_timer(dispatch_source_t, dispatch_time_t start,
/// uint64_t interval, uint64_t leeway)`
///
/// FIXME (ACCURACY): leeway is ignored, and a `dispatch_walltime` start is read as
/// a monotonic one.
pub unsafe extern "C" fn set_timer(handle: u64, start: u64, interval: u64, _leeway: u64) {
    // SAFETY: the guest holds a reference for the call.
    let Some(s) = (unsafe { source(handle) }) else {
        return;
    };
    if s.kind != Type::Timer {
        return;
    }
    let mut state = s.lock();
    state.deadline = if start == time::NOW {
        time::now()
    } else {
        start
    };
    // A forever interval is a one-shot.
    state.interval = if interval == time::FOREVER {
        0
    } else {
        interval
    };
    s.timer_changed.notify_all();
}

/// `dispatch_suspend` for a source.
pub(crate) fn suspend(handle: u64) -> bool {
    // SAFETY: the guest holds a reference for the call.
    let Some(s) = (unsafe { source(handle) }) else {
        return false;
    };
    s.lock().suspended += 1;
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    static FIRED: AtomicU32 = AtomicU32::new(0);
    static SEEN: AtomicU64 = AtomicU64::new(0);
    static CANCELLED: AtomicU32 = AtomicU32::new(0);

    unsafe extern "C" fn on_event(context: *mut c_void) {
        let source = context as u64;
        SEEN.fetch_add(unsafe { get_data(source) }, Ordering::AcqRel);
        FIRED.fetch_add(1, Ordering::AcqRel);
    }

    unsafe extern "C" fn on_cancel(_context: *mut c_void) {
        CANCELLED.fetch_add(1, Ordering::AcqRel);
    }

    fn wait_for(cond: impl Fn() -> bool) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !cond() {
            assert!(std::time::Instant::now() < deadline, "timed out");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// A pipe with bytes in it fires a read source once it is resumed, and
    /// the handler sees how many bytes are waiting.
    #[test]
    fn a_read_source_fires_when_its_descriptor_is_readable() {
        let mut fds = [0; 2];
        // SAFETY: room for two descriptors.
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        let queue = queue::create_serial("read source test");
        // SAFETY: entry points called as a guest would.
        unsafe {
            let s = create(type_read(), fds[0] as u64, 0, queue);
            object::set_context(s, s as *mut c_void);
            set_event_handler_f(s, on_event as *const () as u64);
            set_cancel_handler_f(s, on_cancel as *const () as u64);
            libc::write(fds[1], b"hello".as_ptr().cast(), 5);
            assert_eq!(FIRED.load(Ordering::Acquire), 0, "suspended until resumed");
            resume(s);
            wait_for(|| FIRED.load(Ordering::Acquire) >= 1);
            assert!(SEEN.load(Ordering::Acquire) >= 5);
            cancel(s);
            wait_for(|| CANCELLED.load(Ordering::Acquire) == 1);
            object::release(s);
            object::release(queue);
            libc::close(fds[0]);
            libc::close(fds[1]);
        }
    }

    static ADDED: AtomicU64 = AtomicU64::new(0);

    unsafe extern "C" fn on_add(context: *mut c_void) {
        ADDED.fetch_add(unsafe { get_data(context as u64) }, Ordering::AcqRel);
    }

    /// Merged data coalesces and is delivered as the sum.
    #[test]
    fn data_add_sums_what_was_merged() {
        let queue = queue::create_serial("data source test");
        // SAFETY: entry points called as a guest would.
        unsafe {
            let s = create(type_data_add(), 0, 0, queue);
            object::set_context(s, s as *mut c_void);
            set_event_handler_f(s, on_add as *const () as u64);
            merge_data(s, 2);
            merge_data(s, 3);
            resume(s);
            wait_for(|| ADDED.load(Ordering::Acquire) == 5);
            cancel(s);
            object::release(s);
            object::release(queue);
        }
    }

    static TICKS: AtomicU64 = AtomicU64::new(0);

    unsafe extern "C" fn on_tick(context: *mut c_void) {
        TICKS.fetch_add(unsafe { get_data(context as u64) }, Ordering::AcqRel);
    }

    /// A repeating timer keeps firing until cancelled.
    #[test]
    fn a_timer_repeats_until_cancelled() {
        let queue = queue::create_serial("timer source test");
        // SAFETY: entry points called as a guest would.
        unsafe {
            let s = create(type_timer(), 0, 0, queue);
            object::set_context(s, s as *mut c_void);
            set_event_handler_f(s, on_tick as *const () as u64);
            set_timer(s, time::time(time::NOW, 5_000_000), 5_000_000, 0);
            resume(s);
            wait_for(|| TICKS.load(Ordering::Acquire) >= 3);
            cancel(s);
            object::release(s);
            object::release(queue);
        }
    }

    /// What a released source's handlers did, as its context.
    #[derive(Default)]
    struct Seen {
        source: AtomicU64,
        events: AtomicU32,
        cancels: AtomicU32,
        freed: AtomicU32,
    }

    unsafe fn seen<'a>(context: *mut c_void) -> &'a Seen {
        // SAFETY: the context `watched` set, which outlives its source.
        unsafe { &*(context as *const Seen) }
    }

    unsafe extern "C" fn count_event(context: *mut c_void) {
        unsafe { seen(context) }
            .events
            .fetch_add(1, Ordering::AcqRel);
    }

    unsafe extern "C" fn release_own_source(context: *mut c_void) {
        let seen = unsafe { seen(context) };
        seen.events.fetch_add(1, Ordering::AcqRel);
        unsafe { object::release(seen.source.load(Ordering::Acquire)) };
    }

    unsafe extern "C" fn count_cancel(context: *mut c_void) {
        unsafe { seen(context) }
            .cancels
            .fetch_add(1, Ordering::AcqRel);
    }

    unsafe extern "C" fn count_free(context: *mut c_void) {
        unsafe { seen(context) }
            .freed
            .fetch_add(1, Ordering::AcqRel);
    }

    /// A source of `kind` reporting to `seen`, which hears of its end through
    /// the finalizer. A timer fires every millisecond.
    unsafe fn watched(kind: u64, about: u64, queue: u64, event: Function, seen: &Seen) -> u64 {
        const INTERVAL: u64 = 1_000_000;
        unsafe {
            let s = create(kind, about, 0, queue);
            seen.source.store(s, Ordering::Release);
            object::set_context(s, seen as *const Seen as *mut c_void);
            object::set_finalizer_f(s, count_free as *const () as u64);
            set_event_handler_f(s, event as *const () as u64);
            set_cancel_handler_f(s, count_cancel as *const () as u64);
            set_timer(s, time::time(time::NOW, INTERVAL as i64), INTERVAL, 0);
            s
        }
    }

    /// The timer's thread and a queued delivery are uses of the source, so it
    /// is only freed once both have ended.
    #[test]
    fn a_released_timer_stops_without_its_cancel_handler() {
        let queue = queue::create_serial("released timer test");
        for suspended in [false, true] {
            let seen = Seen::default();
            // SAFETY: entry points called as a guest would.
            unsafe {
                let s = watched(type_timer(), 0, queue, count_event, &seen);
                let handler = Arc::downgrade(source(s).unwrap().lock().event.as_ref().unwrap());
                let mut slot: objc::object::Id = std::ptr::null_mut();
                objc::arc::store_weak(&mut slot, s as objc::object::Id);
                resume(s);
                wait_for(|| seen.events.load(Ordering::Acquire) >= 2);
                if suspended {
                    suspend(s);
                }
                object::release(s);
                assert!(objc::arc::load_weak_retained(&mut slot).is_null());
                wait_for(|| seen.freed.load(Ordering::Acquire) == 1);
                assert!(handler.upgrade().is_none(), "the handler is freed");
            }
            let events = seen.events.load(Ordering::Acquire);
            std::thread::sleep(std::time::Duration::from_millis(20));
            assert_eq!(seen.events.load(Ordering::Acquire), events);
            assert_eq!(seen.cancels.load(Ordering::Acquire), 0);
        }
        unsafe { object::release(queue) };
    }

    /// The handler of a source cancelled and released at once still finds the
    /// source, and the finalizer comes after it, on the same queue.
    #[test]
    fn a_cancel_handler_runs_before_its_released_source_is_freed() {
        #[derive(Default)]
        struct Cancelled {
            source: AtomicU64,
            about: AtomicU64,
            freed: AtomicU32,
            label: Mutex<String>,
        }
        unsafe extern "C" fn cancelled(context: *mut c_void) {
            // Long enough for a finalizer on another queue to overtake this.
            std::thread::sleep(std::time::Duration::from_millis(20));
            // SAFETY: the context outlives the source.
            let seen = unsafe { &*(context as *const Cancelled) };
            assert_eq!(seen.freed.load(Ordering::Acquire), 0);
            let about = unsafe { get_handle(seen.source.load(Ordering::Acquire)) };
            seen.about.store(about, Ordering::Release);
        }
        unsafe extern "C" fn finalized(context: *mut c_void) {
            // SAFETY: as above, and the label of the running queue.
            let seen = unsafe { &*(context as *const Cancelled) };
            let label = unsafe { std::ffi::CStr::from_ptr(queue::queue_get_label(0)) };
            *seen.label.lock().unwrap() = label.to_str().unwrap().into();
            seen.freed.store(1, Ordering::Release);
        }
        let seen = Cancelled::default();
        let queue = queue::create_serial("cancel and release test");
        // SAFETY: entry points called as a guest would.
        unsafe {
            queue::suspend(queue);
            let s = create(type_data_add(), 0x1234, 0, queue);
            seen.source.store(s, Ordering::Release);
            object::set_context(s, &seen as *const Cancelled as *mut c_void);
            object::set_finalizer_f(s, finalized as *const () as u64);
            set_cancel_handler_f(s, cancelled as *const () as u64);
            resume(s);
            cancel(s);
            object::release(s);
            assert_eq!(
                source(s).unwrap().uses.load(Ordering::Acquire),
                1,
                "the queued handler keeps the source"
            );
            queue::resume(queue);
            wait_for(|| seen.freed.load(Ordering::Acquire) == 1);
            object::release(queue);
        }
        assert_eq!(seen.about.load(Ordering::Acquire), 0x1234);
        assert_eq!(*seen.label.lock().unwrap(), "cancel and release test");
    }

    #[test]
    fn a_timer_started_now_reports_one_expiry() {
        static DATA: AtomicU64 = AtomicU64::new(0);
        unsafe extern "C" fn record(context: *mut c_void) {
            DATA.store(unsafe { get_data(context as u64) }, Ordering::Release);
        }
        let queue = queue::create_serial("timer now test");
        // SAFETY: entry points called as a guest would.
        unsafe {
            let s = create(type_timer(), 0, 0, queue);
            object::set_context(s, s as *mut c_void);
            set_event_handler_f(s, record as *const () as u64);
            // Short beside the time since boot, long beside this test.
            set_timer(s, time::NOW, 10_000_000_000, 0);
            resume(s);
            wait_for(|| DATA.load(Ordering::Acquire) != 0);
            assert_eq!(DATA.load(Ordering::Acquire), 1);
            cancel(s);
            object::release(s);
            object::release(queue);
        }
    }

    #[test]
    fn a_timer_released_by_its_own_handler_fires_no_more() {
        let queue = queue::create_serial("self released timer test");
        let seen = Seen::default();
        // SAFETY: entry points called as a guest would.
        unsafe {
            let s = watched(type_timer(), 0, queue, release_own_source, &seen);
            resume(s);
            wait_for(|| seen.freed.load(Ordering::Acquire) == 1);
            object::release(queue);
        }
        assert_eq!(seen.events.load(Ordering::Acquire), 1);
        assert_eq!(seen.cancels.load(Ordering::Acquire), 0);
    }

    /// The registration goes with the source, unless a later source on the same
    /// descriptor has taken it over.
    #[test]
    fn releasing_a_descriptor_source_ends_only_its_own_registration() {
        let mut fds = [0; 2];
        // SAFETY: room for two descriptors.
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        let queue = queue::create_serial("released read source test");
        let registered = |filter, ident| {
            monitor().submit(&Kevent {
                ident,
                filter,
                flags: EV_ENABLE,
                ..Kevent::default()
            })
        };
        let (old, new) = (Seen::default(), Seen::default());
        // SAFETY: entry points called as a guest would.
        unsafe {
            let (reader, writer) = (fds[0] as u64, fds[1] as u64);
            let first = watched(type_read(), reader, queue, count_event, &old);
            resume(first);
            let second = watched(type_read(), reader, queue, count_event, &new);
            resume(second);
            object::release(first);
            wait_for(|| old.freed.load(Ordering::Acquire) == 1);
            libc::write(fds[1], b"x".as_ptr().cast(), 1);
            wait_for(|| new.events.load(Ordering::Acquire) >= 1);
            object::release(second);
            wait_for(|| new.freed.load(Ordering::Acquire) == 1);
            assert!(!registered(EVFILT_READ, fds[0] as usize));

            let signal = crate::signal::signum::SIGWINCH as u64;
            for (kind, filter, about) in [
                (type_write(), EVFILT_WRITE, writer),
                (type_signal(), EVFILT_SIGNAL, signal),
            ] {
                let seen = Seen::default();
                let s = watched(kind, about, queue, count_event, &seen);
                resume(s);
                assert!(registered(filter, about as usize));
                object::release(s);
                wait_for(|| seen.freed.load(Ordering::Acquire) == 1);
                assert!(!registered(filter, about as usize));
            }
            object::release(queue);
            libc::close(fds[0]);
            libc::close(fds[1]);
        }
        assert_eq!(old.cancels.load(Ordering::Acquire), 0);
        assert_eq!(new.cancels.load(Ordering::Acquire), 0);
    }

    static RECEIVED: AtomicU64 = AtomicU64::new(0);

    unsafe extern "C" fn on_message(context: *mut c_void) {
        const RCV_MSG: i32 = 2;
        let port = unsafe { get_handle(context as u64) } as u32;
        let mut buffer = [0u32; 32];
        let size = size_of_val(&buffer) as u32;
        // SAFETY: a receive into a buffer of the size given.
        let r = unsafe {
            crate::mach::msg::mach_msg(buffer.as_mut_ptr().cast(), RCV_MSG, 0, size, port, 0, 0)
        };
        if r == 0 {
            RECEIVED.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Every message fires the source again once the handler took the last.
    #[test]
    fn a_mach_source_fires_for_each_message() {
        use crate::mach::{msg, space};
        let mut port = 0;
        // SAFETY: a live local for the out-parameter.
        unsafe { space::mach_port_allocate(space::TASK_SELF, space::RIGHT_RECEIVE, &mut port) };
        let queue = queue::create_serial("mach source test");
        // SAFETY: entry points called as a guest would.
        unsafe {
            let s = create(type_mach_recv(), port as u64, 0, queue);
            object::set_context(s, s as *mut c_void);
            set_event_handler_f(s, on_message as *const () as u64);
            activate(s);
            activate(s);
            for sent in 1..=3 {
                // Size and destination: a header-only message.
                let mut header = [0, 24, port, 0, 0, 0u32];
                assert_eq!(msg::mach_msg_send(header.as_mut_ptr().cast()), 0);
                wait_for(|| RECEIVED.load(Ordering::Acquire) == sent);
            }
            cancel(s);
            object::release(s);
            object::release(queue);
        }
        space::destroy(port);
    }

    /// A child that exits once its standard input closes.
    fn child() -> std::process::Child {
        #[cfg(unix)]
        let mut command = {
            let mut command = std::process::Command::new("sh");
            command.args(["-c", "read _; exit 0"]);
            command
        };
        #[cfg(windows)]
        let mut command = {
            let mut command = std::process::Command::new("cmd.exe");
            command.args(["/D", "/C", "set /p child_input= & exit /b 0"]);
            command
        };
        command
            .stdin(std::process::Stdio::piped())
            .spawn()
            .expect("a shell")
    }

    unsafe extern "C" fn on_exit(context: *mut c_void) {
        // SAFETY: the counter `exit_source` was given, which outlives it.
        let exits = unsafe { &*(context as *const AtomicU64) };
        exits.fetch_add(1, Ordering::AcqRel);
    }

    /// A resumed source for `pid`'s exit, counting its events in `exits`.
    unsafe fn exit_source(pid: u32, exits: &AtomicU64, queue: u64) -> u64 {
        // SAFETY: entry points called as a guest would.
        unsafe {
            let s = create(type_proc(), pid.into(), NOTE_EXIT.into(), queue);
            object::set_context(s, exits as *const AtomicU64 as *mut c_void);
            set_event_handler_f(s, on_exit as *const () as u64);
            resume(s);
            s
        }
    }

    /// The source reports the exit and leaves the child to its parent.
    #[test]
    fn a_process_source_fires_when_its_process_exits() {
        let queue = queue::create_serial("process source test");
        let exits = AtomicU64::new(0);
        let mut child = child();
        // SAFETY: `exits` outlives the source, which is cancelled below.
        let s = unsafe { exit_source(child.id(), &exits, queue) };
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(exits.load(Ordering::Acquire), 0, "the child is running");
        drop(child.stdin.take());
        wait_for(|| exits.load(Ordering::Acquire) == 1);
        // SAFETY: entry points called as a guest would.
        unsafe {
            assert_eq!(get_data(s), u64::from(NOTE_EXIT));
            assert!(child.wait().expect("still to be reaped").success());
            cancel(s);
            object::release(s);
            object::release(queue);
        }
    }

    #[test]
    fn process_sources_share_exit_delivery_and_cancel_independently() {
        static FIRST: AtomicU64 = AtomicU64::new(0);
        static SECOND: AtomicU64 = AtomicU64::new(0);
        static REMOVED: AtomicU64 = AtomicU64::new(0);
        let queue = queue::create_serial("shared process watch");
        let mut child = child();
        // SAFETY: the counters outlive all deliveries.
        unsafe {
            let first = exit_source(child.id(), &FIRST, queue);
            let second = exit_source(child.id(), &SECOND, queue);
            let cancelled = exit_source(child.id(), &REMOVED, queue);
            cancel(cancelled);
            object::release(cancelled);
            assert!(child.wait().expect("child exit").success());
            wait_for(|| FIRST.load(Ordering::Acquire) == 1 && SECOND.load(Ordering::Acquire) == 1);
            assert_eq!(REMOVED.load(Ordering::Acquire), 0);
            for s in [first, second] {
                assert_eq!(get_data(s), u64::from(NOTE_EXIT));
                cancel(s);
                object::release(s);
            }
            object::release(queue);
        }
    }

    /// An exit before the source was resumed is reported too, and once.
    #[test]
    fn a_process_source_fires_for_a_process_that_already_exited() {
        let queue = queue::create_serial("exited process source test");
        let exits = AtomicU64::new(0);
        let mut child = child();
        child.wait().expect("the child");
        // SAFETY: `exits` outlives the source, which is cancelled below.
        unsafe {
            let s = exit_source(child.id(), &exits, queue);
            wait_for(|| exits.load(Ordering::Acquire) == 1);
            assert_eq!(get_data(s), u64::from(NOTE_EXIT));
            suspend(s);
            resume(s);
            std::thread::sleep(std::time::Duration::from_millis(50));
            assert_eq!(exits.load(Ordering::Acquire), 1);
            cancel(s);
            object::release(s);
            object::release(queue);
        }
    }

    #[test]
    fn an_unknown_type_is_refused() {
        // SAFETY: the type is checked before anything is read.
        assert_eq!(unsafe { create(0x1234, 0, 0, 0) }, 0);
    }
}
