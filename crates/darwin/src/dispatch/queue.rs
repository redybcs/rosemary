use std::collections::VecDeque;
use std::ffi::{CString, c_char, c_void};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};

use super::block;
use super::object::{self, Function, Header, Kind};

/// What a queue holds: either a block copied to the heap, or a function and its
/// context. Both are guest code by the time they arrive here.
enum Work {
    /// A block copied by [`block::copy`] because it outlives its caller's frame:
    /// invoked, then released.
    Owned(u64),
    /// A block the caller keeps alive for the whole call, as `dispatch_sync` does.
    /// Invoked and *not* released - the reference belongs to the caller, and
    /// releasing it here would be one release too many.
    Borrowed(u64),
    Function(Function, u64),
}

impl Work {
    /// # Safety
    ///
    /// The block or function is callable from this thread - for guest code, its
    /// pointers have already been replaced by thunks.
    unsafe fn run(self) {
        // A pool worker is a thread this runtime started, so its thread pointer
        // is the host's and the block about to run is Darwin code: it reads
        // `pthread_self`, `errno` and its stack canary straight off the thread
        // pointer, and its allocator reads a thread identity the same way. Free
        // on a thread that is inside Darwin code already - the main queue's.
        let _darwin = crate::tls::DarwinThread::enter();
        match self {
            // SAFETY: the caller's guarantee. The release pairs with the copy that
            // put it on the queue.
            Work::Owned(b) => unsafe {
                block::invoke(b);
                block::release(b);
            },
            Work::Borrowed(b) => unsafe { block::invoke(b) },
            Work::Function(f, context) => unsafe { f(context as *mut c_void) },
        }
    }
}

enum Item {
    Work(Work),
    /// The place in line of the next of [`State::waiting`]: its caller runs the
    /// work itself, so nothing else may go past.
    Sync,
}

/// What a `dispatch_sync` caller sleeps on until the queue is its to run. Each
/// signal ends one wait.
#[derive(Default)]
struct Turn {
    ready: Mutex<bool>,
    woken: Condvar,
}

impl Turn {
    fn signal(&self) {
        *self.ready.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.woken.notify_one();
    }

    fn wait(&self) {
        let mut ready = self.ready.lock().unwrap_or_else(|e| e.into_inner());
        while !*ready {
            ready = self.woken.wait(ready).unwrap_or_else(|e| e.into_inner());
        }
        *ready = false;
    }
}

/// `#[repr(C)]` is load-bearing, not decoration: [`super::object`] recovers this
/// object by casting a `*mut Header`, which is only the same address as the whole
/// object if `header` is guaranteed to come first. A plain Rust struct may reorder
/// its fields, and one that did would read another field's bytes as the refcount.
#[repr(C)]
pub struct Queue {
    /// Read through a `*mut Header` rather than through this field, which is what
    /// makes it look unused: it must be first, and its bytes are the object
    /// protocol's.
    #[allow(dead_code)]
    header: Header,
    label: CString,
    concurrent: bool,
    main: bool,
    target: u64,
    state: Mutex<State>,
}

struct State {
    pending: VecDeque<Item>,
    /// `dispatch_sync` callers waiting for this queue, in order: one for each
    /// [`Item::Sync`] of a serial queue, or all those a suspended concurrent queue
    /// is holding back.
    waiting: VecDeque<Arc<Turn>>,
    /// Held by the one thread allowed to run this serial queue's work: a worker or
    /// a `dispatch_sync` caller. Unused for a concurrent queue, which has no such
    /// restriction.
    draining: bool,
    /// A serial queue is waiting in the pool (or on its target) for a worker. With
    /// `draining`, this keeps a serial queue in the pool at most once, however much
    /// work is submitted to it.
    enqueued: bool,
    /// `dispatch_suspend`s not yet balanced by a resume. Work stays queued.
    suspended: u32,
}

/// The queue a handle names, if it names a live one.
///
/// # Safety
///
/// `handle` is null or an object this module allocated.
unsafe fn queue<'a>(handle: u64) -> Option<&'a Queue> {
    // SAFETY: the caller's guarantee, and the kind check makes the cast sound.
    unsafe { object::typed(handle, Kind::Queue) }.map(|h| {
        // SAFETY: a `Header` of kind `Queue` is the first field of a `Queue`.
        unsafe { &*(h as *const Header as *const Queue) }
    })
}

fn new(label: &str, concurrent: bool, main: bool) -> u64 {
    let queue = Box::new(Queue {
        header: Header::new(Kind::Queue),
        label: CString::new(label).unwrap_or_default(),
        concurrent,
        main,
        target: 0,
        state: Mutex::new(State {
            pending: VecDeque::new(),
            waiting: VecDeque::new(),
            draining: false,
            enqueued: false,
            suspended: 0,
        }),
    });
    Box::into_raw(queue) as u64
}

/// A queue the process owns, which no release can free.
fn global(label: &str, concurrent: bool, main: bool) -> u64 {
    let handle = new(label, concurrent, main);
    // SAFETY: just allocated by this module.
    unsafe { object::make_global(handle) };
    handle
}

/// A serial queue, for this module's own tests and callers.
pub fn create_serial(label: &str) -> u64 {
    new(label, false, false)
}

/// Whether the caller is the process's first thread, the one the main queue
/// belongs to.
///
/// Not whichever thread bound `_dispatch_main_q`: the Java launcher loads the
/// VM and its libraries from a second thread, then sends `JavaMain` back to the
/// first one with a synchronous main-queue perform.
fn on_main_thread() -> bool {
    // SAFETY: no arguments; answers about the calling thread.
    unsafe { crate::pthread::main_np() != 0 }
}

/// `_dispatch_main_q`, which a guest takes the address of.
///
/// `dispatch_get_main_queue()` is an inline function in Darwin's SDK, so a guest
/// never calls anything to get this - it references the object directly, and the
/// symbol has to resolve to a real one.
pub fn main_queue() -> u64 {
    static MAIN: OnceLock<u64> = OnceLock::new();
    *MAIN.get_or_init(|| global("com.apple.main-thread", false, true))
}

/// What wakes the main thread's run loop when work lands on the main queue.
static MAIN_WAKE: AtomicUsize = AtomicUsize::new(0);

/// Install the waker for the main queue.
///
/// On a Mac the main queue is a port the main run loop listens on, so work sent
/// to it from another thread ends the loop's wait at once. Without a waker it
/// waits for whatever else ends the wait - a frame posted by a worker sat out the
/// rest of the run loop's slice.
pub fn set_main_wake_hook(hook: fn()) {
    MAIN_WAKE.store(hook as usize, Ordering::Release);
    // Anything queued before the hook existed is still owed a turn.
    hook();
}

fn wake_main() {
    let hook = MAIN_WAKE.load(Ordering::Acquire);
    if hook != 0 {
        // SAFETY: only `set_main_wake_hook` stores here, and it stores a `fn()`.
        let hook: fn() = unsafe { std::mem::transmute(hook) };
        hook();
    }
}

/// Run everything the main queue is holding; true if anything ran.
///
/// Called from whatever turns the main thread's run loop. Only the work already
/// queued on entry runs: a block that submits to the main queue would otherwise be
/// able to hold the run loop here forever, and starving the run loop starves drawing
/// and input along with it. A run loop turned from inside a main-queue block does
/// not drain it again, since the queue is serial.
pub fn drain_main() -> bool {
    let handle = main_queue();
    // SAFETY: the main queue is this module's own and lives for the process.
    let Some(main) = (unsafe { queue(handle) }) else {
        return false;
    };
    if inside(handle) {
        return false;
    }
    let mut budget = {
        let state = main.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.suspended > 0 {
            0
        } else {
            state.pending.len()
        }
    };
    let mut ran = false;
    while budget > 0 {
        let Some(Item::Work(work)) = main
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pending
            .pop_front()
        else {
            break;
        };
        budget -= 1;
        ran = true;
        // SAFETY: guest work whose pointers are thunks. Run with no lock held: it is
        // guest code, and it may submit to this very queue.
        run_tracked(handle, || unsafe { work.run() });
    }
    ran
}

thread_local! {
    /// The queues whose work this thread is currently running, innermost last.
    ///
    /// A stack rather than one value because a block may `dispatch_sync` to another
    /// queue, and the block that runs there is inside both.
    static CURRENT: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Run `f` with `handle` noted as the queue this thread is inside.
fn run_tracked<R>(handle: u64, f: impl FnOnce() -> R) -> R {
    struct Pop;
    impl Drop for Pop {
        fn drop(&mut self) {
            CURRENT.with(|c| {
                c.borrow_mut().pop();
            });
        }
    }
    CURRENT.with(|c| c.borrow_mut().push(handle));
    // Popped by the guard even if the work unwinds, so a queue is never left
    // falsely marked as this thread's.
    let _pop = Pop;
    f()
}

fn inside(handle: u64) -> bool {
    CURRENT.with(|c| c.borrow().contains(&handle))
}

fn current_label() -> *const c_char {
    let handle = CURRENT.with(|c| c.borrow().last().copied());
    // SAFETY: a handle this module put there, still live while this thread runs it.
    match handle.and_then(|h| unsafe { queue(h) }) {
        Some(q) => q.label.as_ptr(),
        None => c"".as_ptr(),
    }
}

struct Pool {
    state: Mutex<PoolState>,
    wake: Condvar,
}

struct PoolState {
    /// Queues with work to run. A concurrent queue may appear more than once; a
    /// duplicate finds nothing to do and costs one wakeup. A serial queue appears
    /// at most once.
    runnable: VecDeque<u64>,
    idle: usize,
    threads: usize,
}

/// The ceiling on worker threads.
///
/// Generous because these threads are mostly *blocked*, not running: a block that
/// waits on a semaphore holds a worker while using no CPU, and a pool sized to the
/// core count would be entirely consumed by a handful of those.
fn max_threads() -> usize {
    // SAFETY: `sysconf` takes a name and returns a long.
    let cpus = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
    (cpus.max(1) as usize * 4).clamp(8, 128)
}

fn pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| Pool {
        state: Mutex::new(PoolState {
            runnable: VecDeque::new(),
            idle: 0,
            threads: 0,
        }),
        wake: Condvar::new(),
    })
}

/// Hand `handle` to the pool, keeping it alive until a worker has drained it.
fn schedule(handle: u64) {
    object::retain(handle);
    let target = target(handle);
    if target != 0 {
        enqueue(target, Work::Function(run_targeted, handle));
        return;
    }
    let pool = pool();
    let mut state = pool.state.lock().unwrap_or_else(|e| e.into_inner());
    state.runnable.push_back(handle);
    // A new thread only for work no idle worker is about to take, or the pool would
    // grow without bound. A worker still counts as idle until it has woken, so a
    // burst has to be measured against how many there are.
    if state.runnable.len() > state.idle && state.threads < max_threads() {
        state.threads += 1;
        drop(state);
        if std::thread::Builder::new()
            .name("dispatch".into())
            .stack_size(512 * 1024)
            .spawn(worker)
            .is_err()
        {
            // The thread did not start, so the count must not claim it did - and
            // whoever is already running has to be told there is work.
            let mut state = pool.state.lock().unwrap_or_else(|e| e.into_inner());
            state.threads -= 1;
            drop(state);
            pool.wake.notify_all();
        }
        return;
    }
    // A worker counts itself idle before it sleeps, under this lock.
    let idle = state.idle > 0;
    drop(state);
    if idle {
        pool.wake.notify_one();
    }
}

/// How long an idle worker waits before retiring.
const IDLE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

fn worker() {
    crate::pthread::apply_start_qos(crate::pthread::QOS_CLASS_UNSPECIFIED, 0);
    let pool = pool();
    loop {
        let handle = {
            let mut state = pool.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(handle) = state.runnable.pop_front() {
                    break handle;
                }
                state.idle += 1;
                let (next, timeout) = pool
                    .wake
                    .wait_timeout(state, IDLE_TIMEOUT)
                    .unwrap_or_else(|e| e.into_inner());
                state = next;
                state.idle -= 1;
                if timeout.timed_out() && state.runnable.is_empty() {
                    state.threads -= 1;
                    return;
                }
            }
        };
        run_pooled(handle);
    }
}

/// Give a worker's turn to `handle`, whose work may leave the thread at a priority
/// of its own: the next queue is not to inherit that.
fn run_pooled(handle: u64) {
    run_one(handle);
    crate::pthread::reset_qos();
    // SAFETY: the reference `schedule` took for the pool.
    unsafe { object::release(handle) };
}

/// Whether `q` needs handing to the pool now that `state` has work, decided under
/// the queue's lock so that a submit and the end of a drain cannot both miss it.
///
/// A waiting `dispatch_sync` is given the queue instead: its thread can run what is
/// ahead of it, while the pool may have no worker to spare.
fn claim_schedule(q: &Queue, state: &mut State) -> bool {
    if q.concurrent {
        if state.suspended == 0 {
            state.waiting.drain(..).for_each(|turn| turn.signal());
        }
        return !state.pending.is_empty();
    }
    // Whoever is draining takes new work before it lets go, and a suspended queue
    // is scheduled again by its resume.
    if state.pending.is_empty() || state.draining || state.suspended > 0 {
        return false;
    }
    if let Some(turn) = state.waiting.front() {
        state.draining = true;
        turn.signal();
        return false;
    }
    !std::mem::replace(&mut state.enqueued, true)
}

/// Let go of a serial queue this thread was draining, passing on what is left.
fn stop_draining(handle: u64, q: &Queue, mut state: MutexGuard<'_, State>) {
    state.draining = false;
    let needs_schedule = claim_schedule(q, &mut state);
    drop(state);
    if needs_schedule {
        schedule(handle);
    }
}

/// How long a worker keeps draining one serial queue before it lets the other
/// runnable queues have a turn. Our own figure, not libdispatch's.
const SERIAL_DRAIN_SLICE: std::time::Duration = std::time::Duration::from_millis(10);

/// Run work from `handle`: one item of a concurrent queue, or a serial queue's
/// items in order until it is empty, suspended, out of its slice or a
/// `dispatch_sync` caller's turn has come.
fn run_one(handle: u64) {
    // SAFETY: the pool holds a reference, so the queue is live.
    let Some(q) = (unsafe { queue(handle) }) else {
        return;
    };
    if q.concurrent {
        let work = {
            let mut state = q.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.suspended > 0 {
                return;
            }
            match state.pending.pop_front() {
                Some(Item::Work(work)) => work,
                _ => return,
            }
        };
        // Every other item has a turn in the pool of its own.
        run_item(handle, work);
        return;
    }
    let deadline = std::time::Instant::now() + SERIAL_DRAIN_SLICE;
    let mut state = q.state.lock().unwrap_or_else(|e| e.into_inner());
    state.enqueued = false;
    if state.draining || state.suspended > 0 {
        return;
    }
    state.draining = true;
    while state.suspended == 0
        && let Some(work) = pop_work(&mut state)
    {
        drop(state);
        run_item(handle, work);
        state = q.state.lock().unwrap_or_else(|e| e.into_inner());
        if std::time::Instant::now() >= deadline {
            break;
        }
    }
    stop_draining(handle, q, state);
}

/// The next work of a serial queue, unless a `dispatch_sync` is due first.
fn pop_work(state: &mut State) -> Option<Work> {
    match state
        .pending
        .pop_front_if(|item| matches!(item, Item::Work(_)))
    {
        Some(Item::Work(work)) => Some(work),
        _ => None,
    }
}

/// Run one item taken off `handle`, with no queue lock held: the work is guest
/// code and may submit to this queue or block on another.
fn run_item(handle: u64, work: Work) {
    // A worker thread has no pool of its own, and Apple drains one around each
    // work item; without it whatever the work autoreleases leaks.
    let pool = objc::arc::pool_push();
    // SAFETY: guest work whose pointers are thunks.
    run_tracked(handle, || unsafe { work.run() });
    objc::arc::pool_pop(pool);
}

/// Put `work` on `handle`.
fn enqueue(handle: u64, work: Work) {
    // SAFETY: the caller holds a reference for the duration of the call.
    let Some(q) = (unsafe { queue(handle) }) else {
        return;
    };
    let needs_schedule = {
        let mut state = q.state.lock().unwrap_or_else(|e| e.into_inner());
        state.pending.push_back(Item::Work(work));
        !q.main && claim_schedule(q, &mut state)
    };
    // The main queue is drained by the main thread alone; handing it to the pool
    // would run its work on the wrong thread, which is the one thing it promises.
    if q.main {
        wake_main();
    } else if needs_schedule {
        schedule(handle);
    }
}

/// `dispatch_queue_t dispatch_queue_create(const char *label, dispatch_queue_attr_t)`.
///
/// A null attribute is `DISPATCH_QUEUE_SERIAL`; the only other one a guest can name
/// is the concurrent attribute this module publishes.
pub unsafe extern "C" fn queue_create(label: *const c_char, attr: u64) -> u64 {
    // SAFETY: a null or NUL-terminated C string from the guest.
    let label = unsafe { label_of(label) };
    new(&label, attr == concurrent_attr(), false)
}

/// `dispatch_queue_attr_t dispatch_queue_attr_make_with_qos_class(
/// dispatch_queue_attr_t, dispatch_qos_class_t, int relative_priority)`.
///
/// FIXME (ACCURACY): queues here have no quality of service of their own, so
/// the attribute comes back without it.
pub unsafe extern "C" fn attr_make_with_qos_class(attr: u64, _qos: u32, _relative: i32) -> u64 {
    attr
}

/// `void dispatch_activate(dispatch_object_t)`. Only sources start inactive:
/// no attribute here makes a queue that does.
pub unsafe extern "C" fn activate(handle: u64) {
    super::source::activate(handle);
}

/// `void dispatch_suspend(dispatch_object_t)`.
pub unsafe extern "C" fn suspend(handle: u64) {
    if super::source::suspend(handle) {
        return;
    }
    // SAFETY: the guest holds a reference for the duration of the call.
    if let Some(q) = unsafe { queue(handle) } {
        q.state.lock().unwrap_or_else(|e| e.into_inner()).suspended += 1;
    }
}

/// `void dispatch_resume(dispatch_object_t)`.
pub unsafe extern "C" fn resume(handle: u64) {
    if super::source::resume(handle) {
        return;
    }
    // SAFETY: the guest holds a reference for the duration of the call.
    let Some(q) = (unsafe { queue(handle) }) else {
        return;
    };
    let turns = {
        let mut state = q.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.suspended == 0 {
            return;
        }
        state.suspended -= 1;
        if state.suspended > 0 {
            0
        } else if q.main {
            usize::from(!state.pending.is_empty())
        } else if claim_schedule(q, &mut state) {
            // The turns a concurrent queue's items had may be spent already.
            if q.concurrent { state.pending.len() } else { 1 }
        } else {
            0
        }
    };
    for _ in 0..turns {
        if q.main {
            wake_main();
        } else {
            schedule(handle);
        }
    }
}

/// `dispatch_queue_t dispatch_queue_create_with_target(const char *,
/// dispatch_queue_attr_t, dispatch_queue_t target)`.
///
pub unsafe extern "C" fn queue_create_with_target(
    label: *const c_char,
    attr: u64,
    target: u64,
) -> u64 {
    let handle = unsafe { queue_create(label, attr) };
    object::retain(target);
    unsafe {
        let q = &mut *(handle as *mut Queue);
        q.target = target;
        // A serial target runs one item at a time whatever the attribute says.
        q.concurrent &= queue(target).is_none_or(|t| t.concurrent);
    }
    handle
}

impl Drop for Queue {
    fn drop(&mut self) {
        unsafe {
            object::release(self.target);
        }
    }
}

pub(crate) fn target(handle: u64) -> u64 {
    unsafe { queue(handle) }.map_or(0, |q| q.target)
}

unsafe extern "C" fn run_targeted(context: *mut c_void) {
    let handle = context as u64;
    run_one(handle);
    unsafe {
        object::release(handle);
    }
}

/// # Safety
///
/// `label` is null or a NUL-terminated C string.
unsafe fn label_of(label: *const c_char) -> String {
    if label.is_null() {
        return String::new();
    }
    unsafe { std::ffi::CStr::from_ptr(label) }
        .to_string_lossy()
        .into_owned()
}

/// `const char *dispatch_queue_get_label(dispatch_queue_t)`.
///
/// A null queue is `DISPATCH_CURRENT_QUEUE_LABEL`, which asks about the queue the
/// caller is running on.
pub unsafe extern "C" fn queue_get_label(handle: u64) -> *const c_char {
    if handle == 0 {
        return current_label();
    }
    // SAFETY: the guest holds a reference for the duration of the call.
    match unsafe { queue(handle) } {
        Some(q) => q.label.as_ptr(),
        None => c"".as_ptr(),
    }
}

/// The global concurrent queues, one per quality of service.
///
/// Never released: they are the process's, and a guest that releases one - which
/// Darwin ignores - must not be able to free it.
fn global_queue(qos: i64) -> u64 {
    static GLOBALS: OnceLock<[u64; 5]> = OnceLock::new();
    let globals = GLOBALS.get_or_init(|| {
        [
            global("com.apple.root.background-qos", true, false),
            global("com.apple.root.utility-qos", true, false),
            global("com.apple.root.default-qos", true, false),
            global("com.apple.root.user-initiated-qos", true, false),
            global("com.apple.root.user-interactive-qos", true, false),
        ]
    });
    // A guest passes either a `qos_class_t` or one of the older
    // `DISPATCH_QUEUE_PRIORITY_*`, which are small signed numbers. The two spaces do
    // not collide, so one match answers both.
    use crate::pthread::{
        QOS_CLASS_BACKGROUND, QOS_CLASS_USER_INITIATED, QOS_CLASS_USER_INTERACTIVE,
        QOS_CLASS_UTILITY,
    };
    const PRIORITY_BACKGROUND: i64 = i16::MIN as i64;
    let index = match qos {
        n if n == QOS_CLASS_BACKGROUND as i64 => 0,
        n if n == QOS_CLASS_UTILITY as i64 => 1,
        n if n == QOS_CLASS_USER_INITIATED as i64 => 3,
        n if n == QOS_CLASS_USER_INTERACTIVE as i64 => 4,
        PRIORITY_BACKGROUND => 0,
        -2 => 1,
        2 => 3,
        0 | 0x15 => 2,
        _ => return 0,
    };
    globals[index]
}

/// `dispatch_queue_t dispatch_get_global_queue(long identifier, unsigned long flags)`.
pub unsafe extern "C" fn get_global_queue(identifier: i64, flags: u64) -> u64 {
    if flags != 0 {
        return 0;
    }
    global_queue(identifier)
}

/// `_dispatch_queue_attr_concurrent`, which `DISPATCH_QUEUE_CONCURRENT` names.
///
/// Its address is the whole of it: nothing reads the object, and
/// [`queue_create`] only compares.
pub fn concurrent_attr() -> u64 {
    static ATTR: OnceLock<u64> = OnceLock::new();
    *ATTR.get_or_init(|| Box::into_raw(Box::new(0u64)) as u64)
}

/// `void dispatch_async(dispatch_queue_t, dispatch_block_t)`.
///
/// The block outlives this call, so it is copied. A copy that fails is dropped
/// rather than queued: queueing the original would run a block whose captures live
/// in the caller's frame, long after that frame is gone.
pub unsafe extern "C" fn async_(handle: u64, block: u64) {
    let Some(copied) = block::copy(block) else {
        return;
    };
    enqueue(handle, Work::Owned(copied));
}

/// Transfer an already copied block to the queue.
pub(crate) fn async_owned(handle: u64, block: u64) {
    enqueue(handle, Work::Owned(block));
}

/// `void dispatch_async_f(dispatch_queue_t, void *context, dispatch_function_t)`.
pub unsafe extern "C" fn async_f(handle: u64, context: u64, function: u64) {
    if function == 0 {
        return;
    }
    // SAFETY: a `dispatch_function_t`, called later with `context`.
    let f = unsafe { std::mem::transmute::<u64, Function>(function) };
    enqueue(handle, Work::Function(f, context));
}

/// Run `work` on `handle` and do not return until it has.
fn sync_work(handle: u64, work: Work) {
    // SAFETY: the guest holds a reference for the duration of the call.
    if unsafe { queue(handle) }.is_none() {
        return;
    }
    let mut work = Some(work);
    sync_on(handle, &mut || {
        if let Some(work) = work.take() {
            // SAFETY: guest work whose pointers are thunks.
            unsafe { work.run() }
        }
    });
}

/// Run `run` once, inside `handle` and every queue it targets.
///
/// On the calling thread, as Darwin does, so a pool whose workers are all blocked
/// cannot hold it up; only the main queue has a thread of its own. Running on the
/// queue already, or being the main thread and asked for the main queue, would wait
/// for a drain that this thread is the one responsible for. Darwin deadlocks on
/// those; running the work inline is what the caller wanted.
fn sync_on(handle: u64, run: &mut dyn FnMut()) {
    // SAFETY: the caller, or the queue targeting this one, holds a reference.
    let Some(q) = (unsafe { queue(handle) }) else {
        // Past the last target.
        return run();
    };
    if inside(handle) || (q.main && on_main_thread()) {
        return run_tracked(handle, run);
    }
    if q.main {
        let turn = Arc::new(Turn::default());
        let mut call = MainSync {
            run,
            done: Arc::clone(&turn),
        };
        enqueue(handle, Work::Function(run_main_sync, &raw mut call as u64));
        return turn.wait();
    }
    let mut state = q.state.lock().unwrap_or_else(|e| e.into_inner());
    if q.concurrent {
        if state.suspended > 0 {
            let turn = Arc::new(Turn::default());
            state.waiting.push_back(Arc::clone(&turn));
            drop(state);
            turn.wait();
        } else {
            drop(state);
        }
        return sync_on(q.target, &mut || run_tracked(handle, &mut *run));
    }
    if state.pending.is_empty() && !state.draining && state.suspended == 0 {
        state.draining = true;
        drop(state);
        sync_on(q.target, &mut || run_tracked(handle, &mut *run));
        let state = q.state.lock().unwrap_or_else(|e| e.into_inner());
        return stop_draining(handle, q, state);
    }
    let turn = Arc::new(Turn::default());
    state.pending.push_back(Item::Sync);
    state.waiting.push_back(Arc::clone(&turn));
    let needs_schedule = claim_schedule(q, &mut state);
    debug_assert!(!needs_schedule, "a waiting sync takes the queue itself");
    drop(state);
    let mut ran = false;
    while !ran {
        turn.wait();
        sync_on(q.target, &mut || ran = drain_to_sync(handle, q, run));
        let state = q.state.lock().unwrap_or_else(|e| e.into_inner());
        stop_draining(handle, q, state);
    }
}

/// Run what is ahead of the first waiting `dispatch_sync` of a serial queue this
/// thread is draining, then its `run`. False if a suspension came first.
fn drain_to_sync(handle: u64, q: &Queue, run: &mut dyn FnMut()) -> bool {
    loop {
        let mut state = q.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.suspended > 0 {
            return false;
        }
        match state.pending.pop_front() {
            Some(Item::Work(work)) => {
                drop(state);
                run_item(handle, work);
            }
            Some(Item::Sync) => {
                state.waiting.pop_front();
                drop(state);
                run_tracked(handle, run);
                return true;
            }
            None => unreachable!("a waiting sync keeps its place in line"),
        }
    }
}

/// A `dispatch_sync` handed to the main thread, on its caller's stack.
struct MainSync<'a> {
    run: &'a mut dyn FnMut(),
    done: Arc<Turn>,
}

unsafe extern "C" fn run_main_sync(context: *mut c_void) {
    // SAFETY: `sync_on` keeps the call alive until the signal below, which must
    // therefore go through a reference of its own.
    let call = unsafe { &mut *(context as *mut MainSync<'_>) };
    let done = Arc::clone(&call.done);
    (call.run)();
    done.signal();
}

/// `void dispatch_sync(dispatch_queue_t, dispatch_block_t)`.
///
/// No copy: the block cannot outlive a call that does not return until it has run.
pub unsafe extern "C" fn sync(handle: u64, block: u64) {
    if block == 0 {
        return;
    }
    sync_work(handle, Work::Borrowed(block));
}

/// `void dispatch_sync_f(dispatch_queue_t, void *context, dispatch_function_t)`.
pub unsafe extern "C" fn sync_f(handle: u64, context: u64, function: u64) {
    if function == 0 {
        return;
    }
    // SAFETY: a `dispatch_function_t`, called with `context` before this returns.
    let f = unsafe { std::mem::transmute::<u64, Function>(function) };
    sync_work(handle, Work::Function(f, context));
}

struct Timer {
    deadline: u64,
    /// Breaks ties so that two timers with one deadline keep submission order.
    seq: u64,
    queue: u64,
    work: Work,
}

// SAFETY: the block and function pointers a `Work` holds are process-wide code
// addresses and heap blocks, both valid on whichever thread runs them.
unsafe impl Send for Timer {}

struct Timers {
    state: Mutex<Armed>,
    wake: Condvar,
}

struct Armed {
    timers: Vec<Timer>,
    next_seq: u64,
}

fn timers() -> &'static Timers {
    static TIMERS: OnceLock<Timers> = OnceLock::new();
    TIMERS.get_or_init(|| Timers {
        state: Mutex::new(Armed {
            timers: Vec::new(),
            next_seq: 0,
        }),
        wake: Condvar::new(),
    })
}

/// Start the one thread that watches deadlines, if it is not running.
fn start_timer_thread() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("dispatch-timer".into())
            .spawn(timer_thread);
    });
}

/// One thread for every timer, rather than a thread per `dispatch_after`.
///
/// It holds no lock while submitting, because a submit can spawn a worker and a
/// worker can add a timer.
fn timer_thread() {
    crate::pthread::apply_start_qos(crate::pthread::QOS_CLASS_UNSPECIFIED, 0);
    let timers = timers();
    loop {
        let mut due = Vec::new();
        {
            let mut state = timers.state.lock().unwrap_or_else(|e| e.into_inner());
            let now = super::time::now();
            let mut index = 0;
            while index < state.timers.len() {
                if state.timers[index].deadline <= now {
                    due.push(state.timers.swap_remove(index));
                } else {
                    index += 1;
                }
            }
            if due.is_empty() {
                // Sleep until the earliest deadline, or until something is added.
                let wait = state
                    .timers
                    .iter()
                    .map(|t| t.deadline.saturating_sub(now))
                    .min()
                    .map(std::time::Duration::from_nanos)
                    .unwrap_or(std::time::Duration::from_millis(50))
                    .min(std::time::Duration::from_millis(50));
                let _unused = timers
                    .wake
                    .wait_timeout(state, wait)
                    .unwrap_or_else(|e| e.into_inner());
                continue;
            }
        }
        // Order is by deadline, then by submission, so two timers that came due in
        // one pass run in the order a caller would expect.
        due.sort_by_key(|t| (t.deadline, t.seq));
        for timer in due {
            enqueue(timer.queue, timer.work);
            // SAFETY: the reference taken when the timer was armed.
            unsafe { object::release(timer.queue) };
        }
    }
}

fn arm(deadline: u64, handle: u64, work: Work) {
    // A deadline that never arrives would hold the block forever; Darwin never runs
    // it either, so the block is simply dropped.
    if deadline == super::time::FOREVER {
        if let Work::Owned(b) = work {
            block::release(b);
        }
        return;
    }
    // SAFETY: the queue must outlive the wait, so the timer holds a reference.
    object::retain(handle);
    start_timer_thread();
    let timers = timers();
    let mut state = timers.state.lock().unwrap_or_else(|e| e.into_inner());
    let seq = state.next_seq;
    state.next_seq += 1;
    state.timers.push(Timer {
        deadline,
        seq,
        queue: handle,
        work,
    });
    drop(state);
    timers.wake.notify_all();
}

/// `void dispatch_after(dispatch_time_t when, dispatch_queue_t, dispatch_block_t)`.
pub unsafe extern "C" fn after(when: u64, handle: u64, block: u64) {
    let Some(copied) = block::copy(block) else {
        return;
    };
    arm(when, handle, Work::Owned(copied));
}

/// `void dispatch_after_f(dispatch_time_t, dispatch_queue_t, void *,
/// dispatch_function_t)`.
pub unsafe extern "C" fn after_f(when: u64, handle: u64, context: u64, function: u64) {
    if function == 0 {
        return;
    }
    // SAFETY: a `dispatch_function_t`, called later with `context`.
    let f = unsafe { std::mem::transmute::<u64, Function>(function) };
    arm(when, handle, Work::Function(f, context));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, AtomicU64};

    static ORDER: Mutex<Vec<u64>> = Mutex::new(Vec::new());

    /// Counts into whatever `AtomicU32` the caller passed as its context, so each
    /// test owns its own counter and the suite can run in parallel.
    unsafe extern "C" fn bump(context: *mut c_void) {
        // SAFETY: every caller below passes the address of a live `AtomicU32`.
        unsafe { &*(context as *const AtomicU32) }.fetch_add(1, Ordering::AcqRel);
    }

    fn wait_for(counter: &AtomicU32, target: u32) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while counter.load(Ordering::Acquire) < target {
            assert!(std::time::Instant::now() < deadline, "work never ran");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    unsafe extern "C" fn note(context: *mut c_void) {
        ORDER
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(context as u64);
        // Long enough that a concurrent queue would interleave, so the ordering
        // assertion below is actually testing the serial guarantee.
        std::thread::sleep(std::time::Duration::from_millis(2));
    }

    #[test]
    fn async_f_runs_on_another_thread() {
        let counter = AtomicU32::new(0);
        let at = &counter as *const _ as u64;
        let q = create_serial("async test");
        // SAFETY: a live queue, a host function, and a counter that outlives the wait.
        unsafe {
            for _ in 0..16 {
                async_f(q, at, bump as *const () as usize as u64);
            }
        }
        wait_for(&counter, 16);
        // SAFETY: giving up the create reference.
        unsafe { object::release(q) };
    }

    /// The promise a serial queue exists for: submission order, one at a time, even
    /// though any of the pool's threads may pick it up.
    #[test]
    fn a_serial_queue_keeps_order() {
        ORDER.lock().unwrap_or_else(|e| e.into_inner()).clear();
        let q = create_serial("order test");
        // SAFETY: a live queue and a host function.
        unsafe {
            for i in 1..=8u64 {
                async_f(q, i, note as *const () as usize as u64);
            }
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        loop {
            if ORDER.lock().unwrap_or_else(|e| e.into_inner()).len() == 8 {
                break;
            }
            assert!(std::time::Instant::now() < deadline, "queue never drained");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(
            *ORDER.lock().unwrap_or_else(|e| e.into_inner()),
            (1..=8u64).collect::<Vec<_>>()
        );
        // SAFETY: giving up the create reference.
        unsafe { object::release(q) };
    }

    unsafe extern "C" fn block_until_released(context: *mut c_void) {
        // SAFETY: the test passes a live `(AtomicU32, AtomicU32)`: started, released.
        let (started, released) = unsafe { &*(context as *const (AtomicU32, AtomicU32)) };
        started.store(1, Ordering::Release);
        wait_for(released, 1);
    }

    /// Work submitted while a serial queue's worker is busy waits for that worker,
    /// rather than handing the queue to the pool again where it would wake - or
    /// spawn - another thread that can only find the queue already taken.
    #[test]
    fn a_busy_serial_queue_is_not_rescheduled_per_submission() {
        const BURST: u32 = 1000;
        let gate = (AtomicU32::new(0), AtomicU32::new(0));
        let counter = AtomicU32::new(0);
        // Every time the serial queue is handed on, it lands on its target as one
        // more pending item, which makes the handoffs countable.
        let target = create_serial("burst target");
        // SAFETY: a NUL-terminated label, the serial attribute and a live target.
        let q = unsafe { queue_create_with_target(c"burst test".as_ptr(), 0, target) };
        // SAFETY: live queues, host functions, and a gate and counter that outlive
        // the waits below.
        unsafe {
            async_f(
                q,
                &gate as *const _ as u64,
                block_until_released as *const () as usize as u64,
            );
            wait_for(&gate.0, 1);
            for _ in 0..BURST {
                async_f(
                    q,
                    &counter as *const _ as u64,
                    bump as *const () as usize as u64,
                );
            }
        }
        // SAFETY: the test holds a reference to `target`.
        let handoffs = unsafe { queue(target) }.map(|t| {
            t.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pending
                .len()
        });
        gate.1.store(1, Ordering::Release);
        wait_for(&counter, BURST);
        assert_eq!(handoffs, Some(0));
        // SAFETY: giving up the create references.
        unsafe {
            object::release(q);
            object::release(target);
        }
    }

    /// `dispatch_sync` must not return before the work has run.
    #[test]
    fn sync_f_has_already_run_when_it_returns() {
        let counter = AtomicU32::new(0);
        let q = create_serial("sync test");
        // SAFETY: a live queue, a host function, and a live counter.
        unsafe {
            sync_f(
                q,
                &counter as *const _ as u64,
                bump as *const () as usize as u64,
            );
            assert_eq!(counter.load(Ordering::Acquire), 1);
            object::release(q);
        }
    }

    /// The tests that occupy every worker, one at a time: two would each hold
    /// some of the pool and wait for the rest.
    static WHOLE_POOL: Mutex<()> = Mutex::new(());

    unsafe extern "C" fn run_closure(context: *mut c_void) {
        // SAFETY: `submit_fn` boxed it, for this call alone.
        let f = unsafe { Box::from_raw(context as *mut Box<dyn FnOnce() + Send>) };
        f();
    }

    fn submit_fn(
        submit: unsafe extern "C" fn(u64, u64, u64),
        q: u64,
        f: impl FnOnce() + Send + 'static,
    ) {
        let f: Box<Box<dyn FnOnce() + Send>> = Box::new(Box::new(f));
        // SAFETY: a live queue, and a function that takes the box back once.
        unsafe {
            submit(
                q,
                Box::into_raw(f) as u64,
                run_closure as *const () as usize as u64,
            )
        };
    }

    /// Block every worker of the pool until the returned gate is set.
    fn fill_pool() -> &'static AtomicU32 {
        let started: &AtomicU32 = Box::leak(Box::default());
        let gate: &AtomicU32 = Box::leak(Box::default());
        for _ in 0..max_threads() {
            submit_fn(async_f, global_queue(0), || {
                started.fetch_add(1, Ordering::AcqRel);
                wait_for(gate, 1);
            });
        }
        wait_for(started, max_threads() as u32);
        gate
    }

    #[test]
    fn a_pool_full_of_syncs_onto_one_queue_finishes() {
        static FINISHED: AtomicU32 = AtomicU32::new(0);
        let _pool = WHOLE_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let q = create_serial("contended test");
        let gate = fill_pool();
        // Behind the blocked workers, so every one of them meets more of these
        // before anything the serial queue could hand to the pool.
        let blocks = max_threads() as u32 * 4;
        for _ in 0..blocks {
            submit_fn(async_f, global_queue(0), move || {
                submit_fn(sync_f, q, || {
                    FINISHED.fetch_add(1, Ordering::AcqRel);
                });
            });
        }
        gate.store(1, Ordering::Release);
        wait_for(&FINISHED, blocks);
    }

    #[test]
    fn a_sync_runs_after_earlier_work_without_a_free_worker() {
        static RAN: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        let _pool = WHOLE_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let gate = fill_pool();
        let q = create_serial("queued ahead test");
        let sender = std::thread::spawn(move || {
            for i in 0..3 {
                submit_fn(async_f, q, move || RAN.lock().unwrap().push(i));
            }
            submit_fn(sync_f, q, || RAN.lock().unwrap().push(3));
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !sender.is_finished() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let finished = sender.is_finished();
        gate.store(1, Ordering::Release);
        assert!(finished, "the sync waited for a worker");
        assert_eq!(*RAN.lock().unwrap(), [0, 1, 2, 3]);
        // SAFETY: giving up the create reference.
        unsafe { object::release(q) };
    }

    #[test]
    fn a_sync_runs_on_the_calling_thread() {
        let target = create_serial("sync thread target");
        // SAFETY: NUL-terminated labels, live queues, and slots that outlive the calls.
        unsafe {
            let targeting = queue_create_with_target(c"targeting".as_ptr(), 0, target);
            let concurrent = queue_create(c"concurrent".as_ptr(), concurrent_attr());
            for q in [target, targeting, concurrent, global_queue(0)] {
                let ran_on = AtomicU32::new(0);
                sync_f(
                    q,
                    &ran_on as *const _ as u64,
                    note_thread as *const () as usize as u64,
                );
                assert_eq!(ran_on.load(Ordering::Acquire), crate::pthread::id());
            }
            object::release(concurrent);
            object::release(targeting);
            object::release(target);
        }
    }

    #[test]
    fn work_submitted_during_a_sync_runs_after_it() {
        static RAN: AtomicU32 = AtomicU32::new(0);
        let q = create_serial("left over test");
        submit_fn(sync_f, q, move || {
            submit_fn(async_f, q, || {
                RAN.store(1, Ordering::Release);
            });
            std::thread::sleep(std::time::Duration::from_millis(20));
            assert_eq!(RAN.load(Ordering::Acquire), 0, "the queue was still busy");
        });
        wait_for(&RAN, 1);
        // SAFETY: giving up the create reference.
        unsafe { object::release(q) };
    }

    /// Both a suspension from before the sync, and one made by the work ahead of it.
    #[test]
    fn a_suspended_queue_holds_a_sync_back() {
        static AHEAD: AtomicU32 = AtomicU32::new(0);
        static RAN: AtomicU32 = AtomicU32::new(0);
        let settle = || std::thread::sleep(std::time::Duration::from_millis(30));
        let q = create_serial("suspended test");
        // SAFETY: a live queue throughout.
        unsafe { suspend(q) };
        submit_fn(async_f, q, move || {
            // SAFETY: as above.
            unsafe { suspend(q) };
            AHEAD.store(1, Ordering::Release);
        });
        let sender = std::thread::spawn(move || {
            submit_fn(sync_f, q, || RAN.store(1, Ordering::Release));
        });
        settle();
        assert_eq!(AHEAD.load(Ordering::Acquire), 0);
        assert_eq!(RAN.load(Ordering::Acquire), 0);
        // SAFETY: as above.
        unsafe { resume(q) };
        wait_for(&AHEAD, 1);
        settle();
        assert_eq!(RAN.load(Ordering::Acquire), 0);
        // SAFETY: as above.
        unsafe { resume(q) };
        wait_for(&RAN, 1);
        sender.join().unwrap();
        // SAFETY: giving up the create reference.
        unsafe { object::release(q) };
    }

    #[test]
    fn a_suspended_concurrent_queue_holds_a_sync_back() {
        static RAN: AtomicU32 = AtomicU32::new(0);
        // SAFETY: a NUL-terminated label, and a queue that is live throughout.
        let q = unsafe { queue_create(c"suspended concurrent".as_ptr(), concurrent_attr()) };
        unsafe { suspend(q) };
        let sender = std::thread::spawn(move || {
            submit_fn(sync_f, q, || RAN.store(1, Ordering::Release));
        });
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert_eq!(RAN.load(Ordering::Acquire), 0);
        // SAFETY: as above.
        unsafe { resume(q) };
        wait_for(&RAN, 1);
        sender.join().unwrap();
        // SAFETY: giving up the create reference.
        unsafe { object::release(q) };
    }

    #[test]
    fn a_resumed_concurrent_queue_runs_its_work_at_once() {
        static RUNNING: AtomicU32 = AtomicU32::new(0);
        static DONE: AtomicU32 = AtomicU32::new(0);
        // SAFETY: a NUL-terminated label, and a queue that is live throughout.
        let q = unsafe { queue_create(c"resumed concurrent".as_ptr(), concurrent_attr()) };
        unsafe { suspend(q) };
        for _ in 0..2 {
            submit_fn(async_f, q, || {
                RUNNING.fetch_add(1, Ordering::AcqRel);
                // Each needs the other to be running.
                wait_for(&RUNNING, 2);
                DONE.fetch_add(1, Ordering::AcqRel);
            });
        }
        // The pool spends the turns the submissions took.
        while pool().state.lock().unwrap().runnable.contains(&q) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert_eq!(RUNNING.load(Ordering::Acquire), 0);
        // SAFETY: as above.
        unsafe { resume(q) };
        wait_for(&DONE, 2);
        // SAFETY: giving up the create reference.
        unsafe { object::release(q) };
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn a_worker_does_not_keep_the_priority_its_last_work_took() {
        use crate::pthread::{BACKGROUND_NICE, QOS_CLASS_BACKGROUND, set_qos_class_self_np};
        // SAFETY: reads the calling thread's niceness.
        let nice = || unsafe { libc::getpriority(libc::PRIO_PROCESS, 0) };
        crate::pthread::testing::at_base(3, || {
            let q = create_serial("lowering test");
            // No worker takes it, so this thread can be the one.
            // SAFETY: a live queue.
            unsafe { suspend(q) };
            submit_fn(async_f, q, move || {
                // SAFETY: a valid class, for this thread.
                unsafe { set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0) };
                assert_eq!(nice(), BACKGROUND_NICE);
            });
            {
                // SAFETY: a live queue, which `run_pooled` releases once.
                let q = unsafe { queue(q) }.unwrap();
                q.state.lock().unwrap().suspended = 0;
            }
            object::retain(q);
            run_pooled(q);
            assert_eq!(nice(), 3);
            // SAFETY: giving up the create reference.
            unsafe { object::release(q) };
        });
    }

    /// Two queues sharing a serial target exclude each other, syncs included, and
    /// a concurrent one is held to its target's order.
    #[test]
    fn a_sync_waits_for_its_queues_serial_target() {
        static RAN: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        static STARTED: AtomicU32 = AtomicU32::new(0);
        static GATE: AtomicU32 = AtomicU32::new(0);
        let target = create_serial("shared target");
        // SAFETY: a NUL-terminated label and a live target.
        let q = unsafe { queue_create_with_target(c"over".as_ptr(), concurrent_attr(), target) };
        submit_fn(async_f, target, || {
            STARTED.store(1, Ordering::Release);
            wait_for(&GATE, 1);
            RAN.lock().unwrap().push(0);
        });
        wait_for(&STARTED, 1);
        let sender = std::thread::spawn(move || {
            submit_fn(async_f, q, || RAN.lock().unwrap().push(1));
            submit_fn(sync_f, q, || RAN.lock().unwrap().push(2));
        });
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert!(RAN.lock().unwrap().is_empty());
        GATE.store(1, Ordering::Release);
        sender.join().unwrap();
        assert_eq!(*RAN.lock().unwrap(), [0, 1, 2]);
        // SAFETY: giving up the create references.
        unsafe {
            object::release(q);
            object::release(target);
        }
    }

    /// A `dispatch_sync` from inside the same serial queue is a deadlock on Darwin.
    /// Running it inline is the useful answer, and this is what proves it does not
    /// instead wait for a drain that cannot happen.
    #[test]
    fn sync_onto_the_current_queue_runs_inline() {
        static NESTED: AtomicU64 = AtomicU64::new(0);
        static QUEUE: AtomicU64 = AtomicU64::new(0);

        unsafe extern "C" fn outer(_context: *mut c_void) {
            let q = QUEUE.load(Ordering::Acquire);
            // SAFETY: the queue is live for the test's duration.
            unsafe { sync_f(q, 0, inner as *const () as usize as u64) };
        }
        unsafe extern "C" fn inner(_context: *mut c_void) {
            NESTED.store(1, Ordering::Release);
        }

        let q = create_serial("reentrant test");
        QUEUE.store(q, Ordering::Release);
        // SAFETY: a live queue and host functions.
        unsafe { async_f(q, 0, outer as *const () as usize as u64) };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while NESTED.load(Ordering::Acquire) == 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "a nested sync deadlocked"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        // SAFETY: giving up the create reference.
        unsafe { object::release(q) };
    }

    /// The tests that drain the main queue, one at a time: each would run the
    /// other's work.
    static MAIN_QUEUE: Mutex<()> = Mutex::new(());

    unsafe extern "C" fn note_thread(context: u64) {
        // SAFETY: every caller passes the address of a live `AtomicU32`.
        let ran_on = unsafe { &*(context as *const AtomicU32) };
        ran_on.store(crate::pthread::id(), Ordering::Release);
    }

    /// A `dispatch_sync` to the main queue from another thread waits for the
    /// main thread rather than running where it was sent from.
    #[test]
    fn a_main_queue_sync_from_another_thread_runs_where_the_queue_is_drained() {
        let _main = MAIN_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a NUL-terminated label and a live target.
        let targeting = unsafe { queue_create_with_target(c"ui".as_ptr(), 0, main_queue()) };
        for q in [main_queue(), targeting] {
            static RAN_ON: AtomicU32 = AtomicU32::new(0);
            RAN_ON.store(0, Ordering::Release);
            let sender = std::thread::spawn(move || {
                // SAFETY: the queue outlives the call, and so does the slot.
                unsafe {
                    sync_f(
                        q,
                        &RAN_ON as *const _ as u64,
                        note_thread as *const () as usize as u64,
                    )
                };
                crate::pthread::id()
            });
            while !sender.is_finished() {
                drain_main();
                std::thread::yield_now();
            }
            let sender = sender.join().unwrap();
            assert_eq!(RAN_ON.load(Ordering::Acquire), crate::pthread::id());
            assert_ne!(RAN_ON.load(Ordering::Acquire), sender);
        }
        // SAFETY: giving up the create reference.
        unsafe { object::release(targeting) };
    }

    /// The main queue must not be drained by the pool, only by the main thread.
    #[test]
    fn the_main_queue_waits_for_a_drain() {
        let _main = MAIN_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let counter = AtomicU32::new(0);
        // SAFETY: the main queue is live for the process, and so is the counter.
        unsafe {
            async_f(
                main_queue(),
                &counter as *const _ as u64,
                bump as *const () as usize as u64,
            )
        };
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(
            counter.load(Ordering::Acquire),
            0,
            "no worker may run main-queue work"
        );
        drain_main();
        assert_eq!(counter.load(Ordering::Acquire), 1);
    }

    #[test]
    fn a_timer_runs_after_its_deadline_and_not_before() {
        let counter = AtomicU32::new(0);
        let q = create_serial("timer test");
        let deadline =
            unsafe { crate::dispatch::time::time(crate::dispatch::time::NOW, 60_000_000) };
        // SAFETY: a live queue, a host function, and a counter that outlives the wait.
        unsafe {
            after_f(
                deadline,
                q,
                &counter as *const _ as u64,
                bump as *const () as usize as u64,
            )
        };
        std::thread::sleep(std::time::Duration::from_millis(10));
        assert_eq!(counter.load(Ordering::Acquire), 0, "fired early");
        wait_for(&counter, 1);
        // SAFETY: giving up the create reference.
        unsafe { object::release(q) };
    }

    #[test]
    fn a_global_queue_is_the_same_object_each_time() {
        // SAFETY: no memory is touched.
        unsafe {
            assert_eq!(get_global_queue(0, 0), get_global_queue(0, 0));
            assert_ne!(get_global_queue(0, 0), main_queue());
        }
    }

    #[test]
    fn a_label_survives_the_round_trip() {
        let label = c"com.example.q";
        // SAFETY: a live C string, and the queue is released below.
        unsafe {
            let q = queue_create(label.as_ptr(), 0);
            assert_eq!(std::ffi::CStr::from_ptr(queue_get_label(q)), label);
            object::release(q);
        }
    }
}
