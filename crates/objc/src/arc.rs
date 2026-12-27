use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::address::{AddressMap, ShardedAddressMap};
use crate::object::Id;

const SHARDS: usize = 64;

static COUNTS: [Mutex<AddressMap<usize>>; SHARDS] =
    [const { Mutex::new(HashMap::with_hasher(std::hash::BuildHasherDefault::new())) }; SHARDS];

fn counts(object: Id) -> MutexGuard<'static, AddressMap<usize>> {
    let shard = (crate::address::mix(object as u64) >> 58) as usize % SHARDS;
    COUNTS[shard].lock().unwrap_or_else(|e| e.into_inner())
}

/// Extra references no number of releases gets through.
const IMMORTAL: usize = usize::MAX / 4;

/// The extra references an object is left with by its last release, until its
/// memory is reused. Midway through the upper half, so that the retains and
/// releases a `-dealloc` makes of itself neither revive it nor end it twice.
const DYING: usize = usize::MAX / 4 * 3;

/// Whether `extra` references are those of an object whose last release has
/// happened: [`DYING`], or the wrapped zero just before it is stored.
fn is_dying_count(extra: usize) -> bool {
    extra > usize::MAX / 2
}

/// How an `OS_object` counts references: `(retain, release, count)`.
///
/// A dispatch object keeps its count in its own header, where `dispatch_retain`
/// reads it. Counting ARC's references here instead would split one object's
/// count in two, and a release that finds nothing here frees the object - even
/// the main queue, which must outlive the process.
///
/// Whoever frees one calls [`clear_weak_references`] first, after its count
/// has reached zero.
pub struct OsObjectRefcount {
    pub retain: fn(Id),
    /// Add a reference unless the last has gone, saying whether it did. Runs
    /// with a weak table lock held, so it may call nothing.
    pub try_retain: fn(Id) -> bool,
    pub release: fn(Id),
    pub count: fn(Id) -> usize,
}

static OS_OBJECT_REFCOUNT: OnceLock<OsObjectRefcount> = OnceLock::new();

/// Install the refcount `OS_object`s use. The first installation wins.
pub fn set_os_object_refcount(refcount: OsObjectRefcount) {
    let _ = OS_OBJECT_REFCOUNT.set(refcount);
}

/// The refcount `object` uses, if it is an `OS_object`.
fn os_object_refcount(object: Id) -> Option<&'static OsObjectRefcount> {
    let refcount = OS_OBJECT_REFCOUNT.get()?;
    // The `isa` compared, not resolved to a class: the one class this asks
    // about is this runtime's own, so nothing else is it.
    // SAFETY: a live object, whose first word is the `isa`.
    let isa = unsafe { crate::object::isa(object) };
    std::ptr::eq(isa, crate::class::ptr(crate::class::os_object_class())).then_some(refcount)
}

/// The word `object` keeps its extra references in, if its class counts
/// inline. See [`crate::class::Class::count_inline`].
#[inline]
fn inline_count<'a>(object: Id) -> Option<&'a AtomicUsize> {
    // SAFETY: a live object, whose first word is the `isa`.
    let class = unsafe { crate::object::class_of(object) }?;
    inline_count_in(object, class)
}

/// [`inline_count`], for `object` as an instance of `class`.
#[inline]
fn inline_count_in<'a>(object: Id, class: &crate::class::Class) -> Option<&'a AtomicUsize> {
    let offset = class.inline_count_offset()?;
    // SAFETY: `count_inline`'s contract: the instance is at least `offset`
    // plus one word long, and the word is aligned because the instance size
    // is a whole number of words.
    Some(unsafe { &*((object as *mut u8).add(offset) as *const AtomicUsize) })
}

/// The count of an object of a class that keeps it in the instance, found from the
/// object's class pointer alone. None says nothing: the long way decides.
#[inline(always)]
fn own_count<'a>(object: Id) -> Option<&'a AtomicUsize> {
    if crate::debug::enabled() {
        return None;
    }
    // SAFETY: a live object starts with its class pointer. A class is an object too,
    // and its metaclass keeps no count.
    let class = crate::class::in_arena(unsafe { *(object as *const *const crate::class::Class) })?;
    inline_count_in(object, class)
}

/// Add a reference to an object counted in `word`.
#[inline]
fn retain_inline(object: Id, word: &AtomicUsize) {
    if word.fetch_add(1, Ordering::Relaxed) == usize::MAX && crate::debug::enabled() {
        crate::fail!("objc debug: retain count overflow for {object:p}");
    }
}

/// Acquire a reference from a non-owning registry. The last release takes the
/// extra-reference count from zero to `usize::MAX`, then [`DYING`].
///
/// # Safety
/// The caller keeps the inline-counted object's storage allocated and its
/// class stable through this call, even if deallocation has already begun.
pub unsafe fn try_retain_inline(object: Id) -> bool {
    inline_count(object).is_some_and(|word| {
        word.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
            (!is_dying_count(n)).then(|| n + 1)
        })
        .is_ok()
    })
}

/// Drop a reference from an object counted in `word`, saying whether it was
/// the last. Zero extra references is a count of one, as in the table. The
/// last leaves the word [`DYING`].
#[inline]
fn release_inline(word: &AtomicUsize) -> bool {
    if word.fetch_sub(1, Ordering::Release) != 0 {
        return false;
    }
    // Everything every other owner did happens before the deallocation.
    std::sync::atomic::fence(Ordering::Acquire);
    word.store(DYING, Ordering::Relaxed);
    true
}

/// [`release_inline`], for an object counted in the table.
fn release_counted(object: Id) -> bool {
    let mut map = counts(object);
    let extra = map.entry(object as usize).or_insert(0);
    if *extra != 0 {
        *extra -= 1;
        return false;
    }
    *extra = DYING;
    true
}

/// [`inline_count`], for use with a weak table lock held: it never realizes a
/// class, which can run guest code. Registering a weak reference already has.
fn realized_inline_count<'a>(object: Id) -> Option<&'a AtomicUsize> {
    // SAFETY: a live object, whose first word is the `isa`.
    let isa = unsafe { crate::object::isa(object) };
    if !crate::class::is_known(isa) {
        return None;
    }
    // SAFETY: a class this runtime built or adopted.
    inline_count_in(object, unsafe { &*isa })
}

/// Whether `object`'s last release has happened.
fn is_dying(object: Id) -> bool {
    // SAFETY: an object still in memory; see [`retain`].
    if unsafe { crate::block::is_block(object) } {
        return crate::block::is_dying(object);
    }
    if let Some(word) = realized_inline_count(object) {
        return is_dying_count(word.load(Ordering::Acquire));
    }
    if let Some(refcount) = os_object_refcount(object) {
        return (refcount.count)(object) == 0;
    }
    counts(object)
        .get(&(object as usize))
        .is_some_and(|extra| is_dying_count(*extra))
}

/// Add a reference unless `object`'s last release has happened, saying whether
/// it did. In one step with the count, so it cannot revive a dying object.
fn try_retain(object: Id) -> bool {
    if crate::class::is_known(object as *const crate::class::Class) {
        return true;
    }
    // SAFETY: an object still in memory; see [`retain`].
    if unsafe { crate::block::is_block(object) } {
        return crate::block::try_retain(object);
    }
    if let Some(word) = realized_inline_count(object) {
        return word
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |extra| {
                (!is_dying_count(extra)).then_some(extra + 1)
            })
            .is_ok();
    }
    if let Some(refcount) = os_object_refcount(object) {
        return (refcount.try_retain)(object);
    }
    let mut map = counts(object);
    let extra = map.entry(object as usize).or_insert(0);
    if is_dying_count(*extra) {
        return false;
    }
    *extra += 1;
    true
}

/// Carry `object`'s extra references from where `from` counts them to where
/// `to` does, for an object whose class is being replaced.
///
/// A subclass counts where its superclass does, so the swaps KVO and the like
/// make move nothing. Between a class counted inline and one counted in the
/// table, a retain on another thread while the class changes can be lost;
/// nothing does that to an object other threads are using.
pub(crate) fn move_count(
    object: Id,
    from: Option<&'static crate::class::Class>,
    to: &'static crate::class::Class,
) {
    let from_offset = from.and_then(|class| class.inline_count_offset());
    if from_offset == to.inline_count_offset() {
        return;
    }
    let extra = match from.and_then(|class| inline_count_in(object, class)) {
        Some(word) => word.swap(0, Ordering::AcqRel),
        None => counts(object).remove(&(object as usize)).unwrap_or(0),
    };
    match inline_count_in(object, to) {
        Some(word) => word.store(extra, Ordering::Release),
        None if extra > 0 => {
            counts(object).insert(object as usize, extra);
        }
        None => {}
    }
}

/// Start a fresh copy of an inline-counted object at one reference: the
/// bytes it was copied from carried the original's count.
pub(crate) fn reset_inline_count(object: Id) {
    if let Some(word) = inline_count(object) {
        word.store(0, Ordering::Release);
    }
}

/// Add a reference. Returns `object`, as `objc_retain` does.
pub fn retain(object: Id) -> Id {
    if object.is_null() {
        return object;
    }
    if let Some(word) = own_count(object) {
        retain_inline(object, word);
        return object;
    }
    crate::debug::validate(object, "retain");
    if crate::class::is_known(object as *const crate::class::Class) {
        return object;
    }
    // A block counts its own references, in its `flags` word: see
    // `crate::block`. Retaining one here would leave the count in the block
    // untouched and a stack block on the stack.
    // SAFETY: a live object, whose first word is the `isa`.
    if unsafe { crate::block::is_block(object) } {
        return crate::block::copy(object);
    }
    if let Some(word) = inline_count(object) {
        retain_inline(object, word);
        return object;
    }
    if let Some(refcount) = os_object_refcount(object) {
        (refcount.retain)(object);
        return object;
    }
    let mut map = counts(object);
    let extra = map.entry(object as usize).or_insert(0);
    if crate::debug::enabled() {
        *extra = extra
            .checked_add(1)
            .unwrap_or_else(|| crate::fail!("objc debug: retain count overflow for {object:p}"));
    } else {
        *extra += 1;
    }
    object
}

/// Pin `object` for the life of the process: no number of releases frees it.
///
/// For singletons a guest is handed unowned and may over-release. Blocks and
/// `OS_object`s keep their counts elsewhere, where a pin here would not reach.
pub fn make_immortal(object: Id) {
    if object.is_null() || crate::class::is_known(object as *const crate::class::Class) {
        return;
    }
    // SAFETY: a live object; see [`retain`].
    if unsafe { crate::block::is_block(object) } || os_object_refcount(object).is_some() {
        crate::fail!("make_immortal: {object:p} does not use this runtime's refcount");
    }
    if let Some(word) = inline_count(object) {
        word.store(IMMORTAL, Ordering::Release);
        return;
    }
    counts(object).insert(object as usize, IMMORTAL);
}

/// Drop a reference, deallocating at zero.
///
/// Deallocation is `-dealloc` if the class implements it, and a plain `free`
/// otherwise - the same order Apple's runtime uses, and the reason a class that
/// owns memory gets a chance to give it back.
pub fn release(object: Id) {
    if object.is_null() {
        return;
    }
    if let Some(word) = own_count(object) {
        if release_inline(word) {
            last_release(object);
        }
        return;
    }
    crate::debug::validate(object, "release");
    if crate::class::is_known(object as *const crate::class::Class) {
        return;
    }
    // SAFETY: a live object; see [`retain`].
    if unsafe { crate::block::is_block(object) } {
        return crate::block::release(object);
    }
    if let Some(word) = inline_count(object) {
        if release_inline(word) {
            last_release(object);
        }
        return;
    }
    if let Some(refcount) = os_object_refcount(object) {
        return (refcount.release)(object);
    }
    if release_counted(object) {
        last_release(object);
    }
}

/// The current reference count, as `-retainCount` reports it: zero once the
/// last release has happened.
pub fn retain_count(object: Id) -> usize {
    if object.is_null() {
        return 0;
    }
    crate::debug::validate(object, "retainCount");
    if crate::class::is_known(object as *const crate::class::Class) {
        return usize::MAX;
    }
    if let Some(refcount) = os_object_refcount(object) {
        return (refcount.count)(object);
    }
    let extra = match inline_count(object) {
        Some(word) => word.load(Ordering::Acquire),
        None => counts(object).get(&(object as usize)).copied().unwrap_or(0),
    };
    match is_dying_count(extra) {
        true => 0,
        false => 1 + extra,
    }
}

/// Drop `object`'s entry, which outlives every reference to it, before its
/// memory is reused for another object.
pub(crate) fn forget_count(object: Id) {
    let released = match inline_count(object) {
        // An inline count goes with the memory it lives in.
        Some(word) => is_dying_count(word.load(Ordering::Acquire)),
        None => counts(object)
            .remove(&(object as usize))
            .is_some_and(is_dying_count),
    };
    // A class counting its own references sends itself `-dealloc`, and never
    // comes through `release`.
    if !released {
        clear_weak_references(object);
    }
}

static LAST_RELEASE: OnceLock<fn(Id) -> bool> = OnceLock::new();

/// Has `hook` take the instances of [`crate::class::Class::bury`]'s classes when their
/// last reference goes. One it returns true for is its own to [`deallocate`] later.
pub fn on_last_release(hook: fn(Id) -> bool) {
    let _ = LAST_RELEASE.set(hook);
}

fn last_release(object: Id) {
    // The hook first: without one, no dealloc pays for finding the class.
    if let Some(hook) = LAST_RELEASE.get()
        // SAFETY: the object is live until it is deallocated.
        && unsafe { crate::object::class_of(object) }.is_some_and(|class| class.is_buried())
    {
        // Nobody may find it again, whenever its memory goes.
        clear_weak_references(object);
        if hook(object) {
            return;
        }
    }
    deallocate(object);
}

/// Runs an object's `dealloc`, once nothing refers to it.
/// Send `-dealloc` if there is one, then give the memory back.
pub fn deallocate(object: Id) {
    crate::debug::begin_deallocation(object);
    clear_weak_references(object);
    let dealloc = crate::sel!("dealloc");
    // SAFETY: `object` is an object this runtime allocated.
    if let Some(class) = unsafe { crate::object::class_of(object) }
        && let Some(method) = class.method(dealloc)
    {
        let imp = method.implementation();
        // SAFETY: `-dealloc` is `void (*)(id, SEL)` in every Objective-C there
        // has ever been.
        let f: unsafe extern "C" fn(Id, crate::sel::Sel) = unsafe { std::mem::transmute(imp) };
        // SAFETY: as above. An override is expected to end by calling super's,
        // and `NSObject`'s is what frees.
        unsafe { f(object, dealloc) };
        crate::debug::require_finalized(object);
        return;
    }
    // SAFETY: nothing holds a reference; see `release`.
    unsafe { crate::object::dispose_instance(object) };
}

/// Free an object whose `-dealloc` chain has finished. `NSObject`'s `-dealloc`.
pub fn finalize(object: Id) {
    // SAFETY: reached only from the end of a `-dealloc` chain.
    unsafe { crate::object::dispose_instance(object) }
}

thread_local! {
    /// The autorelease stack for this thread: one `Vec` of objects per pool.
    static POOLS: std::cell::RefCell<Vec<Pool>> = const { std::cell::RefCell::new(Vec::new()) };
}

struct Pool {
    token: *mut c_void,
    objects: Vec<Id>,
}

/// The sentinel `objc_autoreleasePoolPop` is given back.
///
/// The depth of the pool that was pushed, plus one so it is never null. Apple
/// returns an interior pointer; nothing may read it either way.
/// The token of a pool pushed after this thread's pools were destroyed: a
/// destructor running at thread exit gets one, and popping it does nothing.
/// No real token is this value.
const DEAD_POOL: *mut c_void = usize::MAX as *mut c_void;

pub fn pool_push() -> *mut c_void {
    POOLS
        .try_with(|pools| {
            let mut pools = pools.borrow_mut();
            let token = if crate::debug::enabled() {
                crate::debug::new_pool(thread_id())
            } else {
                (pools.len() + 1) as *mut c_void
            };
            pools.push(Pool {
                token,
                objects: Vec::new(),
            });
            token
        })
        .unwrap_or(DEAD_POOL)
}

/// Release everything added since the matching [`pool_push`].
///
/// Pools nest, so a token naming an outer pool pops the inner ones too - which
/// is what happens when a `@autoreleasepool` unwinds past one.
///
/// A pool stays in place while its objects are released, so what a `-dealloc`
/// autoreleases meanwhile joins it and is released by the same pop.
pub fn pool_pop(token: *mut c_void) {
    if token == DEAD_POOL {
        return;
    }
    if crate::debug::enabled() {
        let Ok(found) =
            POOLS.try_with(|pools| pools.borrow().iter().any(|pool| pool.token == token))
        else {
            return;
        };
        crate::debug::validate_pool(token, thread_id());
        if !found {
            crate::fail!(
                "objc debug: autorelease pool token {token:p} is not on this thread's stack"
            );
        }
    }
    let _ = POOLS.try_with(|pools| {
        loop {
            let mut stack = pools.borrow_mut();
            let Some(pool) = stack.last_mut() else {
                if crate::debug::enabled() {
                    crate::fail!("objc debug: autorelease pool pop with an empty pool stack");
                }
                return;
            };
            let drained = pool.token;
            let objects = std::mem::take(&mut pool.objects);
            if objects.is_empty() {
                stack.pop();
            }
            // A `-dealloc` autoreleases, and pushes and pops pools of its own.
            drop(stack);
            // Before the releases: a `-dealloc` popping this pool too is a fault.
            if crate::debug::enabled() {
                crate::debug::pool_popped(drained);
            }
            if objects.is_empty() && drained == token {
                return;
            }
            for object in objects {
                release(object);
            }
        }
    });
}

/// Hand `object` to the innermost pool. Returns `object`.
///
/// With no pool at all the object is leaked rather than released, and said so
/// once: releasing it here would be a use-after-free in the caller, which is
/// strictly worse than a leak.
pub fn autorelease(object: Id) -> Id {
    if object.is_null() {
        return object;
    }
    crate::debug::validate(object, "autorelease");
    let pushed = POOLS.try_with(|pools| match pools.borrow_mut().last_mut() {
        Some(pool) => pool.objects.push(object),
        None => no_pool(),
    });
    if pushed.is_err() {
        no_pool();
    }
    object
}

fn no_pool() {
    use std::sync::atomic::{AtomicBool, Ordering};
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Ordering::Relaxed) {
        eprintln!("rosemary: objc: autorelease with no pool in place; leaking");
    }
}

/// A reference held across calls into the program, which may drop its own.
/// Unlike an autoreleased one it may be taken on an object in its `-dealloc`.
pub struct Held(Id);

impl Held {
    pub fn new(object: Id) -> Self {
        Self(retain(object))
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        release(self.0);
    }
}

/// The `__weak` slots pointing at each object.
type WeakSlots = AddressMap<Vec<usize>>;

/// Every live `__weak` slot, by the object it points at.
///
/// A slot holding an object is read, written and unregistered only with that
/// object's shard locked, and an object is freed only after its slots were
/// nulled under the same lock. So an object found in a slot under the lock is
/// still in memory, and its count says whether it is dying. No guest code runs
/// with a shard locked; a count's own lock may be taken inside it.
static WEAK: ShardedAddressMap<Vec<usize>> = ShardedAddressMap::new();

/// `slot`, which a deallocation on another thread may be nulling.
///
/// # Safety
///
/// `slot` is a word of initialized weak storage.
unsafe fn weak_word<'a>(slot: *mut Id) -> &'a AtomicPtr<c_void> {
    // SAFETY: the caller's obligation.
    unsafe { AtomicPtr::from_ptr(slot) }
}

/// Register `slot` as pointing at `object`, answering what it may hold: nil
/// for an object already dying, whose slots have been nulled.
fn register_weak(slots: &mut WeakSlots, slot: *mut Id, object: Id) -> Id {
    if object.is_null() || is_dying(object) {
        return std::ptr::null_mut();
    }
    slots
        .entry(object as usize)
        .or_default()
        .push(slot as usize);
    object
}

fn unregister_weak(slots: &mut WeakSlots, slot: *mut Id, object: Id) {
    if let Some(registered) = slots.get_mut(&(object as usize)) {
        registered.retain(|s| *s != slot as usize);
        if registered.is_empty() {
            slots.remove(&(object as usize));
        }
    }
}

/// Point `slot` at `object`, registering it to be zeroed on deallocation.
/// Returns what it now holds, which is nil if `object` is deallocating.
pub fn store_weak(slot: *mut Id, object: Id) -> Id {
    crate::debug::weak_store(slot, object);
    // Realizes the class; see [`realized_inline_count`].
    // SAFETY: null or an object the caller keeps in memory.
    let _ = unsafe { crate::object::class_of(object) };
    // SAFETY: the caller owns `slot`, which is a word of its own storage.
    let word = unsafe { weak_word(slot) };
    loop {
        let old = word.load(Ordering::Acquire);
        let (mut shard, mut old_shard) = WEAK.write_pair(object as usize, old as usize);
        // Nulled or stored to before the lock was held.
        if word.load(Ordering::Acquire) != old {
            continue;
        }
        unregister_weak(old_shard.as_deref_mut().unwrap_or(&mut *shard), slot, old);
        let object = register_weak(&mut shard, slot, object);
        word.store(object, Ordering::Release);
        return object;
    }
}

/// The object in `slot`, retained, or nil if its last release has happened.
pub fn load_weak_retained(slot: *mut Id) -> Id {
    crate::debug::weak_load(slot, "objc_loadWeakRetained");
    // SAFETY: the caller owns `slot`.
    let word = unsafe { weak_word(slot) };
    loop {
        let object = word.load(Ordering::Acquire);
        if object.is_null() {
            return object;
        }
        let _shard = WEAK.read(object as usize);
        // Nulled or stored to before the lock was held.
        if word.load(Ordering::Acquire) != object {
            continue;
        }
        return match try_retain(object) {
            true => object,
            false => std::ptr::null_mut(),
        };
    }
}

/// Unregister `slot` and clear it. Nothing writes to it afterwards.
pub fn destroy_weak(slot: *mut Id) {
    crate::debug::weak_destroy(slot);
    // SAFETY: the caller owns `slot`.
    let word = unsafe { weak_word(slot) };
    loop {
        let object = word.load(Ordering::Acquire);
        if object.is_null() {
            return;
        }
        let mut shard = WEAK.write(object as usize);
        // Nulled before the lock was held.
        if word.load(Ordering::Acquire) != object {
            continue;
        }
        unregister_weak(&mut shard, slot, object);
        word.store(std::ptr::null_mut(), Ordering::Release);
        return;
    }
}

/// Initialize uninitialized weak storage. Returns what it now holds, as
/// [`store_weak`] does.
pub fn init_weak(slot: *mut Id, object: Id) -> Id {
    crate::debug::weak_init(slot, object);
    if object.is_null() {
        // SAFETY: the caller supplies a writable word of uninitialized storage.
        unsafe { slot.write(object) };
        return object;
    }
    // Realizes the class; see [`realized_inline_count`].
    // SAFETY: an object the caller keeps in memory.
    let _ = unsafe { crate::object::class_of(object) };
    let mut shard = WEAK.write(object as usize);
    let object = register_weak(&mut shard, slot, object);
    // SAFETY: as above.
    unsafe { slot.write(object) };
    object
}

/// Initialize the uninitialized weak storage `to` with what `from` holds.
pub fn copy_weak(to: *mut Id, from: *mut Id) {
    crate::debug::weak_load(from, "objc_copyWeak");
    // The object is not named: it may be freed before the lock is held.
    crate::debug::weak_init(to, std::ptr::null_mut());
    // SAFETY: the caller owns `from`.
    let word = unsafe { weak_word(from) };
    loop {
        let object = word.load(Ordering::Acquire);
        if object.is_null() {
            // SAFETY: the caller supplies a writable word.
            unsafe { to.write(object) };
            return;
        }
        let mut shard = WEAK.write(object as usize);
        // Nulled or stored to before the lock was held.
        if word.load(Ordering::Acquire) != object {
            continue;
        }
        let object = register_weak(&mut shard, to, object);
        // SAFETY: as above.
        unsafe { to.write(object) };
        return;
    }
}

/// Zero every weak slot that pointed at `object`, whose last release has
/// happened and whose memory is still intact.
pub fn clear_weak_references(object: Id) {
    // Asked under the shard's shared lock first: nearly every object freed was
    // never pointed at weakly, and the exclusive lock would serialize every
    // thread freeing anything in that shard.
    if !WEAK.read(object as usize).contains_key(&(object as usize)) {
        return;
    }
    let mut shard = WEAK.write(object as usize);
    // Nulled with the shard locked: a slot's owner may free it as soon as
    // `destroy_weak` returns.
    for slot in shard.remove(&(object as usize)).into_iter().flatten() {
        // SAFETY: registered, so not yet destroyed. This is the whole point of
        // the registration: the owner is about to read a pointer that would
        // otherwise dangle.
        unsafe { weak_word(slot as *mut Id) }.store(std::ptr::null_mut(), Ordering::Release);
    }
}

/// One recursive lock per object, created on first use and never reclaimed.
static MONITORS: ShardedAddressMap<&'static Monitor> = ShardedAddressMap::new();

/// A recursive mutex, which is what `@synchronized` needs and what a plain
/// `Mutex` is not: the same thread may enter twice.
struct Monitor {
    owner: Mutex<Option<(u64, usize)>>,
    condition: std::sync::Condvar,
}

fn monitor(object: Id) -> &'static Monitor {
    if let Some(monitor) = MONITORS.read(object as usize).get(&(object as usize)) {
        return monitor;
    }
    MONITORS
        .write(object as usize)
        .entry(object as usize)
        .or_insert_with(|| {
            Box::leak(Box::new(Monitor {
                owner: Mutex::new(None),
                condition: std::sync::Condvar::new(),
            }))
        })
}

fn thread_id() -> u64 {
    // A value unique to this thread for as long as it runs, which is all the
    // recursion check needs.
    thread_local! {
        static SLOT: u8 = const { 0 };
    }
    SLOT.with(|slot| slot as *const u8 as u64)
}

pub fn sync_enter(object: Id) {
    if object.is_null() {
        return;
    }
    crate::debug::validate(object, "objc_sync_enter");
    let monitor = monitor(object);
    let me = thread_id();
    let mut owner = monitor.owner.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        match *owner {
            Some((holder, ref mut depth)) if holder == me => {
                *depth += 1;
                return;
            }
            None => {
                *owner = Some((me, 1));
                return;
            }
            Some(_) => {
                owner = monitor
                    .condition
                    .wait(owner)
                    .unwrap_or_else(|e| e.into_inner());
            }
        }
    }
}

pub fn sync_exit(object: Id) {
    if object.is_null() {
        return;
    }
    crate::debug::validate(object, "objc_sync_exit");
    let monitor = monitor(object);
    let mut owner = monitor.owner.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((holder, ref mut depth)) = *owner
        && holder == thread_id()
    {
        *depth -= 1;
        if *depth == 0 {
            *owner = None;
            monitor.condition.notify_one();
        }
        return;
    }
    if crate::debug::enabled() {
        crate::fail!(
            "objc debug: objc_sync_exit({object:p}) without a matching enter on this thread"
        );
    }
}

/// `objc_setAssociatedObject`'s table: per object, its values by key, and
/// whether this table holds a reference to each.
///
/// Addresses rather than pointers, so the table is `Send` without an assertion
/// this crate would then have to justify.
static ASSOCIATIONS: ShardedAddressMap<Associations> = ShardedAddressMap::new();

/// One object's associations: by key, the value and whether it is owned.
type Associations = AddressMap<(usize, bool)>;

/// Set once anything is associated, so the many objects freed in a program
/// that never associates anything skip the table.
static ANY_ASSOCIATED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `objc_AssociationPolicy`.
pub const OBJC_ASSOCIATION_ASSIGN: usize = 0;
pub const OBJC_ASSOCIATION_RETAIN_NONATOMIC: usize = 1;
pub const OBJC_ASSOCIATION_COPY_NONATOMIC: usize = 3;
pub const OBJC_ASSOCIATION_RETAIN: usize = 0x301;
pub const OBJC_ASSOCIATION_COPY: usize = 0x303;

/// A policy's low byte: bit 0 retains, and `3` copies.
const POLICY_RETAIN: usize = 1;
const POLICY_COPY: usize = 3;

/// [`set_associated_with_policy`] with `OBJC_ASSOCIATION_ASSIGN`.
pub fn set_associated(object: Id, key: *const c_void, value: Id) {
    set_associated_with_policy(object, key, value, OBJC_ASSOCIATION_ASSIGN);
}

/// `objc_setAssociatedObject`: the table retains or copies `value` as
/// `policy` says, and lets go of what the key held before.
pub fn set_associated_with_policy(object: Id, key: *const c_void, value: Id, policy: usize) {
    crate::debug::validate(object, "objc_setAssociatedObject");
    crate::debug::validate(value, "objc_setAssociatedObject value");
    if object.is_null() {
        return;
    }
    let (value, owned) = match policy & 0xff {
        _ if value.is_null() => (value, false),
        POLICY_COPY => {
            // SAFETY: an object, sent `-copy`, which answers one it owns.
            let copy = unsafe {
                let f: unsafe extern "C" fn(Id, crate::sel::Sel) -> Id =
                    std::mem::transmute(crate::msg::entry());
                f(value, crate::sel!("copy"))
            };
            (copy, true)
        }
        p if p & POLICY_RETAIN != 0 => (retain(value), true),
        _ => (value, false),
    };
    ANY_ASSOCIATED.store(true, std::sync::atomic::Ordering::Release);
    let previous = {
        let mut map = ASSOCIATIONS.write(object as usize);
        let entries = map.entry(object as usize).or_default();
        let previous = match value.is_null() {
            true => entries.remove(&(key as usize)),
            false => entries.insert(key as usize, (value as usize, owned)),
        };
        if entries.is_empty() {
            map.remove(&(object as usize));
        }
        previous
    };
    // Released with the table unlocked: a release can run a `-dealloc` that
    // associates or removes associations itself.
    if let Some((old, true)) = previous {
        release(old as Id);
    }
}

/// A plain word kept against `object` under `key`, dropped with the object's
/// associations. Not an object, so nothing is retained or validated; zero
/// removes it.
pub fn set_associated_word(object: Id, key: *const c_void, word: usize) {
    crate::debug::validate(object, "objc_setAssociatedObject");
    if object.is_null() {
        return;
    }
    ANY_ASSOCIATED.store(true, std::sync::atomic::Ordering::Release);
    let mut map = ASSOCIATIONS.write(object as usize);
    let entries = map.entry(object as usize).or_default();
    match word {
        0 => entries.remove(&(key as usize)),
        word => entries.insert(key as usize, (word, false)),
    };
    if entries.is_empty() {
        map.remove(&(object as usize));
    }
}

/// `objc_removeAssociatedObjects`, which an object's destruction also runs.
pub fn remove_associated(object: Id) {
    if !ANY_ASSOCIATED.load(std::sync::atomic::Ordering::Acquire) || object.is_null() {
        return;
    }
    // As for weak references: the shared lock answers the common case.
    if !ASSOCIATIONS
        .read(object as usize)
        .contains_key(&(object as usize))
    {
        return;
    }
    let removed = ASSOCIATIONS
        .write(object as usize)
        .remove(&(object as usize));
    for (value, owned) in removed
        .into_iter()
        .flat_map(|entries| entries.into_values())
    {
        if owned {
            release(value as Id);
        }
    }
}

pub fn associated(object: Id, key: *const c_void) -> Id {
    crate::debug::validate(object, "objc_getAssociatedObject");
    ASSOCIATIONS
        .read(object as usize)
        .get(&(object as usize))
        .and_then(|entries| entries.get(&(key as usize)))
        .map_or(std::ptr::null_mut(), |(v, _)| *v as Id)
}

#[cfg(test)]
mod lifetime_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static DEALLOCATED: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn counting_dealloc(object: Id, _sel: crate::sel::Sel) {
        DEALLOCATED.fetch_add(1, Ordering::SeqCst);
        finalize(object);
    }

    /// An object retained and released back to one reference many times keeps
    /// its count, and is freed once, by the release which ends the last one.
    #[test]
    fn an_object_released_back_to_one_reference_is_freed_by_its_last_release() {
        crate::bootstrap();
        let nsobject = crate::class::lookup(c"NSObject").expect("NSObject");
        let class = crate::class::allocate_pair(Some(nsobject), c"RosemaryCountedDealloc", 0)
            .expect("an unused name");
        assert!(class.add_method(
            crate::sel!("dealloc"),
            counting_dealloc as crate::class::Imp,
            c"v16@0:8",
        ));
        crate::class::register_pair(class);
        let object = crate::object::create_instance(class, 0);
        for _ in 0..3 {
            retain(object);
            retain(object);
            assert_eq!(retain_count(object), 3);
            release(object);
            release(object);
            assert_eq!(retain_count(object), 1);
        }
        assert_eq!(DEALLOCATED.load(Ordering::SeqCst), 0);
        release(object);
        assert_eq!(DEALLOCATED.load(Ordering::SeqCst), 1);
    }

    thread_local! {
        /// Objects [`pooling_dealloc`] ended on this thread.
        static POOLING_FREED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    /// Autoreleases what the object's payload names - once inside a pool of
    /// its own, once into the pool being drained.
    unsafe extern "C" fn pooling_dealloc(object: Id, _sel: crate::sel::Sel) {
        POOLING_FREED.set(POOLING_FREED.get() + 1);
        // SAFETY: an instance of [`pooling_chain`]'s class.
        let next = unsafe { *(object as *const Id).add(1) };
        let pool = pool_push();
        autorelease(retain(next));
        pool_pop(pool);
        assert!(next.is_null() || retain_count(next) == 1);
        autorelease(next);
        finalize(object);
    }

    /// An object whose `-dealloc` autoreleases the next of `length`.
    fn pooling_chain(length: usize) -> Id {
        static CLASS: std::sync::LazyLock<&crate::class::Class> = std::sync::LazyLock::new(|| {
            crate::bootstrap();
            let nsobject = crate::class::lookup(c"NSObject").expect("NSObject");
            let class = crate::class::allocate_pair(
                Some(nsobject),
                c"RosemaryPoolingDealloc",
                size_of::<Id>(),
            )
            .expect("an unused name");
            assert!(class.add_method(
                crate::sel!("dealloc"),
                pooling_dealloc as crate::class::Imp,
                c"v16@0:8",
            ));
            crate::class::register_pair(class);
            class
        });
        (0..length).fold(std::ptr::null_mut(), |next, _| {
            let object = crate::object::create_instance(*CLASS, 0);
            // SAFETY: the payload word after the `isa`.
            unsafe { *(object as *mut Id).add(1) = next };
            object
        })
    }

    fn open_pools() -> usize {
        POOLS.with(|pools| pools.borrow().len())
    }

    #[test]
    fn an_object_autoreleased_during_a_drain_goes_with_it_without_an_outer_pool() {
        let pool = pool_push();
        autorelease(pooling_chain(3));
        pool_pop(pool);
        assert_eq!(POOLING_FREED.get(), 3);
        assert_eq!(open_pools(), 0);
    }

    #[test]
    fn an_object_autoreleased_during_a_drain_stays_out_of_the_outer_pool() {
        let outer = pool_push();
        autorelease(pooling_chain(1));
        let pool = pool_push();
        autorelease(pooling_chain(3));
        pool_pop(pool);
        assert_eq!(POOLING_FREED.get(), 3, "the outer pool's object lives");
        assert_eq!(open_pools(), 1);
        pool_pop(outer);
        assert_eq!(POOLING_FREED.get(), 4);
        assert_eq!(open_pools(), 0);
    }

    #[test]
    fn popping_an_outer_pool_drains_the_inner_ones_still_open() {
        let outermost = pool_push();
        let outer = pool_push();
        autorelease(pooling_chain(2));
        for _ in 0..2 {
            pool_push();
            autorelease(pooling_chain(2));
        }
        pool_pop(outer);
        assert_eq!(POOLING_FREED.get(), 6);
        assert_eq!(open_pools(), 1);
        pool_pop(outermost);
        assert_eq!(open_pools(), 0);
    }

    static INLINE_FREED: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn inline_dealloc(object: Id, _sel: crate::sel::Sel) {
        // SAFETY: the inline word lives until finalize, even on the last release.
        assert!(!unsafe { try_retain_inline(object) });
        // What posting a notification about the object does.
        for _ in 0..2 {
            retain(object);
            release(object);
        }
        INLINE_FREED.fetch_add(1, Ordering::SeqCst);
        finalize(object);
    }

    /// A class with two words past the `isa`: a payload and the count.
    fn two_word_class(name: &std::ffi::CStr, inline: bool) -> &'static crate::class::Class {
        crate::bootstrap();
        let nsobject = crate::class::lookup(c"NSObject").expect("NSObject");
        let class = crate::class::allocate_pair(Some(nsobject), name, 2 * size_of::<usize>())
            .expect("an unused name");
        assert!(class.add_method(
            crate::sel::get("dealloc"),
            inline_dealloc as crate::class::Imp,
            c"v16@0:8",
        ));
        if inline {
            class.count_inline();
        }
        crate::class::register_pair(class);
        class
    }

    /// An inline count lives in the instance, follows the object across a
    /// class change in both directions, starts a copy afresh, and frees at the
    /// last release.
    #[test]
    fn an_inline_count_lives_in_the_instance_and_frees_at_the_last_release() {
        let inline = two_word_class(c"RosemaryInlineCounted", true);
        let table = two_word_class(c"RosemaryTableCounted", false);
        let object = crate::object::create_instance(inline, 0);
        let word = inline_count(object).expect("counted inline");

        retain(object);
        // SAFETY: the caller holds the object alive.
        assert!(unsafe { try_retain_inline(object) });
        assert_eq!(word.load(Ordering::SeqCst), 2);
        assert_eq!(retain_count(object), 3);
        assert!(!counts(object).contains_key(&(object as usize)));

        // SAFETY: both classes have the same layout.
        unsafe { crate::object::set_class(object, table) };
        assert_eq!(retain_count(object), 3);
        assert_eq!(counts(object).get(&(object as usize)), Some(&2));
        // SAFETY: as above.
        unsafe { crate::object::set_class(object, inline) };
        assert_eq!(word.load(Ordering::SeqCst), 2);
        assert!(!counts(object).contains_key(&(object as usize)));

        // SAFETY: a live object of a registered class.
        let copy = unsafe { crate::api::object_copy(object, 0) };
        assert_eq!(retain_count(copy), 1);

        release(object);
        release(object);
        assert_eq!(INLINE_FREED.load(Ordering::SeqCst), 0);
        release(object);
        release(copy);
        assert_eq!(INLINE_FREED.load(Ordering::SeqCst), 2);
    }

    /// Allocate, retain, release and free objects of a compiled class, as a
    /// guest's own are, on every core at once. Run with `cargo test --release
    /// -p objc -- --ignored --nocapture lifecycle_cost`.
    #[test]
    #[ignore = "a benchmark, not a check"]
    fn lifecycle_cost() {
        const ROUNDS: usize = 500_000;
        crate::bootstrap();
        // Dispatch's refcount is installed in any program that runs a queue.
        set_os_object_refcount(OsObjectRefcount {
            retain: |_| {},
            try_retain: |_| true,
            release: |_| {},
            count: |_| 1,
        });
        let (_, _, class) = crate::class::tests::adopt_under_nsobject(
            c"RosemaryLifecycleCompiled",
            crate::class::tests::COMPILED_RO,
        );
        crate::class::register_pair(class);
        // A program of any size has some weak references and associations
        // somewhere, so neither table is empty while the objects come and go.
        let keeper = crate::object::create_instance(class, 0);
        let mut slot: Id = std::ptr::null_mut();
        store_weak(&mut slot, keeper);
        set_associated(keeper, std::ptr::dangling(), keeper);
        let threads = std::thread::available_parallelism().map_or(2, |n| n.get());
        let start = std::time::Instant::now();
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    for _ in 0..ROUNDS {
                        let object = crate::object::create_instance(class, 0);
                        retain(std::hint::black_box(object));
                        release(object);
                        release(object);
                    }
                });
            }
        });
        eprintln!(
            "lifecycle: {:.2} ns per object, {threads} threads",
            start.elapsed().as_nanos() as f64 / (ROUNDS * threads) as f64
        );
        destroy_weak(&mut slot);
    }

    /// A subclass made after the class counts inline - as KVO makes one of a
    /// live object's class - counts in the same word, so swapping an object's
    /// class to it and back moves nothing.
    #[test]
    fn a_subclass_counts_in_its_superclass_word() {
        let inline = two_word_class(c"RosemaryInlineCountedBase", true);
        let subclass = crate::class::allocate_pair(Some(inline), c"RosemaryInlineCountedSub", 0)
            .expect("an unused name");
        crate::class::register_pair(subclass);
        assert_eq!(subclass.inline_count_offset(), inline.inline_count_offset());

        let object = crate::object::create_instance(inline, 0);
        let word = inline_count(object).expect("counted inline");
        retain(object);
        // SAFETY: a subclass adding no ivars has the same layout.
        unsafe { crate::object::set_class(object, subclass) };
        assert_eq!(word.load(Ordering::SeqCst), 1);
        assert_eq!(retain_count(object), 2);
        assert!(!counts(object).contains_key(&(object as usize)));
        // Not freed: `INLINE_FREED` belongs to the test above.
        release(object);
        assert_eq!(retain_count(object), 1);
    }

    /// A load that finds its slot not yet nulled, because the last release has
    /// counted but not got as far as the weak table, answers nil.
    #[test]
    fn a_weak_load_between_the_last_release_and_the_clear_answers_nil() {
        let inline = two_word_class(c"RosemaryWeakInline", true);
        let table = two_word_class(c"RosemaryWeakTable", false);
        for class in [inline, table] {
            let object = crate::object::create_instance(class, 0);
            let mut slot: Id = std::ptr::null_mut();
            assert_eq!(store_weak(&mut slot, object), object);
            assert_eq!(load_weak_retained(&mut slot), object);
            assert_eq!(retain_count(object), 2);
            release(object);

            assert!(match inline_count(object) {
                Some(word) => release_inline(word),
                None => release_counted(object),
            });
            assert_eq!(slot, object, "the slot is not nulled yet");
            assert!(load_weak_retained(&mut slot).is_null());
            let mut copy: Id = std::ptr::null_mut();
            copy_weak(&mut copy, &mut slot);
            assert!(copy.is_null());

            clear_weak_references(object);
            assert!(slot.is_null());
            // SAFETY: the last reference went above.
            unsafe { crate::object::dispose_instance(object) };
        }
    }

    /// Slots enough that nulling them all takes far longer than noticing the
    /// first go.
    const MANY_SLOTS: usize = 200_000;

    /// A slot destroyed while its object's slots are being nulled is its
    /// owner's again: nothing writes to it once `destroy_weak` has returned.
    #[test]
    fn a_slot_destroyed_during_the_clear_is_not_written_afterwards() {
        let class = two_word_class(c"RosemaryWeakDestroyedInClear", false);
        let object = crate::object::create_instance(class, 0) as usize;
        let slots: Vec<AtomicPtr<c_void>> = (0..MANY_SLOTS)
            .map(|_| AtomicPtr::new(std::ptr::null_mut()))
            .collect();
        for slot in &slots {
            init_weak(slot.as_ptr(), object as Id);
        }
        let (first, last) = (&slots[0], &slots[MANY_SLOTS - 1]);
        let reused = std::ptr::dangling_mut::<c_void>();
        std::thread::scope(|scope| {
            scope.spawn(|| clear_weak_references(object as Id));
            while !first.load(Ordering::Acquire).is_null() {
                std::hint::spin_loop();
            }
            destroy_weak(last.as_ptr());
            // The owner's next use of the memory the slot was in.
            last.store(reused, Ordering::Release);
        });
        assert_eq!(last.load(Ordering::Acquire), reused);
        // SAFETY: nothing else refers to it.
        unsafe { crate::object::dispose_instance(object as Id) };
    }

    static SEEN_IN_DEALLOC: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    static mut WATCHED: Id = std::ptr::null_mut();

    unsafe extern "C" fn weakly_loading_dealloc(object: Id, _sel: crate::sel::Sel) {
        // What ARC emits around a use of `self`.
        retain(object);
        release(object);
        let watched = &raw mut WATCHED;
        let (mut stored, mut initialized): (Id, Id) = (std::ptr::null_mut(), object);
        let seen = [
            load_weak_retained(watched),
            store_weak(&mut stored, object),
            init_weak(&mut initialized, object),
            stored,
            initialized,
        ];
        SEEN_IN_DEALLOC
            .lock()
            .unwrap()
            .extend(seen.map(|id| id as usize));
        finalize(object);
    }

    /// Inside `-dealloc` a weak reference to self loads nil and a new one
    /// cannot be formed, and the object is still deallocated just once.
    #[test]
    fn a_weak_reference_to_self_inside_dealloc_is_nil() {
        crate::bootstrap();
        let nsobject = crate::class::lookup(c"NSObject").expect("NSObject");
        for (name, inline) in [
            (c"RosemaryWeakInDeallocInline", true),
            (c"RosemaryWeakInDeallocTable", false),
        ] {
            let class = crate::class::allocate_pair(Some(nsobject), name, 2 * size_of::<usize>())
                .expect("an unused name");
            assert!(class.add_method(
                crate::sel!("dealloc"),
                weakly_loading_dealloc as crate::class::Imp,
                c"v16@0:8",
            ));
            if inline {
                class.count_inline();
            }
            crate::class::register_pair(class);
            let object = crate::object::create_instance(class, 0);
            let watched = &raw mut WATCHED;
            store_weak(watched, object);
            release(object);
            let seen = std::mem::take(&mut *SEEN_IN_DEALLOC.lock().unwrap());
            assert_eq!(seen, [0; 5], "one `-dealloc`, seeing only nil");
        }
    }

    /// Storing over a slot moves its registration: the old object's end leaves
    /// it alone and the new one's nulls it, also when they are one object.
    #[test]
    fn a_stored_over_weak_slot_follows_its_new_object() {
        let class = two_word_class(c"RosemaryWeakStoredOver", false);
        let [first, second] = [(); 2].map(|()| crate::object::create_instance(class, 0));
        let mut slot: Id = std::ptr::null_mut();
        for object in [first, second, second] {
            assert_eq!(store_weak(&mut slot, object), object);
        }
        clear_weak_references(first);
        assert_eq!(slot, second);
        clear_weak_references(second);
        assert!(slot.is_null());
        for object in [first, second] {
            // SAFETY: nothing else refers to it.
            unsafe { crate::object::dispose_instance(object) };
        }
    }

    /// `-dealloc` sent directly, as a class with its own count does, nulls the
    /// weak references before the memory goes.
    #[test]
    fn disposing_of_an_object_never_released_nulls_its_weak_slots() {
        let class = two_word_class(c"RosemaryWeakOwnCount", false);
        let object = crate::object::create_instance(class, 0);
        let mut slot: Id = std::ptr::null_mut();
        store_weak(&mut slot, object);
        // SAFETY: nothing else refers to it.
        unsafe { crate::object::dispose_instance(object) };
        assert!(slot.is_null());
    }
}
