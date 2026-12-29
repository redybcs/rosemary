use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::object::Id;
use crate::sel::Sel;

/// The `IMP` to jump to for `(receiver, sel)`, or the "unrecognised" trampoline.
///
/// Called from [`msg_send`]'s prologue with the receiver, the selector, and
/// where on its frame the receiver is spilled; the rest of the arguments are
/// still spilled there too. A forwarded message is sent on by rewriting that
/// slot, which is what the trampoline restores the receiver from.
///
/// # Safety
///
/// `receiver` must be a non-null object pointer, and `slot` null or the
/// trampoline's saved receiver.
unsafe extern "C" fn lookup(receiver: Id, sel: Sel, slot: *mut Id) -> *const c_void {
    let refused = match logging_unrecognised() {
        true => unrecognised_logged as *const c_void,
        false => unrecognised as *const c_void,
    };
    let generation = crate::class::generation();
    // SAFETY: the caller's obligations.
    let resolved = unsafe { resolve(receiver, sel, slot) };
    if let Some((class, imp)) = resolved {
        // SAFETY: as above.
        unsafe { sends::remember(receiver, class, sel, slot, imp, generation) };
    }
    resolved.map_or(refused, |(_, imp)| imp)
}

/// Every send [`msg_send`] resolved, cached by the receiver's class and the
/// selector, which its prologue probes before it saves a register.
///
/// A message from a game is a Metal or Foundation call, tens of thousands a
/// frame; spilling every argument register to ask Rust was most of their cost.
/// An entry is a sequence lock: odd while it is written, so a probe which reads
/// the same even sequence before and after its loads saw a whole entry. Writers
/// take [`WRITER`]; the probe takes nothing.
mod sends {
    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicU64;

    /// log2 of the entry count. A game sends to thousands of distinct
    /// (class, selector) pairs a frame, and one entry per index means two hot
    /// pairs on the same index evict each other on every send: at 4096 entries
    /// the refills were a measurable share of a game's main thread. 32768
    /// entries is one MiB of table.
    pub(super) const BITS: u32 = 15;
    /// Fibonacci hashing's 2^64 / phi, full width: the index is the product's
    /// top bits, and a 32-bit multiplier leaves those blind to the key's low
    /// 18 bits, where selectors of one image differ.
    pub(super) const MULTIPLIER: i64 = 0x9E37_79B9_7F4A_7C15_u64 as i64;
    /// [`MULTIPLIER`] as the 16-bit pieces AArch64's `movz` and `movk` build
    /// it from.
    #[cfg(target_arch = "aarch64")]
    pub(super) const MULTIPLIER_CHUNKS: [u16; 4] = {
        let wide = MULTIPLIER as u64;
        [
            wide as u16,
            (wide >> 16) as u16,
            (wide >> 32) as u16,
            (wide >> 48) as u16,
        ]
    };

    #[repr(C, align(32))]
    pub(super) struct Entry {
        sequence: AtomicU64,
        class: AtomicUsize,
        sel: AtomicUsize,
        imp: AtomicUsize,
    }

    #[allow(clippy::declare_interior_mutable_const)]
    const EMPTY: Entry = Entry {
        sequence: AtomicU64::new(0),
        class: AtomicUsize::new(0),
        sel: AtomicUsize::new(0),
        imp: AtomicUsize::new(0),
    };

    pub(super) static TABLE: [Entry; 1 << BITS] = [EMPTY; 1 << BITS];
    /// Held by a writer, and `true` while any entry may be filled.
    static WRITER: Mutex<bool> = Mutex::new(false);

    /// The entry the probe reads for `(class, sel)`: the same arithmetic as
    /// its assembly.
    pub(super) fn index(class: usize, sel: usize) -> usize {
        let key = ((class as u64) << 7) ^ sel as u64;
        (key.wrapping_mul(MULTIPLIER as u64) >> (64 - BITS)) as usize
    }

    /// The `IMP` cached for `(class, sel)`, read as the probe reads it.
    #[cfg(test)]
    pub(super) fn cached(class: usize, sel: usize) -> Option<usize> {
        let entry = &TABLE[index(class, sel)];
        let before = entry.sequence.load(Ordering::Acquire);
        let found = (entry.class.load(Ordering::Acquire) == class
            && entry.sel.load(Ordering::Acquire) == sel)
            .then(|| entry.imp.load(Ordering::Acquire));
        (before.is_multiple_of(2) && entry.sequence.load(Ordering::Acquire) == before)
            .then_some(found)
            .flatten()
    }

    /// Cache what [`resolve`] found on `class` for a direct send, unless the
    /// message was forwarded, or [`remember_class`] declines.
    ///
    /// The class is `resolve`'s, never the receiver's `isa` read again: another
    /// thread may have changed that since, and the entry would send every
    /// instance of the new class to the old one's method.
    ///
    /// # Safety
    ///
    /// As [`lookup`].
    pub(super) unsafe fn remember(
        receiver: Id,
        class: &'static crate::class::Class,
        sel: Sel,
        slot: *mut Id,
        imp: *const c_void,
        generation: usize,
    ) {
        // SAFETY: the trampoline's spill slot, by the caller.
        if slot.is_null() || unsafe { *slot } == receiver {
            remember_class(class, sel, imp, generation);
        }
    }

    /// Cache what a direct or super send found searching from `class`, unless
    /// the class is still being initialized, a method table changed since
    /// `generation`, or hardening is on (the probe checks nothing).
    pub(super) fn remember_class(
        class: &'static crate::class::Class,
        sel: Sel,
        imp: *const c_void,
        generation: usize,
    ) {
        if !cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) || crate::debug::enabled() {
            return;
        }
        // A probe skips `+initialize`, so it must not find a class before
        // that has run.
        if !crate::class::is_initialized(class) {
            return;
        }
        // A send which finds the lock taken skips the cache rather than
        // queue behind it: two hot sends sharing an entry would otherwise
        // serialize every thread sending either.
        let Ok(mut filled) = WRITER.try_lock() else {
            return;
        };
        if crate::class::generation() != generation {
            return;
        }
        *filled = true;
        let key = crate::class::ptr(class) as usize;
        let entry = &TABLE[index(key, sel as usize)];
        let sequence = entry.sequence.load(Ordering::Relaxed);
        entry.sequence.store(sequence + 1, Ordering::Release);
        entry.class.store(key, Ordering::Release);
        entry.sel.store(sel as usize, Ordering::Release);
        entry.imp.store(imp as usize, Ordering::Release);
        entry.sequence.store(sequence + 2, Ordering::Release);
    }

    pub(super) fn forget() {
        let mut filled = WRITER.lock().unwrap_or_else(|e| e.into_inner());
        // Classes register methods by the thousand before anything is sent.
        if !std::mem::take(&mut *filled) {
            return;
        }
        for entry in &TABLE {
            let sequence = entry.sequence.load(Ordering::Relaxed);
            entry.sequence.store(sequence + 1, Ordering::Release);
            entry.class.store(0, Ordering::Release);
            entry.sequence.store(sequence + 2, Ordering::Release);
        }
    }
}

/// Drop every cached send, for a method table which changed.
pub(crate) fn forget_cached_sends() {
    sends::forget();
}

/// The x86-64 probe of [`sends::TABLE`], for the class in rax and the selector
/// in `$sel`, entered with rax saved on the stack because a variadic call's
/// vector count is in it. A hit restores rax, runs `$enter` and jumps to the
/// cached `IMP`; a miss, or a class of zero (which is also what a forgotten
/// entry holds), branches to `8:` with rax still saved. Uses r10 and r11.
#[cfg(target_arch = "x86_64")]
macro_rules! x86_64_probe {
    ($sel:literal, $enter:literal) => {
        concat!(
            "test    rax, rax\n",
            "jz      8f\n",
            "mov     r11, rax\n",
            "shl     r11, 7\n",
            "xor     r11, ",
            $sel,
            "\n",
            // The multiplier is 64 bits wide, too wide for imul's immediate.
            "mov     r10, {multiplier}\n",
            "imul    r11, r10\n",
            "shr     r11, {shift}\n",
            "shl     r11, 5\n",
            "lea     r10, [rip + {table}]\n",
            "add     r10, r11\n",
            "mov     r11, [r10]\n",
            "test    r11, 1\n",
            "jnz     8f\n",
            "cmp     rax, [r10 + 8]\n",
            "jne     8f\n",
            "cmp     ",
            $sel,
            ", [r10 + 16]\n",
            "jne     8f\n",
            "mov     rax, [r10 + 24]\n",
            "cmp     r11, [r10]\n",
            "jne     8f\n",
            "mov     r11, rax\n",
            "pop     rax\n",
            $enter,
            "\n",
            "jmp     r11",
        )
    };
}

/// The AArch64 probe of [`sends::TABLE`], for the class in x9 and the selector
/// in x1. A hit runs `$enter` and jumps to the cached `IMP`; a miss, or a class
/// of zero, branches to `8:`. Uses only x9-x17, which a call may clobber.
///
/// Unlike x86-64, loads may be reordered: the sequence is read with acquire,
/// and the entry's loads are fenced before it is read again.
#[cfg(target_arch = "aarch64")]
macro_rules! aarch64_probe {
    ($enter:literal) => {
        concat!(
            "cbz     x9, 8f\n",
            "eor     x10, x1, x9, lsl #7\n",
            "movz    x11, #{m0}\n",
            "movk    x11, #{m1}, lsl #16\n",
            "movk    x11, #{m2}, lsl #32\n",
            "movk    x11, #{m3}, lsl #48\n",
            "mul     x10, x10, x11\n",
            "lsr     x10, x10, #{shift}\n",
            "adrp    x11, {table}\n",
            "add     x11, x11, :lo12:{table}\n",
            "add     x11, x11, x10, lsl #5\n",
            "ldar    x12, [x11]\n",
            "tbnz    x12, #0, 8f\n",
            "ldp     x13, x14, [x11, #8]\n",
            "ldr     x17, [x11, #24]\n",
            "dmb     ishld\n",
            "ldr     x15, [x11]\n",
            "cmp     x13, x9\n",
            "ccmp    x14, x1, #0, eq\n",
            "ccmp    x15, x12, #0, eq\n",
            "b.ne    8f\n",
            $enter,
            "\n",
            "br      x17",
        )
    };
}

/// The method `sel` resolves to for `receiver`, after the class has had its
/// `+resolveInstanceMethod:` (or `+resolveClassMethod:`) chance to add one,
/// and after `-forwardingTargetForSelector:` has had its chance to name
/// another receiver - which is then written to `slot`. With it, the class of
/// that receiver the method was looked up on.
///
/// # Safety
///
/// As [`lookup`].
unsafe fn resolve(
    receiver: Id,
    sel: Sel,
    slot: *mut Id,
) -> Option<(&'static crate::class::Class, *const c_void)> {
    let mut receiver = receiver;
    // Bounded: two proxies naming each other must not hang the send.
    for _ in 0..8 {
        // SAFETY: a live object, by the caller and by each forwarding target.
        let class = unsafe { crate::object::class_of(receiver) }?;
        crate::class::ensure_initialized(class);
        let found = class
            .method(sel)
            .or_else(|| unsafe { resolve_dynamically(class, receiver, sel) });
        if let Some(method) = found {
            if !slot.is_null() {
                // SAFETY: the trampoline's spill slot, by the caller.
                unsafe { *slot = receiver };
            }
            return Some((class, method.implementation()));
        }
        let target = unsafe { forwarding_target(class, receiver, sel) };
        if target.is_null() || target == receiver || slot.is_null() {
            return None;
        }
        receiver = target;
    }
    None
}

/// `+resolveInstanceMethod:`, or `+resolveClassMethod:` for a class
/// receiver: the class may add the method now, and the lookup is tried again.
///
/// # Safety
///
/// `receiver` is a live object of `class`.
unsafe fn resolve_dynamically(
    class: &'static crate::class::Class,
    receiver: Id,
    sel: Sel,
) -> Option<&'static crate::class::Method> {
    let (resolver, asked) = match class.is_meta() {
        true => (crate::sel!("resolveClassMethod:"), receiver),
        false => (
            crate::sel!("resolveInstanceMethod:"),
            crate::class::ptr(class) as Id,
        ),
    };
    // Only a class that implements the resolver is asked: the default
    // answers no, and asking through a send would recurse here for a class
    // that has none.
    let meta = match class.is_meta() {
        true => class,
        false => class.metaclass(),
    };
    let method = meta.method(resolver)?;
    if method.implementation() == crate::nsobject::default_resolver() {
        return None;
    }
    // SAFETY: `BOOL (id, SEL, SEL)`, the resolver's prototype.
    let added = unsafe {
        let f: unsafe extern "C" fn(Id, Sel, Sel) -> u8 =
            std::mem::transmute(method.implementation());
        f(asked, resolver, sel)
    };
    match added {
        0 => None,
        _ => class.method(sel),
    }
}

/// What `-forwardingTargetForSelector:` names for `sel`, or nil.
///
/// # Safety
///
/// As [`resolve_dynamically`].
unsafe fn forwarding_target(class: &'static crate::class::Class, receiver: Id, sel: Sel) -> Id {
    let forward = crate::sel!("forwardingTargetForSelector:");
    let Some(method) = class.method(forward) else {
        return std::ptr::null_mut();
    };
    if method.implementation() == crate::nsobject::default_forwarding_target() {
        return std::ptr::null_mut();
    }
    // SAFETY: `id (id, SEL, SEL)`, the method's prototype.
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel, Sel) -> Id =
            std::mem::transmute(method.implementation());
        f(receiver, forward, sel)
    }
}

/// What a message no class answers lands on.
///
/// A named abort rather than a jump to null: the selector and the class are the
/// whole of the diagnostic, and a null call would print neither.
unsafe extern "C" fn unrecognised(receiver: Id, sel: Sel) -> ! {
    // SAFETY: reached only from `lookup`, which was given a live receiver.
    let line = unsafe { describe_unrecognised(receiver, sel) };
    crate::fail!("{line}");
}

/// The `IMP` a message nothing answers resolves to, for a caller that asked for
/// one rather than sent the message - `-methodForSelector:` and the
/// `-performSelector:` family.
///
/// Never null, and that is the point: a call site handed nil jumps to zero, and
/// a null jump reports neither the class nor the selector. This is Apple's
/// `_objc_msgForward` position, minus the forwarding machinery - the only thing
/// left to do with the message is name it.
pub fn forward() -> *const c_void {
    match logging_unrecognised() {
        true => unrecognised_logged as *const c_void,
        false => unrecognised as *const c_void,
    }
}

/// The class and selector of a message nothing answers, as one line, with a
/// class receiver called a class: a missing `+` method otherwise reads as a
/// missing instance method.
///
/// # Safety
///
/// `receiver` is null or a live object.
pub(crate) unsafe fn describe_unrecognised(receiver: Id, sel: Sel) -> String {
    let class = unsafe { crate::object::class_of(receiver) };
    let name = class.map_or("nil", |c| c.name_str());
    let kind = match class.is_some_and(|c| c.is_meta()) {
        true => "class",
        false => "instance of",
    };
    let selector = match sel.is_null() {
        true => std::borrow::Cow::Borrowed("<null selector>"),
        // SAFETY: a registered selector is a NUL-terminated interned name.
        false => unsafe { std::ffi::CStr::from_ptr(sel) }.to_string_lossy(),
    };
    format!("unrecognized selector sent to {kind} {name}: {selector}")
}

/// `ROSEMARY_LOG_UNRECOGNIZED=1`: report each unanswered message once and answer
/// nil, instead of aborting on the first one.
///
/// A diagnostic and not a mode, and the difference matters: answering nil to a
/// message the class does not implement is exactly the silent-wrong-answer this
/// runtime exists to avoid, and a program run this way is a program whose later
/// behaviour cannot be trusted. What it buys is the *whole* list in one run
/// rather than one name per rebuild - which is the only affordable way to find
/// out which of forty-odd missing classes a large program actually uses.
pub fn logging_unrecognised() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ROSEMARY_LOG_UNRECOGNIZED").is_some())
}

/// [`unrecognised`] under [`logging_unrecognised`]: one line per distinct
/// message, then nil.
unsafe extern "C" fn unrecognised_logged(receiver: Id, sel: Sel) -> usize {
    use std::sync::Mutex;
    static SEEN: Mutex<Option<std::collections::BTreeSet<String>>> = Mutex::new(None);

    let line = unsafe { describe_unrecognised(receiver, sel) };
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.get_or_insert_default().insert(line.clone()) {
        eprintln!("rosemary: objc: {line} - answering nil (ROSEMARY_LOG_UNRECOGNIZED is set)");
    }
    0
}

/// [`unrecognised`] for the `_stret` ABI, where the argument registers are one
/// place along and the first of them is the caller's return buffer.
#[cfg(target_arch = "x86_64")]
unsafe extern "C" fn unrecognised_stret(_buffer: *mut c_void, receiver: Id, sel: Sel) -> ! {
    // SAFETY: reached only from `lookup_stret`, which was given a live receiver.
    unsafe { unrecognised(receiver, sel) }
}

/// [`unrecognised_logged`] for the `_stret` ABI: the buffer is left as the
/// caller set it, which is what messaging nil does to it too.
#[cfg(target_arch = "x86_64")]
unsafe extern "C" fn unrecognised_stret_logged(_buffer: *mut c_void, receiver: Id, sel: Sel) {
    // SAFETY: reached only from `lookup_stret`, which was given a live receiver.
    unsafe { unrecognised_logged(receiver, sel) };
}

/// [`lookup`] for the `_stret` ABI.
///
/// # Safety
///
/// As [`lookup`].
#[cfg(target_arch = "x86_64")]
unsafe extern "C" fn lookup_stret(receiver: Id, sel: Sel, slot: *mut Id) -> *const c_void {
    let refused = match logging_unrecognised() {
        true => unrecognised_stret_logged as *const c_void,
        false => unrecognised_stret as *const c_void,
    };
    let generation = crate::class::generation();
    // SAFETY: the caller's obligations.
    let resolved = unsafe { resolve(receiver, sel, slot) };
    if let Some((class, imp)) = resolved {
        // SAFETY: as above. An `IMP` is the same whichever entry point sent to
        // it, so the probes of both share the table.
        unsafe { sends::remember(receiver, class, sel, slot, imp, generation) };
    }
    resolved.map_or(refused, |(_, imp)| imp)
}

/// `objc_msgSend`'s address.
pub fn entry() -> *const c_void {
    msg_send as *const c_void
}

/// `objc_msgSend_stret`'s address: the entry point for a message whose return
/// value the ABI hands back through a caller-provided buffer rather than in
/// registers.
///
/// Separate from [`entry`] on x86-64 because the buffer occupies the first
/// argument register, so the receiver is in the second and the selector in the
/// third - a message sent through [`entry`] would look up a method on whatever
/// the caller's return slot happened to contain. On AArch64 the buffer travels
/// in `x8`, which displaces nothing, so there is one entry point and this is it.
///
/// Which of the two a message needs is the return type's, not the selector's:
/// anything the System V ABI classifies as MEMORY - `NSRect`, at four doubles -
/// comes here, and `NSPoint` and `NSSize` at two do not.
pub fn entry_stret() -> *const c_void {
    #[cfg(target_arch = "x86_64")]
    {
        msg_send_stret as *const c_void
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        msg_send as *const c_void
    }
}

/// The entry point for a message whose method returns the C type `R`: which of
/// [`entry`] and [`entry_stret`] that is differs by host for the same type.
pub fn entry_returning<R>() -> *const c_void {
    match crate::send::returns_through_memory::<R>() {
        true => entry_stret(),
        false => entry(),
    }
}

/// The trampoline itself.
///
/// Naked rather than assembled separately so that the symbol is Rust's to name:
/// this runtime must never export `objc_msgSend` under that spelling, or a Mac
/// could not load it alongside the host's own libobjc - which is exactly the
/// arrangement that lets both be tested here.
#[cfg(target_arch = "aarch64")]
#[unsafe(naked)]
unsafe extern "C" fn msg_send() {
    // x0 = receiver, x1 = selector, x2-x7 and v0-v7 the rest, x8 an indirect
    // return buffer. All of them have to survive the lookup call; the probe
    // uses only x9-x17, which a call may clobber anyway.
    core::arch::naked_asm!(
        "cbz     x0, 9f",
        "ldr     x9, [x0]",
        aarch64_probe!(""),
        "8:",
        "stp     x29, x30, [sp, #-16]!",
        "mov     x29, sp",
        "sub     sp, sp, #208",
        "stp     q0, q1, [sp, #0]",
        "stp     q2, q3, [sp, #32]",
        "stp     q4, q5, [sp, #64]",
        "stp     q6, q7, [sp, #96]",
        "stp     x0, x1, [sp, #128]",
        "stp     x2, x3, [sp, #144]",
        "stp     x4, x5, [sp, #160]",
        "stp     x6, x7, [sp, #176]",
        "str     x8,      [sp, #192]",
        "add     x2, sp, #128",
        "bl      {lookup}",
        "mov     x9, x0",
        "ldp     q0, q1, [sp, #0]",
        "ldp     q2, q3, [sp, #32]",
        "ldp     q4, q5, [sp, #64]",
        "ldp     q6, q7, [sp, #96]",
        "ldp     x0, x1, [sp, #128]",
        "ldp     x2, x3, [sp, #144]",
        "ldp     x4, x5, [sp, #160]",
        "ldp     x6, x7, [sp, #176]",
        "ldr     x8,      [sp, #192]",
        "add     sp, sp, #208",
        "ldp     x29, x30, [sp], #16",
        "br      x9",
        // Messaging nil is the language, not an error: the return registers are
        // zeroed and the send is over. x0 is already zero, which is the test.
        "9:",
        "mov     x1, #0",
        "movi    d0, #0",
        "movi    d1, #0",
        "movi    d2, #0",
        "movi    d3, #0",
        "ret",
        lookup = sym lookup,
        table = sym sends::TABLE,
        m0 = const sends::MULTIPLIER_CHUNKS[0],
        m1 = const sends::MULTIPLIER_CHUNKS[1],
        m2 = const sends::MULTIPLIER_CHUNKS[2],
        m3 = const sends::MULTIPLIER_CHUNKS[3],
        shift = const 64 - sends::BITS,
    )
}

/// [`msg_send`] for x86-64, where this runtime is cross-built.
#[cfg(all(target_arch = "x86_64", not(windows)))]
#[unsafe(naked)]
unsafe extern "C" fn msg_send() {
    // rdi = receiver, rsi = selector, rdx/rcx/r8/r9 and xmm0-7 the rest, and rax
    // the vector-register count a variadic call site set.
    core::arch::naked_asm!(
        "test    rdi, rdi",
        "je      9f",
        "push    rax",
        "mov     rax, [rdi]",
        x86_64_probe!("rsi", ""),
        "8:",
        "pop     rax",
        "push    rbp",
        "mov     rbp, rsp",
        "sub     rsp, 192",
        "movaps  [rsp + 0], xmm0",
        "movaps  [rsp + 16], xmm1",
        "movaps  [rsp + 32], xmm2",
        "movaps  [rsp + 48], xmm3",
        "movaps  [rsp + 64], xmm4",
        "movaps  [rsp + 80], xmm5",
        "movaps  [rsp + 96], xmm6",
        "movaps  [rsp + 112], xmm7",
        "mov     [rsp + 128], rdi",
        "mov     [rsp + 136], rsi",
        "mov     [rsp + 144], rdx",
        "mov     [rsp + 152], rcx",
        "mov     [rsp + 160], r8",
        "mov     [rsp + 168], r9",
        "mov     [rsp + 176], rax",
        "lea     rdx, [rsp + 128]",
        "call    {lookup}",
        "mov     r11, rax",
        "movaps  xmm0, [rsp + 0]",
        "movaps  xmm1, [rsp + 16]",
        "movaps  xmm2, [rsp + 32]",
        "movaps  xmm3, [rsp + 48]",
        "movaps  xmm4, [rsp + 64]",
        "movaps  xmm5, [rsp + 80]",
        "movaps  xmm6, [rsp + 96]",
        "movaps  xmm7, [rsp + 112]",
        "mov     rdi, [rsp + 128]",
        "mov     rsi, [rsp + 136]",
        "mov     rdx, [rsp + 144]",
        "mov     rcx, [rsp + 152]",
        "mov     r8,  [rsp + 160]",
        "mov     r9,  [rsp + 168]",
        "mov     rax, [rsp + 176]",
        "add     rsp, 192",
        "pop     rbp",
        "jmp     r11",
        "9:",
        "xor     eax, eax",
        "xor     edx, edx",
        "xorps   xmm0, xmm0",
        "xorps   xmm1, xmm1",
        "ret",
        lookup = sym lookup,
        table = sym sends::TABLE,
        multiplier = const sends::MULTIPLIER,
        shift = const 64 - sends::BITS,
    )
}

/// [`msg_send`] for a message returning through a buffer, which on x86-64 puts
/// the buffer in `rdi` and pushes the receiver and selector to `rsi` and `rdx`.
///
/// Which registers the probe and the lookup call read is the only thing that
/// differs: `rsi` and `rdx` rather than `rdi` and `rsi`. Everything else - the
/// spill, the restore, the tail jump - is the same, because the implementation
/// is entered with the registers the call site set, buffer included.
#[cfg(all(target_arch = "x86_64", not(windows)))]
#[unsafe(naked)]
unsafe extern "C" fn msg_send_stret() {
    core::arch::naked_asm!(
        "test    rsi, rsi",
        "je      9f",
        // The receiver is in rsi and the selector in rdx.
        "push    rax",
        "mov     rax, [rsi]",
        x86_64_probe!("rdx", ""),
        "8:",
        "pop     rax",
        "push    rbp",
        "mov     rbp, rsp",
        "sub     rsp, 192",
        "movaps  [rsp + 0], xmm0",
        "movaps  [rsp + 16], xmm1",
        "movaps  [rsp + 32], xmm2",
        "movaps  [rsp + 48], xmm3",
        "movaps  [rsp + 64], xmm4",
        "movaps  [rsp + 80], xmm5",
        "movaps  [rsp + 96], xmm6",
        "movaps  [rsp + 112], xmm7",
        "mov     [rsp + 128], rdi",
        "mov     [rsp + 136], rsi",
        "mov     [rsp + 144], rdx",
        "mov     [rsp + 152], rcx",
        "mov     [rsp + 160], r8",
        "mov     [rsp + 168], r9",
        "mov     [rsp + 176], rax",
        // The receiver and selector, one register along from where the lookup
        // takes them.
        "mov     rdi, rsi",
        "mov     rsi, rdx",
        "lea     rdx, [rsp + 136]",
        "call    {lookup}",
        "mov     r11, rax",
        "movaps  xmm0, [rsp + 0]",
        "movaps  xmm1, [rsp + 16]",
        "movaps  xmm2, [rsp + 32]",
        "movaps  xmm3, [rsp + 48]",
        "movaps  xmm4, [rsp + 64]",
        "movaps  xmm5, [rsp + 80]",
        "movaps  xmm6, [rsp + 96]",
        "movaps  xmm7, [rsp + 112]",
        "mov     rdi, [rsp + 128]",
        "mov     rsi, [rsp + 136]",
        "mov     rdx, [rsp + 144]",
        "mov     rcx, [rsp + 152]",
        "mov     r8,  [rsp + 160]",
        "mov     r9,  [rsp + 168]",
        "mov     rax, [rsp + 176]",
        "add     rsp, 192",
        "pop     rbp",
        "jmp     r11",
        // Messaging nil, where the only thing to hand back is the buffer address
        // a struct return owes its caller in `rax`. The buffer itself is left
        // alone, as Apple's own `_stret` leaves it: its size is not something
        // this entry point is told, so there is nothing here that could zero it.
        // A caller that might be holding nil has to check, and this tree's do.
        "9:",
        "mov     rax, rdi",
        "ret",
        lookup = sym lookup_stret,
        table = sym sends::TABLE,
        multiplier = const sends::MULTIPLIER,
        shift = const 64 - sends::BITS,
    )
}

/// `struct objc_super`, the first argument of every `Super` spelling.
///
/// `class` is what the search starts *at* for `objc_msgSendSuper` and the class
/// whose superclass it starts at for `objc_msgSendSuper2`. Both slots are filled
/// from a `__objc_superrefs` entry, which is why those have to name a class this
/// runtime knows: see `rosemary::objc::rewrite_refs`.
#[repr(C)]
struct Super {
    receiver: Id,
    class: *const crate::class::Class,
}

/// The `IMP` for a `[super ...]` send, searching from `super.class` itself.
///
/// # Safety
///
/// `sup` must point at a live `objc_super` whose receiver is non-null.
unsafe extern "C" fn lookup_super(sup: *const Super, sel: Sel) -> *const c_void {
    let generation = crate::class::generation();
    let sup = unsafe { &*sup };
    // SAFETY: `class` is a class pointer this runtime handed out, or null.
    match unsafe { crate::class::from_ptr(sup.class) } {
        Some(class) => imp_or_unrecognised(class, sel, generation),
        None => unrecognised as *const c_void,
    }
}

/// [`lookup_super`] for `objc_msgSendSuper2`, where the search starts one class
/// higher: clang names the class the method is *in*, so that a category or a
/// subclass compiled separately still resolves against the right superclass.
///
/// # Safety
///
/// As [`lookup_super`].
unsafe extern "C" fn lookup_super2(sup: *const Super, sel: Sel) -> *const c_void {
    let generation = crate::class::generation();
    let sup = unsafe { &*sup };
    match unsafe { crate::class::from_ptr(sup.class) }.and_then(|c| c.superclass()) {
        Some(class) => imp_or_unrecognised(class, sel, generation),
        None => unrecognised as *const c_void,
    }
}

fn imp_or_unrecognised(
    class: &'static crate::class::Class,
    sel: Sel,
    generation: usize,
) -> *const c_void {
    match class.method(sel) {
        Some(method) => {
            let imp = method.implementation();
            sends::remember_class(class, sel, imp, generation);
            imp
        }
        None => unrecognised as *const c_void,
    }
}

/// `objc_msgSendSuper`'s address.
pub fn entry_super() -> *const c_void {
    msg_send_super as *const c_void
}

/// `objc_msgSendSuper2`'s address.
pub fn entry_super2() -> *const c_void {
    msg_send_super2 as *const c_void
}

/// `objc_msgSendSuper_stret`'s address. As [`entry_stret`], one entry point on
/// AArch64 and a second one on x86-64.
pub fn entry_super_stret() -> *const c_void {
    #[cfg(target_arch = "x86_64")]
    {
        msg_send_super_stret as *const c_void
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        msg_send_super as *const c_void
    }
}

/// `objc_msgSendSuper2_stret`'s address.
pub fn entry_super2_stret() -> *const c_void {
    #[cfg(target_arch = "x86_64")]
    {
        msg_send_super2_stret as *const c_void
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        msg_send_super2 as *const c_void
    }
}

#[cfg(windows)]
mod win64;
#[cfg(windows)]
use win64::{
    forward_to_first_word, msg_send, msg_send_stret, msg_send_super, msg_send_super_stret,
    msg_send_super2, msg_send_super2_stret,
};
#[cfg(windows)]
pub(crate) use win64::{
    msg_send_fixup, msg_send_stret_fixup, msg_send_super2_fixup, msg_send_super2_stret_fixup,
};

/// The two `Super` trampolines, which differ only in which lookup they call and
/// in the class their probe starts from.
///
/// Each is [`msg_send`] with three changes: the receiver is `[x0]`/`[rdi]`
/// rather than the first argument itself, and it is put back into the argument
/// register before the jump - the implementation is entered as if it had been
/// sent directly - and the cache is probed for the class the search starts at
/// rather than the receiver's. A direct send to an instance of that class
/// finds the same method, which is why the two share entries.
#[cfg(not(windows))]
macro_rules! super_trampoline {
    (
        $name:ident,
        $lookup:ident,
        aarch64: [$($aarch64_climb:literal),*],
        x86_64: [$($x86_64_climb:literal),*]
    ) => {
        #[cfg(target_arch = "aarch64")]
        #[unsafe(naked)]
        unsafe extern "C" fn $name() {
            core::arch::naked_asm!(
                "cbz     x0, 9f",
                "ldr     x9, [x0]",
                "cbz     x9, 9f",
                // The cached send, keyed by the class the search starts at.
                "ldr     x9, [x0, #8]",
                $($aarch64_climb,)*
                aarch64_probe!("ldr     x0, [x0]"),
                "8:",
                "stp     x29, x30, [sp, #-16]!",
                "mov     x29, sp",
                "sub     sp, sp, #208",
                "stp     q0, q1, [sp, #0]",
                "stp     q2, q3, [sp, #32]",
                "stp     q4, q5, [sp, #64]",
                "stp     q6, q7, [sp, #96]",
                "stp     x0, x1, [sp, #128]",
                "stp     x2, x3, [sp, #144]",
                "stp     x4, x5, [sp, #160]",
                "stp     x6, x7, [sp, #176]",
                "str     x8,      [sp, #192]",
                "bl      {lookup}",
                "mov     x9, x0",
                "ldp     q0, q1, [sp, #0]",
                "ldp     q2, q3, [sp, #32]",
                "ldp     q4, q5, [sp, #64]",
                "ldp     q6, q7, [sp, #96]",
                "ldp     x0, x1, [sp, #128]",
                "ldp     x2, x3, [sp, #144]",
                "ldp     x4, x5, [sp, #160]",
                "ldp     x6, x7, [sp, #176]",
                "ldr     x8,      [sp, #192]",
                "add     sp, sp, #208",
                "ldp     x29, x30, [sp], #16",
                // x0 still holds the `objc_super`; the callee wants its receiver.
                "ldr     x0, [x0]",
                "br      x9",
                "9:",
                "mov     x0, #0",
                "mov     x1, #0",
                "movi    d0, #0",
                "movi    d1, #0",
                "movi    d2, #0",
                "movi    d3, #0",
                "ret",
                lookup = sym $lookup,
                table = sym sends::TABLE,
                m0 = const sends::MULTIPLIER_CHUNKS[0],
                m1 = const sends::MULTIPLIER_CHUNKS[1],
                m2 = const sends::MULTIPLIER_CHUNKS[2],
                m3 = const sends::MULTIPLIER_CHUNKS[3],
                shift = const 64 - sends::BITS,
            )
        }

        #[cfg(all(target_arch = "x86_64", not(windows)))]
        #[unsafe(naked)]
        unsafe extern "C" fn $name() {
            core::arch::naked_asm!(
                "test    rdi, rdi",
                "je      9f",
                "cmp     qword ptr [rdi], 0",
                "je      9f",
                // The cached send, keyed by the class the search starts at.
                "push    rax",
                "mov     rax, [rdi + 8]",
                $($x86_64_climb,)*
                x86_64_probe!("rsi", "mov     rdi, [rdi]"),
                "8:",
                "pop     rax",
                "push    rbp",
                "mov     rbp, rsp",
                "sub     rsp, 192",
                "movaps  [rsp + 0], xmm0",
                "movaps  [rsp + 16], xmm1",
                "movaps  [rsp + 32], xmm2",
                "movaps  [rsp + 48], xmm3",
                "movaps  [rsp + 64], xmm4",
                "movaps  [rsp + 80], xmm5",
                "movaps  [rsp + 96], xmm6",
                "movaps  [rsp + 112], xmm7",
                "mov     [rsp + 128], rdi",
                "mov     [rsp + 136], rsi",
                "mov     [rsp + 144], rdx",
                "mov     [rsp + 152], rcx",
                "mov     [rsp + 160], r8",
                "mov     [rsp + 168], r9",
                "mov     [rsp + 176], rax",
                "call    {lookup}",
                "mov     r11, rax",
                "movaps  xmm0, [rsp + 0]",
                "movaps  xmm1, [rsp + 16]",
                "movaps  xmm2, [rsp + 32]",
                "movaps  xmm3, [rsp + 48]",
                "movaps  xmm4, [rsp + 64]",
                "movaps  xmm5, [rsp + 80]",
                "movaps  xmm6, [rsp + 96]",
                "movaps  xmm7, [rsp + 112]",
                "mov     rdi, [rsp + 128]",
                "mov     rsi, [rsp + 136]",
                "mov     rdx, [rsp + 144]",
                "mov     rcx, [rsp + 152]",
                "mov     r8,  [rsp + 160]",
                "mov     r9,  [rsp + 168]",
                "mov     rax, [rsp + 176]",
                "add     rsp, 192",
                "pop     rbp",
                // As above: the callee is entered on the receiver.
                "mov     rdi, [rdi]",
                "jmp     r11",
                "9:",
                "xor     eax, eax",
                "xor     edx, edx",
                "xorps   xmm0, xmm0",
                "xorps   xmm1, xmm1",
                "ret",
                lookup = sym $lookup,
                table = sym sends::TABLE,
                multiplier = const sends::MULTIPLIER,
                shift = const 64 - sends::BITS,
            )
        }
    };
}

#[cfg(not(windows))]
super_trampoline!(msg_send_super, lookup_super, aarch64: [], x86_64: []);
// The search starts at the superclass, the second word of the class's header.
#[cfg(not(windows))]
super_trampoline!(
    msg_send_super2,
    lookup_super2,
    aarch64: ["cbz     x9, 8f", "ldr     x9, [x9, #8]"],
    x86_64: ["test    rax, rax", "jz      8f", "mov     rax, [rax + 8]"]
);

/// The `_stret` spellings of the two above, which exist only on x86-64: the
/// return buffer takes `rdi`, so the `objc_super` is in `rsi` and the selector
/// in `rdx`.
#[cfg(all(target_arch = "x86_64", not(windows)))]
macro_rules! super_stret_trampoline {
    ($name:ident, $lookup:ident, [$($climb:literal),*]) => {
        #[unsafe(naked)]
        unsafe extern "C" fn $name() {
            core::arch::naked_asm!(
                "test    rsi, rsi",
                "je      9f",
                "cmp     qword ptr [rsi], 0",
                "je      9f",
                "push    rax",
                "mov     rax, [rsi + 8]",
                $($climb,)*
                x86_64_probe!("rdx", "mov     rsi, [rsi]"),
                "8:",
                "pop     rax",
                "push    rbp",
                "mov     rbp, rsp",
                "sub     rsp, 192",
                "movaps  [rsp + 0], xmm0",
                "movaps  [rsp + 16], xmm1",
                "movaps  [rsp + 32], xmm2",
                "movaps  [rsp + 48], xmm3",
                "movaps  [rsp + 64], xmm4",
                "movaps  [rsp + 80], xmm5",
                "movaps  [rsp + 96], xmm6",
                "movaps  [rsp + 112], xmm7",
                "mov     [rsp + 128], rdi",
                "mov     [rsp + 136], rsi",
                "mov     [rsp + 144], rdx",
                "mov     [rsp + 152], rcx",
                "mov     [rsp + 160], r8",
                "mov     [rsp + 168], r9",
                "mov     [rsp + 176], rax",
                "mov     rdi, rsi",
                "mov     rsi, rdx",
                "call    {lookup}",
                "mov     r11, rax",
                "movaps  xmm0, [rsp + 0]",
                "movaps  xmm1, [rsp + 16]",
                "movaps  xmm2, [rsp + 32]",
                "movaps  xmm3, [rsp + 48]",
                "movaps  xmm4, [rsp + 64]",
                "movaps  xmm5, [rsp + 80]",
                "movaps  xmm6, [rsp + 96]",
                "movaps  xmm7, [rsp + 112]",
                "mov     rdi, [rsp + 128]",
                "mov     rsi, [rsp + 136]",
                "mov     rdx, [rsp + 144]",
                "mov     rcx, [rsp + 152]",
                "mov     r8,  [rsp + 160]",
                "mov     r9,  [rsp + 168]",
                "mov     rax, [rsp + 176]",
                "add     rsp, 192",
                "pop     rbp",
                "mov     rsi, [rsi]",
                "jmp     r11",
                // Messaging nil, as in `msg_send_stret`: the buffer is left
                // alone and its address is what the caller is owed.
                "9:",
                "mov     rax, rdi",
                "ret",
                lookup = sym $lookup,
                table = sym sends::TABLE,
                multiplier = const sends::MULTIPLIER,
                shift = const 64 - sends::BITS,
            )
        }
    };
}

#[cfg(all(target_arch = "x86_64", not(windows)))]
super_stret_trampoline!(msg_send_super_stret, lookup_super, []);
#[cfg(all(target_arch = "x86_64", not(windows)))]
super_stret_trampoline!(
    msg_send_super2_stret,
    lookup_super2,
    ["test    rax, rax", "jz      8f", "mov     rax, [rax + 8]"]
);

/// Guest `objc_class` structures standing for classes of this runtime, keyed by
/// address, with the range they span so the common case is two compares.
///
/// A pre-10.6 compiler names a class from its own image by the address of its
/// `objc_class` in code (`lea`), not through a `__objc_classrefs` slot a loader
/// could rewrite, so the receiver of `[MyClass alloc]` or the class of a
/// `[super ...]` is a structure this runtime never made. That toolchain only
/// ever sends through the `_fixup` entry points, so they are the one place the
/// translation is needed - and the only place it costs anything.
static ALIASES: std::sync::RwLock<Option<std::collections::HashMap<usize, usize>>> =
    std::sync::RwLock::new(None);
static ALIAS_LO: AtomicUsize = AtomicUsize::new(usize::MAX);
static ALIAS_HI: AtomicUsize = AtomicUsize::new(0);

/// Record that the guest `objc_class` at `guest` stands for `class`.
pub fn alias_class(guest: usize, class: *const c_void) {
    ALIASES
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .insert(guest, class as usize);
    ALIAS_LO.fetch_min(guest, Ordering::AcqRel);
    ALIAS_HI.fetch_max(guest + 1, Ordering::AcqRel);
}

/// The class `addr` stands for, or `addr` itself.
pub fn unalias_class(addr: usize) -> usize {
    ALIASES
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&addr).copied())
        .unwrap_or(addr)
}

#[cfg(target_arch = "x86_64")]
extern "C" fn unalias_class_c(addr: usize) -> usize {
    unalias_class(addr)
}

/// The `_fixup` spellings a pre-10.9 x86-64 toolchain calls through a
/// `message_ref_t` (`{IMP, SEL}`): the selector register holds the ref, not the
/// `SEL`. Apple's runtime rewrites each ref's `IMP` to a trampoline that loads
/// the `SEL` and carries on; binding the import to that trampoline directly is
/// the same thing without the rewrite. The `SEL` half is uniqued at load.
///
/// `$class` is the operand holding the receiver (or `objc_super.class`), which
/// is translated through [`ALIASES`] when it falls in their range.
#[cfg(not(windows))]
macro_rules! fixup_trampoline {
    ($name:ident, $sel:literal, $class:literal, $target:ident) => {
        #[cfg(target_arch = "x86_64")]
        #[unsafe(naked)]
        pub(crate) unsafe extern "C" fn $name() {
            core::arch::naked_asm!(
                concat!("mov ", $sel, ", [", $sel, " + 8]"),
                concat!("mov r11, ", $class),
                "cmp r11, [rip + {lo}]",
                "jb {target}",
                "cmp r11, [rip + {hi}]",
                "jae {target}",
                "push rbp",
                "mov rbp, rsp",
                "sub rsp, 192",
                "movaps [rsp + 0], xmm0",
                "movaps [rsp + 16], xmm1",
                "movaps [rsp + 32], xmm2",
                "movaps [rsp + 48], xmm3",
                "movaps [rsp + 64], xmm4",
                "movaps [rsp + 80], xmm5",
                "movaps [rsp + 96], xmm6",
                "movaps [rsp + 112], xmm7",
                "mov [rsp + 128], rdi",
                "mov [rsp + 136], rsi",
                "mov [rsp + 144], rdx",
                "mov [rsp + 152], rcx",
                "mov [rsp + 160], r8",
                "mov [rsp + 168], r9",
                "mov [rsp + 176], rax",
                "mov rdi, r11",
                "call {unalias}",
                "mov r11, rax",
                "movaps xmm0, [rsp + 0]",
                "movaps xmm1, [rsp + 16]",
                "movaps xmm2, [rsp + 32]",
                "movaps xmm3, [rsp + 48]",
                "movaps xmm4, [rsp + 64]",
                "movaps xmm5, [rsp + 80]",
                "movaps xmm6, [rsp + 96]",
                "movaps xmm7, [rsp + 112]",
                "mov rdi, [rsp + 128]",
                "mov rsi, [rsp + 136]",
                "mov rdx, [rsp + 144]",
                "mov rcx, [rsp + 152]",
                "mov r8,  [rsp + 160]",
                "mov r9,  [rsp + 168]",
                "mov rax, [rsp + 176]",
                "add rsp, 192",
                "pop rbp",
                concat!("mov ", $class, ", r11"),
                "jmp {target}",
                target = sym $target,
                lo = sym ALIAS_LO,
                hi = sym ALIAS_HI,
                unalias = sym unalias_class_c,
            )
        }
    };
}

// `objc_super` is `{receiver, class}`; a super send's class is its second word.
#[cfg(not(windows))]
fixup_trampoline!(msg_send_fixup, "rsi", "rdi", msg_send);
#[cfg(not(windows))]
fixup_trampoline!(msg_send_stret_fixup, "rdx", "rsi", msg_send_stret);
#[cfg(not(windows))]
fixup_trampoline!(
    msg_send_super2_fixup,
    "rsi",
    "qword ptr [rdi + 8]",
    msg_send_super2
);
#[cfg(not(windows))]
fixup_trampoline!(
    msg_send_super2_stret_fixup,
    "rdx",
    "qword ptr [rsi + 8]",
    msg_send_super2_stret
);

/// An `IMP` that sends the same message, every argument untouched, to the
/// object in the receiver's first instance word (the one after `isa`).
///
/// For a companion object that answers for another: AppKit's `-cell` here is
/// state its control already owns, so a cell's methods are its control's.
/// Not for a method returning through a buffer, whose receiver is elsewhere.
pub fn entry_forward_to_first_word() -> *const c_void {
    forward_to_first_word as *const c_void
}

#[cfg(all(target_arch = "x86_64", not(windows)))]
#[unsafe(naked)]
unsafe extern "C" fn forward_to_first_word() {
    core::arch::naked_asm!(
        "mov rdi, [rdi + 8]",
        "jmp {send}",
        send = sym msg_send,
    )
}

#[cfg(target_arch = "aarch64")]
#[unsafe(naked)]
unsafe extern "C" fn forward_to_first_word() {
    core::arch::naked_asm!(
        "ldr x0, [x0, #8]",
        "b {send}",
        send = sym msg_send,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `objc_msgSend` for a message taking no arguments and answering an
    /// integer, called as a guest calls it.
    fn send_answer(receiver: Id, sel: Sel) -> u64 {
        // SAFETY: the trampoline takes any message; this one's signature.
        let send: unsafe extern "C" fn(Id, Sel) -> u64 = unsafe { std::mem::transmute(entry()) };
        // SAFETY: a live receiver whose method has this signature.
        unsafe { send(receiver, sel) }
    }

    unsafe extern "C" fn answer_one(_receiver: Id, _sel: Sel) -> u64 {
        1
    }

    unsafe extern "C" fn answer_two(_receiver: Id, _sel: Sel) -> u64 {
        2
    }

    /// A fresh NSObject subclass answering `sel` with `imp`.
    fn class_answering(
        name: &std::ffi::CStr,
        sel: Sel,
        imp: unsafe extern "C" fn(Id, Sel) -> u64,
    ) -> &'static crate::class::Class {
        crate::bootstrap();
        let nsobject = crate::class::lookup(c"NSObject").expect("NSObject");
        let class = crate::class::allocate_pair(Some(nsobject), name, 0).expect("an unused name");
        assert!(class.add_method(sel, imp as crate::class::Imp, c"Q16@0:8"));
        crate::class::register_pair(class);
        class
    }

    fn isa(object: Id) -> usize {
        // SAFETY: a live object, whose first word is its class.
        unsafe { *(object as *const usize) }
    }

    /// Selectors of one image sit within a few KiB of each other; sends to one
    /// class with neighbouring selectors must not share entries.
    #[test]
    fn neighbouring_selectors_spread_over_the_table() {
        let class = 0x6000_0123_4560_usize;
        let base = 0x1_0040_0000_usize;
        let mut seen: Vec<usize> = (0..64)
            .map(|i| sends::index(class, base + i * 16))
            .collect();
        seen.sort_unstable();
        seen.dedup();
        assert!(seen.len() >= 60, "{} distinct entries of 64", seen.len());
    }

    /// Held by the test which empties the send cache for seconds on end, and
    /// by those which look for their own sends in it.
    static CACHE_USERS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn cache_user() -> std::sync::MutexGuard<'static, ()> {
        CACHE_USERS.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The `IMP` that `send` leaves cached for `(class, sel)`.
    ///
    /// The cache is the whole process's: any test registering a class empties
    /// it, and a send which finds it being written caches nothing. So `send`
    /// is repeated until it is cached; the limit only keeps a cache that never
    /// fills from hanging the test.
    fn cached_by(send: impl Fn(), class: usize, sel: Sel) -> Option<usize> {
        let limit = std::time::Instant::now() + std::time::Duration::from_secs(60);
        loop {
            send();
            let cached = sends::cached(class, sel as usize);
            if cached.is_some() || std::time::Instant::now() > limit {
                return cached;
            }
            std::thread::yield_now();
        }
    }

    /// A lookup which began before a method was replaced caches nothing if it
    /// ends after.
    #[test]
    fn a_lookup_overtaken_by_a_replacement_is_not_cached() {
        let sel = crate::sel!("rosemaryOvertakenAnswer");
        let class = class_answering(c"RosemaryOvertakenLookup", sel, answer_one);
        let instance = crate::object::create_instance(class, 0);
        assert_eq!(send_answer(instance, sel), 1);
        let generation = crate::class::generation();
        class.replace_method(sel, answer_two as crate::class::Imp, c"Q16@0:8");
        sends::remember_class(class, sel, answer_one as *const c_void, generation);
        assert_eq!(sends::cached(isa(instance), sel as usize), None);
        assert_eq!(send_answer(instance, sel), 2);
    }

    static RECLASSED: AtomicUsize = AtomicUsize::new(0);
    static RECLASSED_TO: AtomicUsize = AtomicUsize::new(0);

    /// Stands for a thread which changes the receiver's class while a send to
    /// it is being looked up, as starting to observe it does.
    unsafe extern "C" fn reclass_receiver(_class: Id, _sel: Sel) {
        let object = RECLASSED.load(Ordering::Acquire) as Id;
        let class = RECLASSED_TO.load(Ordering::Acquire) as *const crate::class::Class;
        // SAFETY: a live object, and a registered class of the same layout.
        unsafe { crate::object::set_class(object, &*class) };
    }

    #[test]
    fn a_receiver_changing_class_during_lookup_does_not_cache_for_the_new_class() {
        let sel = crate::sel!("rosemaryReclassedAnswer");
        let after = class_answering(c"RosemaryReclassedAfter", sel, answer_two);
        let before = class_answering(c"RosemaryReclassedBefore", sel, answer_one);
        assert!(before.metaclass().add_method(
            crate::sel!("initialize"),
            reclass_receiver as crate::class::Imp,
            c"v16@0:8",
        ));
        let other = crate::object::create_instance(after, 0);
        // Runs `+initialize`, which caching waits for.
        assert_eq!(send_answer(other, sel), 2);
        let receiver = crate::object::create_instance(before, 0);
        RECLASSED.store(receiver as usize, Ordering::Release);
        RECLASSED_TO.store(crate::class::ptr(after) as usize, Ordering::Release);
        assert_eq!(send_answer(receiver, sel), 1);
        assert_eq!(isa(receiver), crate::class::ptr(after) as usize);
        assert_eq!(send_answer(receiver, sel), 2);
        assert_eq!(send_answer(other, sel), 2);
    }

    #[test]
    fn a_cached_send_follows_a_replaced_implementation() {
        let sel = crate::sel!("rosemaryCachedAnswer");
        let class = class_answering(c"RosemaryCachedSendReplaced", sel, answer_one);
        let instance = crate::object::create_instance(class, 0);
        assert_eq!(send_answer(instance, sel), 1);
        if cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
            let _user = cache_user();
            let send = || assert_eq!(send_answer(instance, sel), 1);
            let cached = cached_by(send, isa(instance), sel);
            assert_eq!(cached, Some(answer_one as *const () as usize));
        }
        class.replace_method(sel, answer_two as crate::class::Imp, c"Q16@0:8");
        assert_eq!(send_answer(instance, sel), 2);
    }

    /// Four words, which the System V ABI returns through a buffer.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Quad([u64; 4]);

    unsafe extern "C" fn quad_one(_receiver: Id, _sel: Sel) -> Quad {
        Quad([1, 2, 3, 4])
    }

    unsafe extern "C" fn quad_two(_receiver: Id, _sel: Sel) -> Quad {
        Quad([5, 6, 7, 8])
    }

    /// `objc_msgSend_stret`, called as a guest calls it.
    fn send_quad(receiver: Id, sel: Sel) -> Quad {
        // SAFETY: the trampoline takes any message; this one's signature.
        let send: unsafe extern "C" fn(Id, Sel) -> Quad =
            unsafe { std::mem::transmute(entry_stret()) };
        // SAFETY: a live receiver whose method has this signature.
        unsafe { send(receiver, sel) }
    }

    #[test]
    fn a_cached_struct_return_send_follows_a_replaced_implementation() {
        crate::bootstrap();
        let sel = crate::sel!("rosemaryCachedQuad");
        let nsobject = crate::class::lookup(c"NSObject").expect("NSObject");
        let class = crate::class::allocate_pair(Some(nsobject), c"RosemaryCachedQuad", 0)
            .expect("an unused name");
        assert!(class.add_method(sel, quad_one as crate::class::Imp, c"{Quad=QQQQ}16@0:8"));
        crate::class::register_pair(class);
        let instance = crate::object::create_instance(class, 0);
        assert_eq!(send_quad(instance, sel), Quad([1, 2, 3, 4]));
        if cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
            let _user = cache_user();
            let send = || assert_eq!(send_quad(instance, sel), Quad([1, 2, 3, 4]));
            let cached = cached_by(send, isa(instance), sel);
            assert_eq!(cached, Some(quad_one as *const () as usize));
        }
        class.replace_method(sel, quad_two as crate::class::Imp, c"{Quad=QQQQ}16@0:8");
        assert_eq!(send_quad(instance, sel), Quad([5, 6, 7, 8]));
    }

    unsafe extern "C" fn answer_three(_receiver: Id, _sel: Sel) -> u64 {
        3
    }

    /// A subclass of `superclass` answering `sel` with `imp`, if it is given.
    fn subclass(
        superclass: &'static crate::class::Class,
        name: &std::ffi::CStr,
        answer: Option<(Sel, crate::class::Imp, &std::ffi::CStr)>,
    ) -> &'static crate::class::Class {
        let class = crate::class::allocate_pair(Some(superclass), name, 0).expect("unused");
        if let Some((sel, imp, types)) = answer {
            assert!(class.add_method(sel, imp, types));
        }
        crate::class::register_pair(class);
        class
    }

    /// A `[super ...]` send through `entry`, for a method taking no arguments.
    fn send_super<R>(
        entry: *const c_void,
        receiver: Id,
        class: &'static crate::class::Class,
        sel: Sel,
    ) -> R {
        let sup = Super {
            receiver,
            class: crate::class::ptr(class),
        };
        // SAFETY: the trampoline takes any message; this one's signature.
        let send: unsafe extern "C" fn(*const Super, Sel) -> R =
            unsafe { std::mem::transmute(entry) };
        // SAFETY: a live receiver whose method has this signature.
        unsafe { send(&sup, sel) }
    }

    #[test]
    fn a_cached_super_send_reaches_the_superclass_method_and_follows_its_replacement() {
        let sel = crate::sel!("rosemaryCachedSuperAnswer");
        let base = class_answering(c"RosemaryCachedSuperBase", sel, answer_one);
        let derived = subclass(
            base,
            c"RosemaryCachedSuperDerived",
            Some((sel, answer_two as crate::class::Imp, c"Q16@0:8")),
        );
        let instance = crate::object::create_instance(derived, 0);
        // A direct send runs `+initialize`, which caching waits for.
        assert_eq!(send_answer(instance, sel), 2);
        for _ in 0..2 {
            assert_eq!(send_super::<u64>(entry_super2(), instance, derived, sel), 1);
            assert_eq!(send_super::<u64>(entry_super(), instance, base, sel), 1);
            assert_eq!(send_super::<u64>(entry_super(), instance, derived, sel), 2);
        }
        if cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
            let _user = cache_user();
            let send = || assert_eq!(send_super::<u64>(entry_super2(), instance, derived, sel), 1);
            let cached = cached_by(send, crate::class::ptr(base) as usize, sel);
            assert_eq!(cached, Some(answer_one as *const () as usize));
        }
        base.replace_method(sel, answer_three as crate::class::Imp, c"Q16@0:8");
        assert_eq!(send_super::<u64>(entry_super2(), instance, derived, sel), 3);
        assert_eq!(send_answer(instance, sel), 2);
    }

    #[test]
    fn a_super_send_caches_nothing_for_a_class_not_yet_initialized() {
        let sel = crate::sel!("rosemaryUninitializedSuperAnswer");
        let base = class_answering(c"RosemaryUninitializedSuperBase", sel, answer_one);
        let derived = subclass(base, c"RosemaryUninitializedSuperDerived", None);
        let instance = crate::object::create_instance(derived, 0);
        assert_eq!(send_super::<u64>(entry_super2(), instance, derived, sel), 1);
        assert_eq!(
            sends::cached(crate::class::ptr(base) as usize, sel as usize),
            None
        );
    }

    #[test]
    fn a_cached_struct_return_super_send_reaches_the_superclass_method() {
        crate::bootstrap();
        let sel = crate::sel!("rosemaryCachedSuperQuad");
        let nsobject = crate::class::lookup(c"NSObject").expect("NSObject");
        let types = c"{Quad=QQQQ}16@0:8";
        let base = subclass(
            nsobject,
            c"RosemaryCachedSuperQuadBase",
            Some((sel, quad_one as crate::class::Imp, types)),
        );
        let derived = subclass(
            base,
            c"RosemaryCachedSuperQuadDerived",
            Some((sel, quad_two as crate::class::Imp, types)),
        );
        let instance = crate::object::create_instance(derived, 0);
        assert_eq!(send_quad(instance, sel), Quad([5, 6, 7, 8]));
        for _ in 0..2 {
            let quad: Quad = send_super(entry_super2_stret(), instance, derived, sel);
            assert_eq!(quad, Quad([1, 2, 3, 4]));
            let quad: Quad = send_super(entry_super_stret(), instance, derived, sel);
            assert_eq!(quad, Quad([5, 6, 7, 8]));
        }
    }

    #[test]
    fn classes_sharing_a_selector_each_reach_their_own_method() {
        let sel = crate::sel!("rosemaryCachedShared");
        let first = crate::object::create_instance(
            class_answering(c"RosemaryCachedSharedOne", sel, answer_one),
            0,
        );
        let second = crate::object::create_instance(
            class_answering(c"RosemaryCachedSharedTwo", sel, answer_two),
            0,
        );
        for _ in 0..100 {
            assert_eq!(send_answer(first, sel), 1);
            assert_eq!(send_answer(second, sel), 2);
        }
    }

    unsafe extern "C" fn forward_to_target(_receiver: Id, _sel: Sel, _asked: Sel) -> Id {
        FORWARD_TARGET.load(Ordering::Acquire) as Id
    }

    static FORWARD_TARGET: AtomicUsize = AtomicUsize::new(0);

    #[test]
    fn a_forwarded_send_is_not_cached_for_the_forwarder() {
        let sel = crate::sel!("rosemaryCachedForwarded");
        let target = crate::object::create_instance(
            class_answering(c"RosemaryCachedForwardTarget", sel, answer_two),
            0,
        );
        FORWARD_TARGET.store(target as usize, Ordering::Release);
        let nsobject = crate::class::lookup(c"NSObject").expect("NSObject");
        let forwarder_class =
            crate::class::allocate_pair(Some(nsobject), c"RosemaryCachedForwarder", 0)
                .expect("an unused name");
        assert!(forwarder_class.add_method(
            crate::sel!("forwardingTargetForSelector:"),
            forward_to_target as crate::class::Imp,
            c"@24@0:8:16",
        ));
        crate::class::register_pair(forwarder_class);
        let forwarder = crate::object::create_instance(forwarder_class, 0);
        assert_eq!(send_answer(forwarder, sel), 2);
        assert_eq!(send_answer(forwarder, sel), 2);
        assert_eq!(sends::cached(isa(forwarder), sel as usize), None);
    }

    #[test]
    fn sends_racing_replaced_implementations_reach_one_of_them() {
        let _user = cache_user();
        let sel = crate::sel!("rosemaryCachedRace");
        let class = class_answering(c"RosemaryCachedRace", sel, answer_one);
        let instance = crate::object::create_instance(class, 0) as usize;
        let sel_address = sel as usize;
        const SENDERS: usize = 4;
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        // The replacing starts once every sender is sending: on a busy machine
        // with few cores it could otherwise be over before one had run.
        let running = std::sync::Arc::new(std::sync::Barrier::new(SENDERS + 1));
        let senders: Vec<_> = (0..SENDERS)
            .map(|_| {
                let stop = std::sync::Arc::clone(&stop);
                let running = std::sync::Arc::clone(&running);
                std::thread::spawn(move || {
                    let mut sent = 0u64;
                    loop {
                        let answer = send_answer(instance as Id, sel_address as Sel);
                        assert!(answer == 1 || answer == 2, "a send reached {answer}");
                        sent += 1;
                        if sent == 1 {
                            running.wait();
                        }
                        if stop.load(Ordering::Relaxed) {
                            break;
                        }
                    }
                    sent
                })
            })
            .collect();
        running.wait();
        for round in 0..20_000 {
            let imp = match round % 2 {
                0 => answer_two as crate::class::Imp,
                _ => answer_one as crate::class::Imp,
            };
            class.replace_method(sel, imp, c"Q16@0:8");
        }
        stop.store(true, Ordering::Relaxed);
        let sent: u64 = senders
            .into_iter()
            .map(|sender| sender.join().expect("a sender"))
            .sum();
        assert!(sent > 0);
    }

    /// Dispatch cost of a send whose method is found. Run with `cargo test
    /// --release -p objc -- --ignored --nocapture send_cost`.
    #[test]
    #[ignore = "a benchmark, not a check"]
    fn send_cost() {
        const SENDS: u64 = 20_000_000;
        let sel = crate::sel!("rosemaryBenchmarkAnswer");
        let instance = crate::object::create_instance(
            class_answering(c"RosemaryBenchmarkSend", sel, answer_one),
            0,
        );
        let start = std::time::Instant::now();
        let mut total = 0;
        for _ in 0..SENDS {
            total += send_answer(std::hint::black_box(instance), sel);
        }
        assert_eq!(total, SENDS);
        eprintln!(
            "send: {:.2} ns each",
            start.elapsed().as_nanos() as f64 / SENDS as f64
        );
    }

    /// Dispatch cost of a `[super ...]` send whose method is found. Run with
    /// `cargo test --release -p objc -- --ignored --nocapture super_send_cost`.
    #[test]
    #[ignore = "a benchmark, not a check"]
    fn super_send_cost() {
        const SENDS: u64 = 20_000_000;
        let sel = crate::sel!("rosemaryBenchmarkSuperAnswer");
        let base = class_answering(c"RosemaryBenchmarkSuperBase", sel, answer_one);
        let derived = subclass(
            base,
            c"RosemaryBenchmarkSuperDerived",
            Some((sel, answer_two as crate::class::Imp, c"Q16@0:8")),
        );
        let instance = crate::object::create_instance(derived, 0);
        assert_eq!(send_answer(instance, sel), 2);
        let start = std::time::Instant::now();
        let mut total = 0;
        for _ in 0..SENDS {
            total +=
                send_super::<u64>(entry_super2(), std::hint::black_box(instance), derived, sel);
        }
        assert_eq!(total, SENDS);
        eprintln!(
            "super send: {:.2} ns each",
            start.elapsed().as_nanos() as f64 / SENDS as f64
        );
    }

    /// A missing `+` method names the class as the receiver, not an instance.
    #[test]
    fn unrecognised_names_a_class_receiver_as_a_class() {
        crate::bootstrap();
        let nsobject = crate::class::lookup(c"NSObject").expect("NSObject");
        let sel = crate::sel!("noSuchMessage");
        let instance = crate::object::create_instance(nsobject, 0);
        let class = crate::class::ptr(nsobject) as Id;
        // SAFETY: a live instance and a registered class.
        let (to_instance, to_class) = unsafe {
            (
                describe_unrecognised(instance, sel),
                describe_unrecognised(class, sel),
            )
        };
        assert_eq!(
            to_instance,
            "unrecognized selector sent to instance of NSObject: noSuchMessage"
        );
        assert_eq!(
            to_class,
            "unrecognized selector sent to class NSObject: noSuchMessage"
        );
    }

    #[test]
    fn nearby_classes_and_selectors_use_distinct_send_cache_entries() {
        // Interned selector names sit a few bytes apart, as do classes
        // allocated together; neither may crowd into a few entries.
        const KEYS: usize = 64;
        let class = 0x7f5c_f93a_ac80;
        let selector = 0x05c3_d50a_9c80;
        let by_selector: std::collections::HashSet<usize> = (0..KEYS)
            .map(|i| sends::index(class, selector + i * 0x20))
            .collect();
        let by_class: std::collections::HashSet<usize> = (0..KEYS)
            .map(|i| sends::index(class + i * 0x80, selector))
            .collect();
        assert_eq!(by_selector.len(), KEYS);
        assert_eq!(by_class.len(), KEYS);
    }
}
