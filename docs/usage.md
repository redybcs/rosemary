# Rosemary CLI Reference

## Running applications

Pass an app bundle or a Mach-O executable to `run`:

```sh
rosemary /some/app.app
rosemary --emulated "/some/My App.app" [args...]
rosemary /some/app.app/Contents/MacOS/App [args...]
```

For a bundle, Rosemary reads `Contents/Info.plist` (XML or binary) and runs
the executable named by `CFBundleExecutable` in `Contents/MacOS`. An empty
or missing name falls back to `NSExecutable`, then the bundle's name without
`.app`. Arguments go to that executable, and the usual backend selection and
bundle resource lookup apply. Invalid bundles report an error.

Binaries and apps installed in the prefix take priority over host filesystem paths. Think of this as a sort of "overlay" - if `/Applications/MyApp.app` is present in your prefix, Rosemary prioritizes the prefix first. If not, it will search the host filesystem for that directory.

## Compiling ahead of time

The `emulated` backend keeps an on-disk cache of x86-64 code compiled ahead of time
(see `docs/aot.md`). Cached code runs straight from the cache files' own pages, so it
takes no memory of the process's own, and a region is published only when the run
first reaches it. A run that finds an image of its program uncached, or that earlier
runs have since compiled much uncached code for, starts a build in the background, at
the lowest priority (in the background band on macOS), and does not wait for it.
To build or rebuild the cache yourself, which also takes in the code earlier runs
had to compile on the fly:

```sh
rosemary aot /some/app.app
rosemary aot --deadline 300 --threads 4 /some/app.app/Contents/MacOS/App
```

What earlier runs executed and what start-up needs is compiled first, into a file of
its own that is usable as soon as it is written; everything else follows, compiled
cheaply (a run recompiles what it actually uses, as it does its own code).
`--deadline` stops starting work after that many seconds and writes what finished;
`--hot-only` compiles only that first part; `--only-missing` leaves images that
already have a cache file alone; `--refresh` builds images with no cache file and
rebuilds the first part of those whose runs have outgrown it, which is what a
background build does.

On a terminal, `rosemary aot` draws a live panel on standard error: each image's
progress (start-up regions in orange, the rest in blue), the entry points still
being discovered, what each compiler thread is lifting or compiling and how its
time is split, and an estimate of the time left. Its last frame stays as a
summary. `--no-progress` turns it off; it is never drawn when standard error is
not a terminal, under `--detach`, or with `TERM=dumb`, and `NO_COLOR` drops
its colours.

## Preparing shaders

Metal shader libraries are translated when a program first uses them, and kept in a
cache. To translate everything a program ships before its first launch:

```sh
rosemary shaders /some/app.app
```

Run it with the environment the program will get, since the result depends on the
graphics card and on Rosemary's graphics settings.

Some effects go by what Roblox's shaders look like, which an update may change. To see
how many of them each still knows, and fail if one knows none:

```sh
rosemary shaders --check RobloxPlayer.app
```

## Entering a shell

Rosemary ships a full MiniDarwin base system, including basic utilities like `bash` and `zsh`.

To enter a shell in the Rosemary prefix, first create one with `rosemary prefix create`, then simply run either:

```sh
rosemary /bin/bash
```

or

```sh
rosemary /bin/zsh
```

depending on your preference.

## The process server

On non-macOS, every guest is a host process of its own and none can see the
others by itself. A per-prefix **process server** tracks resources that `top`,
`ps` and `task_for_pid` read. It starts on demand and exits when idle. It can
also be run or stopped by hand:

```sh
rosemary server --foreground   # run this prefix's server in the terminal
rosemary server --stop         # ask this prefix's server to exit
```

## The virtual desktop

With `ROSEMARY_DESKTOP` set, the windows of every guest in a prefix are drawn
into one host window, the way a Mac's window server draws every program's. The
desktop is a process of its own, `rosemary desktop`, which the first guest to
make a window starts with that guest's `ROSEMARY_DESKTOP` size; later guests
join it whatever size they ask for. It exits a few seconds after the last guest
has gone. It can also be run by hand, keeping its diagnostics in the terminal:

```sh
ROSEMARY_DESKTOP=1600x900 rosemary desktop --foreground
```

## Environment variables


| Key | Default | Description |
| --- | ------- | ----------- |
| `ROSEMARY_OBJC` | `native` (macOS), `builtin` (other) | Set the Objective-C runtime implementation to use. On Linux, there is only `builtin`. On macOS, `native` uses the real Objective-C, and `builtin` uses the compatibility implementation which can only talk to cross platform reimplementations. `native` yields better compatibility and performance, so use it if you can. It is only recommended you use `builtin` if you are differentially testing, or working upon the compatibility layer from a real macOS system. Make sure that if you're on macOS you also set `ROSEMARY_BUNDLED=1`. |
| `ROSEMARY_BUNDLED` | `0` | (macOS only) - determines if Rosemary should re-execute from a virtual repackage of the application. Makes the real Objective-C runtime recognize plist registrations, unnecessary with `builtin` (and possibly problematic). |
| `ROSEMARY_GUI` | `0` | (macOS only) Turn on the built in GUI and its hotkeys. See the GUI section. `ROSEMARY_GUI_OPEN=1` also shows it from the first frame. |
| `ROSEMARY_FPS` | unset | (macOS only) Print the guest's frame rate every this many seconds. Unlike `ROSEMARY_PROFILE`, it never suspends a thread, so it also works under `rosemary-hv`. |
| `ROSEMARY_HV_16K_PAGES` | `0` | (`rosemary-hv`) Use a 16 KiB translation granule. The default is 4 KiB. |
| `ROSEMARY_HV_BACKTRACE` | unset | (`rosemary-hv`) Print the guest frame chain each time it makes the named BSD syscall or Mach trap. |
| `ROSEMARY_HV_GPU_MEMORY` | `0` | (`rosemary-hv`) Allow adoption of host GPU driver memory tagged `VM_MEMORY_IOACCELERATOR`. |
| `ROSEMARY_HV_PROBE` | unset | (`rosemary-hv`) Print guest registers and a backtrace when execution reaches any of the comma-separated shared-cache addresses. |
| `ROSEMARY_HV_SHARED_FILES` | `0` | (`rosemary-hv`) Allow writable `MAP_SHARED` mappings of regular files through host-backed shared memory. |
| `ROSEMARY_HV_STACKS` | unset | (`rosemary-hv`) After the specified number of seconds, print guest threads' pending syscalls and frame chains. |
| `ROSEMARY_HV_STATS` | unset | (`rosemary-hv`) Print hypervisor counters at the specified interval in seconds. |
| `ROSEMARY_HV_VCPUS` | host limit | (`rosemary-hv`) Cap the number of pooled vCPUs at this positive integer, up to the host limit. |
| `ROSEMARY_LIBC` | `native` (macOS), `builtin` (other) | Select the libc shim implementation for guest imports. Guest-aware default modules remain active in both modes. |
| `ROSEMARY_DEAD_FLAGS` | `0` | Enable Microlift's dead flag elimination pass. Improves performance in some applications, but not by a wide enough margin. **May have semantic accuracy bugs, use with extreme caution**. |
| `ROSEMARY_TSO` | `1` (non-x86 hosts), `0` (x86 hosts) | Fence guest memory accesses so an AArch64 host keeps x86's total store order. Without it, lock-free guest code that publishes data with plain stores (Mono's class setup, for one) can see another thread's writes out of order; Subnautica aborts in Mono on `ac->rank` while loading the world. Where the host can run a thread under total store order in hardware (Apple silicon on an Asahi Linux kernel with `PR_SET_MEM_MODEL`), every guest thread does so and no fences are emitted; otherwise Rosemary uses barriers and, in tight AArch64 loops, acquire loads and release stores for naturally aligned scalar accesses. macOS offers no way to ask for the hardware mode outside Rosetta, except under the `rosemary-hv` hypervisor companion, whose `rosemary.hv.tso` sysctl Rosemary uses the same way (see `docs/design/hypervisor-companion.md`). `ROSEMARY_STATS` reports which memory model a run used. |
| `ROSEMARY_FP_ENVIRONMENT` | `native` (AArch64 hosts), `emulated` (other) | (emulated) Who provides `MXCSR` to guest SSE. `native` runs guest code with its rounding and flush modes in the host's `FPCR`, and collects its exception flags from `FPSR`. `afp` also uses FEAT_AFP, on a CPU that has it (Apple M4, for one), which gives the host x86's NaNs, denormal handling and `min`/`max`: scalar SSE gets faster and the last inaccuracies go away, but every call into a host library costs about 20 ns more, and exits from translated code cost more too. `emulated` applies the rounding mode to conversions only, and never flushes denormals or sets a flag. Host code, signal handlers included, keeps its own modes in all three. Expect a separate code cache for each. |
| `ROSEMARY_UNSAFE_SKIP_FP_RESET` | unset | **Unsafe.** (emulated, `native` or `afp` only) Leave guest floating-point modes in place when host code runs, to save resetting them. A comma-separated list of `mxcsr` (the rounding and flush modes and the exception flags, so a host `libm` rounds as the guest asked, but so does everything else on the thread) and `afp` (FEAT_AFP's modes, under which host scalar code computes different upper vector elements and NaNs). |
| `ROSEMARY_PROC_TRANSLATED` | `1` | (emulated) Tell an x86-64 guest it runs under Rosetta 2, as on an Apple silicon Mac: `sysctl.proc_translated` reads 1, and the commpage and the process's `P_TRANSLATED` flag say so too. Set to `0` to hide all three, as on an Intel Mac. A program that chooses what to download by architecture, such as Roblox's installer, otherwise fetches an arm64-only build, which an x86-64 host cannot run. |
| `ROSEMARY_CALL_RETURN` | `0` | Enable Microlift native call return support. Can improve performance in some applications - disabled by default as measurements were inconclusive and it is additional, complex code surface. |
| `ROSEMARY_SIDE_STACK` | `0` | (emulated, AArch64 hosts) Predict guest returns with the CPU's own return predictor: each guest call is a host `bl` that also records its return address on a per-thread side stack, and each return is a `ret`. Replaces `ROSEMARY_CALL_RETURN` and `ROSEMARY_HOST_FRAMES`. Needs pinned links and link cells. Faster where returns are hard to predict, but slower on many small or deeply nested calls, so it is off by default. With `ROSEMARY_STATS`, also counts how many returns matched, which changes the generated code: take timings without it, and expect a separate code cache. |
| `ROSEMARY_PINNED_REGS` | host-dependent | (emulated) Replace the entire set of guest registers carried across links. Use comma-separated GPR names, `flags` for lazy flags, and `xmm0` through `xmm15` for vectors. AArch64 defaults to all 16 GPRs and flags, plus all 16 XMM registers in vector mode (`fast` or `all` with NEON) unless host call frames are on. With the full XMM set in numerical order, scalar regions can leave vectors in the context across host calls. To disable XMM pinning alone, use `rsp,rdi,rax,rbp,rsi,rdx,rcx,rbx,r8,r9,r10,r11,r12,r13,r14,r15,flags`. Explicit XMM pinning requires vector mode. An invalid or oversized set disables pinned links. |
| `ROSEMARY_NO_LAZY_FLAGS` | `0` | (emulated, AArch64 hosts) Carry guest flags across links in the context instead of in three pinned registers holding the operation that last wrote them. Lazy flags are on whenever the host has registers left after pinning all sixteen integer registers. `ROSEMARY_PINNED_REGS` also accepts `flags` to pin them explicitly. |
| `ROSEMARY_NO_FAULT_STATES` | `0` | (emulated) Stop recording where the guest's registers are at each instruction that can fault. Without the record, a `SIGSEGV` or `SIGBUS` in translated code never reaches the guest's own handler, which runtimes such as Mono and the JVM rely on to raise null-reference exceptions. Expect a separate code cache. |
| `ROSEMARY_TRACE_GUEST_FAULTS` | `0` | (emulated) Print each memory fault in translated code that is delivered to the guest's handler, with how many registers could not be located. |
| `ROSEMARY_DIRECT_ENTRIES` | `1` | (emulated) Compile each region as one function per entry, so a link runs only the code its address reaches instead of loading what every entry needs. Needs pinned links, and has no effect with host call frames. Faster on call-heavy code, at the cost of more lifting and compiling. `0` compiles each region as one function. |
| `ROSEMARY_DIRECT_ENTRIES_SHARED` | `16` | (emulated) The most instructions an entry's function may copy from code it shares with the region's other entries. Past that it continues in one function the entries share. |
| `ROSEMARY_NO_JIT_TIERS` | `0` | (emulated) Compile every region at its final optimisation level from the start. By default a region is first compiled cheaply (Cranelift's `opt_level=none` and single-pass register allocation, about twice as fast to compile and half as fast to run), and worker threads recompile it at the final level and swap the new code in. Start-up is mostly compiling code that runs a handful of times, so tiering roughly halves it, and the code still running after start-up ends up as fast as before. A thread that only moves between regions through links switches to the new code the next time it enters a region that was replaced, but a loop that never leaves the region it entered keeps the cheap code until it does. |
| `ROSEMARY_LIFT_AHEAD` | `1` | (emulated) How many static hops ahead of the code a guest is running worker threads compile regions: the constant branch and call targets of each region translated, then theirs, and so on. Lets a thread running cold code find its next region compiled instead of compiling one region after another itself. In code the guest wrote, such as a .NET JIT's, only targets one hop from code that ran are compiled ahead, together with the return addresses of the calls each such region ends at. `0` turns it off. Initializers are compiled ahead in the order they run, whatever this says. |
| `ROSEMARY_LINK_ROWS` | `65536` | Rows in each guest thread's block-link table, rounded up to a power of two (at least 256). A row lets translated code continue straight into the next region instead of exiting to the run loop, so a working set larger than the table shows up as `window miss(es)` and `indirect call` / `ret out of region` exits under `ROSEMARY_STATS`. 32 bytes a row, committed only where rows are written. |
| `ROSEMARY_LINK_WAYS` | `4` | How many rows of the block-link table one guest address may occupy: `1`, `2` or `4`. Fewer ways let hot addresses that share a row evict each other on every transfer, which Mono's densely packed JIT code does as soon as ASLR overlaps it with another image modulo the table's span. Measure with `tools/unitybench`. |
| `ROSEMARY_STRICT_IMPORTS` | `0` | Refuse to run a program that has unbound imports, rather than announcing them on stderr and running anyway. Unbound imports are always announced; this only decides whether they are fatal. |
| `ROSEMARY_DISABLE_SANDBOX_SUPPORT_WARNING_THIS_IS_UNSAFE` | unset | **Unsafe.** Make `sandbox_init`, `sandbox_init_with_parameters` and `sandbox_apply` report success without confining anything, with a warning on stderr each time. By default a macOS host enforces the profile (see [Sandboxed programs](#sandboxed-programs)), and any other host refuses it with an error, since Rosemary cannot enforce one there. For running a program that insists on a sandbox on such a host, and for debugging sandboxed processes. Never set it while opening untrusted content. |
| `ROSEMARY_NO_PASSTHROUGH` | `0` | (non-macOS) Never answer a guest import with a host library's symbol. Only what Rosemary implements (Darwin, the frameworks, the Objective-C runtime, the OpenGL bridge and other explicit shims) binds; everything else is reported unbound. Covers the program's link, `dlopen`ed images, `dlsym`, and `dlopen` of host libraries, which is refused. Use it to catch a guest silently bound to a coincidentally-named host function, such as the host's `libstdc++` in place of `libc++`. Combine with `ROSEMARY_STRICT_IMPORTS=1` to make any gap fatal. |
| `ROSEMARY_SYSCALL_INTERPOSE` | `0` | (native mode, x86-64 Linux with glibc) Set to `1` to trap the raw `syscall` instructions guest code makes itself, rather than through a libc function, before they reach the host kernel under Darwin's numbering. Uses the kernel's syscall user dispatch (Linux 5.11 or later). A trapped call Rosemary does not translate fails with `ENOSYS`. Experimental and off by default: host code that makes raw syscalls outside libc while a guest thread is running can be trapped by mistake, until Rosemary switches the trap off at every guest-to-host boundary. Elsewhere, and in emulated mode, it has no effect. |
| `ROSEMARY_SYSCALL_TRACE` | unset | (native mode, x86-64 Linux with glibc) The mode for which to trace system calls in. `unknown` logs only unknown syscalls, `all` logs every system call made. |
| `ROSEMARY_UNBOUND_DETAIL` | `40` | How many unbound imports are named one by one before the rest are only counted. Set to `all` for the whole list. A large application has hundreds, so the default keeps the interesting output - what comes *after* the list - on screen; raise it when a fault at address zero has to be matched against a symbol. |
| `ROSEMARY_NO_FOREIGN` | `0` | (macOS only - unsafe) Assume that we have reimplemented every framework this app asks of us, disabling foreign Objective-C support in the reimplementations for a slight performance boost. Assumed to be always on with non-macOS systems, since there are no native Objective C frameworks to conflict with. |
| `ROSEMARY_STEAM` | `1` | Bridge a guest's Steamworks calls to the host's own Steam client, and answer the Mach service `libsteam_api` asks where Steam is. Stands down for a macOS Steam client, and for games while one runs in the prefix. Set to `0` to turn both off, so that a guest asking for Steam is told there is none. Has no effect unless a generated `steamclient.dylib` exists. |
| `ROSEMARY_STEAM_CLIENT` | (found) | The generated guest-facing `steamclient.dylib`. Looked for beside the `rosemary` binary, and then in `tools/steamclient/generated/` above it, which is where a checkout leaves it. |
| `ROSEMARY_STEAM_HOST_CLIENT` | (found) | The host's own `steamclient.so`. Looked for under `$STEAM_COMPAT_CLIENT_INSTALL_PATH`, `~/.steam/sdk64`, `~/.steam/root`, `~/.steam/steam` and `~/.local/share/Steam`. |
| `ROSEMARY_STEAM_TRACE` | unset | Report every bridged Steamworks call on stderr: the dispatch id, the host interface, and the vtable slot it landed on. |
| `ROSEMARY_TRACE_BINDINGS` | unset | Report on stderr each Cocoa binding value handed to a bound object through `-setValue:forKey:` (the plain `NSObject` binding, as opposed to a control's own setter): the bound class and binding, the observed class and key path, and the value's address. |
| `ROSEMARY_SWAP_INTERVAL` | `none` | Force a specific swap interval on OpenGL applications. Allows enabling immediate (0), VSync (1), and -1 (Adaptive VSync), along with other V-blank values, allowing unlocked framerate on apps that use VSync. |
| `ROSEMARY_HUGE_PAGES` | `0` | (Linux) `1` lets the program and everything it starts use transparent huge pages: code is copied onto them and the heap is merged into them in the background, so a game's main thread walks fewer page tables. They commit 2 MiB wherever one byte is touched (hundreds of megabytes more in a large program such as Roblox Studio), and merging compacts memory synchronously, which stalls a program on a host whose memory is fragmented. Off, code is mapped from its file and the heap commits a small page at a time. |
| `ROSEMARY_VIDEO_MEMORY_MB` | unset | Megabytes of video memory `CGLDescribeRenderer` reports to OpenGL applications. Unset, it is read from the driver (`GL_NVX_gpu_memory_info`, `GL_ATI_meminfo`, or amdgpu/xe sysfs), and a GPU that reports none - an integrated one - is given half of physical memory. Roblox sizes its texture quality from this. |
| `ROSEMARY_GL_HOST_FEATURES` | `0` | (built-in OpenGL) Offer the GL driver's own version, extensions and entry points instead of a Mac's (GL 4.1 core, 2.1 legacy, Apple's export list). Some programs have newer GL paths that a Mac never takes; the price is that the program runs code no Mac tested, which is what the default exists to prevent. |
| `ROSEMARY_PREFIX` | the default prefix (`off` on macOS) | The prefix a guest runs in: a directory holding a Darwin filesystem, whose `root/` subdirectory is the guest's `/`. Unset, `rosemary run` uses `$XDG_DATA_HOME/rosemary/prefixes/default` (or `$HOME/.local/share/rosemary/prefixes/default`), creating it on first use. Set it to another path to keep a guest's files separate, or to `off` to leave guest paths alone entirely. |
| `ROSEMARY_PREFIX_HOME` | `prefix` | Where the guest's home directory is. `prefix` keeps it inside the prefix, so a prefix is one directory to copy, archive or delete. `host` mounts the guest's `/Users/<name>` onto the real `$HOME` instead, for a user who would rather keep one set of documents than two. |
| `ROSEMARY_DARWIN_RELEASE` | `24.0.0` | The Darwin release the guest is told it runs on (`kern.osrelease`). Every other version answer follows from it - `kern.osproductversion`, `Gestalt`, `NSProcessInfo` and the prefix's `SystemVersion.plist` - so they never disagree: Darwin 20 to 24 are macOS 11 to 15, and Darwin 25 is macOS 26. Set `25.0.0` for a program or package that requires macOS 26, such as MacPorts' Tahoe installer. |
| `ROSEMARY_DARWIN_BUILD` | `24A335` | The build that goes with `ROSEMARY_DARWIN_RELEASE`: `kern.osversion` and `SystemVersion.plist`'s `ProductBuildVersion`. |
| `ROSEMARY_PREFIX_SETUP` | `ask` | What to do when a prefix needs its Darwin base and it is not cached. `ask` asks - a dialog under `rosemary run` when there is a display, then the terminal - and declines when there is nobody to ask. `download` fetches it without asking. `fail` never downloads. The base is verified against hashes compiled into Rosemary whichever route it takes. |
| `ROSEMARY_AOT_CACHE` | `$XDG_CACHE_HOME/rosemary/aot` | Where code compiled ahead of time is cached, and where each run logs the image code it had to JIT (`profile/`). Falls back to `$HOME/.cache/rosemary/aot`; `0`, `off` or empty disables both. See `docs/aot.md`. |
| `ROSEMARY_AOT_BACKGROUND` | on | `0` or `off` stops a run from starting `rosemary aot` in the background when an image of its program has no cache file, or one built before runs compiled much uncached code. |
| `ROSEMARY_AOT_CACHE_KEEP` | unset | Keep the AOT caches of other Rosemary builds instead of removing them when this build stores one, for bisecting between two builds. |
| `ROSEMARY_ROOTFS_CACHE` | `$XDG_CACHE_HOME/rosemary/rootfs` | Where verified Darwin bases are cached, shared by every prefix. Falls back to `$HOME/.cache/rosemary/rootfs`. |
| `ROSEMARY_ENVIRON` | unset | (builtin libc) Variables the guest starts with, one `NAME=VALUE` per line. A line that is a bare `NAME` copies the host's value, if it has one. Nothing else of the host's environment reaches the guest: it gets only `HOME`, `USER`, `LOGNAME`, `SHELL`, `PATH`, `TMPDIR` and `PWD` with its own values, plus the host's `TERM` and `COLORTERM`, and `LANG` and `LC_*` unless the guest is an application bundle (an app launched from the Finder has no locale variables; a bare `LANG` line still copies it). This keeps a Darwin program from following host settings such as `DISPLAY` or `QT_PLUGIN_PATH`. Example: `ROSEMARY_ENVIRON=$'FOO=bar\nDISPLAY'`. |
| `ROSEMARY_FORWARD_ENV_VARS` | unset | (builtin libc) Comma-separated names of variables a guest may set for a Rosemary process it launches (another Mach-O it `exec`s or spawns); a name ending in `*` matches by prefix. Unset, nothing the guest sets reaches that process's own environment. Read from Rosemary's environment, never the guest's, unless the list names `ROSEMARY_FORWARD_ENV_VARS` itself. Example: `ROSEMARY_STATS,ROSEMARY_TRACE_PREFIX`. |
| `ROSEMARY_GUEST_ENVIRON`, `ROSEMARY_GUEST_ENVIRON_<n>` | unset | (internal) Set by a guest's `exec` of another Mach-O to carry the guest's environment block, one entry per variable, to the child runtime. The child guest starts with exactly that block, and `ROSEMARY_ENVIRON` is not applied again. Never visible to a guest. |
| `ROSEMARY_DYLD_INSERT_LIBRARIES` | unset | Colon-separated dylibs linked into the guest's program ahead of its own dependencies, like dyld's `DYLD_INSERT_LIBRARIES`. Read from the *host's* environment only: a guest that sets it changes nothing. A program that opted into the hardened runtime (without `allow-dyld-environment-variables`) or has a `__RESTRICT` segment ignores it. |
| `DYLD_INSERT_LIBRARIES`, `DYLD_LIBRARY_PATH`, `DYLD_FALLBACK_LIBRARY_PATH` | unset | Honored when present in the *guest's* environment block (`ROSEMARY_ENVIRON`, or what the guest set before an `exec`), never from the host's, so a macOS host's own dyld does not insert a library a second time. Under the `native` libc the guest's block is Rosemary's own, so `DYLD_INSERT_LIBRARIES` is left to the host's dyld, which loads this computer's slice of each library into Rosemary; use `ROSEMARY_DYLD_INSERT_LIBRARIES` to link one into the guest. `DYLD_LIBRARY_PATH` and the fallback path apply to the program's link and to `dlopen`. |
| `ROSEMARY_TRACE_PREFIX` | unset | Report every guest-to-host path translation on stderr, as the pair of spellings. The namespace sits underneath every file call a guest makes, so this is the first thing to reach for when a program behaves differently inside a prefix. |
| `ROSEMARY_SERVER` | `on` | Whether guests join their prefix's process server, which is how one guest sees another: `top`, `ps`, `task_for_pid`, `proc_listpids`. The first guest starts the server as `rosemary server` and it exits a few seconds after the last guest. Set to `off` to keep every guest to itself, as if it were the only process on the system. |
| `ROSEMARY_SERVER_LINGER` | `5` | Seconds a process server stays up with no guest connected, so a shell running one short guest after another keeps one server rather than starting a new one each time. Fractions are accepted; `0` exits as soon as the last guest leaves. |
| `ROSEMARY_AUDIO_INPUT` | unset | Prefer a recording device by its exact SDL display name for CoreAudio. Other inputs remain selectable. If the name matches zero or multiple devices, CoreAudio reports no default input. Start the audio source before launching the guest. |
| `ROSEMARY_WEBKIT_BRIDGE` | unset | Path of a Unix socket whose listener shows `WKWebView`s in place of the embedded WebKitGTK, for example in a window of its own. The two exchange one JSON object per line (`crates/webkit/src/bridge.rs`). If it cannot be reached within five seconds, web views are embedded as usual. WebKit1 `WebView`s are always embedded. |
| `ROSEMARY_DECORATIONS` | `client` | Who draws a titled window's titlebar. `client` draws a Mac-style titlebar (window buttons, title, and the application's menus) in the window itself, and keeps SDL from loading libdecor, whose GTK 3 plugin cannot share a process with the GTK 4 that WebKit loads. `server` leaves the titlebar to the host's window manager. Applies to the `builtin` AppKit on every host, including macOS with `ROSEMARY_OBJC=builtin`. |
| `ROSEMARY_MENU` | `global` | Where the application's main menu is shown. `global` (the default) puts it on the desktop's global menu bar when there is one - KDE Plasma's Global Menu widget, or another menu bar that imports `com.canonical.dbusmenu` (on Wayland only through KWin's appmenu protocol) - and takes it out of the windows, except a full-screen window's titlebar reveal, since the window covers that bar; while there is none, the menus are in the windows as with `titlebar`, and they move between the two as the global menu comes and goes. `titlebar` puts them in the titlebar after the window buttons; `strip` puts them in a row of their own under the titlebar, which is the only in-window placement under `server` decorations; `none` shows no menus. A window whose content fills its frame (`NSWindowStyleMaskFullSizeContentView`, as Firefox's does) shows only the window buttons over its content, so under `titlebar` its menus go in a strip above it instead. Key equivalents work whichever is chosen. |
| `ROSEMARY_DESKTOP` | unset | Show the windows of every guest of the prefix inside one host window, a virtual desktop, instead of one host window each. `fullscreen` makes the desktop the size of the display; `<width>x<height>` (for example `1600x900`) makes it a window of that size, in points. On the desktop Rosemary places, stacks, focuses, moves and resizes the guests' windows itself, so what a host's window system withholds from separate windows (Wayland gives a program neither its windows' positions nor a way to set them) works as on a Mac: global window frames, the global pointer position, window levels, child and docking windows. It is the guests' only screen. On Wayland and X11 the desktop is clear between the guests' windows and takes no pointer input there, so the host's own windows behind it are seen and used as usual (X11 needs a compositing window manager for the first, and a Wayland compositor may show nothing behind a `fullscreen` window, as the protocol asks of it); on any other host, and under `SDL_VIDEO_WAYLAND_SCALE_TO_DISPLAY`, it is an opaque grey that takes the clicks made on it. All guests of a prefix share one desktop (see [The virtual desktop](#the-virtual-desktop)); the first to make a window gives it its size. Windows drawn with OpenGL and Vulkan surfaces are refused (Metal presents through readback, as with `ROSEMARY_PRESENT_READBACK`), a window cannot be minimized, titlebars are always the `client` ones, and host file dialogs stay host windows. |
| `ROSEMARY_COMMAND_KEY` | `super` | Which host key the guest sees as Command, everywhere it reads modifiers: key codes, `-modifierFlags` and Carbon's `GetCurrentKeyModifiers`. `super`, `ctrl` or `alt`; the key named takes Command's place and Super takes the role that key had, so `ctrl` swaps Control and Super and `alt` (Command where a Mac keyboard has it) swaps Option and Super. Add `+ctrl:<keys>` to also let Control stand in for Command in chords with those keys only, and stay Control everywhere else, for a program that reads Control as a key of its own: `<keys>` is `edit` (A, C, V, X, Y and Z: select all, copy, paste, cut, redo, undo) or a run of letters and digits, as in `super+ctrl:edit` or `super+ctrl:acvxyzs`. From the chord key until Control is let go, the guest sees Control released and Command held; any other key or a click pressed meanwhile gets Control back first. Meant for desktops that keep Super's letter chords for themselves, where Command-V never reaches the guest. Not with `ctrl`, where Control is Command already. The deprecated `ROSEMARY_SWAP_CTRL_CMD=1` still means `ctrl` when this is unset. |
| `ROSEMARY_KEY_MAP` | unset | Keys, mouse buttons and controller inputs that act as others: `from:to`, separated by commas, as in `8:9` for E acting as F or `mouse4:44` for the first side button acting as Space. A key is its `SDL_Scancode` in decimal; `mouse` takes SDL's button number; `pad` takes an `SDL_GamepadButton`, or 32 and up for the halves of each `SDL_GamepadAxis` (`pad32` is the left stick to the right, `pad33` to the left). Each acts as one other. Modifiers cannot be mapped, and nothing but a controller input to another is while the program is taking typed text. With a controller input in it, every controller is presented as an Xbox one. |
| `ROSEMARY_HEALTH_LOG` | unset | (Linux only) `1` prints a line a minute with the frame rate and what may limit it, what every thread waits in when the program stops responding, and changes of its windows and display. A crash the program handles itself is reported first. No key, text, name or device name is ever in it |
| `ROSEMARY_USER_NOTIFICATIONS` | unset | A socket a launcher listens on, to which a program's UserNotifications are sent and from which clicks on them come back; the messages are described in `crates/appkit/src/user_notifications.rs`. Unset, programs are told notifications are turned off. |
| `ROSEMARY_CONTROL_EDIT_KEYS` | unset | Shorthand for `ROSEMARY_COMMAND_KEY=super+ctrl:edit`: Control acts as Command in the editing shortcuts only. Ignored when `ROSEMARY_COMMAND_KEY` or `ROSEMARY_SWAP_CTRL_CMD` is set. Any value but `0` turns it on. |
| `ROSEMARY_PLAIN_CTRL_CLICK` | `0` | Deliver a left click made with Control held as a plain left click, Control taken out of its `-modifierFlags`. Mac programs read Control-click as the secondary click, which on a PC turns every left click made while Control is held (crouch, in many games) into a right click; the right button is still a right click. Set to `0` to give the guest Control-clicks as a Mac would. |
| `ROSEMARY_CONFINE_POINTER` | unset | Keep the pointer inside the focused window's content, off the titlebar Rosemary draws; pushed against the edge it holds still and keeps reporting deltas. A workaround, not Mac behavior: some ports (Feral's, e.g. Life Is Strange) confine the cursor with a Win32 `ClipCursor` emulation that clamps only once and counts on warping the pointer back when it strays, which cannot reach a pointer that has left the window on Wayland. Their drag interactions stop short without it. |
| `ROSEMARY_GLIBC` | `auto` | (packaged builds) Which glibc the launcher runs Rosemary on: `host`, `bundled`, or `auto`, which uses the host's when it defines every symbol version the bundle's libraries need and the bundled one otherwise. |
| `ROSEMARY_EXE` | (set by the launcher) | The path that starts another copy of Rosemary. Under the bundled glibc the kernel reports the bundled dynamic loader as this process's executable, so the runtime re-launches itself (`rosemary server`, a guest spawning a Mach-O) through this instead. |
| `ROSEMARY_METAL_BACKEND` | `vulkan` | Experimental: set to `native` on macOS to return guest-wrapped devices and basic resources backed by the host Metal framework, while retaining `ROSEMARY_OBJC=builtin`. The experimental backend supports native device discovery, queues, buffers, textures, samplers, texture copies and mipmap generation, source-MSL shaders, precompiled `.metallib` dispatch-data loading, compute and render pipelines, vertex descriptors, color blending, depth/stencil state, texture/sampler bindings, indexed drawing, rasterization state, asynchronous command-buffer completion handlers, and guest `CAMetalLayer` drawables. A full-window SDL Metal view is attached by AppKit's video-thread pump when available. This is **not** a complete Metal implementation: shader specialization, all texture formats and advanced rendering operations, complete window/layer composition, and other API surfaces remain incomplete. Roblox 0.747 has successfully joined Crossroads and DOORS, and GPU readbacks verified actual world and UI rendering; a DOORS-lobby Metal HUD comparison measured roughly native performance on Apple M2. Extended interactive gameplay, long-running stability, and broad application compatibility are **not yet verified**; use this mode for research, not production. The existing Metal-to-Vulkan translator remains the default even on macOS. |
| `ROSEMARY_METAL_DISPLAY_SYNC` | unset | (Vulkan Metal backend) Set to `1` to honour `CAMetalLayer.displaySyncEnabled`: a layer with it set (its default) is paced to its window's display, one frame per refresh, and `nextDrawable` waits until the frame after a drawable has replaced it on screen, as Core Animation does. Unset, a presented drawable is reusable as soon as it has been copied, so a program renders as fast as it can whatever the flag says. Frames are spaced a refresh apart rather than aligned to the display's vertical blank. |
| `ROSEMARY_METAL_DEVICE` | unset | Choose the GPU that becomes Metal's default device, as `vendor:device` PCI ids in hex (`lspci -nn` prints them), with an optional `:n` counting equal cards from zero. Without it, discrete GPUs come first. A value that names no Vulkan device keeps the default order and prints one line. |
| `ROSEMARY_METAL_PRESENTATION_MODE` | unset | Set the presentation mode used by Vulkan in Rosemary's Metal translation. Valid values are `immediate`, `fifo`, `fifo_relaxed`, and `mailbox`. With the native Metal backend on macOS, `immediate` disables display synchronization on the host `CAMetalLayer`; other values leave the guest layer’s `displaySyncEnabled` setting unchanged. |
| `ROSEMARY_REFLEX` | unset (`1` with `ROSEMARY_LATE_WARP`) | (Vulkan Metal backend) NVIDIA Reflex through `VK_NV_low_latency2`. `1` turns low-latency mode on, `boost` also keeps the GPU's clocks up between frames, `0` leaves it off. The guest thread sleeps after committing the command buffer that presents a frame, until the driver says the next one should start, so the input it reads is fresher. Needs a driver with `VK_NV_low_latency2` and `VK_KHR_present_id`; without them it is ignored, with a trace saying so. |
| `ROSEMARY_REFLEX_FPS` | unset | With `ROSEMARY_REFLEX`, a frame-rate cap the driver paces to. |
| `ROSEMARY_LATE_WARP` | unset | `1`: turn each finished 3D scene by the mouse motion made after its camera was set, before the HUD is drawn over it. Only for a renderer of one shape (reversed infinite-Z depth, camera at vertex buffer 0), and only while the pointer is captured; it learns the mouse sensitivity from the frames first. What the turn uncovers beside something near is filled from the surface behind it; what was never drawn, at the picture's edge, shows the unturned picture with a dithered edge. On Wayland the mouse is read as the compositor reports it; elsewhere only as often as the program reads its own events, which leaves less motion to add. |
| `ROSEMARY_LATE_WARP_AHEAD` | `0` | With `ROSEMARY_LATE_WARP`, how many refresh intervals (0 to 2) past the warp to predict the turn through, from the mouse's speed over the last 16 ms, so the frame is aimed where the view will be when it is shown. `0` predicts nothing; higher values cover more delay but overshoot when a turn stops. |
| `ROSEMARY_TICK_FPS` | unset | (Vulkan Metal backend) How many frames a second the program itself makes, evenly spaced, for a game that goes wrong when its frames come faster. Between them, up to the display's refresh rate, its last frame is drawn again from where the mouse has turned the camera since, with the camera, how far it magnifies, what is held before it and the characters carried on as they last moved, so looking around, aiming and walking are smooth. They overshoot by up to one of the program's frames when they stop or turn; anything else in the scene moves at the program's rate, and what it left out as out of view may be missing at the edge of a fast turn for a moment. Only for the kind of renderer `ROSEMARY_LATE_WARP` recognizes, and not with `ROSEMARY_DLSS`; elsewhere it only caps the frame rate. It takes the place of `ROSEMARY_LATE_WARP` when both are set, and costs GPU time for every frame it draws. |
| `ROSEMARY_FRAME_GENERATION` | unset | (Vulkan Metal backend) `1`: show frames between the program's own, up to the display's refresh rate, while it runs as fast as it can. Each is drawn anew from the program's last frame, seen from where the mouse and camera are by now, with characters carried on, so none is held back and the HUD is not smeared. It helps where the processor limits the frame rate, and does nothing where the GPU does. Works as `ROSEMARY_TICK_FPS` does, with the same limits, but does not hold the program to a rate; with both, that one does. |
| `ROSEMARY_AUTO_QUALITY` | unset | (Vulkan Metal backend) Frames a second the GPU is to have time for. While a frame takes it longer, it does without the light of `ROSEMARY_OVERDRIVE`, then shadows, then `ROSEMARY_CORNER_SHADOWS`, and then draws the scene at 0.85 to 0.5 of the size, one at a time; they come back once there is time to spare. Does nothing for a game the processor holds up. |
| `ROSEMARY_MOUSE_SMOOTH` | `3` | With `ROSEMARY_TICK_FPS`, how many milliseconds (0 to 50) the mouse is averaged over as frames are drawn again, so each turns the camera by an even share of its motion. Half of it is added delay. `0` turns it off. |
| `ROSEMARY_TICK_ON_INPUT` | `1` | (Wayland) With `ROSEMARY_TICK_FPS`, let the program begin its next frames early when a button or key goes down or up, so it answers without waiting for those that were due: up to 20 more frames a second. And also while the mouse turns the view by more than 2 degrees for each of its frames, however many that takes, as what it left out of its last would be missing at the edge. `0` turns both off. |
| `ROSEMARY_TICK_ON_SERVER` | `1` | With `ROSEMARY_TICK_FPS`, begin the program's frames just after the server is heard from, if that sends as steadily as they are made, so what it sent is not left for half a frame: a lower ping, at the same frame rate. `0` turns it off. |
| `ROSEMARY_CORNER_SHADOWS` | unset | (Vulkan Metal backend) `0` to `1`: darken where the surfaces of a 3D scene meet, found from its depth, by this much. For the same renderer as `ROSEMARY_LATE_WARP`, and only what the first pass of a frame draws. What is drawn over that later, such as glass and the HUD, stays as it is. |
| `ROSEMARY_LAMP_SHADOWS` | unset | (Vulkan Metal backend) `0` to `1`: shadows, this strong, from lamps Roblox draws none for, found from what stands before them in the scene's depth. What is not in the picture throws none, so one can come and go at its edge. Of the lamps that light a place, the two brightest without a shadow get one. |
| `ROSEMARY_SUN_SHADOWS` | unset | (Vulkan Metal backend) `0` to `1`: shadows, this strong, of what stands within four studs of a surface towards the sun, found from the scene's depth. They add what Roblox's own are too coarse for, or stand in for them where it draws none. |
| `ROSEMARY_SHINE` | unset | (Vulkan Metal backend) `0` to `1`: light surfaces as uneven as their textures look, by the lamp that lights each the most, with its gleam. Roblox leaves that out of what is not near at a low quality level. All surfaces gleam alike: what each is made of is not known. |
| `ROSEMARY_LAMP_GLOW` | unset | (Vulkan Metal backend) `0` to `1`: the glow of the air about lamps that are in view. |
| `ROSEMARY_SMOOTH_EDGES` | unset | (Vulkan Metal backend) `0` to `1`: smooth the stairs along the edges of things in a 3D scene, by this much. Textures stay as sharp, and so does what is drawn after the first pass of a frame, such as the HUD. |
| `ROSEMARY_RAY_TRACING` | unset | (Vulkan Metal backend, a GPU with ray queries and transform feedback) `1`: with `ROSEMARY_LAMP_SHADOWS` or `ROSEMARY_SUN_SHADOWS`, tell what stands in the light by casting rays through what the scene is made of, not by its depth. Shadows then reach up to 60 studs, soften with distance, and come from things that are hidden behind others. What is out of the picture throws none, and leaves and fences cut out of a texture throw none. Takes more video memory: 38 MB for the triangles alone. |
| `ROSEMARY_OVERDRIVE` | unset | (as `ROSEMARY_RAY_TRACING`, which it turns on) `0` to `1`: light the scene by rays, this strongly. Surfaces take light and colour from what is around them and are dark where little gets in, in place of `ROSEMARY_CORNER_SHADOWS`, and all shadows of `ROSEMARY_LAMP_SHADOWS` and `ROSEMARY_SUN_SHADOWS` are at least as strong. What is out of the picture gives a guess of its light. Smooth surfaces and water reflect what is around them, as smooth as Roblox has them; of what is out of the picture they show what they did. |
| `ROSEMARY_PATH_TRACING` | unset | (as `ROSEMARY_OVERDRIVE`, which it turns on in full) `1` to `8`: follow light by rays from surface to surface, this many of them. At each a ray looks for the sun and one for a lamp, picked by how bright it is there, and beside the two brightest lamps of a place one of all others has its shadow looked for too. Light Roblox makes up counts only where a path ends or meets what is out of the picture. More surfaces light corners and rooms better and take the GPU longer; `3` does for most. With `libnvidia-ngx-dlssd.so.*` beside DLSS in `ROSEMARY_DLSS` and a GPU that supports Ray Reconstruction, follow a path at every scene pixel instead of one in four and let DLSS clean up the noise. This costs more GPU time. `ROSEMARY_TICK_FPS` and `ROSEMARY_FRAME_GENERATION` keep the usual filter instead. |
| `ROSEMARY_MOTION_BLUR` | unset | (Vulkan Metal backend) `0` to `1`: blur what moves by itself in a 3D scene along its way, for this part of a frame. What only the camera's motion moves stays sharp, and so does what the camera follows. For the same renderer as `ROSEMARY_LATE_WARP`. |
| `ROSEMARY_SHADOW_SHARPNESS` | unset | (Vulkan Metal backend) `0` to `1`: soften Roblox's own shadows this much less. At `1` not at all, which shows the squares they are made of. |
| `ROSEMARY_CLOUD_DETAIL` | unset | (Vulkan Metal backend) `2` to `8`: draw Roblox's clouds with so many times the steps, for finer edges. Takes the GPU as many times as long for them, which is little. |
| `ROSEMARY_SHADOW_EVERY` | unset | (Vulkan Metal backend) `2` to `60`: draw a shadow map again only every so many frames while its light has not moved. Shadows of what moves are then late by as many frames. |
| `ROSEMARY_REFLECTION_EVERY` | unset | (Vulkan Metal backend) `2` to `60`: draw the map of what is around, which shiny surfaces reflect, only every so many frames. It takes little time as it is, so this gains little. |
| `ROSEMARY_MATERIALS` | unset | (Vulkan Metal backend) A directory of `<16 hex digits>.pam` pictures (`RGB_ALPHA`, maxval 255) shown in place of textures the program uploads. `ROSEMARY_MATERIALS_DUMP=<directory>` writes each texture under its name, for making them; that stutters. |
| `ROSEMARY_HDR` | unset | (Vulkan Metal backend) The display's peak in cd/m², `203` to `10000`: show windows in HDR where the desktop takes it, with highlights made mildly brighter, the HUD's white too. Off with frame generation layers. |
| `ROSEMARY_PHOTO` | unset | (Vulkan Metal backend) A directory: `Ctrl` + `F12` saves the 3D scene there without the HUD, as a 16-bit PNG. Hold the camera still for smoother edges. |
| `ROSEMARY_STEREO` | unset | **Experimental.** (with `ROSEMARY_TICK_FPS` or `ROSEMARY_FRAME_GENERATION`) Studs between the eyes, `0.01` to `5`, such as `0.2`: show a frame for each eye, side by side at half the width, for 3D displays and for showing a desktop in a headset. Each frame is drawn twice. With `ROSEMARY_DLSS` near things can leave a faint trail. The view does not follow the head. |
| `ROSEMARY_GPU_OVERLAY` | unset | (Vulkan Metal backend) `1`: show GPU milliseconds per frame for each kind of pass at the bottom left, updated every second. Pass names are guessed from Roblox's shapes. Not shown with `ROSEMARY_HDR`. |
| `ROSEMARY_WORLD_SCALE` | unset | (Vulkan Metal backend) `0.5` to `1`: draw a 3D scene at this much of its width and height and enlarge it with AMD's FSR 1, or with DLSS if `ROSEMARY_DLSS` is set. It raises the frame rate where the GPU limits it, and not where the processor does. The HUD, and what is drawn after the first pass of a frame, stay at full size. Off by itself at graphics qualities with ambient occlusion of the program's own. |
| `ROSEMARY_POTATO` | unset | (Vulkan Metal backend) `1`: the least that still shows a game, for the most frames. No fog, sky, clouds, bloom, blur, sun rays or shadows; lamps light by the coarse light of each four studs; textures are blurry; the scene is drawn at half its width and height unless `ROSEMARY_WORLD_SCALE` says otherwise; and none of the effects above are added. Seeing through fog may count as cheating in some games. |
| `ROSEMARY_DLSS` | unset | (Linux, Vulkan Metal backend, NVIDIA RTX) A directory holding NVIDIA's `libnvidia-ngx-dlss.so.*`, from [NVIDIA/DLSS](https://github.com/NVIDIA/DLSS) (`lib/Linux_x86_64/rel`): antialias each finished 3D scene with DLSS at its own resolution (DLAA), before the HUD is drawn over it. That costs frame rate; with `ROSEMARY_WORLD_SCALE` it enlarges a smaller scene instead, which can raise it. Only for the kind of renderer `ROSEMARY_LATE_WARP` recognizes, with its own multisampling off. Motion is taken from the camera and from the characters and parts found moving; limbs and other things that move by themselves can leave a faint trail. Games that ask for MetalFX get FSR 1 for spatial scaling and DLSS with their own motion and depth for temporal scaling, or FSR 1 with jitter removed if DLSS is unavailable. On a supported GPU, `libnvidia-ngx-dlssd.so.*` and `libnvidia-ngx-dlssg.so.*` in the same directory enable MetalFX ray reconstruction and frame interpolation respectively. Only Metal command buffers, not Metal 4. |
| `ROSEMARY_DLSS5` | unset | **Experimental.** (Linux, RTX 50 series, with `ROSEMARY_DLSS`) The directory `tools/dlss5/install.sh` set up: have NVIDIA's DLSS 5 neural rendering paint over the finished 3D scene, never the HUD. NVIDIA has published it for Windows only, so it runs in a helper under Wine. It takes some 3 ms or more of each frame at 2560x1440, so it lowers the frame rate, and names and signs that hang in the world are painted over as well. |
| `NVPRESENT_ENABLE_SMOOTH_MOTION` | unset | (Linux, Vulkan Metal backend, GeForce RTX 40 series and newer) `1`: have NVIDIA's driver show a generated frame between every two of the program's (Smooth Motion). The driver's own variable, which Rosemary makes work where the driver's libraries are outside the default search path, as on NixOS. It smooths motion and adds latency. |
| `ROSEMARY_CONTROL_SOCKET` | unset | (Linux, Vulkan Metal backend) Open a socket through which another program of the same user can capture presented frames, send input to the window and read its status. A path, or `1` for `$XDG_RUNTIME_DIR/rosemary-control.sock`. Anything that can connect can type into the program. See `docs/control.md`. |
| `ROSEMARY_METAL_PROFILE` | unset | (Vulkan Metal backend) `1`: print the pipelines the GPU spent the most time on, every 5 seconds. `passes`: take turns between that and whole render passes, with how many vertices and pixels each shaded. Frames are not drawn again for `ROSEMARY_TICK_FPS` meanwhile. |
| `ROSEMARY_METAL_RECORDER_THREAD` | `1` with four or more processors | (Vulkan Metal backend) Turn a program's Metal encoder calls into Vulkan commands on a thread of their own instead of the thread that makes them. Set to `0` to record on the calling thread, for example to rule the thread out while debugging. Parallel render encoders and event waits always record on the calling thread. |
| `ROSEMARY_METAL_UNIFORM_BUFFERS` | `1` | (Vulkan Metal backend) Give shaders their constant buffers as Vulkan uniform buffers where the device lays them out as Metal does. Set to `0` to use storage buffers for every buffer. |
| `ROSEMARY_PIN_PERFORMANCE_CORES` | unset | (Linux, hybrid CPUs) Keep guest threads that ask for the user-interactive or user-initiated QoS class on the performance cores. Host threads those threads start stay there too. Any value but `0` turns it on. Not yet measured on hybrid hardware. |
| `ROSEMARY_MAIN_THREAD_CORE` | unset | (Linux) `1` keeps the process's other threads off one of its fastest cores, which leaves that core to the main thread, once the program has presented a frame. `auto` lets that take turns with the usual arrangement while the main thread limits the frame rate, and keeps the faster one. Needs three cores. Threads that set an affinity of their own keep it. |
| `ROSEMARY_MEMORY_SCOUT` | unset | (Linux, Intel) `1` learns which memory the main thread waits for and has the other hardware thread of its core prefetch it each frame. Needs `ROSEMARY_MAIN_THREAD_CORE`, whose core then stays reserved without a comparison, and `kernel.perf_event_paranoid` at `2` or lower. |
| `ROSEMARY_SPARE_CPUS` | unset | (Linux) Processors outside the process's affinity, as `12-19`, for its background threads while `ROSEMARY_MAIN_THREAD_CORE` reserves a core. |
| `ROSEMARY_MAIN_THREAD_CORE_RESULT` | unset | (Linux) A file which keeps what `ROSEMARY_MAIN_THREAD_CORE=auto` found, so later starts on the same processors do not compare again. Delete it to compare again. |
| `ROSEMARY_ULOCK_SPINS` | `128` | How many times a guest `__ulock_wait` re-reads its word before the thread sleeps. A word that does not change within that many is spun on less and less often, until it does. Job systems hand work between threads through these words, and a longer spin turns more of those hand-offs into a short busy wait instead of a sleep and a wake: higher frame rates in programs whose main thread waits on worker threads every frame (Roblox: about 7% at `10000`), at the cost of more CPU time. `0` never spins. |
| `ROSEMARY_METAL_MAP_MIX_TO_FMIX` | unset | Map Metal's mix() to SPIR-V's fmix() operation directly, which trades floating point precision for performance. This is an **inaccurate** optimization, however, most applications will render perfectly fine with it. Ensure this option is disabled when writing bug reports on Metal applications. |
| `ROSEMARY_SHADER_CACHE` | `$XDG_CACHE_HOME/rosemary/metal-shaders` | Where Metal shaders translated to SPIR-V are cached, together with each GPU's Vulkan pipeline cache (`pipelines-<vendor>-<device>-<uuid>.bin`), so a second run neither retranslates shaders nor recompiles pipelines. Falls back to `$HOME/.cache/rosemary/metal-shaders`. Each build of the translator keeps its own subdirectory and removes the others; `ROSEMARY_SHADER_CACHE_KEEP` keeps them. Set to `off`, `0` or the empty string to disable both caches. |
| `ROSEMARY_REGION_COUNT_REUSE` | unset | (FreeBSD) Reuse the count of memory regions that `task_info(TASK_VM_INFO)` and the process's own information report, for up to a second. FreeBSD only counts them through `kern.proc.vmmap`, which also counts every region's resident pages while it holds the process's map lock: tens of milliseconds in a game's address space, during which its other threads cannot map memory, and some engines ask several times a second. Any value but `0` turns it on. Off by default because the count can then be up to a second out of date. |
| `ROSEMARY_SCREEN_REFRESH_RATE` | unset | Hertz that guests are told the display refreshes at, in place of the host's mode: `NSScreen`/`UIScreen` `maximumFramesPerSecond` and the refresh-interval properties. |
| `ROSEMARY_OVERLAY_IMAGE` | unset | A PAM picture (`P7`, `TUPLTYPE RGB_ALPHA`, maxval 255) copied over every presented frame, for a launcher to show something over the game, such as the server's region. Pixels with alpha below half are left as the game drew them. It slides in from its edge and back out when the file empties; the file is read again when it changes.
| `ROSEMARY_OVERLAY_POSITION` | `top` | Where `ROSEMARY_OVERLAY_IMAGE` goes, 12 pixels in from the edges: `top` or `bottom` (centred), or `top-left`, `top-right`, `bottom-left`, `bottom-right`. |
| `ROSEMARY_HUD_IMAGE` | unset | A second picture like `ROSEMARY_OVERLAY_IMAGE`, drawn over it, so a launcher can keep a panel such as a performance readout up while it shows a notice. `Shift` + `F12` hides or shows it while the window has the keyboard. |
| `ROSEMARY_HUD_POSITION` | `top` | Where `ROSEMARY_HUD_IMAGE` goes; the same values as `ROSEMARY_OVERLAY_POSITION`. |
| `ROSEMARY_FRAME_STATS` | unset | A file replaced about once a second with `frames`, `seconds` and `worst_ms` lines for the second just past, for a launcher to show the frame rate. Nothing is written while nothing is presented. |
| `ROSEMARY_MOTION_LOG` | unset | With `ROSEMARY_CONTROL_SOCKET`, a file to write where the camera was in each frame shown, to measure how evenly a game moves. Each line is `own` (a frame the program made), `made` (such a one that was not shown, as a newer drawing of it was) or `drawn` (one drawn between), `CLOCK_MONOTONIC` nanoseconds, the camera's x, y and z, its yaw and pitch in radians, and for `drawn` how many frames past the program's it is and the x, y and z of who the camera follows, if known. |
| `ROSEMARY_EXPOSE_LIBSYSTEM_EXTENSIONS` | unset | Whether to enable Rosemary specific extensions useful for implementing out of tree features to Rosemary. Disabled by default for full environment accuracy. Set to `1` to enable it - See `crates/darwin/src/rosemary/mod.rs` for more details. |
| `ROSEMARY_VIDEO_DECODERS` | `vulkan,vaapi,cuda` (`vulkan,vaapi,cuda,gstreamer` in a build with the `videotoolbox` crate's `gstreamer` feature) | The H.264 decoders VideoToolbox decompression sessions may use, in the order they are tried. `vulkan`, `vaapi` and `cuda` are FFmpeg 7 or newer (the newest of FFmpeg 9's `libavcodec.so.63` and `libavutil.so.61`, 8's `.62` and `.60`, and 7's `.61` and `.59` the host has, loaded when first needed, never linked) over that hardware API; each is tried once per process on a tiny clip before it is used, and skipped if the host's FFmpeg, driver or GPU cannot decode it. VA-API tries each render node under `/dev/dri/by-path`, and Vulkan FFmpeg's default device and then each device by index. FFmpeg's software fallback is never used by these. `gstreamer` is GStreamer's software `avdec_h264`, only in a build with that feature, which links GStreamer. A decoder specification asking for hardware (`RequireHardwareAcceleratedVideoDecoder`) passes over `gstreamer`, and one that disables it (`EnableHardwareAcceleratedVideoDecoder` false) passes over the rest. `none` turns decoding off. With no decoder that works, sessions report `kVTCouldNotFindVideoDecoderErr` and the program falls back to its own decoding. A session announces the decoder it got, and why there is none, on stderr, and says when its first frame reaches the program. |

## Prefixes

A **prefix** is the Darwin filesystem a guest runs in - a directory whose
`root/` is the guest's `/`. Off macOS, `rosemary run` makes one at
`~/.local/share/rosemary/prefixes/default` the first time it is used and runs
every guest in it, because this host has no `/Users`, no `/Applications` and no
`/Library`, and a Mac program told otherwise writes its files into a shape
nothing else agrees about.

```sh
rosemary prefix create            # the default prefix, made on first run anyway
rosemary prefix create ~/prefixes/game
rosemary prefix info              # where it is, and what it says about itself
```

A guest does **not** have to be inside the prefix to run: the app stays wherever
it is and the guest sees it under `/Volumes/Host`, so
`rosemary run ~/games/Foo.app/Contents/MacOS/Foo` works with no setup.

To run a guest in a prefix of its own for separate saves/preferences:

```sh
ROSEMARY_PREFIX=~/prefixes/game rosemary run ~/games/Foo.app/Contents/MacOS/Foo
```

### Sandboxed programs

On a macOS host, a program that confines itself with a Seatbelt profile
(`sandbox_init` and its relatives, as browsers do for the processes that handle
web content) is confined by the host's kernel. Rosemary rewrites the profile
first, so that its rules name what the guest means by them:

* a path is the prefix's file, whichever mount it is in, for `literal`,
  `subpath`, `prefix` and `regex` filters alike;
* a Mach service is one registered in the prefix, a preferences domain is the
  prefix's property list, and a POSIX shared memory object is the guest's own;
* programs the guest starts stay confined, and one that the profile does not
  allow fails to start with `EPERM`.

It adds the few things the runtime itself needs, such as its own libraries and
the sockets that carry Mach messages, and denies the rest of the directory that
Rosemary's processes share. A filter with no translation makes the call fail with an error
that names it. What differs from a Mac:

* A profile that allows reading every file also allows reading the host's, which
  the prefix has at `/Volumes/Host`.
* The runtime can read the host's system libraries, fonts, time zones and package
  manager libraries, and some facts about the processor, so a guest can too.
* The process list and preferences that the process server answers with are not
  checked against the profile. The server does not let a confined program
  shut it down, start applications its profile forbids, or read another
  process's memory map.
* A profile that lists the system calls it allows has to list those the runtime
  makes. The kernel stops the program otherwise.
* Compiled Metal shaders are not saved to the cache from inside a sandbox.

To see what a profile denied, look in the host's log:

```sh
log stream --style compact --predicate 'sender == "Sandbox"'
```

### The Darwin base

A prefix also holds a **base**: the [MiniDarwin](https://github.com/V3L0C1T13S/minidarwin)
userland - real `/usr/lib` dylibs, the BSD tools in `/bin` and `/usr/bin`, and a
terminfo database. The system libraries a guest *links against* are still this
runtime's own reimplementations; the base is there for a guest that stats,
reads or `dlopen`s a system file, and so that a prefix has a real Darwin
filesystem shape. A prefix without one still runs guests.

The exception is Swift. A Swift guest loads the base's `/usr/lib/swift`
libraries as it would on a Mac, and the Swift half of Foundation (`Data`, `URL`,
`JSONEncoder`, ...) is the base's `libswiftFoundation.dylib`, which this
runtime's Foundation re-exports when the built-in Objective-C runtime is in use.
In a prefix whose base predates it, those imports are unbound.

libSystem is the other. Under the built-in libc it re-exports two of the base's
own images as Apple's libSystem does: `libcopyfile.dylib`, and configd's client
library `libsystem_configuration.dylib`, which is how libresolv asks for the
DNS configuration. Apple never released libxpc, so XPC is this runtime's, over
its Mach ports: a guest's `xpc_connection_create_mach_service` reaches a
listener in any other guest of the same user, and either side's death reaches
the other as `XPC_ERROR_CONNECTION_INTERRUPTED` or `XPC_ERROR_CONNECTION_INVALID`.

A new prefix gets its base when it is created, and nothing is downloaded
without consent: `rosemary run` asks with a dialog or on the terminal, and
`ROSEMARY_PREFIX_SETUP` answers in advance. The download (about 2 MB) is
checked against hashes compiled into this build of Rosemary, and kept in a
cache so that every other prefix, and every repair, works offline.

When a build ships with a newer MiniDarwin release, `rosemary run` offers to
update prefixes created from an official release, including those selected
with `ROSEMARY_PREFIX`. Prefixes created with `--spec` are updated manually.

```sh
rosemary prefix create                        # shape, then base for this host's architecture
rosemary prefix create --arch x86_64          # the base for a given guest architecture
rosemary prefix create --bundle B.bundle.zip  # offline, from a MiniDarwin release bundle
rosemary prefix create --spec S.spec.yaml     # a MiniDarwin image this build does not pin
rosemary prefix create --system-files immutable
rosemary prefix create --no-base              # the shape only

rosemary prefix verify         # hash every system file against the manifest
rosemary prefix repair         # put back what differs, offline (--dry-run to preview)
rosemary prefix reset-system   # also moves aside what a user put in a system directory
rosemary prefix update         # move to the release this build pins (--allow-downgrade)
rosemary prefix cache list     # cached bases, and which prefixes use them
rosemary prefix cache gc       # remove the ones nothing uses
```

`--bundle` checks the bundle against the pinned spec (or `--spec`), never
against the spec inside it. That file travelled with what it vouches for.

`--system-files` decides what happens when a guest writes a file the base owns:

* `repair` (the default) - allowed, and restored at the guest's next start;
* `warn` - allowed, and reported at every start until `prefix repair`;
* `immutable` - refused with `EROFS`. The base's files are then hardlinked
  from the cache where the filesystem cannot clone them.

`update`, `create` and `reset-system` refuse a pinned release older than one
the prefix has already accepted, unless given `--allow-downgrade`.

Nothing a user made is ever deleted. `repair` and `reset-system` move
anything in the way to `<prefix>/.rosemary/displaced/`.

When a guest behaves differently inside a prefix, `ROSEMARY_TRACE_PREFIX=1`
prints every path translation as a pair, which is almost always enough to
see which one is wrong.

## GUI

On macOS, Rosemary has a built in GUI drawn over the guest's Metal or OpenGL frames, under either backend and with either Objective-C runtime. It is off unless `ROSEMARY_GUI=1` is set; once on, `SHIFT` + `F7` shows or hides it. It shows the framerate of the application and has various profiling utilities built in, useful for narrowing down performance bottlenecks. `SHIFT` + `F8` gives it the mouse, and `SHIFT` + `F6`, `F9` and `F10` start an Instruments recording, region-entry counting and sampling. Under `ROSEMARY_OBJC=builtin` the hotkeys arrive only while the guest's window has the keyboard. Region-entry counting and sampling measure recompiled code, so under `--native` they have nothing to show.

## Execution modes

`rosemary run --objc-debug <mach-o> [args...]` enables expensive, fail-fast
checks in the built-in Objective-C runtime. It adds allocation tail guards,
quarantines finalized objects, and validates reference counting, weak slots,
autorelease pools, synchronization, selectors, and class handles. The option
requires `ROSEMARY_OBJC=builtin`; it is intended for diagnosis rather than
normal execution and can substantially increase memory use.

`rosemary prefix <create|info|verify|repair|reset-system|update> [PREFIX]`
manages a prefix, defaulting to the standard one when no path is given, and
`rosemary prefix cache <list|gc>` the cache of Darwin bases. See the Prefixes
section above.

Rosemary has two execution modes currently:

* native - which runs the app natively if it has a slice for your CPU
* emulated - which runs the app under Microlift's x86-64 recompilation.

If not specified at the CLI, Rosemary will automatically try to see if there is a slice available in the app for your native architecture and run it without getting Microlift involved. Otherwise, it will check if it has an emulated implementation for the architecture.

`--emulated` takes an optional mode, which the Mach-Os the guest executes inherit:

* `--emulated=x86-64` (the default for a bare `--emulated`) - as under Rosetta 2, a child
  with an x86-64 slice runs it emulated, and one without any (such as `/usr/bin/unzip` in an
  arm64 prefix) runs natively. That native child's own children choose their backend
  automatically again.
* `--emulated=x86-64-strict` - every executed Mach-O must have an x86-64 slice; one without
  fails to launch.

ARM emulation is not supported yet, but the groundwork is laid for it.

## Built-in OpenGL

`ROSEMARY_OBJC=builtin` uses the same SDL3-backed OpenGL and CGL compatibility
implementation on every host, including macOS. Linked imports and dynamic
lookups use that implementation; unsupported GL/CGL functions do not fall back
to Apple's OpenGL framework. Native Objective-C continues to use native frameworks.

CGL handles obtained from `NSOpenGLContext` belong to Rosemary. Querying a handle
does not create or bind a GL context. The Objective-C and CGL current-context
queries share thread-local state, and swap interval settings apply to the named
context. Contexts move between threads through a bounded handoff; an EGL backend
can fall back to a sibling sharing textures and buffers, but not vertex arrays,
framebuffers, or queries. Other backends report contention if handoff fails.

The framework answers exactly the names Apple's `OpenGL.framework`, `libGL.dylib`
and `libGLU.dylib` export (lists in `crates/opengl/src/exports/`), so a `dlsym`
of a newer function such as `glDispatchCompute` is null, as on a Mac. Each GL
name binds to the driver function of the same name or to Rosemary's own. A
context reports a Mac's profile: core contexts are GL 4.1 with GLSL 4.10, legacy
contexts GL 2.1 with GLSL 1.20, and both list only the extensions a Mac lists
for that profile and the driver also has, plus `GL_ARB_copy_image` and its
`glCopyImageSubData` in core contexts. `ROSEMARY_GL_HOST_FEATURES=1` offers
the driver's own version, extensions and functions instead.

GLU is the Darwin base's `/usr/lib/libGLU.1.dylib`, which the framework
re-exports and which draws through the GL above; no host GLU library is used. A
prefix whose base is not the guest's architecture leaves GLU unbound. Apple's
private `CTX` and `CFM` GLU variants are not provided.

## Bounded Metal frame captures

`ROSEMARY_FRAME_OUT` selects a directory for diagnostic PPM frame captures.
`ROSEMARY_FRAME_INTERVAL` selects the sampling interval in frames (default 30).
`ROSEMARY_FRAME_LIMIT` caps scheduled captures per process (default 8; 0 disables
capture). Failed writes also consume the limit. Filenames include the process ID
to avoid collisions between concurrent guests.
