# The control socket

`ROSEMARY_CONTROL_SOCKET` lets another program of the same user see the frames
a guest presents, send input to its window alone, and ask how it is doing. It
is off unless the variable is set:

```sh
ROSEMARY_CONTROL_SOCKET=1 rosemary App.app            # $XDG_RUNTIME_DIR/rosemary-control.sock
ROSEMARY_CONTROL_SOCKET=/path/to/socket rosemary App.app
```

Linux only. Frames come from Metal guests on the Vulkan backend.

The socket opens when the main window's first Metal frame is presented. Every
process a guest starts inherits the variable, but only one that renders opens
it, and one that finds the path taken waits for the other to go. The file's
mode is 0600, and clients of other users are refused.

**Anything that can connect can type into the program.** Set the variable only
for runs that need it.

## Protocol

A `SOCK_SEQPACKET` Unix socket: one packet is one request, and each gets one
reply, `ok name=value ...` or `error reason`. Times are `CLOCK_MONOTONIC`
nanoseconds, which is Python's `time.monotonic_ns()`.
`tools/control_client.py` is a client in standard Python.

### `frame [after=TIME] [timeout=MS]`

The first frame presented later than `after`, or the next one. Waits up to
`timeout` (1000 by default, 10000 at most), then answers `error timeout`.

```
ok window=2 frame=1264 time=30539439479799 width=2560 height=1440 stride=10240 format=BGRA size=14745600 buffer=new
```

The pixels are in shared memory, whose descriptor comes with the reply
(`SCM_RIGHTS`) when `buffer=new`: the first time, and whenever the size
changes. Otherwise `buffer=same`, and it is the one already held. It is written
only while a `frame` request is waiting, so a frame stays whole until the next
request.

- The image is what the guest drew, after `ROSEMARY_LATE_WARP`. Window
  decorations, web views and other native views over it are not in it.
- When the frame's camera was recognized, the reply also has the fields of
  [`camera`](#camera), for the very frame in the picture.
- `time` is when the frame was handed over to be shown. It was *drawn* earlier:
  up to three frames can be on their way, so the first frames `after` an input
  may not show it yet. Skip three, plus however long the program takes to react.
- Nothing is copied while nobody asks. A hidden window can still be captured, as
  long as the program keeps presenting.

### `camera`

```
ok frame=1264 time=30539439479799 position=-36.5,23.6,-376.9 forward=0.9,-0.07,-0.42 up=0.06,0.99,-0.03 fov=70
```

The camera the last frame was drawn with: where it stands, its forward and up
directions, and its vertical field of view in degrees. It is found in what the
program gives the GPU, and only for the kind of renderer `ROSEMARY_LATE_WARP`
knows, which need not be on: an error where none was recognized, as in a menu.
It is the camera's place and not the character's. With the late warp on, the
picture is turned from it by whatever the mouse did since. The user's own mouse
does not count while a client has the input.

### `bodies`

How the camera and the characters move, and how well that is drawn, where
`ROSEMARY_TICK_FPS` or `ROSEMARY_FRAME_GENERATION` draws frames between the
program's own: to find out why something looks wrong. An error before the first
such frame.

```
ok time=80362257298412 frame=5120 every=16.6 camera=direct camera_off=0.02 camera_turn_off=0.1 place=20.1,-14.8,-42 speed=16,0,0.2 turn=0 others=none
```

`every` is how many milliseconds after the last the program's frame began.
`camera` is `eased` if the game does not turn it at once by the mouse.
`camera_off` and `camera_turn_off` are how far from where the program has it by
now the camera was drawn, in the world's units and in degrees. `place`, `speed`
and `turn` (radians a second) are of who the camera follows, if that is known.

`others` are the other bodies in the frame, for a build that can tell them apart.
This one cannot, and says `none`.

### `overlay X Y WIDTH HEIGHT`, `overlay hide`, `overlay show`

Text a program draws over its finished frame in a draw of its own, such as a
debug display. Only the one renderer's kind `crates/metal/src/overlay_text.rs`
describes is known; the program's ordinary interface is never taken for it.

```
ok time=30539439479799 glyphs=2142,1108,5,15,1752,0;2149,1110,9,10,7808,0
```

With an area, the characters next drawn whose centres are in those pixels of the
frame, each as `x,y,width,height,u,v`: its box, and where its picture is in the
font's texture. Which character that is, is for the client to know. An error
after 250 ms if no such text is drawn.

`overlay hide` leaves that text out of every frame, on screen and captured,
until `overlay show`, `release` or the end of the connection. It can still be
read. `status` says `overlay=hidden` or `overlay=shown`.

`tools/roblox_position.py` reads the character's place this way from Roblox's
own debug overlay (Shift+F3, then Shift+1 four times), or from the picture.

### Input

One input a line, up to 256 in a packet, which the program gets in order:

| Line | |
| --- | --- |
| `key down NAME`, `key up NAME` | `a`-`z`, `0`-`9`, `f1`-`f12`, `space`, `enter`, `escape`, `tab`, `backspace`, `delete`, `shift`, `ctrl`, `alt`, `cmd` (and `rshift`, `rctrl`, `ralt`, `rcmd`), `capslock`, `left`, `right`, `up`, `down`, `home`, `end`, `pageup`, `pagedown`, `insert`, or the character or SDL name of a punctuation key. US layout. |
| `button down NAME`, `button up NAME` | `left`, `right`, `middle`, `x1`, `x2` |
| `move X Y` | Put the pointer at this pixel of the frame. |
| `motion DX DY` | Move the pointer by this much, for mouse look. |
| `scroll DX DY` | Turn the wheel. Positive is up, and right. |

The reply, `ok time=...`, comes once the program's event loop has taken all of
it, or is an error after two seconds if it is not reading input; the input then
stays queued. With `soon` as the packet's first line it comes at once, for motion
as often as a mouse sends it: a program held to 60 frames a second takes input
only that often.

The first input claims the window for the client. Until it lets go:

- The program believes its window is focused, whatever is in front of it. The
  desktop's own pointer and focus are not touched.
- **The user's own mouse and keyboard do not reach that window.**
- Other clients are refused input. They may still ask for frames.

### `limit fps=N`, `limit off`

Hold the program to `N` frames a second, 10 to 1000, to save heat and power. It
waits for its next drawable, as it would for a slower display. The slowest
client's limit applies, alongside any other limit in force. It needs no claim on
the input, and ends with `limit off`, `release` or the connection.

Input is still taken once a frame by a program that draws on its event loop's
thread, so at 60 a reply to an input can take 17 ms.

### `clip /PATH`, `clip off`

Write every picture shown to a file, to look at how a game moves in slow motion:
a screen recorder misses most where they go straight to the display. Each is
eight bytes of time, in the machine's own order, and then 800 by 450 pixels of
four bytes, red first. At most 4000 are written, some 6 GB, and it slows the
program down meanwhile. It needs no claim on the input, and ends with
`clip off`, `release` or the connection.

### `release`

Let go of every key and button the client holds, lift its limit, end its clip, show the overlay and give the
window back.
Closing the connection, or the client dying, does the same. A client that is
alive but stuck keeps what it holds.

### `status`

```
ok version=1 pid=280073 now=30539427357675 window=2 frame=1261 time=30539427188615 width=2560 height=1440 window_width=2560 window_height=1440 input=free held=none pointer=free focused=yes minimized=unknown occluded=no limit=off overlay=shown
```

`frame` and `time` are the last frame presented, so `now - time` is how long
ago that was. `input` is `free`, `mine` or `other`; `held` is what the client
with the input holds, as `w,shift,button:left`. `pointer` is `locked` while the
program holds the pointer for mouse look and `free` otherwise. It is read as the
request is answered, but a program may itself wait for the mouse to move before
it takes or frees the pointer. `motion 0 0` sends a move that goes nowhere.

`focused`, `minimized` and `occluded` are the desktop's own view of the window,
whoever has the input, and `unknown` where it does not say. `occluded` is that
nothing of it is on screen, for any reason. Wayland never says `minimized=yes`
of a window the user minimized, only `occluded`, and that from compositors with
`xdg_wm_base` 6 or later; it reads `unknown` until the first time it is `yes`.
`limit` is the frame rate limit in force from this socket, or `off`.

A process cannot report its own end: the connection closes. For whether it
exited or crashed, open a pidfd for the peer (`SO_PEERCRED`) while it runs, and
ask that with `PIDFD_GET_INFO` (Linux 6.15 or later), as
`exit_status()` in the Python client does. Rosemary handles some faults itself
and may then exit with a code rather than die of a signal.
