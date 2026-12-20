#!/usr/bin/env python3
"""A client for ROSEMARY_CONTROL_SOCKET; the protocol is in docs/control.md.

Standard library only. Import `Rosemary`, or run this file to print the status
and save one frame as a PPM: control_client.py [SOCKET] [OUT.ppm]
"""

import fcntl
import mmap
import os
import select
import socket
import struct
import sys
import time

PEER_CREDENTIALS = struct.Struct("3i")
# linux/pidfd.h: PIDFD_GET_INFO, _IOWR(0xFF, 11, struct pidfd_info).
PIDFD_INFO_EXIT = 1 << 3
PIDFD_INFO = struct.Struct("=QQ11Ii")


def default_path():
    return os.path.join(os.environ["XDG_RUNTIME_DIR"], "rosemary-control.sock")


class ControlError(Exception):
    """Rosemary answered, and refused."""


class Gone(ControlError):
    """The process went away."""


def parsed(value):
    for kind in (int, float, lambda text: tuple(map(float, text.split(",")))):
        try:
            return kind(value)
        except ValueError:
            pass
    return value


class Rosemary:
    def __init__(self, path=None, timeout=15):
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.socket.settimeout(timeout)
        self.socket.connect(path or default_path())
        credentials = self.socket.getsockopt(
            socket.SOL_SOCKET, socket.SO_PEERCRED, PEER_CREDENTIALS.size
        )
        self.pid = PEER_CREDENTIALS.unpack(credentials)[0]
        # Held while it runs, so it names this process whatever becomes of the pid.
        self.pidfd = os.pidfd_open(self.pid)
        self.pixels = None

    def close(self):
        """Letting go of the socket releases every key and button held."""
        self.socket.close()
        os.close(self.pidfd)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def request(self, text):
        try:
            self.socket.send(text.encode())
            data, files, _, _ = socket.recv_fds(self.socket, 65536, 1)
        except (BrokenPipeError, ConnectionResetError) as error:
            raise Gone(str(error)) from error
        if not data:
            raise Gone("the connection closed")
        if files:
            self.pixels = mmap.mmap(files[0], 0, mmap.MAP_SHARED, mmap.PROT_READ)
            os.close(files[0])
        word, _, rest = data.decode().partition(" ")
        if word != "ok":
            raise ControlError(rest)
        return {
            name: parsed(value)
            for name, _, value in (field.partition("=") for field in rest.split())
        }

    def status(self):
        return self.request("status")

    def camera(self):
        """The last frame's position, forward and up, as (x, y, z), and
        vertical fov in degrees. ControlError if none was recognized."""
        return self.request("camera")

    def frame(self, after=None, timeout=1.0):
        """(info, pixels): the first frame presented after `after`, which is
        time.monotonic_ns(), or the next one. BGRA; the view is overwritten by
        the next call, so copy it to keep it."""
        since = "" if after is None else f" after={after}"
        info = self.request(f"frame{since} timeout={int(timeout * 1000)}")
        return info, memoryview(self.pixels)[: info["size"]]

    def input(self, *lines):
        """Send input in order; the time the game had taken all of it."""
        return self.request("\n".join(lines))["time"]

    def limit(self, fps=None):
        """Hold the game to this many frames a second; None lifts it. Ends on
        release() and when this connection closes, too."""
        self.request(f"limit fps={fps}" if fps else "limit off")

    def release(self):
        """Let go of everything, lift the limit and give the window back to the user."""
        self.request("release")

    def exit_status(self):
        """None while it runs, else ("exited", code) or ("crashed", signal).
        ("gone", None) where the kernel cannot say (before Linux 6.15)."""
        if not select.select([self.pidfd], [], [], 0)[0]:
            return None
        info = bytearray(PIDFD_INFO.pack(PIDFD_INFO_EXIT, *[0] * 13))
        request = 3 << 30 | len(info) << 16 | 0xFF << 8 | 11
        try:
            fcntl.ioctl(self.pidfd, request, info)
        except OSError:
            return ("gone", None)
        fields = PIDFD_INFO.unpack(info)
        if not fields[0] & PIDFD_INFO_EXIT:
            return ("gone", None)
        status = fields[-1]
        if os.WIFSIGNALED(status):
            return ("crashed", os.WTERMSIG(status))
        return ("exited", os.waitstatus_to_exitcode(status))


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else None
    out = sys.argv[2] if len(sys.argv) > 2 else None
    with Rosemary(path) as game:
        print(game.status())
        began = time.perf_counter()
        info, pixels = game.frame()
        print(info, f"{(time.perf_counter() - began) * 1000:.1f} ms")
        if out:
            rgb = bytearray(info["width"] * info["height"] * 3)
            for channel in range(3):
                rgb[channel::3] = pixels[2 - channel :: 4]
            with open(out, "wb") as file:
                file.write(f"P6 {info['width']} {info['height']} 255\n".encode() + rgb)


if __name__ == "__main__":
    main()
