#!/usr/bin/env python3
"""Read the player's coordinates off Roblox's own debug overlay.

Shift+F3, then Shift+1 four times, shows a Streaming panel at the bottom right
whose "Player Replication Focus" is where the character is. This reads that line
from a frame of ROSEMARY_CONTROL_SOCKET (docs/control.md): pixels only.

`read(info, pixels)` takes what `Rosemary.frame()` gives and returns (x, y, z),
or None if the line is not there or any character of it is unclear. `glance(game)`
keeps the overlay shut but for the moment it takes to read it: Shift+F3 alone
brings back the page last shown. Run as a program it prints the position until
interrupted.

`Position(game)` needs no picture: it has Rosemary leave the overlay, which must
be open, out of every frame, and reads the text from what Roblox draws.
"""

import re
import sys
import time

# The line's place from the frame's bottom right corner, which the panel keeps
# to. Its left edge moves with its widest line, so that is searched for.
TOP = 333
RIGHT = 50
WIDEST = 560
ADVANCE = 8.04
CELL_WIDTH, CELL_HEIGHT = 9, 14
# Text is near white on a panel that never gets this bright.
DARKEST, GAIN = 110, 2
# How unlike its best match a character may be, and how much better that has to
# be than the next, as shares of the brightest possible cell.
WORST_MATCH, CLEAREST_MARGIN = 0.15, 0.015

# Each character's brightness in its cell, sixteen levels, row by row.
GLYPHS = {
    " ": "000000000000000000000000000000000000000000002000000000000000000000000000000000000000000000000000000000000002000000000000000000",
    "(": "000000000000000000002200000005000000005000005004000000013000000021000000021000000012000000004000000004000008005000000003000000",
    ",": "000000000000000000000000000000000000000000000000000000000000000000000000100000000000000000242000000252000000000000000000000000",
    "-": "000000000000000000000000000000000000000000000000000000000000000000000000035520000000000000000000000000000000000000000000000000",
    ".": "000000000000000000000000012000000000000000000000000000000000000000000000000000000000000000000000000341000000000000000000000000",
    "0": "000000000000000000001aeb20100b504a2007d3008200ab9104610926403820920922820a2057692092009e91065004c3000a406a21000aeb200000000000",
    "1": "00000000000000000000033000000694000016ba30000001320000001330000001430000001430000001430000001430000001430002000000000000000000",
    "2": "000000000000000000006cc50000661093000210063000000072000000072000000630000005400000054000000761000003cfeeea22000000000000000000",
    "3": "000000000000000000005ce71000583186000540044000000054000000175000007e8100000007600000002530022003630068219601006dd6000000000000",
    "4": "00000000000000000000003a30000008c3000005892000035162000062062000620062002ba79d940000039500000006200000006200000000000000000000",
    "5": "000000000000000000029eeea2102410000002300000003510000004a778400011003620000000450000001550037205700003ac8100000000000000000000",
    "6": "000000000000000000004cd4000038327300062000000042000000057cd40000a8128300073005200052004200042005200056138301006dc3000000000000",
    "7": "000000000000000000deeef5000000073000000451000000630000002620000005400000007300000046100000073000000373000000000000000000000000",
    "8": "000000000000000000000cd200000930a00000800500000800600000900b00000affd00009a006b000c0000b000c0000b02099008c04006ef9000000000000",
    "9": "000000000000000000005bb3000056116300043004300032003200032003200043004300005796100000075000000352000000860001000000000000000000",
    ":": "000000000000000000000000000000000000352000000341000000000000000000000000000000000000000000352000000241000000000000000000000000",
    "x": "0000000000000000000000000000000000005e000f3000c509b00000f5f0000005f20000009f5000001f0f00000f305d0008c000d500000000000000000000",
    "y": "000000000000000000000000000000000000c6000f0003c002e0000f00a50000b10f000002a0e000000e96000000af00000003d0000000a5000001ea000000",
    "z": "0000000000000000000000000000000000002ffff20040000b00040007300000018000000090000000650000000c00000054ffff5004000000000000000000",
}
TEMPLATES = {
    name: [int(level, 16) * 17 for level in levels] for name, levels in GLYPHS.items()
}
NUMBER = r"(-?\d+\.\d\d)"
# The letters and the closing bracket are not in OFFSETS.
LINE = re.compile(rf"\(\?:{NUMBER},\?:{NUMBER},\?:{NUMBER}\?")
DIGITS = "0123456789"
LONGEST_NUMBER = 7


def difference(cell, template):
    return sum(abs(a - b) for a, b in zip(cell, template))


def read(info, pixels):
    width, height, stride = info["width"], info["height"], info["stride"]
    left, top = width - RIGHT - WIDEST, height - TOP
    if left < 0 or top < 0:
        return None
    rows = []
    for y in range(top, top + CELL_HEIGHT):
        row = bytes(pixels[y * stride + left * 4 : y * stride + (width - RIGHT) * 4])
        rows.append(
            [
                min(255, max(0, min(color) - DARKEST) * GAIN)
                for color in zip(row[::4], row[1::4], row[2::4])
            ]
        )

    def cell(x):
        return [level for row in rows for level in row[x : x + CELL_WIDTH]]

    full = 255 * CELL_WIDTH * CELL_HEIGHT

    def opening(x):
        start = [cell(x + round(ADVANCE * k)) for k in range(3)]
        return sum(difference(c, TEMPLATES[n]) for c, n in zip(start, "(x:"))

    last = WIDEST - round(ADVANCE * 3) - CELL_WIDTH
    start = min(range(last), key=opening)
    if opening(start) / 3 / full > WORST_MATCH:
        return None

    def ranked(k, names):
        """(difference, name) of each name for character k, best first."""
        x = start + round(ADVANCE * k)
        # Text is laid out in fractions of a pixel: it may sit one off.
        cells = [cell(x + shift) for shift in (-1, 0, 1)]
        return sorted(
            (min(difference(c, TEMPLATES[name]) for c in cells) / full, name)
            for name in names
        )

    # `(x: 1.23, y: -4.56, z: 7.89)`, told by its layout where the characters
    # are too small to tell apart: a point and a comma differ by a few pixels.
    k = 4
    position = []
    for _ in "xyz":
        number = ""
        if ranked(k, DIGITS + "- ")[0][1] == "-":
            number, k = "-", k + 1
        decimals = None
        for _ in range(LONGEST_NUMBER):
            if k * ADVANCE + start + CELL_WIDTH + 1 > WIDEST:
                return None
            best, second = ranked(k, DIGITS + ".")[:2]
            if best[0] > WORST_MATCH or second[0] - best[0] < CLEAREST_MARGIN:
                return None
            k += 1
            number += best[1]
            if best[1] == ".":
                if decimals is not None:
                    return None
                decimals = 0
            elif decimals is not None:
                decimals += 1
            if decimals == 2:
                break
        else:
            return None
        try:
            position.append(float(number))
        except ValueError:
            return None
        # `, y: `
        if len(position) < 3:
            label = "yz"[len(position) - 1]
            if ranked(k + 2, "xyz" + DIGITS)[0][1] != label:
                return None
            k += 5
    return tuple(position)


def toggle(game):
    """Show or hide the overlay; the time the game had the keys."""
    return game.input("key down shift", "key down f3", "key up f3", "key up shift")


def glance(game, patience=0.5):
    """Open the overlay, read it and shut it again: (position, info) of the
    frame read, or None if it was not read in `patience` seconds. The overlay
    must be shut to begin with, and shift not held. Returns once it is gone."""
    asked = toggle(game)
    until = time.monotonic() + patience
    seen = None
    while seen is None and time.monotonic() < until:
        info, pixels = game.frame(after=asked)
        position = read(info, pixels)
        if position:
            seen = position, info
    asked = toggle(game)
    until = time.monotonic() + patience
    while seen and time.monotonic() < until and read(*game.frame(after=asked)):
        pass
    return seen


# The font's characters lie side by side in its texture in ASCII order. Where
# each starts, from the colon, in the texture's own units.
OFFSETS = {
    "(": -1256, ",": -1016, "-": -976, ".": -920, "0": -816, "1": -728,
    "2": -672, "3": -592, "4": -512, "5": -424, "6": -344, "7": -256,
    "8": -176, "9": -88, ":": 0,
}
CHARACTERS = {offset: name for name, offset in OFFSETS.items()}
# The line's height, and room for the widest one.
LINE_HEIGHT = 17


class Position:
    def __init__(self, game, width=2560, height=1440):
        self.game = game
        left, top = width - RIGHT - WIDEST, height - TOP - 3
        self.area = f"{left} {top} {WIDEST} {LINE_HEIGHT}"
        game.request("overlay hide")

    def read(self):
        """(x, y, z) as next drawn, or None if the line is not there."""
        from control_client import ControlError, Gone

        try:
            reply = self.game.request("overlay " + self.area)
        except Gone:
            raise
        except ControlError:
            return None
        glyphs = [
            tuple(map(float, glyph.split(",")))
            for glyph in str(reply["glyphs"]).split(";")
            if glyph
        ]
        return decode(glyphs)

    def close(self):
        """Let the overlay be seen again. Losing the connection, or its
        `release()`, does the same."""
        self.game.request("overlay show")


def decode(glyphs):
    """(x, y, z) from the line's (x, y, width, height, u, v) glyphs."""
    glyphs = sorted(glyphs)
    # `(x:` gives the colon everything else is measured from.
    if len(glyphs) < 4:
        return None
    colon = glyphs[2][4]
    text = "".join(CHARACTERS.get(round(g[4] - colon), "?") for g in glyphs)
    match = LINE.fullmatch(text)
    return tuple(map(float, match.groups())) if match else None


def main():
    from control_client import Rosemary

    with Rosemary(sys.argv[1] if len(sys.argv) > 1 else None) as game:
        while True:
            print(read(*game.frame()), flush=True)
            time.sleep(0.25)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
