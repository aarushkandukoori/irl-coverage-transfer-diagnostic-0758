"""Minimal grayscale PNG plotting with the Python standard library only.

run_demo.py uses this when matplotlib is not installed, so the demo always
writes results/figure.png. It draws lines, dashed lines, markers, axes, tick
labels and text in a built-in 5 x 7 bitmap font (text is shown in capitals).
"""
import math
import struct
import zlib

# 5 x 7 bitmap font. Each glyph is 7 rows, each row a 5-bit mask (MSB = left).
FONT = {
    " ": (0, 0, 0, 0, 0, 0, 0),
    "0": (14, 17, 19, 21, 25, 17, 14), "1": (4, 12, 4, 4, 4, 4, 14),
    "2": (14, 17, 1, 2, 4, 8, 31), "3": (31, 2, 4, 2, 1, 17, 14),
    "4": (2, 6, 10, 18, 31, 2, 2), "5": (31, 16, 30, 1, 1, 17, 14),
    "6": (6, 8, 16, 30, 17, 17, 14), "7": (31, 1, 2, 4, 8, 8, 8),
    "8": (14, 17, 17, 14, 17, 17, 14), "9": (14, 17, 17, 15, 1, 2, 12),
    "A": (14, 17, 17, 17, 31, 17, 17), "B": (30, 17, 17, 30, 17, 17, 30),
    "C": (14, 17, 16, 16, 16, 17, 14), "D": (28, 18, 17, 17, 17, 18, 28),
    "E": (31, 16, 16, 30, 16, 16, 31), "F": (31, 16, 16, 30, 16, 16, 16),
    "G": (14, 17, 16, 23, 17, 17, 15), "H": (17, 17, 17, 31, 17, 17, 17),
    "I": (14, 4, 4, 4, 4, 4, 14), "J": (7, 2, 2, 2, 2, 18, 12),
    "K": (17, 18, 20, 24, 20, 18, 17), "L": (16, 16, 16, 16, 16, 16, 31),
    "M": (17, 27, 21, 21, 17, 17, 17), "N": (17, 17, 25, 21, 19, 17, 17),
    "O": (14, 17, 17, 17, 17, 17, 14), "P": (30, 17, 17, 30, 16, 16, 16),
    "Q": (14, 17, 17, 17, 21, 18, 13), "R": (30, 17, 17, 30, 20, 18, 17),
    "S": (15, 16, 16, 14, 1, 1, 30), "T": (31, 4, 4, 4, 4, 4, 4),
    "U": (17, 17, 17, 17, 17, 17, 14), "V": (17, 17, 17, 17, 17, 10, 4),
    "W": (17, 17, 17, 21, 21, 21, 10), "X": (17, 17, 10, 4, 10, 17, 17),
    "Y": (17, 17, 17, 10, 4, 4, 4), "Z": (31, 1, 2, 4, 8, 16, 31),
    ".": (0, 0, 0, 0, 0, 12, 12), ",": (0, 0, 0, 0, 12, 4, 8),
    ":": (0, 12, 12, 0, 12, 12, 0), "=": (0, 0, 31, 0, 31, 0, 0),
    "-": (0, 0, 0, 31, 0, 0, 0), "+": (0, 4, 4, 31, 4, 4, 0),
    "(": (2, 4, 8, 8, 8, 4, 2), ")": (8, 4, 2, 2, 2, 4, 8),
    "/": (0, 1, 2, 4, 8, 16, 0),
}
GLYPH_W = 5
ADVANCE = 6
BLACK, GRAY, WHITE = 0, 128, 255


class Canvas:
    """8-bit grayscale pixel buffer with a few drawing primitives."""

    def __init__(self, width, height):
        self.w, self.h = width, height
        self.px = bytearray([WHITE]) * (width * height)

    def put(self, x, y, v=BLACK):
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y * self.w + x] = v

    def block(self, x, y, size, v=BLACK):
        for yy in range(y, y + size):
            for xx in range(x, x + size):
                self.put(xx, yy, v)

    def polyline(self, pts, v=BLACK, width=1, dash=None):
        """Connect points; dash=(on, off) in pixels, continuous across segments."""
        travelled = 0.0
        half = (width - 1) / 2.0
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            seg = math.hypot(x1 - x0, y1 - y0)
            n = max(1, int(seg * 2))
            for i in range(n + 1):
                t = i / n
                if dash and (travelled + t * seg) % (dash[0] + dash[1]) >= dash[0]:
                    continue
                x = int(round(x0 + t * (x1 - x0) - half))
                y = int(round(y0 + t * (y1 - y0) - half))
                self.block(x, y, width, v)
            travelled += seg

    def marker(self, x, y, shape, face=BLACK, r=4.0):
        """Marker 'o', 's' or '^' with a black outline and the given face shade."""
        cx, cy = int(round(x)), int(round(y))
        self._shape(cx, cy, shape, r, BLACK)
        if face != BLACK:
            self._shape(cx, cy, shape, r - 1.5, face)

    def _shape(self, cx, cy, shape, r, v):
        ri = int(math.ceil(r))
        for dy in range(-ri, ri + 1):
            for dx in range(-ri, ri + 1):
                if shape == "o":
                    inside = dx * dx + dy * dy <= r * r + 0.5
                elif shape == "s":
                    inside = max(abs(dx), abs(dy)) <= r * 0.85
                else:  # "^", triangle pointing up
                    inside = abs(dy) <= r and abs(dx) <= 0.6 * (dy + r)
                if inside:
                    self.put(cx + dx, cy + dy, v)

    def text(self, x, y, s, scale=1, v=BLACK, align="left", vertical=False):
        """Draw text. Horizontal: (x, y) is the top of the glyphs at the anchor.

        Vertical text reads bottom to top; x is the glyph-top edge and y the
        anchor along the vertical direction.
        """
        s = s.upper()
        length = len(s) * ADVANCE * scale - scale
        shift = {"left": 0.0, "center": length / 2.0, "right": float(length)}[align]
        x, y = int(round(x)), int(round(y))
        for i, ch in enumerate(s):
            base = int(round(i * ADVANCE * scale - shift))
            for row, bits in enumerate(FONT.get(ch, FONT[" "])):
                for col in range(GLYPH_W):
                    if (bits >> (GLYPH_W - 1 - col)) & 1:
                        if vertical:
                            self.block(x + row * scale,
                                       y - base - col * scale - (scale - 1), scale, v)
                        else:
                            self.block(x + base + col * scale, y + row * scale, scale, v)

    def save(self, path):
        """Write an 8-bit grayscale PNG."""
        raw = b"".join(b"\x00" + bytes(self.px[y * self.w:(y + 1) * self.w])
                       for y in range(self.h))

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(raw, 9))
               + chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(png)


class Axes:
    """A rectangular plot area on a Canvas, box = (left, top, right, bottom)."""

    def __init__(self, canvas, box, xlim, ylim, xlog=False):
        self.cv = canvas
        self.l, self.t, self.r, self.b = box
        self.xlog = xlog
        self.xlim = tuple(math.log10(v) for v in xlim) if xlog else tuple(xlim)
        self.ylim = tuple(ylim)

    def px(self, x, y, ylim=None):
        if self.xlog:
            x = math.log10(x)
        x0, x1 = self.xlim
        y0, y1 = ylim or self.ylim
        return (self.l + (x - x0) / (x1 - x0) * (self.r - self.l),
                self.b - (y - y0) / (y1 - y0) * (self.b - self.t))

    def frame(self):
        l, t, r, b = self.l, self.t, self.r, self.b
        self.cv.polyline([(l, t), (r, t), (r, b), (l, b), (l, t)])

    def xticks(self, ticks, labels):
        for tk, lab in zip(ticks, labels):
            x, _ = self.px(tk, self.ylim[0])
            self.cv.polyline([(x, self.b), (x, self.b + 4)])
            self.cv.text(x, self.b + 7, lab, align="center")

    def yticks(self, ticks, labels, right=False, ylim=None):
        for tk, lab in zip(ticks, labels):
            _, y = self.px(10 ** self.xlim[0] if self.xlog else self.xlim[0], tk, ylim)
            if right:
                self.cv.polyline([(self.r, y), (self.r + 4, y)])
                self.cv.text(self.r + 6, y - 3, lab)
            else:
                self.cv.polyline([(self.l - 4, y), (self.l, y)])
                self.cv.text(self.l - 6, y - 3, lab, align="right")

    def plot(self, xs, ys, shape, face, dash=None, ylim=None):
        pts = [self.px(x, y, ylim) for x, y in zip(xs, ys)]
        self.cv.polyline(pts, dash=dash)
        for x, y in pts:
            self.cv.marker(x, y, shape, face)

    def title(self, s):
        self.cv.text((self.l + self.r) / 2, self.t - 14, s, align="center")

    def xlabel(self, s):
        self.cv.text((self.l + self.r) / 2, self.b + 20, s, align="center")

    def ylabel(self, s, right=False):
        x = self.r + 40 if right else self.l - 38
        self.cv.text(x, (self.t + self.b) / 2, s, align="center", vertical=True)


def legend(canvas, x, y, entries, spacing=12):
    """entries: (label, shape, face, dash). Drawn as a column starting at (x, y)."""
    for i, (label, shape, face, dash) in enumerate(entries):
        yy = y + i * spacing + 3
        canvas.polyline([(x, yy), (x + 24, yy)], dash=dash)
        canvas.marker(x + 12, yy, shape, face, r=3.0)
        canvas.text(x + 32, yy - 3, label)


def nice_ticks(vmax, n=5):
    """Upper limit and round tick values for an axis from 0 to about vmax."""
    if not vmax > 0:
        vmax = 1.0
    raw = vmax * 1.05 / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw)
    count = int(math.ceil(vmax * 1.05 / step))
    return count * step, [round(i * step, 10) for i in range(count + 1)]
