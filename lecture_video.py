#!/usr/bin/env python3
"""lecture_video.py: turn lecture notes into animated, narrated explainer videos.

A single-file toolkit. You write a *lesson* (a small Python module): a list of
beats, each with the sentence(s) to be spoken and a draw function that animates
the picture while those words are spoken. This file then:

  1. narrates every beat with Piper TTS (offline) and measures each beat's length,
  2. renders each beat frame by frame with matplotlib (30 fps, 1920x1080), so the
     picture for a beat lasts exactly as long as its narration,
  3. encodes the beats in parallel and joins them with the voice-over into one MP4.

Usage (see README.md for details):
    python lecture_video.py init my_lesson.py            # write a starter lesson
    python lecture_video.py narrate my_lesson.py         # export narration + run Piper
    python lecture_video.py stills  my_lesson.py         # one PNG per beat + contact sheet
    python lecture_video.py render  my_lesson.py         # full MP4
    python lecture_video.py build   my_lesson.py         # narrate + render + verify
    python lecture_video.py doctor                       # check which tools are available

Requires: Python 3.8+, numpy, matplotlib.
Video encoding uses the `ffmpeg` command if found; otherwise OpenCV (cv2) for H.264 plus a
tiny C muxer compiled on the fly against the system libav* libraries (Linux, needs gcc + pkg-config).
"""
import argparse
import importlib.util
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import wave
from multiprocessing import Pool

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patches  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402

__version__ = "1.0.0"

# Lessons do `from lecture_video import *`; when this file runs as a script, make that import
# resolve to this same module (also in multiprocessing workers).
if __name__ in ("__main__", "__mp_main__"):
    sys.modules.setdefault("lecture_video", sys.modules[__name__])

# =============================================================================================
# Settings
# =============================================================================================
FPS = 30
W, H = 1920, 1080
XMAX, YMAX = 8.0, 4.5                  # scene coordinates: x in [-8, 8], y in [-4.5, 4.5]
PPU = W / (2 * XMAX)                   # pixels per scene unit

matplotlib.rcParams["mathtext.fontset"] = "cm"     # Computer Modern maths

# Palette (dark background, bright accents)
BG = "#0f1117"
WHITE = "#ece9e1"
DIM = "#8a8f98"
FAINT = "#3a3f4a"
BLUE = "#58c4dd"
TEAL = "#5cd0b3"
GREEN = "#83c167"
YELLOW = "#ffff66"
GOLD = "#f0ac5f"
RED = "#fc6255"
PURPLE = "#b189c6"
PINK = "#d147bd"
COPPER = "#c8834a"

# Text font: set LECTURE_VIDEO_FONT / LECTURE_VIDEO_FONT_BOLD to .ttf paths to override.
FONT = os.environ.get("LECTURE_VIDEO_FONT")
FONT_B = os.environ.get("LECTURE_VIDEO_FONT_BOLD")
# Characters many UI fonts lack; replaced in plain text (put them in f.tex(...) instead).
GLYPH_SUBST = (("∝", "~"), ("∥", "||"), ("∠", " at "), ("✓", "+"))

# Narration timing (Piper) and pacing
TTS_LEAD = 0.6          # silence before the first beat (s)
TTS_GAP = 0.55          # silence after every beat (s), plus the beat's own `hold`
TTS_LENGTH_SCALE = 1.07  # >1 = slower speech
TTS_SENTENCE_SILENCE = 0.3
WORDS_PER_MIN = 160     # used for silent previews (--tts none)


# =============================================================================================
# Easing helpers
# =============================================================================================
def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def lerp(a, b, k):
    return a + (b - a) * k


def lerp2(p, q, k):
    return (lerp(p[0], q[0], k), lerp(p[1], q[1], k))


# =============================================================================================
# Maths layout: matplotlib's mathtext draws \frac small, so top-level fractions are laid out
# by hand at full size.
# =============================================================================================
_WCACHE = {}


def _split_frac(s):
    """Split tex into [("t", text), ("f", num, den), ...] at top-level \\frac{..}{..}."""
    out, i, buf = [], 0, ""

    def grab(j):
        depth, k = 0, j
        while True:
            if s[k] == "{":
                depth += 1
            elif s[k] == "}":
                depth -= 1
                if depth == 0:
                    return s[j + 1:k], k + 1
            k += 1

    depth = 0
    while i < len(s):
        if s.startswith(r"\left", i):
            depth += 1
        elif s.startswith(r"\right", i):
            depth -= 1
        elif s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
        if depth == 0 and s.startswith(r"\frac", i):
            if buf:
                out.append(("t", buf))
                buf = ""
            num, j = grab(i + 5)
            den, j = grab(j)
            out.append(("f", num, den))
            i = j
        else:
            buf += s[i]
            i += 1
    if buf:
        out.append(("t", buf))
    return out


def _font(bold=False, size=30):
    path = FONT_B if bold else FONT
    if path and os.path.exists(path):
        return FontProperties(fname=path, size=size)
    return FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal", size=size)


# =============================================================================================
# Frame: everything a beat's draw function needs
# =============================================================================================
class Frame:
    """Passed to each beat's draw function once per frame.

    f.t  : seconds since the start of this beat        f.T : length of this beat (s)
    Coordinates: x in [-8, 8], y in [-4.5, 4.5], origin at the centre of the screen.
    Anything given t0 fades/rises in at that time, so the same function draws every frame.
    """

    def __init__(self, ax, t, T, beat):
        self.ax, self.t, self.T, self.beat = ax, t, T, beat

    # ---- timing ----------------------------------------------------------------------------
    def k(self, t0, d=0.6):
        """Eased 0 -> 1 progress of something starting at t0 and lasting d seconds."""
        if d <= 0:
            return 1.0 if self.t >= t0 else 0.0
        return smooth((self.t - t0) / d)

    def lin(self, t0, d):
        """Linear 0 -> 1 progress."""
        return min(max((self.t - t0) / d, 0.0), 1.0)

    def out(self, t1, d=0.5):
        """1 -> 0 fade for something leaving at t1."""
        return 1.0 - self.k(t1, d)

    # ---- text and maths --------------------------------------------------------------------
    def text(self, x, y, s, size=30, color=WHITE, alpha=1.0, t0=None, d=0.6, ha="center", va="center",
             bold=False, rise=0.18, z=5, rot=0):
        a, dy = alpha, 0.0
        if t0 is not None:
            kk = self.k(t0, d)
            a *= kk
            dy = -(1 - kk) * rise
        if a <= 0.003:
            return None
        if "$" not in s:
            for bad, good in GLYPH_SUBST:
                s = s.replace(bad, good)
            fp = _font(bold, size)
        else:
            fp = FontProperties(size=size)
        return self.ax.text(x, y + dy, s, fontproperties=fp, color=color, alpha=min(a, 1), ha=ha, va=va,
                            zorder=z, rotation=rot)

    def _measure(self, s, size):
        key = (s, size)
        if key not in _WCACHE:
            t = self.ax.text(0, 0, "$" + s + "$", fontproperties=FontProperties(size=size))
            bb = t.get_window_extent(renderer=self.ax.figure.canvas.get_renderer())
            t.remove()
            _WCACHE[key] = (bb.width / PPU, bb.height / PPU)
        return _WCACHE[key]

    def tex(self, x, y, s, size=34, color=WHITE, alpha=1.0, t0=None, d=0.6, ha="center", rise=0.18, z=5,
            box=None):
        """Maths (no $ needed), e.g. r"i = \\frac{V - e}{R}". Top-level fractions are full size.
        box=(color, t0) traces a highlight box around it. Returns (cx, cy, w, h)."""
        parts = _split_frac(s)
        em = size * 100 / 72 / PPU
        gap = 0.12 * em
        widths = []
        for p in parts:
            if p[0] == "t":
                core = re.sub(r"\\q?quad|\\[,;: !]|\s", "", p[1])
                if core:
                    wdt = self._measure(p[1], size)[0]
                else:
                    wdt = em * (2 * p[1].count("qquad") + p[1].replace("qquad", "").count("quad"))
                widths.append(wdt + 0.14 * em)
            else:
                widths.append(max(self._measure(p[1], size)[0], self._measure(p[2], size)[0]) + 0.25 * em)
        total = sum(widths)
        hgt = (2.4 if any(p[0] == "f" for p in parts) else 1.2) * em
        x0 = x - total / 2 if ha == "center" else (x - total if ha == "right" else x)
        a, dy = alpha, 0.0
        if t0 is not None:
            kk = self.k(t0, d)
            a *= kk
            dy = -(1 - kk) * rise
        if box is not None:
            self.box(x0 + total / 2, y, total + 0.4, hgt + 0.3, color=box[0], t0=box[1])
        if a > 0.003:
            yy = y + dy
            base = yy - 0.27 * em
            fp = FontProperties(size=size)
            cx = x0
            for p, w in zip(parts, widths):
                if p[0] == "t":
                    if p[1].strip():
                        self.ax.text(cx, base, "$" + p[1] + "$", fontproperties=fp, color=color, alpha=min(a, 1),
                                     ha="left", va="baseline", zorder=z)
                else:
                    mid = cx + w / 2
                    self.ax.text(mid, yy + gap, "$" + p[1] + "$", fontproperties=fp, color=color, alpha=min(a, 1),
                                 ha="center", va="bottom", zorder=z)
                    self.ax.text(mid, yy - gap, "$" + p[2] + "$", fontproperties=fp, color=color, alpha=min(a, 1),
                                 ha="center", va="top", zorder=z)
                    self.ax.plot([cx + 0.06 * em, cx + w - 0.06 * em], [yy, yy], color=color, lw=size / 14,
                                 alpha=min(a, 1), zorder=z, solid_capstyle="butt")
                cx += w
        return (x0 + total / 2, y, total, hgt)

    def eqs(self, x, y, lines, size=34, gap=0.9, t0=0.0, stagger=1.2, color=WHITE, alpha=1.0, ha="left", box=None):
        """Stack of equations appearing one after another. lines: tex or (tex, color).
        box=(index, color, t0) highlights one line."""
        for i, ln in enumerate(lines):
            s, c = ln if isinstance(ln, tuple) else (ln, color)
            bx = (box[1], box[2]) if box is not None and box[0] == i else None
            self.tex(x, y - i * gap, s, size=size, color=c, t0=t0 + i * stagger, ha=ha, alpha=alpha, box=bx)

    # ---- shapes ----------------------------------------------------------------------------
    def line(self, p, q, color=WHITE, lw=3, alpha=1.0, z=3, ls="-", grow=None):
        if alpha <= 0.003:
            return
        if grow is not None:
            q = lerp2(p, q, grow)
        self.ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw, alpha=min(alpha, 1), zorder=z,
                     solid_capstyle="round", ls=ls)

    def path(self, xs, ys, color=WHITE, lw=3, alpha=1.0, z=3, ls="-"):
        if alpha <= 0.003 or len(xs) < 2:
            return
        self.ax.plot(xs, ys, color=color, lw=lw, alpha=min(alpha, 1), zorder=z, ls=ls,
                     solid_capstyle="round", solid_joinstyle="round")

    def head(self, tip, u, size=0.2, color=WHITE, alpha=1.0, z=6):
        """Arrowhead at `tip` pointing along direction u."""
        if alpha <= 0.003:
            return
        n = math.hypot(*u)
        ux, uy = u[0] / n, u[1] / n
        base = (tip[0] - ux * size, tip[1] - uy * size)
        w = size * 0.55
        self.poly([tip, (base[0] - uy * w, base[1] + ux * w), (base[0] + uy * w, base[1] - ux * w)], fc=color,
                  alpha=alpha, z=z)

    def arrow(self, p, q, color=WHITE, lw=4, alpha=1.0, z=6, head=0.22, grow=None):
        if alpha <= 0.003:
            return
        if grow is not None:
            q = lerp2(p, q, grow)
        dx, dy = q[0] - p[0], q[1] - p[1]
        L = math.hypot(dx, dy)
        if L < 0.03:
            return
        h = min(head, 0.45 * L)
        ux, uy = dx / L, dy / L
        base = (q[0] - ux * h, q[1] - uy * h)
        self.ax.plot([p[0], base[0]], [p[1], base[1]], color=color, lw=lw, alpha=min(alpha, 1), zorder=z,
                     solid_capstyle="butt")
        self.head(q, (ux, uy), h, color=color, alpha=alpha, z=z)

    def arrow_on(self, xs, ys, frac, color=WHITE, alpha=1.0, head=0.2, z=6):
        """Arrowhead at fraction `frac` along a polyline (e.g. to show flow along a curve)."""
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        seg = np.hypot(np.diff(xs), np.diff(ys))
        if seg.sum() == 0:
            return
        target = frac * seg.sum()
        c = np.cumsum(seg)
        j = min(int(np.searchsorted(c, target)), len(seg) - 1)
        L = seg[j]
        if L < 1e-9:
            return
        ux, uy = (xs[j + 1] - xs[j]) / L, (ys[j + 1] - ys[j]) / L
        kk = (target - (c[j] - L)) / L
        tip = (xs[j] + ux * L * kk + ux * head / 2, ys[j] + uy * L * kk + uy * head / 2)
        self.head(tip, (ux, uy), head, color=color, alpha=alpha, z=z)

    def rect(self, cx, cy, w, h, fc="none", ec=WHITE, lw=2, alpha=1.0, z=2, r=0.0, angle=0.0):
        if alpha <= 0.003:
            return
        if r > 0:
            p = patches.FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                       fc=fc, ec=ec, lw=lw, alpha=min(alpha, 1), zorder=z)
        else:
            p = patches.Rectangle((cx - w / 2, cy - h / 2), w, h, fc=fc, ec=ec, lw=lw, alpha=min(alpha, 1), zorder=z)
            if angle:
                import matplotlib.transforms as mt
                p.set_transform(mt.Affine2D().rotate_deg_around(cx, cy, angle) + self.ax.transData)
        self.ax.add_patch(p)

    def circle(self, cx, cy, r, fc="none", ec=WHITE, lw=2, alpha=1.0, z=2):
        if alpha <= 0.003:
            return
        self.ax.add_patch(patches.Circle((cx, cy), r, fc=fc, ec=ec, lw=lw, alpha=min(alpha, 1), zorder=z))

    def ellipse(self, cx, cy, w, h, fc="none", ec=WHITE, lw=2, alpha=1.0, z=2, angle=0.0, th1=None, th2=None):
        """Full ellipse, or an arc from th1 to th2 degrees."""
        if alpha <= 0.003:
            return
        if th1 is None:
            self.ax.add_patch(patches.Ellipse((cx, cy), w, h, angle=angle, fc=fc, ec=ec, lw=lw,
                                              alpha=min(alpha, 1), zorder=z))
        else:
            self.ax.add_patch(patches.Arc((cx, cy), w, h, angle=angle, theta1=th1, theta2=th2, ec=ec, lw=lw,
                                          alpha=min(alpha, 1), zorder=z))

    def poly(self, pts, fc=WHITE, ec="none", lw=0, alpha=1.0, z=2):
        if alpha <= 0.003:
            return
        self.ax.add_patch(patches.Polygon(pts, closed=True, fc=fc, ec=ec, lw=lw, alpha=min(alpha, 1), zorder=z))

    def wedge(self, cx, cy, r, th1, th2, fc=WHITE, alpha=1.0, z=2, width=None):
        if alpha <= 0.003:
            return
        self.ax.add_patch(patches.Wedge((cx, cy), r, th1, th2, width=width, fc=fc, ec="none",
                                        alpha=min(alpha, 1), zorder=z))

    def box(self, cx, cy, w, h, color=YELLOW, t0=0.0, d=0.6, alpha=1.0, lw=3):
        """Highlight box that traces itself on."""
        kk = self.k(t0, d)
        if kk <= 0:
            return
        x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
        pts = [(x0, y1), (x1, y1), (x1, y0), (x0, y0), (x0, y1)]
        L = kk * 2 * (w + h)
        xs, ys = [pts[0][0]], [pts[0][1]]
        for a, b in zip(pts, pts[1:]):
            seg = math.hypot(b[0] - a[0], b[1] - a[1])
            if L <= 0:
                break
            q = min(1.0, L / seg)
            xs.append(lerp(a[0], b[0], q))
            ys.append(lerp(a[1], b[1], q))
            L -= seg
        self.path(xs, ys, color=color, lw=lw, alpha=alpha, z=7)

    def axes(self, ox, oy, w, h, xlab="", ylab="", alpha=1.0, color=DIM):
        """Simple x/y axes with arrowheads, origin at (ox, oy)."""
        self.arrow((ox, oy), (ox + w, oy), color=color, lw=2, alpha=alpha, head=0.15)
        self.arrow((ox, oy), (ox, oy + h), color=color, lw=2, alpha=alpha, head=0.15)
        if xlab:
            self.text(ox + w + 0.15, oy, xlab, size=24, color=color, alpha=alpha, ha="left")
        if ylab:
            self.text(ox, oy + h + 0.25, ylab, size=24, color=color, alpha=alpha)

    def plot(self, ox, oy, w, h, fn, x_range, y_range, upto=None, color=YELLOW, lw=3.5, alpha=1.0, n=200):
        """Plot y = fn(x) inside a box at (ox, oy) of size w x h, drawn up to x = upto (for growing curves)."""
        x0, x1 = x_range
        y0, y1 = y_range
        xe = x1 if upto is None else min(max(upto, x0), x1)
        if xe <= x0:
            return
        xs = np.linspace(x0, xe, n)
        ys = np.array([fn(x) for x in xs])
        self.path(ox + (xs - x0) / (x1 - x0) * w, oy + (ys - y0) / (y1 - y0) * h, color=color, lw=lw, alpha=alpha)

    def grid_marks(self, x0, x1, y0, y1, step=0.7, kind="x", color=BLUE, alpha=0.45, s=0.1):
        """Field of x marks (into the page) or dots (out of the page)."""
        if alpha <= 0.003:
            return
        for x in np.arange(x0, x1 + 1e-6, step):
            for y in np.arange(y0, y1 + 1e-6, step):
                if kind == "x":
                    self.line((x - s, y - s), (x + s, y + s), color=color, lw=2, alpha=alpha, z=1)
                    self.line((x - s, y + s), (x + s, y - s), color=color, lw=2, alpha=alpha, z=1)
                else:
                    self.circle(x, y, s * 0.5, fc=color, ec="none", alpha=alpha, z=1)

    # ---- composite slides ------------------------------------------------------------------
    def title_card(self, kicker, title, sub=None, alpha=1.0):
        self.text(0, 1.0, kicker, size=26, color=DIM, alpha=alpha, t0=0.2)
        self.text(0, 0.1, title, size=58, bold=True, alpha=alpha, t0=0.5)
        if sub:
            self.text(0, -0.9, sub, size=28, color=DIM, alpha=alpha, t0=1.0)

    def recap(self, rows, title="Recap", t0=1.5, stagger=1.6, size=34, x=-5.2, top=2.7, gap=1.0, footer=None):
        """Boxed summary. rows: tex strings or (tex, color); prefix "TXT:" for plain text."""
        self.text(0, 3.7, title, size=42, bold=True, color=YELLOW, t0=0.3)
        h = gap * (len(rows) - 1) + 1.4
        self.box(0, top - (len(rows) - 1) * gap / 2, 11.5, h, color=DIM, t0=0.6, d=1.0, lw=2)
        for j, r in enumerate(rows):
            s, c = r if isinstance(r, tuple) else (r, WHITE)
            if s.startswith("TXT:"):
                self.text(x, top - gap * j, s[4:], size=size - 6, color=c, t0=t0 + stagger * j, ha="left")
            else:
                self.tex(x, top - gap * j, s, size=size, color=c, t0=t0 + stagger * j, ha="left")
        if footer:
            self.text(0, -3.9, footer, size=26, color=DIM, t0=t0 + stagger * len(rows))

    def progress(self, frac):
        self.ax.add_patch(patches.Rectangle((-XMAX, -YMAX), 2 * XMAX, 0.06, fc=FAINT, ec="none", zorder=9))
        self.ax.add_patch(patches.Rectangle((-XMAX, -YMAX), 2 * XMAX * frac, 0.06, fc=BLUE, ec="none", zorder=9))


# =============================================================================================
# Lessons
# =============================================================================================
class Beat:
    def __init__(self, say, draw, hold=0.0):
        self.say, self.draw, self.hold = say, draw, hold


class Lesson:
    """code: short id used for file names (e.g. "L01"); title: shown in the output file name.
    beats: list of Beat or (say, draw[, hold]) tuples. draw(lesson, f) is called once per frame."""

    def __init__(self, code, title, beats):
        self.code, self.title = code, title
        self.beats = [b if isinstance(b, Beat) else Beat(*b) for b in beats]


def load_lesson(path):
    path = os.path.abspath(path)
    sys.path.insert(0, os.path.dirname(path))
    spec = importlib.util.spec_from_file_location(os.path.splitext(os.path.basename(path))[0], path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    lesson = getattr(mod, "LESSON", None)
    if lesson is None or not hasattr(lesson, "beats"):
        sys.exit(f"{path}: define LESSON = Lesson(code, title, beats)")
    return lesson


def narration(lesson):
    return [{"id": f"{lesson.code}_{i:03d}", "text": b.say, "hold": b.hold} for i, b in enumerate(lesson.beats)]


# =============================================================================================
# Narration (Piper TTS)
# =============================================================================================
def _write_silence(path, seconds, rate=22050):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))


def synthesize(lesson, out_dir, piper=None, model=None, silent=False):
    """Write <out_dir>/<code>.wav and <code>_dur.json (seconds per beat, gaps included)."""
    os.makedirs(out_dir, exist_ok=True)
    beats = narration(lesson)
    json.dump(beats, open(os.path.join(out_dir, lesson.code + ".json"), "w", encoding="utf-8"), indent=0,
              ensure_ascii=False)
    wav_path = os.path.join(out_dir, lesson.code + ".wav")
    durs = []
    if silent:
        rate = 22050
        total = 0.0
        for i, b in enumerate(beats):
            d = len(b["text"].split()) / WORDS_PER_MIN * 60 + TTS_GAP + b["hold"] + (TTS_LEAD if i == 0 else 0)
            durs.append(d)
            total += d
        _write_silence(wav_path, total, rate)
    else:
        if not piper or not model:
            sys.exit("narrate: pass --piper PATH_TO_PIPER --model VOICE.onnx (or use --tts none for a silent preview)")
        tmp = tempfile.mkdtemp(prefix="lv_tts_")
        lines = "\n".join(json.dumps({"text": b["text"], "output_file": os.path.join(tmp, b["id"] + ".wav")})
                          for b in beats) + "\n"
        cfg = model + ".json"
        cmd = [piper, "--model", model, "--json-input", "--sentence_silence", str(TTS_SENTENCE_SILENCE),
               "--length_scale", str(TTS_LENGTH_SCALE)]
        if os.path.exists(cfg):
            cmd[3:3] = ["--config", cfg]
        r = subprocess.run(cmd, input=lines.encode("utf-8"), capture_output=True)
        if r.returncode != 0:
            sys.exit("piper failed:\n" + r.stderr.decode(errors="replace")[-2000:])
        with wave.open(wav_path, "wb") as w_out:
            params = None
            for i, b in enumerate(beats):
                with wave.open(os.path.join(tmp, b["id"] + ".wav"), "rb") as w_in:
                    if params is None:
                        params = w_in.getparams()
                        w_out.setparams(params)
                        sr, sw, ch = params.framerate, params.sampwidth, params.nchannels
                    frames = w_in.readframes(w_in.getnframes())
                pre = int(TTS_LEAD * sr) if i == 0 else 0
                post = int((TTS_GAP + b["hold"]) * sr)
                w_out.writeframes(b"\x00" * pre * sw * ch + frames + b"\x00" * post * sw * ch)
                durs.append((pre + len(frames) // (sw * ch) + post) / sr)
        shutil.rmtree(tmp, ignore_errors=True)
    json.dump(durs, open(os.path.join(out_dir, lesson.code + "_dur.json"), "w"))
    words = sum(len(b["text"].split()) for b in beats)
    print(f"{lesson.code}: {len(beats)} beats, {words} words, {sum(durs) / 60:.2f} min"
          + (" (silent preview timing)" if silent else ""))
    return wav_path, durs


def estimate_durations(lesson):
    return [len(b.say.split()) / WORDS_PER_MIN * 60 + TTS_GAP + b.hold + (TTS_LEAD if i == 0 else 0)
            for i, b in enumerate(lesson.beats)]


def load_durations(lesson, out_dir, allow_estimate=False):
    p = os.path.join(out_dir, lesson.code + "_dur.json")
    if not os.path.exists(p):
        if allow_estimate:
            return estimate_durations(lesson)
        sys.exit(f"{p} missing: run `narrate` first")
    d = json.load(open(p))
    if len(d) != len(lesson.beats):
        sys.exit(f"{lesson.code}: {len(d)} durations but {len(lesson.beats)} beats; run `narrate` again")
    return d


# =============================================================================================
# Rendering
# =============================================================================================
def _new_fig():
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    return fig, ax


def _prep(ax):
    ax.clear()
    ax.set_facecolor(BG)
    ax.set_xlim(-XMAX, XMAX)
    ax.set_ylim(-YMAX, YMAX)
    ax.set_aspect("equal")
    ax.axis("off")


def frame_counts(durs):
    marks = np.round(np.concatenate([[0], np.cumsum(durs)]) * FPS).astype(int)
    return [int(b - a) for a, b in zip(marks[:-1], marks[1:])], marks


def draw_frame(lesson, i, t, T, ax, fig, progress=None):
    _prep(ax)
    f = Frame(ax, t, T, i)
    lesson.beats[i].draw(lesson, f)
    if progress is not None:
        f.progress(progress)
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()


def _encoder():
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    try:
        import cv2  # noqa: F401
        return "opencv"
    except ImportError:
        return None


def _render_job(args):
    lesson_path, i, durs, out, still, enc = args
    lesson = load_lesson(lesson_path)
    counts, marks = frame_counts(durs)
    fig, ax = _new_fig()
    T = durs[i]
    t_start = time.time()
    if still:
        j = int(counts[i] * 0.85)
        img = draw_frame(lesson, i, j / FPS, T, ax, fig, (marks[i] + j) / marks[-1])
        plt.imsave(out, img)
    elif enc == "ffmpeg":
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                              "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
                              "-crf", "20", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
        for j in range(counts[i]):
            p.stdin.write(draw_frame(lesson, i, j / FPS, T, ax, fig, (marks[i] + j) / marks[-1]).tobytes())
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError("ffmpeg failed on beat %d" % i)
    else:
        import cv2
        w = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"avc1"), FPS, (W, H))
        for j in range(counts[i]):
            img = draw_frame(lesson, i, j / FPS, T, ax, fig, (marks[i] + j) / marks[-1])
            w.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        w.release()
    plt.close(fig)
    return i, time.time() - t_start


def contact_sheet(paths, out, cols=3, tile=(640, 360)):
    tw, th = tile
    rows = (len(paths) + cols - 1) // cols
    sheet = np.zeros((rows * th, cols * tw, 3), dtype=np.float32)
    for k, p in enumerate(paths):
        img = plt.imread(p)[:, :, :3].astype(np.float32)
        if img.max() > 1.5:
            img /= 255.0
        sy, sx = img.shape[0] / th, img.shape[1] / tw
        small = img[(np.arange(th) * sy).astype(int)][:, (np.arange(tw) * sx).astype(int)]
        r, c = divmod(k, cols)
        sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = small
    plt.imsave(out, np.clip(sheet, 0, 1))
    return out


# --------------------------------------------------------------------------------------------- muxing
AVMUX_C = r"""
/* avmux: join H.264 MP4 segments (no re-encode) and add a WAV track as AAC. Built on system libav*. */
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libswresample/swresample.h>
#include <libavutil/audio_fifo.h>
#include <stdio.h>
#define CK(x, m) do { int _r = (x); if (_r < 0) { fprintf(stderr, "%s failed (%d)\n", m, _r); return 1; } } while (0)
static int put(AVFormatContext *o, AVCodecContext *e, AVStream *s) {
    AVPacket p; av_init_packet(&p); p.data = NULL; p.size = 0;
    while (avcodec_receive_packet(e, &p) == 0) { av_packet_rescale_ts(&p, e->time_base, s->time_base);
        p.stream_index = s->index; av_interleaved_write_frame(o, &p); }
    return 0;
}
int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: avmux out.mp4 audio.wav seg1.mp4 [...]\n"); return 2; }
    AVFormatContext *vin = NULL, *ain = NULL, *out = NULL;
    CK(avformat_open_input(&vin, argv[3], NULL, NULL), "open video"); CK(avformat_find_stream_info(vin, NULL), "vinfo");
    CK(avformat_open_input(&ain, argv[2], NULL, NULL), "open audio"); CK(avformat_find_stream_info(ain, NULL), "ainfo");
    int vi = av_find_best_stream(vin, AVMEDIA_TYPE_VIDEO, -1, -1, NULL, 0);
    int ai = av_find_best_stream(ain, AVMEDIA_TYPE_AUDIO, -1, -1, NULL, 0);
    CK(vi, "find video"); CK(ai, "find audio");
    CK(avformat_alloc_output_context2(&out, NULL, "mp4", argv[1]), "alloc");
    AVStream *vs = avformat_new_stream(out, NULL);
    CK(avcodec_parameters_copy(vs->codecpar, vin->streams[vi]->codecpar), "vpar");
    vs->codecpar->codec_tag = 0; vs->time_base = vin->streams[vi]->time_base;
    AVCodec *dec = avcodec_find_decoder(ain->streams[ai]->codecpar->codec_id);
    AVCodecContext *d = avcodec_alloc_context3(dec);
    avcodec_parameters_to_context(d, ain->streams[ai]->codecpar); CK(avcodec_open2(d, dec, NULL), "adec");
    if (!d->channel_layout) d->channel_layout = av_get_default_channel_layout(d->channels);
    AVCodec *enc = avcodec_find_encoder(AV_CODEC_ID_AAC);
    AVCodecContext *e = avcodec_alloc_context3(enc);
    e->sample_rate = 44100; e->channel_layout = AV_CH_LAYOUT_MONO; e->channels = 1;
    e->sample_fmt = AV_SAMPLE_FMT_FLTP; e->bit_rate = 96000; e->time_base = (AVRational){1, 44100};
    if (out->oformat->flags & AVFMT_GLOBALHEADER) e->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    CK(avcodec_open2(e, enc, NULL), "aac");
    AVStream *as = avformat_new_stream(out, NULL);
    avcodec_parameters_from_context(as->codecpar, e); as->time_base = e->time_base;
    SwrContext *swr = swr_alloc_set_opts(NULL, e->channel_layout, e->sample_fmt, e->sample_rate,
                                         d->channel_layout, d->sample_fmt, d->sample_rate, 0, NULL);
    CK(swr_init(swr), "swr");
    AVAudioFifo *fifo = av_audio_fifo_alloc(e->sample_fmt, 1, e->frame_size * 4);
    CK(avio_open(&out->pb, argv[1], AVIO_FLAG_WRITE), "open out");
    AVDictionary *mo = NULL; av_dict_set(&mo, "movflags", "+faststart", 0);
    CK(avformat_write_header(out, &mo), "header");
    AVPacket pkt; av_init_packet(&pkt); int64_t offset = 0;
    for (int s = 3; s < argc; s++) {
        if (s > 3) { avformat_close_input(&vin); CK(avformat_open_input(&vin, argv[s], NULL, NULL), "seg");
            CK(avformat_find_stream_info(vin, NULL), "seginfo");
            vi = av_find_best_stream(vin, AVMEDIA_TYPE_VIDEO, -1, -1, NULL, 0); }
        int64_t end = 0;
        while (av_read_frame(vin, &pkt) >= 0) {
            if (pkt.stream_index == vi) {
                av_packet_rescale_ts(&pkt, vin->streams[vi]->time_base, vs->time_base);
                int64_t x = (pkt.pts != AV_NOPTS_VALUE ? pkt.pts : pkt.dts) + pkt.duration; if (x > end) end = x;
                if (pkt.pts != AV_NOPTS_VALUE) pkt.pts += offset;
                if (pkt.dts != AV_NOPTS_VALUE) pkt.dts += offset;
                pkt.stream_index = vs->index; pkt.pos = -1; CK(av_interleaved_write_frame(out, &pkt), "wv");
            }
            av_packet_unref(&pkt);
        }
        offset += end;
    }
    AVFrame *fr = av_frame_alloc(); int64_t apts = 0; int flushing = 0;
    for (;;) {
        if (!flushing) { if (av_read_frame(ain, &pkt) >= 0) { if (pkt.stream_index == ai) avcodec_send_packet(d, &pkt);
                av_packet_unref(&pkt); } else { avcodec_send_packet(d, NULL); flushing = 1; } }
        int got = 0;
        while (avcodec_receive_frame(d, fr) == 0) { got = 1; uint8_t **b = NULL; int mx = swr_get_out_samples(swr, fr->nb_samples);
            av_samples_alloc_array_and_samples(&b, NULL, 1, mx, e->sample_fmt, 0);
            int n = swr_convert(swr, b, mx, (const uint8_t **)fr->data, fr->nb_samples);
            av_audio_fifo_write(fifo, (void **)b, n); av_freep(&b[0]); av_freep(&b); }
        if (flushing && !got) { uint8_t **b = NULL; int mx = swr_get_out_samples(swr, 0) + 64;
            av_samples_alloc_array_and_samples(&b, NULL, 1, mx, e->sample_fmt, 0);
            int n = swr_convert(swr, b, mx, NULL, 0); if (n > 0) av_audio_fifo_write(fifo, (void **)b, n);
            av_freep(&b[0]); av_freep(&b); }
        while (av_audio_fifo_size(fifo) >= e->frame_size || (flushing && !got && av_audio_fifo_size(fifo) > 0)) {
            int n = FFMIN(av_audio_fifo_size(fifo), e->frame_size);
            AVFrame *ef = av_frame_alloc(); ef->nb_samples = n; ef->format = e->sample_fmt;
            ef->channel_layout = e->channel_layout; ef->sample_rate = e->sample_rate; av_frame_get_buffer(ef, 0);
            av_audio_fifo_read(fifo, (void **)ef->data, n); ef->pts = apts; apts += n;
            avcodec_send_frame(e, ef); av_frame_free(&ef); put(out, e, as); }
        if (flushing && !got) break;
    }
    avcodec_send_frame(e, NULL); put(out, e, as);
    CK(av_write_trailer(out), "trailer"); avio_closep(&out->pb);
    return 0;
}
"""


def _avmux_binary(work):
    exe = os.path.join(work, "avmux")
    if os.path.exists(exe):
        return exe
    if not (shutil.which("gcc") and shutil.which("pkg-config")):
        sys.exit("No ffmpeg found, and cannot build the fallback muxer (needs gcc + pkg-config + libav*-dev).")
    src = os.path.join(work, "avmux.c")
    open(src, "w").write(AVMUX_C)
    flags = subprocess.run(["pkg-config", "--cflags", "--libs", "libavformat", "libavcodec", "libswresample",
                            "libavutil"], capture_output=True, text=True)
    if flags.returncode != 0:
        sys.exit("pkg-config could not find libavformat/libavcodec/libswresample/libavutil (install the -dev packages)")
    r = subprocess.run(["gcc", "-O2", src, "-o", exe] + flags.stdout.split(), capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("building avmux failed:\n" + r.stderr[-2000:])
    return exe


def mux(segments, wav, out, work, enc):
    tmp = out + ".tmp.mp4"
    if enc == "ffmpeg":
        lst = os.path.join(work, "segments.txt")
        with open(lst, "w") as fh:
            for s in segments:
                fh.write("file '%s'\n" % s.replace("'", r"'\''"))
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-i", wav,
               "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "96k", "-ar", "44100",
               "-shortest", "-movflags", "+faststart", tmp]
    else:
        cmd = [_avmux_binary(work), tmp, wav] + list(segments)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("muxing failed:\n" + r.stderr[-2000:])
    os.replace(tmp, out)


def verify(lesson, out, durs):
    """Compare the finished video's length with the narration."""
    n, fps = None, FPS
    try:
        import cv2
        cap = cv2.VideoCapture(out)
        n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or FPS
    except ImportError:
        if shutil.which("ffprobe"):
            r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                                "stream=nb_read_packets", "-of", "csv=p=0", out], capture_output=True, text=True)
            n = int(r.stdout.strip() or 0)
    if n is None:
        print("verify: neither OpenCV nor ffprobe available; skipped")
        return
    diff = n / fps - sum(durs)
    status = "OK" if abs(diff) < 0.1 else "MISMATCH"
    print(f"verify {lesson.code}: video {n / fps:.2f}s, narration {sum(durs):.2f}s, diff {diff:+.3f}s -> {status}")


def render(lesson_path, audio_dir, out_dir, still=False, workers=8, keep=False):
    lesson = load_lesson(lesson_path)
    durs = load_durations(lesson, audio_dir, allow_estimate=still)
    n = len(lesson.beats)
    enc = None if still else _encoder()
    if not still and enc is None:
        sys.exit("render: install ffmpeg (recommended) or opencv-python to encode video")
    work = tempfile.mkdtemp(prefix=f"lv_{lesson.code}_")
    if still:
        frames_dir = os.path.join(out_dir, "frames", lesson.code)
        os.makedirs(frames_dir, exist_ok=True)
        outs = [os.path.join(frames_dir, f"b{i:03d}.png") for i in range(n)]
    else:
        outs = [os.path.join(work, f"b{i:03d}.mp4") for i in range(n)]
    jobs = [(os.path.abspath(lesson_path), i, durs, outs[i], still, enc) for i in range(n)]
    t0 = time.time()
    # each video worker holds a 1080p H.264 encoder (~1 GB): keep workers modest
    with Pool(max(1, min(n, workers))) as pool:
        for i, dt in pool.imap_unordered(_render_job, jobs):
            print(f"  beat {i:2d} done in {dt:5.1f}s", flush=True)
    if still:
        sheet = contact_sheet(outs, os.path.join(out_dir, "frames", f"{lesson.code}_sheet.png"))
        print(f"{lesson.code}: {n} stills -> {os.path.dirname(outs[0])}\n  contact sheet: {sheet}")
        shutil.rmtree(work, ignore_errors=True)
        return sheet
    os.makedirs(out_dir, exist_ok=True)
    safe_title = re.sub(r'[\\/:*?"<>|]+', "-", lesson.title)
    final = os.path.join(out_dir, f"{lesson.code} - {safe_title}.mp4")
    mux(outs, os.path.join(audio_dir, lesson.code + ".wav"), final, work, enc)
    print(f"{lesson.code}: {sum(durs) / 60:.2f} min rendered in {time.time() - t0:.0f}s -> {final}")
    verify(lesson, final, durs)
    if not keep:
        shutil.rmtree(work, ignore_errors=True)
    return final


# =============================================================================================
# Starter lesson
# =============================================================================================
TEMPLATE = r'''"""Starter lesson for lecture_video.py: replace the beats with your own."""
import math

import numpy as np

from lecture_video import *


def b0(L, f):
    # title card, then fade it out and bring in the main picture
    f.title_card("Lesson 1", "A Spinning Arrow", "where sine waves come from", alpha=f.out(4.0, 0.8))
    if f.t > 4.5:
        a = f.k(4.6)
        cx, cy, R = -4.0, 0.5, 1.6
        f.circle(cx, cy, R, ec=FAINT, alpha=a)
        ang = 1.5 * (f.t - 4.5)
        tip = (cx + R * math.cos(ang), cy + R * math.sin(ang))
        f.arrow((cx, cy), tip, color=YELLOW, alpha=a)
        # trace the height of the tip against time
        ts = np.linspace(max(0, f.t - 4.5 - 6), f.t - 4.5, 200)
        f.path(-1.0 + (ts - ts[0]) * 1.2, cy + R * np.sin(1.5 * ts), color=TEAL, alpha=a)
        f.line(tip, (-1.0 + (ts[-1] - ts[0]) * 1.2, tip[1]), color=DIM, lw=1, ls="--", alpha=a)


def b1(L, f):
    f.tex(0, 2.8, r"y(t) = R\,\sin(\omega t)", size=48, color=YELLOW, t0=0.5)
    f.eqs(-3.0, 1.2, [r"R:\ \mathrm{amplitude}", (r"\omega = 2\pi f = \frac{2\pi}{T}", TEAL)], t0=2.5, stagger=2.5)
    f.text(0, -2.5, "one full turn of the arrow = one period T", size=28, t0=7.0)


def b2(L, f):
    f.recap([(r"y = R\sin(\omega t)", YELLOW), (r"\omega = 2\pi f", TEAL),
             "TXT:a sine wave is the shadow of a rotating arrow"], footer="Next: adding two waves")


LESSON = Lesson("L01", "A spinning arrow", [
    ("Hi! Every sine wave is secretly a spinning arrow. Watch the tip of the arrow as it turns, and trace its "
     "height over time.", b0),
    ("The height is R times sine of omega t. R is the amplitude, and omega, two pi f, says how fast the arrow "
     "spins. One full turn is one period.", b1),
    ("To recap: a sine wave is the shadow of a rotating arrow, with amplitude R and angular frequency omega.",
     b2, 1.0),
])
'''


# =============================================================================================
# CLI
# =============================================================================================
def doctor():
    import platform
    print(f"lecture_video {__version__} | Python {platform.python_version()} | matplotlib {matplotlib.__version__}"
          f" | numpy {np.__version__}")
    print("ffmpeg       :", shutil.which("ffmpeg") or "not found")
    try:
        import cv2
        print("opencv       :", cv2.__version__)
    except ImportError:
        print("opencv       : not installed")
    print("gcc/pkg-config:", bool(shutil.which("gcc") and shutil.which("pkg-config")), "(only needed without ffmpeg)")
    print("encoder used :", _encoder() or "NONE: install ffmpeg or opencv-python")
    print("text font    :", FONT or "DejaVu Sans (matplotlib default)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lecture_video", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init", help="write a starter lesson file")
    p.add_argument("path")
    sub.add_parser("doctor", help="show which tools are available")
    for name in ("narrate", "stills", "render", "build"):
        p = sub.add_parser(name)
        p.add_argument("lessons", nargs="+", help="lesson .py files")
        p.add_argument("--audio", default="audio", help="folder for narration wav/json (default ./audio)")
        p.add_argument("--out", default="videos", help="folder for videos and frames (default ./videos)")
        p.add_argument("--workers", type=int, default=8, help="parallel beat renderers (default 8)")
        p.add_argument("--tts", choices=["piper", "none"], default="piper", help="'none' = silent preview timing")
        p.add_argument("--piper", default=os.environ.get("PIPER_BIN"), help="path to the piper executable")
        p.add_argument("--model", default=os.environ.get("PIPER_MODEL"), help="path to a Piper voice .onnx")
        p.add_argument("--keep", action="store_true", help="keep per-beat segment files")
    a = ap.parse_args(argv)
    if a.cmd == "init":
        if os.path.exists(a.path):
            sys.exit(f"{a.path} already exists")
        open(a.path, "w", encoding="utf-8").write(TEMPLATE)
        print(f"wrote {a.path}. Next: python lecture_video.py build {a.path} --tts none")
        return
    if a.cmd == "doctor":
        doctor()
        return
    for path in a.lessons:
        if a.cmd in ("narrate", "build"):
            synthesize(load_lesson(path), a.audio, a.piper, a.model, silent=(a.tts == "none"))
        if a.cmd == "stills":
            render(path, a.audio, a.out, still=True, workers=a.workers)
        if a.cmd in ("render", "build"):
            render(path, a.audio, a.out, workers=a.workers, keep=a.keep)


if __name__ == "__main__":
    main()
