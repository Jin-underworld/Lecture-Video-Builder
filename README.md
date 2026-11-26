# lecture-video

`lecture-video` turns lecture notes or slides into short, animated explainer videos with an offline text-to-speech voice-over. The animations show working mechanisms (moving parts, growing graphs, equations that write themselves on screen), not static slides.

Everything is in one file, **`lecture_video.py`**. You describe a lesson as a list of **beats**. Each beat has one or two sentences of narration and a small Python function that draws the picture while those words are spoken. The tool then:

1. **narrates** every beat with [Piper TTS](https://github.com/rhasspy/piper), which runs fully offline, and measures how long each beat lasts;
2. **animates** each beat frame by frame at 30 fps and 1920×1080 with matplotlib, so the picture for each beat lasts exactly as long as its narration;
3. **encodes** the beats in parallel and joins them with the voice-over into a single MP4;
4. **verifies** that the video and the narration have the same length.

It also ships with a Claude skill (`skills/lecture-video/SKILL.md`) so Claude can run the whole workflow, from reading the source notes to delivering the finished videos.

---

## Requirements

| Need | Notes |
|---|---|
| Python 3.8+ with `numpy` and `matplotlib` | `pip install numpy matplotlib` |
| A video encoder | **ffmpeg** on your PATH is recommended. If ffmpeg is missing, the tool falls back to **OpenCV** (`pip install opencv-python`) for H.264 and builds a tiny C muxer on the fly. That fallback needs Linux with `gcc`, `pkg-config` and the libav development packages (`libavformat-dev libavcodec-dev libswresample-dev libavutil-dev`). |
| Piper TTS (for the voice) | Download a Piper release for your OS and a voice (`.onnx` + `.onnx.json`, e.g. `en_US-lessac-medium`) from the Piper voices page. You can skip this and use `--tts none` for silent previews. |

Run this to see what the tool found:

```bash
python lecture_video.py doctor
```

## Quick start

```bash
python lecture_video.py init my_lesson.py              # writes a small working example lesson
python lecture_video.py stills my_lesson.py            # one PNG per beat + a contact sheet, for checking layout
python lecture_video.py build my_lesson.py --tts none  # silent preview video (timing estimated at 160 wpm)

# with a real voice:
python lecture_video.py build my_lesson.py --piper /path/to/piper --model /path/to/en_US-lessac-medium.onnx
```

You can also set the paths once with environment variables:

```bash
export PIPER_BIN=/path/to/piper
export PIPER_MODEL=/path/to/en_US-lessac-medium.onnx
```

Outputs:
- `audio/<code>.wav`, `audio/<code>_dur.json` and `audio/<code>.json`: the voice track, the length of each beat, and the narration text
- `videos/<code> - <title>.mp4`: the finished video
- `videos/frames/<code>/bNNN.png` and `videos/frames/<code>_sheet.png`: stills for review

## Commands

| Command | What it does |
|---|---|
| `init FILE` | Writes a starter lesson to edit. |
| `narrate LESSON...` | Exports the narration and runs Piper. This writes the WAV and the per-beat durations. |
| `stills LESSON...` | Renders one still per beat at 85% of the way through it, plus a contact sheet. It works before narration, using estimated timings. |
| `render LESSON...` | Renders the full MP4 from existing narration. Use this after changing only the visuals. |
| `build LESSON...` | Runs `narrate`, then `render`, then `verify`. |
| `doctor` | Lists the tools and encoder available. |

Common options: `--audio DIR` (default `audio`), `--out DIR` (default `videos`), `--workers N` (default 8), `--tts piper|none`, `--piper PATH`, `--model PATH`, and `--keep` (keeps the per-beat segment files).

## Writing a lesson

A lesson is a Python file that defines `LESSON`:

```python
import math
import numpy as np
from lecture_video import *          # Frame helpers, colours, Lesson

def b0(L, f):                        # called once per frame; f.t = seconds into this beat
    f.title_card("Lesson 1", "A Spinning Arrow", "where sine waves come from", alpha=f.out(4.0))
    if f.t > 4.5:
        ang = 1.5 * (f.t - 4.5)
        f.arrow((-4, 0), (-4 + 1.6 * math.cos(ang), 1.6 * math.sin(ang)), color=YELLOW, alpha=f.k(4.6))

def b1(L, f):
    f.tex(0, 2.8, r"y(t) = R\,\sin(\omega t)", size=48, color=YELLOW, t0=0.5)
    f.eqs(-3, 1.2, [r"R:\ \mathrm{amplitude}", (r"\omega = \frac{2\pi}{T}", TEAL)], t0=2.5, stagger=2.5)

LESSON = Lesson("L01", "A spinning arrow", [
    ("Hi! Every sine wave is secretly a spinning arrow...", b0),
    ("The height is R times sine of omega t...", b1, 1.0),     # optional 3rd item: extra pause (s)
])
```

### How a beat is timed
- Piper reads each beat's `say` text. The beat lasts for that speech plus 0.55 s, plus the optional `hold`. The first beat also gets 0.6 s of lead-in.
- Your draw function is called for every frame of the beat with `f.t` running from 0 to `f.T`. Schedule things inside the beat with `t0` values, in seconds, and keep the important events within the first roughly 80% of the beat.
- One beat per idea. Two to four sentences, or about 35 to 70 words, makes a beat of roughly 15 to 25 s.

### The drawing toolkit (`f` is a `Frame`)
Scene coordinates run x ∈ [-8, 8] and y ∈ [-4.5, 4.5], with (0, 0) at the centre.

| Timing | |
|---|---|
| `f.k(t0, d=0.6)` | Eased 0→1 progress starting at `t0` and lasting `d` seconds. Use it for alpha, growth and motion. |
| `f.lin(t0, d)` | Linear 0→1 progress. |
| `f.out(t1, d=0.5)` | 1→0 fade-out starting at `t1`. |

| Text and maths | |
|---|---|
| `f.text(x, y, s, size, color, t0=..., ha=..., bold=...)` | Plain text. With `t0`, it fades and rises in. |
| `f.tex(x, y, r"...", size, color, t0, ha, box=(color, t0))` | Maths in Computer Modern (no `$` needed). Top-level `\frac` is drawn full size. `box` draws a highlight box that traces itself around the expression. |
| `f.eqs(x, y, [tex or (tex, color), ...], t0, stagger, box=(i, color, t0))` | A stack of equations appearing one by one. |
| `f.title_card(kicker, title, sub)` | Title card. `f.recap(rows, footer=...)` draws a boxed summary; prefix a row with `"TXT:"` for plain text. |

| Shapes | |
|---|---|
| `line`, `path`, `arrow`, `head`, `arrow_on` | Lines, polylines, arrows, arrowheads, and arrowheads placed partway along a curve. `grow=k` draws a line or arrow growing in. |
| `rect`, `circle`, `ellipse` (or an arc with `th1`/`th2`), `poly`, `wedge` | Basic shapes. |
| `box` | Highlight box that traces itself on. |
| `axes(ox, oy, w, h, xlab, ylab)`, `plot(ox, oy, w, h, fn, x_range, y_range, upto=...)` | Axes and a function curve. Pass `upto` to make the curve grow. |
| `grid_marks(..., kind="x" or "dot")` | Field marks, such as into or out of the page. |

Colours: `WHITE DIM FAINT BLUE TEAL GREEN YELLOW GOLD RED PURPLE PINK COPPER` on the `BG` background.

### Animation patterns that work well
- **Mechanisms as state functions:** compute the physical state from `f.t` (a position, an angle, a current) and draw from it. For a simulation, compute the closed-form or pre-integrated result at time `t`. Never accumulate state between frames, because beats render in parallel and in any order.
- **Live graphs:** plot a curve up to the current time with `upto=` and put a dot at its tip.
- **Live readouts:** `f.tex(x, y, r"\theta = %3.0f^\circ" % deg)`.
- **Carry-over:** to keep an element visible from the previous beat, draw it again with `t0=-10` (already visible) and fade it out with `alpha=f.out(0, 0.8)`.
- **Worked examples:** reveal one line every few seconds, and box the final answer.

### Narration tips (Piper reads exactly what you write)
- Write maths in words: "V over R", "omega", "two pi f", "x squared", "ten to the minus three".
- Spell out abbreviations the way they should be spoken: "D C", "r p m", "A C".
- Keep symbols on screen, not in `say`. Each sentence should describe what is on screen at that moment.
- Calculate every number with code before writing it into a script.
- To leave time for the viewer to try a question, add a `hold` to that beat.

## Troubleshooting
- **Glyph boxes (□) in text:** the font lacks that character. Put it in `f.tex(...)` instead, or set `LECTURE_VIDEO_FONT` to a `.ttf` that has it.
- **Out of memory or a stalled render:** each worker holds a 1080p H.264 encoder (about 1 GB). Lower `--workers`, and run one render at a time.
- **"N durations but M beats":** you added or removed beats. Run `narrate` again.
- **mathtext errors:** matplotlib's mathtext is a subset of LaTeX. Avoid `\begin{...}` environments, `\dfrac` on old matplotlib, and `\!`.

## Using the Claude skill
Copy `skills/lecture-video/` into your skills folder, for example `~/.claude/skills/lecture-video/`, or into a project's `.claude/skills/`. Keep `lecture_video.py` somewhere the skill can reach it, either in the project or at the path the skill describes. Then ask Claude something like *"make explainer videos from these lecture slides"*.

## Repository layout

```
lecture_video.py              # the whole package (engine + TTS + render + mux + CLI)
README.md
skills/lecture-video/SKILL.md # Claude skill that drives the package
.gitignore
```

To publish it:

```bash
git init && git add . && git commit -m "lecture-video: animated, narrated explainer videos"
git branch -M main
git remote add origin https://github.com/<you>/lecture-video.git && git push -u origin main
```

Add a licence (for example MIT) before publishing if you want others to reuse it. Piper and its voices have their own licences, so check them before redistributing any voice files.
