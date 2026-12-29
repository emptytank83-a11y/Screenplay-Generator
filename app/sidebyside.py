"""One MP4 with the film on the left and the screenplay on the right, scrolling and highlighted in time with it.
FFmpeg (libass) sets the type, which also shapes Indic and Arabic script; numpy cuts each frame's window out of the finished strip."""
import math
import re
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np

from .core import movie_dir
from .export import LAYOUT, script, wrap

W, H, PANE = 1920, 1080, 840  # the film gets the remaining 1080 x 1080
ROW, LEFT = 24, 38
PAGE = H // ROW
TOP = 16  # the current line rests about a third of the way down, as in the editor
JOBS, LOCK = {}, threading.Lock()


def layout(blocks, native):
    """-> [(row, kind, text)], {element id: (first row, row after last)}, number of rows"""
    out, span, r = [], {}, TOP
    for kind, t, e in blocks:
        r += 0 if kind in ("paren", "dialogue") else 2 if kind == "heading" else 1
        lines = wrap(t, 30 if native and kind == "dialogue" else LAYOUT[kind][1])
        a = span.get(e["id"], (r, r))[0]
        out += [(r + i, kind, line) for i, line in enumerate(lines)]
        r += len(lines)
        span[e["id"]] = (a, r)
    return out, span, r + PAGE


def draw(rows, total, folder):
    """The whole script as one tall 8-bit picture: 255 is bare paper, 0 is ink. Each page is one frame of a 1 fps clip."""
    pages = math.ceil(total / PAGE)
    ts = lambda s: f"{s // 3600}:{s // 60 % 60:02}:{s % 60:02}.00"
    ass = [f"[Script Info]\nScriptType: v4.00+\nPlayResX: {PANE}\nPlayResY: {H}\nWrapStyle: 2\n\n[V4+ Styles]",
           "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, "
           "Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
           f"Style: S,Courier New,{ROW},&H00000000,&H00000000,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1",
           "\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    for r, kind, t in rows:
        p, y = r // PAGE, r % PAGE * ROW
        x = PANE - LEFT if kind == "transition" else LEFT + round(LAYOUT[kind][0] * ROW * .53)
        t = re.sub(r"[{}\\\r\n]", " ", t)  # these are commands in this subtitle format
        ass.append(f"Dialogue: 0,{ts(p)},{ts(p + 1)},S,,0,0,0,,{{\\an{9 if kind == 'transition' else 7}\\pos({x},{y}){'\\b1' if kind == 'heading' else ''}}}{t}")
    (Path(folder) / "script.ass").write_text("\n".join(ass) + "\n", "utf-8")
    p = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i", f"color=white:s={PANE}x{H}:r=1:d={pages}", "-vf", "ass=script.ass,format=gray",
                        "-f", "rawvideo", "-"], cwd=folder, capture_output=True)  # run in the folder: drive letters cannot be written in a filter
    if p.returncode or len(p.stdout) != pages * H * PANE:
        raise RuntimeError("Could not draw the script: " + p.stderr.decode("utf-8", "replace")[-300:])
    return np.frombuffer(p.stdout, np.uint8).reshape(-1, PANE)


def follow(els, span, fps, n):
    """For each frame: the lit elements and where the window starts, in pixels. Same rule as the editor: the newest spoken line leads, else the newest action."""
    todo = sorted((e["start"], i, min(e["end"], e["start"] + 1.5) if e["type"] == "heading" else e["end"], e["id"], e["type"] == "dialogue")
                  for i, e in enumerate(els) if e["type"] != "transition" and e["id"] in span)
    k, live, goal, pos, speed, dt = 0, [], 0., 0., 0., 1 / fps
    for f in range(n):
        t, was = f / fps, len(live)
        while k < len(todo) and todo[k][0] <= t:
            live.append(todo[k])
            k, was = k + 1, -1
        live = [x for x in live if x[2] > t]
        if live and len(live) != was:
            lead = max((x for x in live if x[4]), key=lambda x: x[1], default=None) or max(live, key=lambda x: x[1])
            goal = float((span[lead[3]][0] - TOP) * ROW)
        speed += (36 * (goal - pos) - 12 * speed) * dt  # a spring without bounce: about half a second to settle
        pos += speed * dt
        if abs(goal - pos) < .5 and abs(speed) < 5:
            pos, speed = goal, 0.
        yield frozenset(x[3] for x in live), max(0, round(pos))


def yuv(rgb):
    r, g, b = (int(rgb[i:i + 2], 16) / 255 for i in (0, 2, 4))
    y = .2126 * r + .7152 * g + .0722 * b
    return 16 + 219 * y, round(128 + 224 * (b - y) / 1.8556), round(128 + 224 * (r - y) / 1.5748)


def panes(strip, span, path):
    """Raw yuv420p frames of the right half. Unchanged frames are repeated without being redrawn."""
    paper, now, ink = yuv("f6f5f1"), yuv("fbe6b4"), yuv("1b1b1a")
    lut = [np.round(ink[0] + (c[0] - ink[0]) * np.arange(256) / 255).astype(np.uint8) for c in (paper, now)]
    last, data = None, b""
    for key in path:
        if key != last:
            lit, y0 = last = key
            y0 = min(y0, len(strip) - H)
            win = strip[y0:y0 + H]
            y, u, v = lut[0][win], np.full((H // 2, PANE // 2), paper[1], np.uint8), np.full((H // 2, PANE // 2), paper[2], np.uint8)
            for i in lit:
                a, b = (min(H, max(0, r * ROW - y0)) for r in span[i])
                y[a:b, LEFT - 8:PANE - LEFT + 8] = lut[1][win[a:b, LEFT - 8:PANE - LEFT + 8]]
                u[a // 2:b // 2, LEFT // 2 - 4:(PANE - LEFT) // 2 + 4], v[a // 2:b // 2, LEFT // 2 - 4:(PANE - LEFT) // 2 + 4] = now[1:]
            data = y.tobytes() + u.tobytes() + v.tobytes()
        yield data


def encoder():
    ok = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=320x240:d=0.1", "-c:v", "h264_nvenc", "-f", "null", "-"], capture_output=True).returncode == 0
    return ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23"] if ok else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "21"]


def render(names, scenes, els, meta, out, native=False, progress=lambda f: True):
    """progress(fraction) returns False to stop. The finished file appears under `out` only when it is complete."""
    dur, fps = meta["duration"], min(meta.get("fps") or 24, 60)
    n, tmp, side = math.ceil(dur * fps), out.with_suffix(".tmp.mp4"), W - PANE
    rows, span, total = layout(script(names, scenes, els, native, join=False), native)
    film = (f"[0:v:0]fps={fps:.6f}:start_time=0,scale=trunc(iw*sar/2)*2:ih,setsar=1,scale={side}:{H}:force_original_aspect_ratio=decrease:force_divisible_by=2:"
            f"out_color_matrix=bt709:out_range=tv,pad={side}:{H}:(ow-iw)/2:(oh-ih)/2,format=yuv420p[a];[1:v]setsar=1[b];[a][b]hstack[v]")
    try:
        with tempfile.TemporaryDirectory() as folder:
            strip = draw(rows, total, folder)
        with tempfile.TemporaryFile() as log:
            p = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", meta["play"], "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{PANE}x{H}",
                                  "-r", f"{fps:.6f}", "-i", "pipe:0", "-filter_complex", film, "-map", "[v]", "-map", "0:a:0?", *encoder(), "-pix_fmt", "yuv420p",
                                  "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                                  "-c:a", "aac", "-b:a", "192k", "-t", f"{dur:.3f}", "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE, stdout=log, stderr=log)
            try:
                for f, data in enumerate(panes(strip, span, follow(els, span, fps, n))):
                    if f % 24 == 0 and not progress(f / n):
                        return False
                    p.stdin.write(data)
                p.stdin.close()
            except OSError:
                pass  # ffmpeg has ended early; its exit code says whether that was an error
            finally:
                if not p.stdin.closed:
                    p.kill()
                    p.wait()  # Windows keeps the half-made file locked until the process is gone
            if p.wait():
                log.seek(0)
                raise RuntimeError("Could not make the video: " + log.read().decode("utf-8", "replace").strip()[-300:])
        tmp.replace(out)
        return True
    finally:
        tmp.unlink(missing_ok=True)


def file(mid):
    return movie_dir(mid) / "side_by_side.mp4"


def status(mid):
    j, p = JOBS.get(mid), file(mid)
    if j and j["state"] != "done":
        return {k: j[k] for k in ("state", "progress", "error")}
    return {"state": "done", "made": p.stat().st_mtime, "size": p.stat().st_size} if p.exists() else {"state": "none"}


def start(mid, meta, doc, native):
    with LOCK:
        if (JOBS.get(mid) or {}).get("state") == "running":
            return False
        j = JOBS[mid] = {"state": "running", "progress": 0., "error": None, "stop": False}

    def tell(f):
        j["progress"] = f
        return not j["stop"]

    def work():
        try:
            render(*doc, meta, file(mid), native, tell)
            j["state"] = "done"  # or cancelled: status() looks at the file, so an earlier video is still offered
        except Exception as e:
            j["state"], j["error"] = "failed", str(e)
    j["thread"] = threading.Thread(target=work, daemon=True)
    j["thread"].start()
    return True


def stop(mid):
    j = JOBS.get(mid)
    if j and j["state"] == "running":
        j["stop"] = True
        j["thread"].join(10)
