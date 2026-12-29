"""FFmpeg: probing, audio, embedded subtitles, a browser-playable copy, frame streaming. TransNetV2: shot boundaries."""
import json
import re
import subprocess
import wave

import numpy as np

SR = 16000
TEXT_SUBS = {"subrip", "ass", "ssa", "mov_text", "webvtt", "text"}


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-show_chapters", "-of", "json", str(path)],
                       capture_output=True, text=True, encoding="utf-8")
    d = json.loads(r.stdout or "{}")
    vid = next((s for s in d.get("streams", []) if s["codec_type"] == "video"
                and not s.get("disposition", {}).get("attached_pic")), None)
    dur = float(d.get("format", {}).get("duration") or (vid or {}).get("duration") or 0)
    if not vid or not dur:
        raise ValueError("This file has no readable video. " + (r.stderr or "").strip()[:200])
    n, q = map(int, (vid.get("avg_frame_rate") or "0/1").split("/"))
    if not n or not q:
        n, q = map(int, vid["r_frame_rate"].split("/"))
    tags = lambda s: {k.lower(): v for k, v in s.get("tags", {}).items()}
    return {
        "duration": dur, "fps": n / q, "width": vid["width"], "height": vid["height"], "vcodec": vid["codec_name"],
        "pix_fmt": vid.get("pix_fmt"), "container": d["format"]["format_name"],
        "audio": [{"index": s["index"], "codec": s["codec_name"], "channels": s.get("channels"),
                   "lang": tags(s).get("language")} for s in d["streams"] if s["codec_type"] == "audio"],
        "subs": [{"index": s["index"], "codec": s["codec_name"], "lang": tags(s).get("language"),
                  "title": tags(s).get("title")} for s in d["streams"] if s["codec_type"] == "subtitle"],
        "chapters": [{"start": float(c["start_time"]), "title": tags(c).get("title", "")} for c in d.get("chapters", [])],
        "tags": tags(d["format"]),
    }


def run_ffmpeg(ctx, args, dur, lo=0.0, hi=1.0, msg=""):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-y", "-progress", "pipe:1", *args],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    tail = []
    for line in p.stdout:
        if line.startswith("out_time_us="):
            v = line.split("=")[1].strip()
            if v.lstrip("-").isdigit():
                ctx.progress(lo + (hi - lo) * max(0, int(v)) / 1e6 / dur, msg)
        elif not re.match(r"^\w+=", line):
            tail = (tail + [line.strip()])[-8:]
    if p.wait():
        raise RuntimeError("ffmpeg: " + " | ".join(tail))


def parse_vtt(txt):
    ts = lambda s: sum(float(x) * 60 ** i for i, x in enumerate(reversed(s.split(":"))))
    out = []
    for m in re.finditer(r"([\d:.]+) --> ([\d:.]+)[^\n]*\n((?:.+\n?)+)", txt.replace("\r", "")):
        body = re.sub(r"<[^>]+>|\{[^}]+\}", "", m[3]).strip()
        if body:
            out.append({"start": ts(m[1]), "end": ts(m[2]), "text": body})
    return out


def ingest(ctx):
    meta = {**ctx.meta, **probe(ctx.src)}
    dur = meta["duration"]
    if meta["audio"]:
        want = ctx.options.get("audio_track", 0)
        a = meta["audio"][want if want < len(meta["audio"]) else 0]["index"]
        # PCM streamed to disk and later memory-mapped: a 3 h film never sits in RAM
        run_ffmpeg(ctx, ["-i", ctx.src, "-map", f"0:{a}", "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le",
                         "-af", "aresample=async=1:first_pts=0", str(ctx.path("audio.wav"))], dur, 0, .3, "Extracting audio")
    else:
        a = None
        with wave.open(str(ctx.path("audio.wav")), "wb") as w:  # a film with no soundtrack is still a film
            w.setparams((1, 2, SR, 0, "NONE", ""))
            for _ in range(int(dur) + 1):
                w.writeframes(bytes(SR * 2))
    subs = []
    for s in meta["subs"]:
        if s["codec"] in TEXT_SUBS:
            r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", ctx.src, "-map", f"0:{s['index']}", "-f", "webvtt", "-"],
                               capture_output=True, text=True, encoding="utf-8")
            subs.append({**s, "cues": parse_vtt(r.stdout)})
    ctx.save("subs", subs)

    # Browsers play H.264/VP9/AV1 with AAC/Opus. Copy what they can play, re-encode at full resolution what they cannot.
    ac = next((x["codec"] for x in meta["audio"] if x["index"] == a), None)
    v_ok = meta["vcodec"] in ("h264", "vp8", "vp9", "av1") and meta["pix_fmt"] in ("yuv420p", "yuvj420p")
    a_ok = ac in ("aac", "mp3", "opus", "vorbis", None)
    webm = "webm" in meta["container"] and ctx.src.lower().endswith(".webm")
    direct = v_ok and a_ok and len(meta["audio"]) < 2 and (webm or ctx.src.lower().endswith((".mp4", ".m4v", ".mov")))
    if direct:
        meta["play"] = ctx.src
    else:
        out = ctx.path("play.mp4")
        maps = ["-i", ctx.src, "-map", "0:v:0"] + (["-map", f"0:{a}"] if a is not None else [])
        aud = ["-c:a", "copy"] if ac in ("aac", "mp3") else ["-c:a", "aac", "-b:a", "192k", "-ac", "2"]
        tail = [*aud, "-movflags", "+faststart", str(out)]
        if v_ok and meta["vcodec"] == "h264":
            run_ffmpeg(ctx, [*maps, "-c:v", "copy", *tail], dur, .3, 1, "Preparing playback copy")
        else:
            gop = str(max(1, round(meta["fps"])))  # a keyframe every second keeps seeking quick
            try:
                run_ffmpeg(ctx, [*maps, "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20", "-g", gop, "-pix_fmt", "yuv420p", *tail],
                           dur, .3, 1, "Preparing playback copy (GPU)")
            except RuntimeError:
                run_ffmpeg(ctx, [*maps, "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-g", gop, "-pix_fmt", "yuv420p", *tail],
                           dur, .3, 1, "Preparing playback copy (CPU)")
        meta["play"] = str(out)
    ctx.db.execute("UPDATE movies SET meta=? WHERE id=?", (json.dumps(meta), ctx.id))


def audio(ctx):
    """Whole soundtrack as a memory-mapped int16 array."""
    p = ctx.path("audio.wav")
    raw = p.read_bytes()[:4096]
    off = raw.index(b"data") + 8
    return np.memmap(p, dtype="<i2", mode="r", offset=off)


def clip(pcm, start, end):
    return np.asarray(pcm[max(0, int(start * SR)):int(end * SR)], dtype=np.float32) / 32768


def frames(src, w, h, fps=None, start=0.0, pix="rgb24"):
    """Decode sequentially as raw frames. Yields (index, HxWx3 uint8)."""
    vf = (f"fps={fps}," if fps else "") + f"scale={w}:{h}"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", *(["-ss", f"{start:.3f}"] if start else []), "-i", str(src), "-map", "0:v:0",
                          "-vf", vf, "-f", "rawvideo", "-pix_fmt", pix, "-"], stdout=subprocess.PIPE, bufsize=1 << 24)
    n, i = w * h * 3, 0
    try:
        while len(b := p.stdout.read(n)) == n:
            yield i, np.frombuffer(b, np.uint8).reshape(h, w, 3)
            i += 1
    finally:
        p.stdout.close()
        p.kill()
        p.wait()


def shots_from_predictions(single, many, fps, thr=0.5):
    """Runs of frames above threshold are transitions. The all-frames head gives a transition's length, so its width
    separates a hard cut from a dissolve or fade. Returns [(first, last_exclusive, transition_in_frames)]."""
    n = len(single)
    on = np.concatenate([[0], (single > thr).astype(int), [0]])
    d = np.diff(on)
    cuts = []
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        mid = int(a + np.argmax(single[a:b]))
        lo = hi = mid
        while lo > 0 and many[lo - 1] > thr:
            lo -= 1
        while hi < n - 1 and many[hi + 1] > thr:
            hi += 1
        if not cuts or mid + 1 - cuts[-1][0] >= max(3, fps * .12):
            cuts.append((mid + 1, hi - lo + 1))
    edges = [(0, 0)] + [c for c in cuts if c[0] < n - 2] + [(n, 0)]
    return [(edges[i][0], edges[i + 1][0], edges[i][1]) for i in range(len(edges) - 1)]


def shots(ctx):
    import torch
    from transnetv2_pytorch import TransNetV2
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = TransNetV2(device=dev).eval()
    fps, total = ctx.meta["fps"], int(ctx.meta["duration"] * ctx.meta["fps"])
    single, many, level, buf = [], [], [], []

    def infer(window):
        x = torch.from_numpy(np.stack(window))[None].to(dev)
        with torch.no_grad():
            one, every = net(x)
        single.append(torch.sigmoid(one)[0, 25:75, 0].cpu().numpy())
        many.append(torch.sigmoid(every["many_hot"])[0, 25:75, 0].cpu().numpy())

    # TransNetV2 looks at 100 frames and trusts the middle 50, so pad 25 at the head and stream with stride 50
    count, last = 0, None
    for i, f in frames(ctx.src, 48, 27, fps=f"{fps:.6f}"):
        if i == 0:
            buf = [f] * 25
        buf.append(f)
        level.append(f.mean())
        last, count = f, i + 1
        if len(buf) == 100:
            infer(buf)
            buf = buf[50:]
        if i % 500 == 0:
            ctx.progress(i / max(1, total), f"{i:,} of {total:,} frames")
    if not count:
        raise RuntimeError("no frames could be decoded")
    while len(single) * 50 < count:
        buf = buf + [last] * (100 - len(buf))
        infer(buf)
        buf = buf[50:]
    s, m, lv = np.concatenate(single)[:count], np.concatenate(many)[:count], np.array(level)
    out = []
    for n, (a, b, t) in enumerate(shots_from_predictions(s, m, fps)):
        kind = "cut"
        if t / fps >= .35:
            around = lv[max(0, a - t // 2 - 3):a + t // 2 + 3]
            kind = "fade" if around.min() < 12 else "dissolve"
        out.append({"i": n, "start": a / fps, "end": b / fps, "in": kind if n else "start", "luma": float(lv[a:b].mean())})
    ctx.save("shots", out)


def grab(src, t, w=960):
    """One frame at time t as BGR, or None past the end."""
    import cv2
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{max(0, t):.3f}", "-i", str(src), "-frames:v", "1",
                        "-vf", f"scale={w}:-2", "-f", "image2", "-c:v", "png", "-"], capture_output=True)
    return cv2.imdecode(np.frombuffer(r.stdout, np.uint8), 1) if r.stdout else None
