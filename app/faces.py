"""Faces: YuNet detection, tracking inside a shot, SFace identity across the film, LR-ASD for whose lips match the sound.
The same single decode saves the frames the vision stage will look at and measures camera movement."""
import sys
from collections import defaultdict

import cv2
import numpy as np

from .core import MODELS
from .media import SR, audio, clip, frames
from .sound import cluster

W, FPS = 960, 25  # LR-ASD was trained at 25 fps
MAX_BEAT = 9.0


def beats(shots):
    """What the vision model describes in one go: a shot, or a slice of a long one so that its action stays timed."""
    out = []
    for s in shots:
        d = s["end"] - s["start"]
        k = max(1, int(np.ceil(d / MAX_BEAT)))
        for j in range(k):
            a, b = s["start"] + d * j / k, s["start"] + d * (j + 1) / k
            n = 1 if b - a < 1 else 2 if b - a < 3 else 3 if b - a < 6 else 4
            out.append({"i": len(out), "shot": s["i"], "start": a, "end": b,
                        "times": [round(a + (b - a) * (q + .5) / n, 3) for q in range(n)]})
    return out


def iou(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    i = max(0, w) * max(0, h)
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


class Talking:
    def __init__(self):
        import torch
        sys.path.insert(0, str(MODELS / "lrasd"))
        from loss import lossAV
        from model.Model import ASD_Model
        self.torch, self.dev = torch, "cuda" if torch.cuda.is_available() else "cpu"
        sd = torch.load(MODELS / "lrasd/weight/finetuning_TalkSet.model", map_location="cpu", weights_only=True)
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        self.net, self.head = ASD_Model(), lossAV()
        self.net.load_state_dict({k[6:]: v for k, v in sd.items() if k.startswith("model.")})
        self.head.load_state_dict({k[7:]: v for k, v in sd.items() if k.startswith("lossAV.")})
        self.net.to(self.dev).eval(), self.head.to(self.dev).eval()

    def __call__(self, crops, x):
        """crops: T x 112 x 112 grey at 25 fps; x: the same stretch of 16 kHz audio. Positive score = these lips say it."""
        from python_speech_features import mfcc
        a = mfcc(x * 32768, SR, numcep=13, winlen=.025, winstep=.010)
        t = min(len(crops), len(a) // 4)
        if t < 5:
            return np.zeros(0)
        out, torch = [], self.torch
        for i in range(0, t, 250):
            j = min(t, i + 250)
            if j - i < 5:
                out.append(np.full(j - i, out[-1][-1] if out else 0.0))
                continue
            with torch.no_grad():
                av = self.net.forward_audio_frontend(torch.from_numpy(a[i * 4:j * 4]).float()[None].to(self.dev))
                vv = self.net.forward_visual_frontend(torch.from_numpy(np.stack(crops[i:j])).float()[None].to(self.dev))
                out.append(self.head(self.net.forward_audio_visual_backend(av, vv)))
        return np.concatenate(out)


def mouth_crop(gray, box, pad):
    """The framing LR-ASD was trained on: face box widened by 40%, resized to 224, centre 112."""
    x, y, w, h = box
    bs, cs = max(w, h) / 2, .4
    cx, cy = x + w / 2 + pad, y + h / 2 + pad
    p = gray[int(max(0, cy - bs)):int(cy + bs * (1 + 2 * cs)), int(max(0, cx - bs * (1 + cs))):int(cx + bs * (1 + cs))]
    return cv2.resize(p, (224, 224))[56:168, 56:168] if p.size else np.zeros((112, 112), np.uint8)


def camera_motion(flow):
    """Name the camera move from the per-step global motion of a shot: [(dx, dy, scale)] as fractions of the frame."""
    if len(flow) < 3:
        return "static"
    f = np.array(flow)
    dx, dy, z = f[:, 0].sum(), f[:, 1].sum(), np.log(np.clip(f[:, 2], .5, 2)).sum()
    if np.abs(np.diff(f[:, :2], axis=0)).mean() > .012 and np.hypot(dx, dy) < .3:
        return "handheld"
    best, v = max((("pan", abs(dx)), ("tilt", abs(dy)), ("zoom", abs(z))), key=lambda q: q[1])
    if v < .08:
        return "static"
    return {"pan": "pan right" if dx < 0 else "pan left", "tilt": "tilt down" if dy < 0 else "tilt up",
            "zoom": "push in" if z > 0 else "pull out"}[best]


def frontal(d):
    """0..1 from YuNet's landmarks: 1 facing the lens, 0 in profile, where identity features mean little."""
    (rx, _), (lx, _), (nx, _) = d[4:6], d[6:8], d[8:10]
    eyes = abs(lx - rx)
    off = abs(nx - (rx + lx) / 2) / (eyes + 1e-6)
    return float(np.clip(eyes / (d[2] + 1e-6) / .35, 0, 1) * np.clip(1.4 - off * 2.6, 0, 1))


def identify(tracks, apart, thr=.62, join=.5):
    """Cluster the tracks that show a face from the front. A profile track joins the closest identity only when it clearly
    matches; otherwise it stays anonymous (None) instead of polluting someone."""
    front = [i for i, t in enumerate(tracks) if t["front"] >= .8]
    pos = {i: k for k, i in enumerate(front)}
    lab = cluster([tracks[i]["emb"] for i in front], thr, [(pos[a], pos[b]) for a, b in apart if a in pos and b in pos])
    ids = [None] * len(tracks)
    for i, l in zip(front, lab):
        ids[i] = int(l)
    if front:
        unit = lambda v: np.asarray(v) / (np.linalg.norm(v) + 1e-9)
        cent = {l: unit(np.mean([unit(tracks[i]["emb"]) for i in front if ids[i] == l], axis=0)) for l in set(lab.tolist())}
        blocked = defaultdict(set)
        for a, b in apart:
            blocked[a].add(b), blocked[b].add(a)
        for i, t in enumerate(tracks):
            if i not in pos:
                taken = {ids[j] for j in blocked[i]}
                s, l = max(((float(unit(t["emb"]) @ c), l) for l, c in cent.items() if l not in taken), default=(0, None))
                ids[i] = l if s > join else None
    return ids


def shot_size(h):
    """Conventional shot size from face height as a fraction of the frame."""
    return "ECU" if h > .62 else "CU" if h > .36 else "MCU" if h > .22 else "MS" if h > .12 else "MLS" if h > .07 else "LS"


def global_motion(a, b):
    p = cv2.goodFeaturesToTrack(a, 120, .01, 8)
    if p is None or len(p) < 12:
        return None
    q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None)
    ok = ok.ravel() == 1
    if ok.sum() < 12:
        return None
    m, _ = cv2.estimateAffinePartial2D(p[ok], q[ok], method=cv2.RANSAC, ransacReprojThreshold=2)
    if m is None:
        return None
    h, w = a.shape
    c = m @ np.array([w / 2, h / 2, 1])
    return (c[0] - w / 2) / w, (c[1] - h / 2) / h, float(np.hypot(m[0, 0], m[1, 0]))


def stage(ctx):
    shots, utts, pcm = ctx.load("shots"), ctx.load("utterances", []), audio(ctx)
    bt = beats(shots)
    dur, H = ctx.meta["duration"], int(round(W * ctx.meta["height"] / ctx.meta["width"] / 2)) * 2
    fdir, cdir = ctx.path("frames"), ctx.path("faces")
    fdir.mkdir(exist_ok=True)
    cdir.mkdir(exist_ok=True)
    want = defaultdict(list)
    for b in bt:
        for q, t in enumerate(b["times"]):
            want[int(round(t * FPS))].append((b["i"], q))
    speech = np.zeros(int(dur * FPS) + 50, bool)
    for u in utts:
        speech[max(0, int(u["start"] * FPS) - 5):int(u["end"] * FPS) + 5] = True

    dw, dh = 640, int(round(H * 640 / W))
    det = cv2.FaceDetectorYN.create(str(MODELS / "yunet.onnx"), "", (dw, dh), .7, .3, 200)
    rec = cv2.FaceRecognizerSF.create(str(MODELS / "sface.onnx"), "")
    talking = Talking() if utts else None

    # Checkpoint once per block of shots: a resume re-opens the video at the first unfinished block
    ck, block = ctx.checkpoint("faces"), 25
    first = next((k for k in range(0, len(shots), block) if k not in ck), None)
    live, cur, prev, flow, seen = [], None, None, [], []

    def close_shot(si):
        tracks = []
        for tr in live:
            fr = [f for f, _ in tr["boxes"]]
            if (fr[-1] - fr[0]) / FPS < .3 or len(fr) < 2:
                continue
            top = sorted(tr["best"], key=lambda q: -q[0])[:4]
            e = np.mean([v / np.linalg.norm(v) for _, v, *_ in top], axis=0)
            talk = []
            runs, k = [], 0  # stretches where every frame has a crop
            keys = sorted(tr["crops"])
            for z in range(1, len(keys) + 1):
                if z == len(keys) or keys[z] != keys[z - 1] + 1:
                    runs.append(keys[k:z])
                    k = z
            for r in runs:
                if len(r) >= 8:
                    s = talking([tr["crops"][f] for f in r], clip(pcm, r[0] / FPS, (r[-1] + 1) / FPS))
                    s = np.convolve(s, np.ones(5) / 5, "same") if len(s) >= 5 else s
                    talk += [[f, round(float(v), 2)] for f, v in zip(r, s)]
            name = f"{si}_{len(tracks)}.jpg"
            cv2.imwrite(str(cdir / name), top[0][2])
            tracks.append({"start": fr[0] / FPS, "end": (fr[-1] + 1) / FPS, "emb": e.tolist(), "crop": name, "q": float(top[0][0]), "front": top[0][3],
                           "boxes": [[f, *[round(float(v), 1) for v in b]] for f, b in tr["boxes"][::3]], "talk": talk})
        sizes = [b[3] / H for tr in live for _, b in tr["boxes"]]
        return {"tracks": tracks, "camera": camera_motion(flow), "seen": round(float(np.median(sizes)), 3) if sizes else 0}

    if first is not None:
        t0 = shots[first]["start"]
        f0 = int(round(t0 * FPS))
        ends = [int(round(s["end"] * FPS)) for s in shots]
        cur, acc = first, []
        for i, rgb in frames(ctx.src, W, H, FPS, start=t0):
            f = f0 + i
            while cur < len(shots) - 1 and f >= ends[cur]:
                acc.append(close_shot(cur))
                live, flow, prev = [], [], None
                cur += 1
                if cur % block == 0:
                    ck.put(cur - block, acc)
                    acc = []
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            talkable = f < len(speech) and speech[f]
            if f % 5 == 0 or talkable or f in want:
                _, faces = det.detect(cv2.resize(bgr, (dw, dh)))
                faces = [] if faces is None else faces[faces[:, 3] > 18]
                gray = None
                used = set()
                for d in sorted(faces, key=lambda d: -d[2] * d[3])[:12]:
                    full = d.copy()
                    full[:14] *= W / dw
                    box = full[:4]
                    tr = max((t for t in live if id(t) not in used and f - t["boxes"][-1][0] <= 12),
                             key=lambda t: iou(t["boxes"][-1][1], box), default=None)
                    if tr is None or iou(tr["boxes"][-1][1], box) < .3:
                        tr = {"boxes": [], "best": [], "crops": {}, "last": -99}
                        live.append(tr)
                    used.add(id(tr))
                    tr["boxes"].append((f, box))
                    fr = frontal(d)
                    q = float(d[14] * min(1, box[3] / 90) * (.2 + fr))
                    if f - tr["last"] >= 8 and (len(tr["best"]) < 6 or q > min(b[0] for b in tr["best"])):
                        tr["last"] = f
                        x, y, w, h = [int(v) for v in box]
                        m = int(h * .35)
                        crop = bgr[max(0, y - m):y + h + m, max(0, x - m):x + w + m].copy()
                        tr["best"] = sorted(tr["best"] + [(q, rec.feature(rec.alignCrop(bgr, full)).ravel(), crop, fr)], key=lambda b: -b[0])[:6]
                    if talkable and talking:
                        if gray is None:
                            pad = 200
                            gray = cv2.copyMakeBorder(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=110)
                        tr["crops"][f] = mouth_crop(gray, box, pad)
            if f in want:
                for b, q in want[f]:
                    cv2.imwrite(str(fdir / f"{b}_{q}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if f % 5 == 0:
                small = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (320, int(320 * H / W)))
                if prev is not None and (g := global_motion(prev, small)):
                    flow.append(g)
                prev = small
            if i % 100 == 0:
                ctx.progress(.97 * f / (dur * FPS), f"{f / FPS / 60:.1f} of {dur / 60:.1f} minutes")
        while cur < len(shots):
            acc.append(close_shot(cur))
            live, flow = [], []
            cur += 1
            if cur % block == 0 or cur == len(shots):
                ck.put((cur - 1) // block * block, acc)
                acc = []
    per_shot = [x for k in range(0, len(shots), block) for x in ck[k]]

    tracks = [{**t, "shot": si} for si, s in enumerate(per_shot) for t in s["tracks"]]
    apart = [(i, j) for i in range(len(tracks)) for j in range(max(0, i - 40), i)
             if tracks[i]["shot"] == tracks[j]["shot"] and min(tracks[i]["end"], tracks[j]["end"]) - max(tracks[i]["start"], tracks[j]["start"]) > .2]
    lab = identify(tracks, apart)
    screen = defaultdict(float)
    for t, l in zip(tracks, lab):
        screen[l] += t["end"] - t["start"]
    order = sorted((l for l in screen if l is not None), key=lambda l: -screen[l])
    rank = {l: n + 1 for n, l in enumerate(order)}  # P1 has the most screen time
    for t, l in zip(tracks, lab):
        t["face"] = rank.get(l)
        del t["emb"]
    for s, x in zip(shots, per_shot):
        s["camera"], s["size"] = x["camera"], shot_size(x["seen"]) if x["seen"] else None
    ctx.save("beats", bt)
    ctx.save("tracks", tracks)
    ctx.save("shots_info", [{"camera": s["camera"], "size": s["size"]} for s in shots])
    ck.finish()


def faces_at(tracks_by_shot, shot, t):
    """[(face id, box in 960-wide pixels)] visible at time t."""
    out = []
    for tr in tracks_by_shot.get(shot, []):
        b = min(tr["boxes"], key=lambda b: abs(b[0] - t * FPS))
        if tr["face"] and abs(b[0] - t * FPS) <= 8:
            out.append((tr["face"], b[1:]))
    return out
