"""The vision model looks at each beat. Faces carry drawn labels (P1, P2...), so its text says "P1 opens the door" and the
name behind P1 can change later without touching the description."""
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2

from .faces import faces_at
from .llm import LLM, SLOTS, STR, arr, enum, obj

# Order matters: the model writes these in turn, so it settles who is in the picture before it describes what they do
SCHEMA = obj(
    people=arr(obj(label=STR, look=STR), 5), setting=enum("INT", "EXT", "UNKNOWN"), location=STR, time_of_day=enum("DAY", "NIGHT", "DAWN", "DUSK", "UNKNOWN"),
    environment=STR, action=STR, talking_only={"type": "boolean"}, on_screen_text=STR, text_kind=enum("none", "title", "credits", "sign", "subtitle", "watermark"),
    shot_size=enum("ECU", "CU", "MCU", "MS", "MLS", "LS", "ELS", "INSERT"), objects=arr(STR, 5))

PROMPT = """These {n} frame(s) are in time order and cover {d:.1f} seconds of one shot in a film. {labels}
Fill in the JSON for a screenplay. Report only what is visible. Do not guess names, relationships, motives, thoughts or speech.
- people: for each clearly visible person, label (P-number, or "" if no box) and look: sex, approximate age, clothing, under 10 words.
- setting: INT inside, EXT outside, UNKNOWN if it cannot be seen.
- location: 1 to 4 plain words, such as "KITCHEN" or "VILLAGE ROAD". Empty if it cannot be seen.
- time_of_day: judge from light in the picture. UNKNOWN if unclear.
- environment: up to 12 words on the place itself: furniture, weather, light, crowd. No people.
- action: what physically happens, one or two short present-tense sentences, 35 words at most: movements, gestures, entrances, exits,
  strong visible emotions. Leave out neutral expressions, standing still, clothing and anything listed under environment.
  Write people as {who}. Do not describe the camera, the image or the labels.
- talking_only: true if people merely talk, listen or hold still.
- on_screen_text: titles, captions, signs or credits belonging to the film itself, copied exactly, else empty. text_kind says what it is.
- objects: up to 5 distinctive props."""


def draw(im, faces):
    im = im.copy()
    for fid, (x, y, w, h) in faces:
        x, y, w, h = int(x), int(y), int(w), int(h)
        cv2.rectangle(im, (x, y), (x + w, y + h), (0, 255, 255), 1)
        t = f"P{fid}"
        (tw, th), _ = cv2.getTextSize(t, 0, .7, 2)
        top = max(th + 6, y)
        cv2.rectangle(im, (x, top - th - 6), (x + tw + 6, top), (0, 255, 255), -1)
        cv2.putText(im, t, (x + 3, top - 4), 0, .7, (0, 0, 0), 2, cv2.LINE_AA)
    return im


def load_beat(ctx, b, by_shot, labels=True):
    ims, seen = [], []
    for q, t in enumerate(b["times"]):
        im = cv2.imread(str(ctx.path("frames") / f"{b['i']}_{q}.jpg"))
        if im is None:
            continue
        fs = faces_at(by_shot, b["shot"], t)
        seen += [f for f, _ in fs]
        ims.append(cv2.resize(draw(im, fs) if labels else im, None, fx=2 / 3, fy=2 / 3, interpolation=cv2.INTER_AREA))
    return ims, sorted(set(seen))


def people_text(ids):
    if not ids:
        return "No face was recognised.", 'a plain description such as "a man in a turban"'
    names = ", ".join(f"P{i}" for i in ids)
    return f"Yellow boxes with the labels {names} were drawn over recognised faces afterwards. They are not part of the film: never report them as text.", f'their label, exactly {names}, never "a man" or "a woman" for somebody who has a box. Only people without a box get a plain description such as "a man in a turban"'


def describe(llm, ctx, b, by_shot):
    ims, ids = load_beat(ctx, b, by_shot)
    if not ims or max(im.mean() for im in ims) < 6:
        return {"black": True, "ids": []}
    labels, who = people_text(ids)
    r = llm.ask(PROMPT.format(n=len(ims), d=b["end"] - b["start"], labels=labels, who=who), SCHEMA, ims)
    if r and not re.sub(r"\bP\d+\b|[\W_]", "", r["on_screen_text"]):
        r["on_screen_text"], r["text_kind"] = "", "none"
    return {**(r or {"failed": True}), "ids": ids}


def stage(ctx):
    bt, tracks = ctx.load("beats"), ctx.load("tracks")
    by_shot = defaultdict(list)
    for t in tracks:
        by_shot[t["shot"]].append(t)
    ck = ctx.checkpoint("vision")
    todo = [b for b in bt if b["i"] not in ck]
    if todo:
        with LLM(ctx) as llm, ThreadPoolExecutor(SLOTS) as ex:
            jobs = {ex.submit(describe, llm, ctx, b, by_shot): b["i"] for b in todo}
            try:
                for j in as_completed(jobs):
                    ck.put(jobs[j], j.result())
                    ctx.progress(len(ck.done) / len(bt), f"{len(ck.done):,} of {len(bt):,} beats")
            except BaseException:
                ex.shutdown(wait=False, cancel_futures=True)
                raise
    ctx.save("vision", [{**b, **ck[b["i"]]} for b in bt])
    ck.finish()
