"""Four independent passes, one per kind of claim: what was said, how it is spelled, who said it, what was seen.
Scores land in data.checks; the weakest one decides the element's confidence, and anything weak goes to review."""
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher

import numpy as np

from .core import row
from .llm import LLM, SLOTS, STR, enum, obj
from .media import SR, audio, clip
from .romanize import by_uroman, is_latin
from .vision import load_beat, people_text

REVIEW = .6


def skeleton(s):
    """Consonant outline of romanized text: spelling and vowel-length differences vanish, different words do not."""
    s = re.sub(r"[^a-z]", "", s.lower())
    for a, b in (("th", "t"), ("dh", "d"), ("bh", "b"), ("kh", "k"), ("gh", "g"), ("ph", "p"), ("zh", "l"), ("sh", "s"), ("ch", "c"), ("ck", "k"), ("w", "v"), ("q", "k")):
        s = s.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", re.sub("[aeiouyh]", "", s))


def similar(a, b):
    x, y = skeleton(a), skeleton(b)
    if not x and not y:
        return SequenceMatcher(None, a.lower(), b.lower()).ratio()
    return SequenceMatcher(None, x, y, autojunk=False).ratio()


def speech_score(words, agreement):
    p = float(np.mean([w["p"] for w in words])) if words else 0
    return p if agreement is None else .45 * p + .55 * agreement


def roman_score(native, roman, conf):
    """No native letters may survive, and an unrelated romanizer must agree on the consonants (a translation never would)."""
    if any(c.isalpha() and not is_latin(c) for c in roman):
        return .1, "native letters left in the line"
    if is_latin(native):
        return 1.0, ""
    s = similar(by_uroman(native)[0], roman)
    if s < .45:
        return min(conf, s), "a second romanizer reads this very differently"
    return min(1, .5 * conf + .5 * min(1, s + .2)), ""


VIS = obj(verdict=enum("supported", "partly", "contradicted"), problem=STR)
VIS_PROMPT = """These frames are in time order from one film shot. {labels}
Check this description against them, statement by statement: "{text}"
"supported": every statement is visible. "partly": something is not visible or uncertain. "contradicted": something is plainly wrong.
problem: name the unsupported words in under 15 words, or leave empty."""


def stage(ctx):
    els = [row(r, "data") for r in ctx.db.execute("SELECT * FROM elements WHERE movie_id=? AND status!='user_verified' ORDER BY ord", (ctx.id,))]
    talk = [e for e in els if e["type"] == "dialogue"]
    seen = [e for e in els if e["type"] in ("action", "super") and "beat" in e["data"]]
    transcript, pcm = ctx.load("transcript"), audio(ctx)
    checks, notes = defaultdict(dict), defaultdict(list)

    # 1. Speech. Indic lines were already heard twice (Hima and Whisper). Others are decoded again with a different window.
    ck = ctx.checkpoint("verify_speech")
    by_seg = defaultdict(list)
    for e in talk:
        by_seg[e["data"]["seg"]].append(e)
    again = [s for s in by_seg if transcript[s]["alt"] is None and s not in ck]
    if again:
        from .speech import second_listen, whisper
        model = whisper()
        for i, s in enumerate(again):
            g = transcript[s]
            ck.put(s, second_listen(model, clip(pcm, g["start"] - .35, g["end"] + .35), g["lang"]))
            ctx.progress(.4 * (i + 1) / len(again), "Second listen")
        del model
    for s, group in by_seg.items():
        g = transcript[s]
        full = " ".join(w["n"] for w in g["words"])
        other = g["alt"] if g["alt"] is not None else ck[s]
        latin = lambda t: t if is_latin(t) else by_uroman(t)[0]
        agree = similar(latin(full), latin(other)) if other else 0
        for e in group:
            checks[e["id"]]["speech"] = speech_score(e["data"]["words"], agree)
            if agree < .5:
                notes[e["id"]].append("Two listens disagree. The other heard: " + other[:160])
            checks[e["id"]]["language"] = max(e["data"]["lang_p"], .3)

    # 2. Romanization and 3. speaker
    for e in talk:
        s, note = roman_score(e["native"], e["roman"], e["data"]["roman_conf"])
        checks[e["id"]]["romanization"] = s
        if note:
            notes[e["id"]].append("Romanization: " + note)
        checks[e["id"]]["speaker"] = e["data"]["who_conf"]
        if e["char_id"] is None:
            notes[e["id"]].append("Speaker unknown")
        elif not e["data"]["seen"]:
            notes[e["id"]].append("Speaker identified by voice only; their lips are not visible")

    # 4. Picture, asked as a yes/no question separate from the pass that wrote the description
    ck2 = ctx.checkpoint("verify_vision")
    for e in seen:  # the action was checked claim by claim while it was written
        if "seen" in e["data"] and e["id"] not in ck2:
            ck2.put(e["id"], {"verdict": "supported" if e["data"]["seen"] else "partly", "problem": e["data"]["note"]})
    todo = [e for e in seen if e["id"] not in ck2]
    if todo:
        vis, by_shot = {b["i"]: b for b in ctx.load("vision")}, defaultdict(list)
        for t in ctx.load("tracks"):
            by_shot[t["shot"]].append(t)
        faces = {v: int(k[1:]) for k, v in ctx.load("char_ids").items() if k[0] == "f"}

        def check(e):
            ims, ids = load_beat(ctx, vis[e["data"]["beat"]], by_shot)
            text = re.sub(r"\{c(\d+)\}", lambda m: f"P{faces.get(int(m[1]), '?')}", e["text"])
            return llm.ask(VIS_PROMPT.format(labels=people_text(ids)[0], text=text), VIS, ims, max_tokens=80)
        with LLM(ctx) as llm, ThreadPoolExecutor(SLOTS) as ex:
            jobs = {ex.submit(check, e): e["id"] for e in todo}
            for i, j in enumerate(as_completed(jobs)):
                ck2.put(jobs[j], j.result() or {"verdict": "partly", "problem": "could not be checked"})
                ctx.progress(.4 + .58 * (i + 1) / len(todo), "Second look")
    for e in seen:
        r = ck2[e["id"]]
        checks[e["id"]]["picture"] = {"supported": .9, "partly": .5, "contradicted": .15}[r["verdict"]]
        if r["verdict"] != "supported" and r["problem"]:
            notes[e["id"]].append("Picture check: " + r["problem"])

    for e in els:
        c = checks.get(e["id"]) or {"source": e["confidence"]}
        if e["type"] == "heading" and e["data"].get("unknown"):
            notes[e["id"]].append("Not visible in the footage: " + ", ".join(e["data"]["unknown"]))
        conf = min(c.values())
        d = {**e["data"], "checks": {k: round(float(v), 2) for k, v in c.items()}, "notes": notes[e["id"]]}
        ctx.db.execute("UPDATE elements SET confidence=?, status=?, data=? WHERE id=? AND status!='user_verified'",
                       (round(float(conf), 3), "auto_verified" if conf >= REVIEW else "needs_review", json.dumps(d, ensure_ascii=False, default=float), e["id"]))
    ck.finish()
    ck2.finish()
