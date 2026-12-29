"""Shots -> narrative scenes -> screenplay elements. Every element keeps the time range it was built from."""
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .llm import LLM, SLOTS, enum, obj

LANGS = {"en": "English", "ta": "Tamil", "hi": "Hindi", "te": "Telugu", "ml": "Malayalam", "kn": "Kannada", "bn": "Bengali", "mr": "Marathi",
         "gu": "Gujarati", "pa": "Punjabi", "ur": "Urdu", "ja": "Japanese", "ko": "Korean", "zh": "Mandarin", "yue": "Cantonese", "ar": "Arabic",
         "ru": "Russian", "fr": "French", "de": "German", "es": "Spanish", "it": "Italian", "pt": "Portuguese", "tr": "Turkish", "fa": "Persian",
         "he": "Hebrew", "el": "Greek", "th": "Thai", "vi": "Vietnamese", "id": "Indonesian", "pl": "Polish", "nl": "Dutch", "sv": "Swedish",
         "uk": "Ukrainian", "as": "Assamese", "or": "Odia", "ne": "Nepali", "si": "Sinhala", "la": "Latin"}

LOOK_PROMPT = """The first {k} picture(s) come from the end of one part of a film, the last {m} from what follows directly after a cut.
Reverse angles, close-ups and cutaways inside one room are the same place. Does the story move to a different place, or clearly to another time?"""


def appearance(ctx, vis):
    """Colour signature of each shot, to recognise a return to the same camera setup."""
    sig = {}
    for b in vis:
        im = cv2.imread(str(ctx.path("frames") / f"{b['i']}_0.jpg"))
        if im is not None:
            h = cv2.calcHist([cv2.cvtColor(im, cv2.COLOR_BGR2HSV)], [0, 1, 2], None, [12, 6, 6], [0, 180, 0, 256, 0, 256]).ravel()
            sig.setdefault(b["shot"], h / (h.sum() + 1e-9))
    return sig


def boundary_facts(shots, lines, sig):
    """For each shot: does a spoken line run across its opening cut, and does it look like one of the four shots before it?"""
    out, spans = [], [(u["start"], u["end"]) for u in lines]
    for s in shots:
        i, t = s["i"], s["start"]
        over = any(a < t - .35 and b > t + .35 for a, b in spans)
        same = any(j in sig and i in sig and float(np.minimum(sig[i], sig[j]).sum()) > .72 for j in range(max(0, i - 4), i))
        out.append({"over": over, "same": same})
    return out


def split_scenes(shots, facts, picks):
    """picks: {first shot: location}. Reject a boundary that contradicts the footage; always start at shot 0.
    facts["look"], when present, is the answer from comparing the pictures on both sides. It settles cuts under running
    speech, but a shot that matches an earlier camera setup is a return to the same scene whatever the answer."""
    keep = [0]
    for i in sorted(picks):
        if i <= 0 or i >= len(shots):
            continue
        soft = shots[i]["in"] in ("dissolve", "fade")
        look = facts[i].get("look")
        if soft and look is not False or not facts[i]["same"] and (look if look is not None else not facts[i]["over"]):
            keep.append(i)
    keep = sorted(set(keep))
    return [(a, b) for a, b in zip(keep, keep[1:] + [len(shots)])]


def vote(items):
    c = Counter()
    for v, w in items:
        if v and v != "UNKNOWN":
            c[v] += w
    return (c.most_common(1)[0][0], c.most_common(1)[0][1] / sum(c.values())) if c else (None, 0)


def words(s):
    return set(re.findall(r"\w+", s.lower())) - {"a", "the", "and", "is", "of", "in", "at", "to", "while", "with", "his", "her", "on"}


def repeats(text, earlier):
    w = words(text)
    return not w or any(len(w & e) / len(w | e) > .55 for e in earlier)


def pronouns(text, sex):
    """"{c1} opens the bag. {c1} smiles." -> "{c1} opens the bag. He smiles." Only where nobody else could be meant."""
    who = set(re.findall(r"\{c(\d+)\}", text))
    if len(who) != 1:
        return text
    c = int(who.pop())
    word = {"man": "He", "boy": "He", "woman": "She", "girl": "She"}.get(sex.get(c))
    start = text.index("}") + 1  # the first mention keeps the name
    return text[:start] + re.sub(r"(?<=[.!?] )\{c%d\}(?! ?')" % c, word, text[start:]) if word else text


def tokens(text, ids, face_char):
    """P3 -> {c12}. A label the model made up (not drawn on that frame) becomes 'someone'."""
    def f(m):
        n = int(m[1])
        return "{c%d}" % face_char[n] if n in ids and n in face_char else "someone"
    text = re.sub(r",? (?:with an? |expression |her |his )?(?:completely )?(?:neutral|calm)(?: facial)?(?: expression)?(?=[.,;]|$)", "", text)  # says nothing
    text = re.sub(r"(^|(?<=[.!?]) )the (?:camera|shot|scene|image|frame)\b[^.!?]*[.!?]?", "", text, flags=re.I)
    t = re.sub(r"([.!?] )someone\b", r"\1Someone", re.sub(r"\bP(\d+)\b", f, text))
    t = t.strip()
    return t and t[:1].upper() + t[1:] + ("" if t[-1:] in ".!?\"'" else ".")


def heading(sc):
    return " - ".join(x for x in (f"{sc['int_ext'] or 'INT./EXT.'} {sc['location'] or 'UNIDENTIFIED LOCATION'}", sc["tod"]) if x)


def look_across(ctx, llm, shots, vis, facts, picks, progress):
    """Settle the doubtful boundaries by looking at the frames on both sides of the cut."""
    frame = {}
    for b in vis:
        if not b.get("black"):
            frame.setdefault(b["shot"], b["i"])
    todo = [i for i in picks if i > 0 and facts[i]["over"]]  # the story saw everything in order; only a cut under running speech is doubtful
    def ask(i):
        before, after = [j for j in range(max(0, i - 3), i) if j in frame], [j for j in range(i, min(len(shots), i + 2)) if j in frame]
        ims = [cv2.imread(str(ctx.path("frames") / f"{frame[j]}_0.jpg")) for j in before + after]
        if not before or not after or any(im is None for im in ims):
            return None
        ims = [cv2.resize(im, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) for im in ims]
        r = llm.ask(LOOK_PROMPT.format(k=len(before), m=len(after)), obj(answer=enum("same", "different")), ims, max_tokens=20)
        return r and r["answer"] == "different"
    with ThreadPoolExecutor(SLOTS) as ex:
        for n, (i, r) in enumerate(zip(todo, ex.map(ask, todo)), 1):
            facts[i]["look"] = r
            progress(n / len(todo))


def element_of(lines, group, span, vis, people, introduced=None):
    """Lines of one passage -> action elements. Lines that start in the same beat share a paragraph; each lasts until the next one starts."""
    sex, by = {c: p.get("sex") for c, p in people.items()}, {}
    for l in lines:
        by.setdefault(l["beat"], []).append(l)
    out = []
    for n, (i, ls) in enumerate(sorted(by.items())):
        text = pronouns(" ".join(tokens(l["text"], [], {}) for l in ls), sex)
        new = []
        if introduced is not None:
            new = [c for c in dict.fromkeys(int(c) for c in re.findall(r"\{c(\d+)\}", text)) if c not in introduced]
            introduced.update(new)
            for c in new:  # described once, on first appearance
                if people.get(c, {}).get("look"):
                    text = text.replace("{c%d}" % c, "{c%d} (%s)" % (c, people[c]["look"]), 1)
        after = [j for j in by if j > i]
        end = vis[min(after)]["start"] if after else vis[span[-1]]["end"]
        out.append({"type": "action", "start": vis[i]["start"], "end": end, "text": text, "conf": .6,
                    "data": {"beat": i, "group": group, "intro": new, "talking": False, "seen": all(l["verdict"] == "yes" for l in ls),
                             "note": "; ".join(l["note"] for l in ls if l["note"])}})
    return out


def compose(ctx, shots, vis, lines, sounds, spans, picks, face_char, story, people={}):
    """Pure assembly: returns [(scene, [elements])]. story: what story.py wrote. people: {character: {"sex", "look"}}"""
    by_shot = defaultdict(list)
    for b in vis:
        by_shot[b["shot"]].append(b)
    spoken = Counter()
    for u in lines:
        spoken[u["lang"]] += u["end"] - u["start"]
    main = spoken.most_common(1)[0][0] if spoken else None
    out, introduced, prev = [], set(), None
    caught = defaultdict(list)
    for b in vis:
        caught[" ".join(sorted(words(b.get("on_screen_text") or "")))].append(b["start"])
    logo = {k for k, t in caught.items() if len(t) > 1 and t[-1] - t[0] > 30}  # the same text minutes apart is a channel's watermark
    told = defaultdict(list)
    for g, (written, span) in enumerate(zip(story["written"], story["groups"])):
        for e in element_of(written, g, span, vis, people, introduced):
            told[e["data"]["beat"]].append(e)
    kind = {vis[p["first"]]["shot"]: p["kind"] for p in story["parts"]}
    for n, (a, b) in enumerate(spans, 1):
        t0, t1 = shots[a]["start"], shots[b - 1]["end"]
        bs = [x for i in range(a, b) for x in by_shot[i]]
        ie, iec = vote([({"INT": "INT.", "EXT": "EXT."}.get(x.get("setting")), x["end"] - x["start"]) for x in bs])
        tod, todc = vote([(x.get("time_of_day"), x["end"] - x["start"]) for x in bs])
        loc = (picks.get(a, {}).get("location") or vote([(x.get("location", "").upper(), x["end"] - x["start"]) for x in bs])[0] or "").upper().strip(" .")
        loc = re.sub(r"^(INT|EXT)\b[./ ]*", "", loc)
        if not re.search(r"\w", loc) or loc in ("UNKNOWN", "UNKNOWN LOCATION"):
            loc = ""
        if prev and not tod and prev["location"] == loc:
            tod, todc = prev["tod"], .4
        us = [u for u in lines if t0 <= u["start"] < t1 or (n == 1 and u["start"] < t0) or (n == len(spans) and u["start"] >= t1)]
        note = {"imagined": " (IMAGINED)", "flashback": " (FLASHBACK)"}.get(kind.get(a), "")
        chars_in = sorted({face_char[f] for x in bs for f in x.get("ids", []) if f in face_char} | {c for x in bs for c in story["there"].get(str(x["i"]), [])})
        sc = {"n": n, "start": t0, "end": t1, "int_ext": ie, "location": loc, "tod": tod, "shots": [a, b], "chars": chars_in,
              "conf": round(float(.4 * iec + .3 * todc + .3 * bool(loc)), 3), "unknown": [k for k, v in (("INT/EXT", ie), ("location", loc), ("time of day", tod)) if not v]}
        els = [{"type": "heading", "start": t0, "end": shots[a]["end"], "text": heading(sc) + note, "conf": sc["conf"], "data": {"unknown": sc["unknown"]}}]
        if n == 1 and shots[a]["luma"] < 12:
            els.insert(0, {"type": "transition", "start": t0, "end": t0 + .5, "text": "FADE IN:", "conf": .8, "data": {}})
        elif n > 1 and shots[a]["in"] in ("dissolve", "fade"):
            out[-1][1].append({"type": "transition", "start": max(out[-1][0]["start"], t0 - 1), "end": t0,
                               "text": "DISSOLVE TO:" if shots[a]["in"] == "dissolve" else "FADE TO:", "conf": .8, "data": {}})

        recent, first = [], True
        for x in bs:
            if told[x["i"]]:
                here = [{**e, "end": min(e["end"], t1)} for e in told[x["i"]]]
                if first:
                    env = next((y["environment"].strip().rstrip(".") for y in bs if y.get("environment")), "")
                    if env:
                        env = env[:1].upper() + env[1:] + ". "
                        here[0] = {**here[0], "text": env + here[0]["text"], "data": {**here[0]["data"], "env": env}}
                    first = False
                els += here
            elif first and x.get("environment") and not any(told[y["i"]] for y in bs):  # an empty room still opens a scene
                els.append({"type": "action", "start": x["start"], "end": x["end"], "text": x["environment"].strip().rstrip(".").capitalize() + ".", "conf": .6,
                            "data": {"beat": x["i"], "intro": [], "talking": False}})
                first = False
            txt = re.sub(r"\bP\d+\b[, ]*", "", x.get("on_screen_text") or "").strip()
            if len(txt) > 2 and (x.get("text_kind") == "title" or x.get("text_kind") == "sign" and len(txt.split()) > 1) and " ".join(sorted(words(txt))) not in logo and not repeats(txt, recent[-6:]):
                els.append({"type": "super", "start": x["start"], "end": x["end"], "text": ("TITLE: " if x["text_kind"] == "title" else "ON SCREEN: ") + f'"{txt}"',
                            "conf": .55, "data": {"beat": x["i"]}})
                recent.append(words(txt))

        heard = {}
        for w in sounds:
            if w["end"] <= t0 or w["start"] >= t1:
                continue
            for fx, p in w["fx"].items():
                at = max(t0, w["start"])
                if p > .5 and at - heard.get(fx, -99) > 20:
                    els.append({"type": "sound", "start": at, "end": min(t1, w["end"]), "text": f"SOUND: {fx}.", "conf": round(p, 3), "data": {}})
                if p > .35:
                    heard[fx] = at

        for u in us:
            ws = [w for w in sounds if w["start"] < u["end"] and w["end"] > u["start"]]
            song = bool(ws) and all(w.get("song") for w in ws)
            paren = [p for p in ("singing" if song else None, f"in {LANGS.get(u['lang'], u['lang'])}" if u["lang"] != main and u["lang_p"] > .6 else None,
                                 "overlapping" if u.get("overlap") else None,
                                 {"whispering": "whispering", "shout": "shouting", "yell": "shouting"}.get(next((w["voice"] for w in ws if w["voice"]), None))) if p]
            here = u["char"] in chars_in
            has_face = u["char"] in face_char.values()
            ext = None if u["seen"] or not has_face else "O.S." if here and not on_camera(u, vis, face_char) else None if here else "V.O."
            els.append({"type": "dialogue", "start": u["start"], "end": u["end"], "char": u["char"], "lang": u["lang"], "native": u["native"],
                        "roman": u["roman"], "paren": "; ".join(paren) or None, "ext": ext, "conf": .5,
                        "data": {"words": u["words"], "seg": u["seg"], "lang_p": u["lang_p"], "roman_conf": u["roman_conf"], "who_conf": u["who_conf"],
                                 "seen": u["seen"], "engine": u["engine"], "song": song, "overlap": bool(u.get("overlap"))}})
        rank = {"transition": 0, "heading": 1, "action": 2, "super": 3, "sound": 4, "dialogue": 5}
        lead = [e for e in els if e["type"] in ("heading", "transition")]
        body = sorted((e for e in els if e not in lead), key=lambda e: (round(e["start"], 2), rank[e["type"]]))
        out.append((sc, lead + body))
        prev = sc
    if out and shots[-1]["luma"] < 12:
        out[-1][1].append({"type": "transition", "start": shots[-1]["start"], "end": shots[-1]["end"], "text": "FADE OUT.", "conf": .8, "data": {}})
    return out


def on_camera(u, vis, face_char):
    """In shot, or possibly in shot: somebody without a recognised face (seen from behind, too dark) may well be the speaker."""
    return any(b["start"] < u["end"] and b["end"] > u["start"] and (any(face_char.get(i) == u["char"] for i in b.get("ids", []))
               or any(p["label"] not in {f"P{i}" for i in b.get("ids", [])} for p in b.get("people", []))) for b in vis)


def stage(ctx):
    shots, vis, lines, sounds = ctx.load("shots"), ctx.load("vision"), ctx.load("lines"), ctx.load("sounds")
    ids = ctx.load("char_ids")
    face_char = {int(k[1:]): v for k, v in ids.items() if k[0] == "f"}
    facts = boundary_facts(shots, lines, appearance(ctx, vis))
    story = ctx.load("story")
    picks = {vis[p["first"]]["shot"]: {"location": p["place"]} for p in story["parts"]} or {0: {"location": ""}}
    for p, q in zip(story["parts"], story["parts"][1:]):
        if p["kind"] != q["kind"]:  # into or out of something imagined or past: always a new scene
            facts[vis[q["first"]]["shot"]].update(over=False, same=False)
    with LLM(ctx) as llm:
        look_across(ctx, llm, shots, vis, facts, picks, lambda f: ctx.progress(.95 * f, "Checking scene breaks against the picture"))
    spans = split_scenes(shots, facts, picks)
    people = {r["id"]: json.loads(r["data"]) for r in ctx.db.execute("SELECT id,data FROM characters WHERE movie_id=?", (ctx.id,))}
    result = compose(ctx, shots, vis, lines, sounds, spans, picks, face_char, story, people)
    c = ctx.db
    c.execute("BEGIN")
    c.execute("DELETE FROM elements WHERE movie_id=?", (ctx.id,))
    c.execute("DELETE FROM scenes WHERE movie_id=?", (ctx.id,))
    o = 0
    for sc, els in result:
        sid = c.execute('INSERT INTO scenes(movie_id,n,start,"end",data) VALUES(?,?,?,?,?)', (ctx.id, sc["n"], sc["start"], sc["end"], json.dumps(sc))).lastrowid
        for e in els:
            o += 1
            c.execute('INSERT INTO elements(movie_id,scene_id,ord,type,start,"end",char_id,lang,native,roman,text,paren,ext,confidence,data) '
                      "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (ctx.id, sid, o, e["type"], e["start"], e["end"], e.get("char"), e.get("lang"), e.get("native"), e.get("roman"), e.get("text"),
                       e.get("paren"), e.get("ext"), e["conf"], json.dumps(e["data"], ensure_ascii=False, default=float)))
    c.execute("COMMIT")
