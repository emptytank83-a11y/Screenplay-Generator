"""Shots -> narrative scenes -> screenplay elements. Every element keeps the time range it was built from."""
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .llm import LLM, SLOTS, STR, arr, enum, obj

LANGS = {"en": "English", "ta": "Tamil", "hi": "Hindi", "te": "Telugu", "ml": "Malayalam", "kn": "Kannada", "bn": "Bengali", "mr": "Marathi",
         "gu": "Gujarati", "pa": "Punjabi", "ur": "Urdu", "ja": "Japanese", "ko": "Korean", "zh": "Mandarin", "yue": "Cantonese", "ar": "Arabic",
         "ru": "Russian", "fr": "French", "de": "German", "es": "Spanish", "it": "Italian", "pt": "Portuguese", "tr": "Turkish", "fa": "Persian",
         "he": "Hebrew", "el": "Greek", "th": "Thai", "vi": "Vietnamese", "id": "Indonesian", "pl": "Polish", "nl": "Dutch", "sv": "Swedish",
         "uk": "Ukrainian", "as": "Assamese", "or": "Odia", "ne": "Nepali", "si": "Sinhala", "la": "Latin"}

SCENE_PROMPT = """You are breaking a film into narrative scenes. A new scene starts when the story moves to another place or jumps in time.
A cut between people talking in the same place is NOT a new scene. Shots marked (same) look like recent shots; shots marked (speech runs over) share
one line of dialogue with the shot before. Descriptions come from a small vision model and may name the same room differently: use judgement.
{context}
Shots {a} to {b}:
{lines}

Go through every shot from {a} to {b} in order. place: 1 to 4 words in English, specific but only what the shots show, and identical wording
for every shot in the same place. new_scene: true where the place or time changes from the shot before."""

LOOK_PROMPT = """The first {k} picture(s) come from the end of one part of a film, the last {m} from what follows directly after a cut.
Reverse angles, close-ups and cutaways inside one room are the same place. Does the story move to a different place, or clearly to another time?"""


EDIT_PROMPT = """You edit the action lines of a screenplay scene. Each line below was written from a different camera shot by somebody who had not
read the others, so they say the same things again and again. Go through the lines in order. For each, give text: only what is NEW and VISIBLE.
Keep: movements, gestures, objects picked up, handed over, opened or shown, entrances, exits, strong emotions on a face.
Cut: people who stand, sit, face or look at each other, talk, listen or are in conversation, once an earlier line has placed them there. Cut clothes,
looks and furniture. When nothing is left, text is "".
Line {first} opens the scene: keep who is there and where they are.
Write people by their P-label. If a line says "a man" or "a woman" and exactly one labelled person listed for that line fits, use the label.
Never add anything the line does not say, and never guess what people think or feel.
Already in the scene: {before}
{lines}"""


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


FREE = set("he she they him them it its their someone who then as with from into onto up down for by an be are was one other another man woman".split())


def faithful(new, old):
    """An edited line may drop, shorten and use labels, but every word that carries meaning must come from the original."""
    src = {w[:4] for w in re.findall(r"[a-z]+", old.lower())}
    said = re.findall(r"[a-z]+", re.sub(r"\bP\d+\b", "", new).lower())
    return all(w in FREE or len(w) < 3 or w[:4] in src for w in words(" ".join(said)))


def edit(llm, vis, spans, progress=lambda f: None):
    """{beat: action line} with everything the scene has already said taken out."""
    out, step = {}, 16
    for n, (a, b) in enumerate(spans):
        bs, kept = [x for x in vis if a <= x["shot"] < b and (x.get("action") or "").strip()], []
        for c in range(0, len(bs), step):
            part = bs[c:c + step]
            who = lambda x: "; ".join(f"{p['label']} = {p['look']}" for p in x.get("people", []) if re.fullmatch(r"P\d+", p["label"]) and int(p["label"][1:]) in x["ids"])
            r = llm.ask(EDIT_PROMPT.format(first=bs[0]["i"], before=" ".join(kept[-6:]) or "nothing yet",
                                           lines="\n".join(f"[{x['i']}] ({who(x) or 'nobody labelled'}) {x['action'].strip()}" for x in part)),
                        obj(lines=arr(obj(line={"type": "integer"}, text=STR), len(part))), max_tokens=1800) or {"lines": []}
            got = {l["line"]: l["text"].strip() for l in r["lines"]}
            for x in part:
                t = got.get(x["i"], x["action"])
                if not faithful(t, x["action"]) or {int(p) for p in re.findall(r"\bP(\d+)\b", t)} - set(x["ids"]) or not t and x is bs[0]:
                    t = x["action"]
                out[x["i"]] = t
                if t:
                    kept.append(t)
        progress((n + 1) / len(spans))
    return out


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
    """Settle every proposed boundary by looking at the frames on both sides of the cut."""
    frame = {}
    for b in vis:
        if not b.get("black"):
            frame.setdefault(b["shot"], b["i"])
    todo = [i for i in picks if i > 0]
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


def scene_picks(llm, shots, vis, facts, progress):
    by = defaultdict(list)
    for b in vis:
        by[b["shot"]].append(b)
    def line(i):
        bs = by[i]
        loc, _ = vote([(f"{b.get('setting', '')} {b.get('location', '')}".strip().upper(), b["end"] - b["start"]) for b in bs])
        tod, _ = vote([(b.get("time_of_day"), 1) for b in bs])
        who = sorted({f"P{x}" for b in bs for x in b.get("ids", [])})
        marks = " (same)" * facts[i]["same"] + " (speech runs over)" * facts[i]["over"] + (f" ({shots[i]['in']})" if shots[i]["in"] in ("dissolve", "fade") else "")
        act = "black screen" if all(b.get("black") for b in bs) else (bs[0].get("action") or "")[:110]
        return f"#{i} {shots[i]['end'] - shots[i]['start']:.0f}s{marks} | {loc or '?'} | {tod or '?'} | {','.join(who) or '-'} | {act}"
    schema = lambda k: obj(shots={**arr(obj(shot={"type": "integer"}, place=STR, new_scene={"type": "boolean"}), k), "minItems": k})
    picks, places, a, n, step = {}, [], 0, len(shots), 40
    while a < n:
        b = min(n, a + step)
        ctxt = "Places seen so far: " + "; ".join(dict.fromkeys(places[-25:])) if places else "This is the start of the film."
        r = llm.ask(SCENE_PROMPT.format(a=a, b=b - 1, context=ctxt, lines="\n".join(line(i) for i in range(a, b))), schema(b - a), max_tokens=3000) or {"shots": []}
        got, before = {}, None
        for s in r["shots"]:
            if a <= s["shot"] < b and (s["shot"] == a or s["new_scene"] or s["place"].upper() != before):
                got[s["shot"]] = {"location": s["place"]}
            before = s["place"].upper()
        got.setdefault(a, {"location": ""})
        for i, s in got.items():
            picks[i] = s
            if s["location"]:
                places.append(s["location"].upper())
        last = max(got)
        a = b if b == n or last == a else last  # re-read the unfinished last scene together with what follows
        progress(a / n)
    return picks


def compose(ctx, shots, vis, lines, sounds, spans, picks, face_char, people={}):
    """Pure assembly: returns [(scene, [elements])]. people: {character: {"sex", "look"}}"""
    sex = {c: p.get("sex") for c, p in people.items()}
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
        lens = [shots[i]["end"] - shots[i]["start"] for i in range(a, b)]
        montage = len(lens) >= 6 and np.mean(lens) < 3.5 and sum(u["end"] - u["start"] for u in us) < .15 * (t1 - t0) \
            and len({x.get("location", "").upper() for x in bs}) >= 4
        chars_in = sorted({face_char[f] for x in bs for f in x.get("ids", []) if f in face_char})
        sc = {"n": n, "start": t0, "end": t1, "int_ext": ie, "location": loc, "tod": tod, "shots": [a, b], "chars": chars_in,
              "montage": bool(montage), "conf": round(float(.4 * iec + .3 * todc + .3 * bool(loc)), 3), "unknown": [k for k, v in (("INT/EXT", ie), ("location", loc), ("time of day", tod)) if not v]}
        els = [{"type": "heading", "start": t0, "end": shots[a]["end"], "text": heading(sc) + (" (MONTAGE)" if montage else ""), "conf": sc["conf"], "data": {"unknown": sc["unknown"]}}]
        if n == 1 and shots[a]["luma"] < 12:
            els.insert(0, {"type": "transition", "start": t0, "end": t0 + .5, "text": "FADE IN:", "conf": .8, "data": {}})
        elif n > 1 and shots[a]["in"] in ("dissolve", "fade"):
            out[-1][1].append({"type": "transition", "start": max(out[-1][0]["start"], t0 - 1), "end": t0,
                               "text": "DISSOLVE TO:" if shots[a]["in"] == "dissolve" else "FADE TO:", "conf": .8, "data": {}})

        recent, first = [], True
        for x in bs:
            act = (x.get("action") or "").strip()
            ids = [i for i in x.get("ids", [])]
            fresh = {i for i in ids if i in face_char and face_char[i] not in introduced}
            bridged = any(u["start"] < x["start"] + .2 and u["end"] > x["end"] - .2 for u in us)
            if first and not act and x.get("environment"):  # an empty room still opens a scene
                els.append({"type": "action", "start": x["start"], "end": x["end"], "text": x["environment"].strip().rstrip(".").capitalize() + ".", "conf": .6,
                            "data": {"beat": x["i"], "intro": [], "talking": False}})
                first = False
            elif act and (first or montage or fresh or not (x.get("talking_only") or bridged)) and (first or not repeats(act, recent[-8:])):
                text = tokens(act, ids, face_char)
                if not text:
                    continue
                if first and x.get("environment"):
                    env = x["environment"].strip().rstrip(".")
                    text = tokens(env[:1].upper() + env[1:], ids, face_char) + " " + text
                new = [c for c in dict.fromkeys(int(c) for c in re.findall(r"\{c(\d+)\}", text)) if c not in introduced]
                introduced.update(new)
                text = pronouns(text, sex)
                for c in new:  # described once, on first appearance
                    if people.get(c, {}).get("look"):
                        text = text.replace("{c%d}" % c, "{c%d} (%s)" % (c, people[c]["look"]), 1)
                els.append({"type": "action", "start": x["start"], "end": x["end"], "text": text, "conf": .6,
                            "data": {"beat": x["i"], "intro": new, "talking": bool(x.get("talking_only"))}})
                first = False
                recent.append(words(act))
            txt = re.sub(r"\bP\d+\b[, ]*", "", x.get("on_screen_text") or "").strip()
            if len(txt) > 2 and x.get("text_kind") in ("title", "sign") and " ".join(sorted(words(txt))) not in logo and not repeats(txt, recent[-6:]):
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
    with LLM(ctx) as llm:
        picks = scene_picks(llm, shots, vis, facts, lambda f: ctx.progress(.6 * f, "Grouping shots into scenes"))
        look_across(ctx, llm, shots, vis, facts, picks, lambda f: ctx.progress(.6 + .2 * f, "Checking scene breaks against the picture"))
        spans = split_scenes(shots, facts, picks)
        new = edit(llm, vis, spans, lambda f: ctx.progress(.8 + .18 * f, "Removing repeated description"))
    people = {r["id"]: json.loads(r["data"]) for r in ctx.db.execute("SELECT id,data FROM characters WHERE movie_id=?", (ctx.id,))}
    result = compose(ctx, shots, [{**b, "action": new.get(b["i"], b.get("action"))} for b in vis], lines, sounds, spans, picks, face_char, people)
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
