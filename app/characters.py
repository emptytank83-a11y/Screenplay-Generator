"""One registry of people for the whole film: faces joined to voices by lip movement, named only on evidence."""
import json
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher

import cv2

from .faces import FPS
from .llm import LLM, STR, arr, enum, obj


def lips(utt, tracks):
    """[(face, score)] of the visible faces while a line is spoken, best first. Score > 0: the lips match the sound."""
    a, b = utt["start"] * FPS, utt["end"] * FPS
    best = {}
    for t in tracks:
        if t["face"] and t["start"] < utt["end"] and t["end"] > utt["start"]:
            v = [s for f, s in t["talk"] if a <= f <= b]
            if len(v) >= max(4, .3 * (b - a)):
                s = sum(v) / len(v) * min(1, len(v) / (b - a + 1))
                best[t["face"]] = max(s, best.get(t["face"], -9))
    return sorted(best.items(), key=lambda q: -q[1])


def link_voices(utts):
    """voice id -> face id, when most of that voice's lip evidence points at one face."""
    votes = defaultdict(Counter)
    for u in utts:
        if u["spk"] is not None and u["lips"] and u["lips"][0][1] > 0:
            votes[u["spk"]][u["lips"][0][0]] += min(2, u["lips"][0][1]) * (u["end"] - u["start"])
    out = {}
    for spk, c in votes.items():
        (face, top), tot = c.most_common(1)[0], sum(c.values())
        if top >= 1 and top / tot >= .55:
            out[spk] = (face, round(top / tot, 3))
    return out


def attribute(utts, voice_face):
    """Give each line a character key ('f', face) or ('v', voice), how sure we are, and whether lips confirmed it."""
    for u in utts:
        top = u["lips"][0] if u["lips"] else None
        second = u["lips"][1][1] if len(u["lips"]) > 1 else -9
        vf = voice_face.get(u["spk"])
        vc = u.get("spk_conf") if u.get("spk_conf") is not None else .5
        if top and top[1] > .4 and top[1] - second > .4 or top and top[1] > 0 and vf and vf[0] == top[0]:
            u["who"], u["seen"] = ("f", top[0]), True
            u["who_conf"] = .95 if vf and vf[0] == top[0] else .7 if not vf else .5  # .5: the voice usually belongs to someone else
        elif vf:
            u["who"], u["seen"], u["who_conf"] = ("f", vf[0]), False, round(.35 + .5 * vc * vf[1], 3)
        elif u["spk"] is not None:
            u["who"], u["seen"], u["who_conf"] = ("v", u["spk"]), False, round(.3 + .4 * vc, 3)
        else:
            u["who"], u["seen"], u["who_conf"] = None, False, .1


def supported(name, line):
    """The proposed name must really be spoken in the quoted line."""
    n = re.sub(r"[^a-z ]", "", name.lower()).split()
    w = re.sub(r"[^a-z ]", " ", line.lower()).split()
    return bool(n) and any(SequenceMatcher(None, n[-1], x).ratio() >= .8 or SequenceMatcher(None, n[0], x).ratio() >= .8 for x in w if len(x) > 2)


NAME_PROMPT = """Dialogue from a film. Every line shows [line number] SPEAKER: words. Dialogue may be in any language, written in Latin letters.
Find where a SPEAKER's own proper name is revealed:
- "self": the speaker states their own name in that line.
- "letter": the speaker reads aloud a letter or message written to them, and it greets them by name ("My dear Meera, I hope...").
- "addressed": somebody else calls them by name. "label" is the person being spoken to, normally whoever speaks right before or after.
Only proper names of people (Meera, Mr. Dyle). Never kinship words, titles alone, pronouns, or people who are only talked about.
Return an empty list when unsure.

{lines}"""


def find_names(llm, lines, credits, progress):
    """{key: [(name, score, line)]}. lines: [(key label, roman text, element time)]"""
    votes = defaultdict(lambda: defaultdict(lambda: [0, []]))
    labels = {l for l, _, _ in lines}
    schema = obj(names=arr(obj(label=STR, name=STR, line={"type": "integer"}, how=enum("self", "letter", "addressed")), 12))
    step = 60
    for a in range(0, len(lines), step - 10):
        part = lines[a:a + step]
        r = llm.ask(NAME_PROMPT.format(lines="\n".join(f"[{a + i}] {l}: {t}" for i, (l, t, _) in enumerate(part))), schema, max_tokens=900)
        for n in (r or {}).get("names", []):
            i = n["line"]
            if n["how"] == "letter" and n["label"] not in labels and a <= i < a + len(part):
                n["label"] = lines[i][0]  # the reader of the line, whatever the model wrote in this field
            if not (a <= i < a + len(part)) or n["label"] not in labels or len(n["name"]) < 2 or not supported(n["name"], lines[i][1]):
                continue
            own = n["how"] in ("self", "letter")
            if own != (lines[i][0] == n["label"]):
                continue  # you do not address yourself, and only you introduce yourself or read your own letter
            v = votes[n["label"]][n["name"].strip().upper()]
            if i not in v[1]:
                v[0] += 2 if own else 1
                v[1].append(i)
        progress(min(1, (a + step) / max(1, len(lines))))
    out = {}
    for label, names in votes.items():
        for name, (score, where) in names.items():
            if any(SequenceMatcher(None, name.lower(), w.lower()).ratio() > .85 for w in credits):
                names[name][0] += 1
        name, (score, where) = max(names.items(), key=lambda q: q[1][0])
        if score >= 2:
            out[label] = (name, score, where)
    taken = {}
    for label, (name, score, where) in sorted(out.items(), key=lambda q: -q[1][1]):
        taken.setdefault(name, label)  # one name, one person: strongest evidence wins
    return {l: v for l, v in out.items() if taken[v[0]] == l}


def number(people):
    """MAN 1, WOMAN 1, MAN 2... for people whose name the film never gives, counted in order of first appearance.
    people: [(key, sex or "voice", first time)]"""
    count, out = Counter(), {}
    for k, sex, _ in sorted(people, key=lambda p: p[2]):
        word = {"man": "MAN", "woman": "WOMAN", "boy": "BOY", "girl": "GIRL", "voice": "VOICE"}.get(sex, "PERSON")
        count[word] += 1
        out[k] = f"{word} {count[word]}"
    return out


def sex_of(look):
    m = re.search(r"\b(woman|female|girl|lady|man|male|boy)\b", look.lower())
    return m and ("f" if m[1] in ("woman", "female", "girl", "lady") else "m")


def unique(name, used):
    base, k = name, 2
    while name in used:
        name, k = f"{base} #{k}", k + 1
    used.add(name)
    return name


def stage(ctx):
    utts, tracks, vis = ctx.load("dialogue"), ctx.load("tracks"), ctx.load("vision")
    j = 0
    for u in utts:
        while j < len(tracks) and tracks[j]["end"] < u["start"] - 120:
            j += 1
        near = []
        for t in tracks[j:]:
            if t["start"] > u["end"] + 1:
                break
            near.append(t)
        u["lips"] = lips(u, near)
    vf = link_voices(utts)
    attribute(utts, vf)

    screen, best, looks = Counter(), {}, defaultdict(list)
    for t in tracks:
        if t["face"]:
            screen[t["face"]] += t["end"] - t["start"]
            if t["face"] not in best or t["q"] > best[t["face"]]["q"]:
                best[t["face"]] = t
    for b in vis:
        for p in b.get("people", []):
            m = re.fullmatch(r"P(\d+)", p["label"].strip())
            if m and int(m[1]) in b["ids"]:
                looks[int(m[1])].append(p["look"])
    named_in_action = {int(x) for b in vis for x in re.findall(r"\bP(\d+)\b", b.get("action", "")) if int(x) in b["ids"]}
    speaks = Counter()
    for u in utts:
        if u["who"]:
            speaks[tuple(u["who"])] += u["end"] - u["start"]
    keys = [k for k, _ in speaks.most_common()] + [("f", f) for f, _ in screen.most_common() if ("f", f) not in speaks and f in named_in_action]
    credits = [w for b in vis if b.get("text_kind") == "credits" for w in re.findall(r"[A-Z][\w.'-]+(?: [A-Z][\w.'-]+)*", b["on_screen_text"])]

    first = {}
    for k, t in [(tuple(u["who"]), u["start"]) for u in utts if u["who"]] + [(("f", t["face"]), t["start"]) for t in tracks if t["face"]]:
        first[k] = min(t, first.get(k, t))
    chars, used, nameless = [], set(), []
    if keys:
        with LLM(ctx) as llm:
            tag = {k: f"C{i}" for i, k in enumerate(keys)}
            lines = [(tag[tuple(u["who"])], u["roman"], u["start"]) for u in utts if u["who"]]
            names = find_names(llm, lines, credits, lambda f: ctx.progress(.6 * f, "Looking for names in dialogue")) if lines else {}
            for i, k in enumerate(keys):
                found = names.get(tag[k])
                info = {"key": k, "screen": round(screen[k[1]], 1) if k[0] == "f" else 0, "speech": round(speaks[k], 1),
                        "crop": best[k[1]]["crop"] if k[0] == "f" else None, "looks": looks.get(k[1], [])[:6] if k[0] == "f" else [],
                        "voices": [s for s, (f, _) in vf.items() if k == ("f", f)] if k[0] == "f" else [k[1]]}
                if k[0] == "f":
                    im = [cv2.resize(cv2.imread(str(ctx.path("faces") / info["crop"])), (256, 256))]
                    sex = (llm.ask("Is the person in this film still a man, a woman, a boy or a girl? Answer unknown only if the face cannot be made out.",
                                   obj(sex=enum("man", "woman", "boy", "girl", "unknown")), im, max_tokens=20) or {}).get("sex", "unknown")
                    fits = [n for n in info["looks"] if sex == "unknown" or sex_of(n) == sex_of(sex)]  # some notes are about whoever stood beside them
                    r = llm.ask("Describe this film character for a screenplay, from visible features only. look: approximate age, then one or two "
                                'lasting features and the clothing, under 9 words, without saying man or woman, such as "40s, mustache, dark suit". '
                                "Seen elsewhere in the film as: " + ("; ".join(fits) or "no notes"), obj(look=STR), im, max_tokens=60) or {}
                    info["sex"], info["look"] = sex, re.sub(r"[(){}]", "", r.get("look", "")).strip(" .")[:70]
                if found:
                    name, by = found[0], "dialogue"
                    info["evidence"] = [{"t": lines[w][2], "line": lines[w][1]} for w in found[2]]
                elif k[0] == "f":
                    name, by = None, "appearance"
                else:
                    name, by = None, "voice"
                if name:
                    name = unique(name, used)
                else:
                    nameless.append((k, info.get("sex", "voice"), first.get(k, 0)))
                chars.append((k, name, by, info))
                ctx.progress(.6 + .4 * (i + 1) / len(keys), f"{i + 1} of {len(keys)} characters")
    label = number(nameless)
    chars = [(k, name or label[k], by, info) for k, name, by, info in chars]
    ctx.db.execute("DELETE FROM characters WHERE movie_id=?", (ctx.id,))
    ids = {}
    for k, name, by, info in chars:
        ids[f"{k[0]}{k[1]}"] = ctx.db.execute("INSERT INTO characters(movie_id,name,named_by,data) VALUES(?,?,?,?)",
                                              (ctx.id, name, by, json.dumps(info, ensure_ascii=False))).lastrowid
    for u in utts:
        u["char"] = ids[f"{u['who'][0]}{u['who'][1]}"] if u["who"] else None
    ctx.save("char_ids", ids)
    ctx.save("lines", utts)
