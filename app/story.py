"""Follow the story first, then write it down.
1. watch:  the model sees a long run of shots in order and settles who is there, what the props are, where it is and what is real or imagined.
2. write:  with that in mind it looks again, several frames a second, and writes the action of a few shots at a time, knowing what came just before.
3. check:  a separate sceptical look splits every line into claims. What the picture contradicts is removed, what cannot be told goes to review.
4. doubts: the few points where the accounts disagree and the picture does not settle it become questions for the person using the app.
People are written P12 (character 12) towards the model and {c12} everywhere else. A "shot" in the prompts is one beat: a long shot has several."""
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2

from .faces import faces_at
from .llm import LLM, STR, arr, enum, obj
from .media import frames
from .vision import draw

INT = {"type": "integer"}
FPS = 6        # frames a second kept for the close look
MAX_IMAGES = 84
QUESTIONS = 4  # never ask for more than this

WATCH = """You have just watched part of a film from beginning to end, as frames in time order, grouped by shot. You are a script supervisor. First understand it as a whole, then write it down.
Judge each shot by its neighbours: an object that is blurred or cut off in one shot is often clear in another, and a person seen from behind, or only as hands, is usually the person from the shots around it.
{known}
- people: everyone who appears. label: the P-label if they have one, else a short plain description that sets them apart, such as "old woman in sari". The same person may wear other clothes in another place. shots: every shot they are in, also from behind or only their hands.
- props: each object somebody uses or looks at, named once after comparing all shots where it appears. If it still cannot be told, use a plain word such as "stick".
- parts: split shots {a} to {b} in order into consecutive parts. A new part starts when the place changes, also when the film cuts away and back. A cut between people in one room, a close-up or a cutaway is NOT a new part. place: 1 to 4 plain words, the same words for the same place. kind: "imagined" when somebody pictures it while staying where they are, "flashback" when it is shown to be the past, else "present". people: the labels of everyone in this part, also of those whose face is hidden. happens: what goes on in this part and how it follows from the part before, under 45 words, only from what is seen and heard, no moods or meanings. Name an activity only if its result is seen: somebody eats when food reaches the mouth, otherwise he holds or moves the thing.
- story: the whole of it in at most 80 words."""

WRITE = """These are frames of consecutive film shots in time order, several a second, so compare neighbouring frames to see what MOVES. {who}
{story}
{settled}Written just before this: {before}
Say what people physically do. For hands and objects decide from the frames and the sounds, not from what one usually does with such an object: what does it touch, does it reach the mouth, does it hit, stir, turn or rest?
- facts: for each shot, one plain observation of movement, under 20 words. "unclear" if it cannot be told.
- lines: then the action lines of a screenplay for these shots, present tense, together at most {w} words. One line for each NEW action, with the number of the shot where it starts, in order. A line is one full sentence of 6 to 25 words that says who does what, with what, to what or where, so that somebody who has not seen the film can picture it. Shots that continue or repeat an action get no line. Keep what matters to the story: what somebody looks at, handles, reacts to. Leave out people who only talk, listen, sit or stand once that is known, and everything already written. Write labelled people as their label, exactly like P12, and use the prop names above. {first}
Never mention shots, cameras, frames, close-ups, cuts, blur or focus. No moods, meanings or guesses. Nothing that facts call unclear.
The dialogue is printed separately: never tell what somebody says, asks or answers. A thing that is only talked about is not seen: write it only if the frames show it."""

CHECK = """Frames of consecutive film shots in time order. {who}
Somebody wrote these lines about them:
{lines}
For every line, split it into its claims: who, what they do, with which object, where. Check each against the frames as a sceptic. seen: what the frames really show for it. verdict: "yes" only if it is plainly visible, "no" if the frames show otherwise, "unsure" if it cannot be told.
fixed: the line again without the claims that are "no", changing nothing else. Empty if nothing true is left."""

DOUBTS = """A screenplay was written from a film without anybody checking it. For each passage you get the script, a summary by somebody who watched the whole film quickly, and what others wrote who saw only single stills of the same moment. All of them can be wrong, but where they disagree about something important, somebody is.
Find at most 3 points where a mistake would spoil the script most: who somebody is (kind who), what an important object is (object), or what somebody is doing (doing). Ignore wording, clothes, furniture, moods, and two ways of saying the same thing. Return an empty list when the accounts fit together.
- passage: its number.
- say: the point as the script has it, one plain short sentence a person can answer with right or wrong by watching the clip, such as "The man is tapping chopsticks on the table."
- other: the most likely different answer, one that cannot be true at the same time as say, same form, and about the same person and thing, such as "The man is eating with chopsticks." Prefer an answer that fits the summary and its objects. Call people by the same P-label in both.
- word: the one word of the script this hangs on, such as "chopsticks".

{passages}"""

PICK = """Watch these frames of consecutive film shots in time order. {who}
Which is true?
A: {a}
B: {b}
"both" if they do not exclude each other. "neither" if the frames show something else."""

BANNED = re.compile(r"\b(camera|close-?ups?|frames?|shots?|on-?screen|off-?screen|viewer|motion blur|blurr(?:y|ed)|out of focus|footage)\b", re.I)
EMPTY = re.compile(r",? (?:and |while |as (?:he|she|they) |which )?(?:appear(?:s|ing) (?:to be )?(?:deep in |lost in |in )?(?:thought|contempl\w+)|convey\w*|emphasi[sz]\w*|suggest\w*|highlight\w*|captur\w*|creating a sense|showing (?:his|her|their) (?:passion|emotion))\b[^.!?]*", re.I)


SAY = r"(?:asks?|says?|tells?|explains?|states?|agrees?|describes?|speaks?|talks?|address(?:es)?|listens?|repl(?:y|ies)|answers?|promises?|mentions?|suggests?|continues? (?:speaking|talking)|speaking|talking|addressing|listening|asking|saying|telling)"
RETOLD = re.compile(rf"^(?:P\d+|(?:An?|The|Two|Three|Some|Someone|Somebody|He|She|They|People)\b(?: [\w-]+){{0,5}}?)(?: and (?:P\d+|(?:an?|the) \w+))?(?: \w+ly)?(?: is| are)? {SAY}\b", re.I)
WHILE = re.compile(rf",? (?:and|while|as|then|,)(?: (?:he|she|they|P\d+))?(?: is| are)?(?: then)? {SAY}\b[^.!?]*|, {SAY}\b[^.!?]*", re.I)


def clean(text):
    """Drop sentences about the filming, clauses that interpret instead of describe, and speech retold as action: the dialogue is printed anyway."""
    text = WHILE.sub("", EMPTY.sub("", text.strip()))
    text = " ".join(s for s in re.split(r"(?<=[.!?])\s+", text) if not RETOLD.search(s))
    return " ".join(s for s in re.split(r"(?<=[.!?])\s+", text) if re.search(r"\w", s) and not BANNED.search(s)).strip()


def windows(sizes, limit):
    """Consecutive runs whose sizes add up to at most `limit` -> [(first, last)]"""
    out, a, total = [], 0, 0
    for i, n in enumerate(sizes):
        if total and total + n > limit:
            out.append((a, i - 1))
            a, total = i, 0
        total += n
    return out + [(a, len(sizes) - 1)] if sizes else []


def tidy_parts(parts, a, b):
    """The model's parts, forced to cover beats a..b in order without gaps; neighbours in the same place become one."""
    out = []
    for p in sorted((p for p in parts if a <= p["first"] <= b), key=lambda p: p["first"]):
        if out and p["first"] <= out[-1]["first"]:
            continue
        if out and (p["place"].lower(), p["kind"]) == (out[-1]["place"].lower(), out[-1]["kind"]):
            out[-1]["happens"] += " " + p["happens"]
            continue
        out.append(dict(p))
    out = out or [{"first": a, "place": "", "kind": "present", "happens": ""}]
    out[0]["first"] = a
    for p, q in zip(out, out[1:] + [{"first": b + 1}]):
        p["last"] = q["first"] - 1
    return out


class Film:
    """Everything the prompts need to know about a beat."""

    def __init__(self, ctx):
        self.ctx, self.vis, self.lines, self.sounds = ctx, ctx.load("vision"), ctx.load("lines"), ctx.load("sounds")
        self.char = {int(k[1:]): v for k, v in ctx.load("char_ids").items() if k[0] == "f"}
        self.looks = {r["id"]: json.loads(r["data"]) for r in ctx.db.execute("SELECT id,data FROM characters WHERE movie_id=?", (ctx.id,))}
        self.tracks = defaultdict(list)
        for t in ctx.load("tracks"):
            self.tracks[t["shot"]].append(t)
        self.there = defaultdict(set)  # beat -> characters, from faces and later from the story
        for b in self.vis:
            self.there[b["i"]] |= {self.char[f] for f in b.get("ids", []) if f in self.char}

    def faces(self, b, t):
        return [(self.char[f], box) for f, box in faces_at(self.tracks, b["shot"], t) if f in self.char]

    def title(self, b):
        """The line of text in front of a beat's frames: what is heard while it is seen."""
        near = lambda x: x["start"] < b["end"] and x["end"] > b["start"]
        fx = sorted({f.lower() for w in self.sounds if near(w) for f in w.get("fx", {})})
        music = any(w.get("music", 0) > .4 for w in self.sounds if near(w))
        said = [f'{"P%d" % u["char"] if u.get("char") in self.looks else "somebody"}: "{u["roman"]}"' for u in self.lines if b["start"] <= u["start"] < b["end"]]
        return f"SHOT {b['i']} ({b['end'] - b['start']:.1f} s)" + (f" sounds: {', '.join(fx)}." if fx else "") + (" Music plays." if music else "") \
            + (" Heard: " + " ".join(said) if said else "")

    def who(self, a, b):
        cs = sorted({c for i in range(a, b + 1) for c in self.there[i]})
        if not cs:
            return ""
        if len(cs) == 1:
            return f"The person in these shots is P{cs[0]} ({self.looks.get(cs[0], {}).get('sex') or 'person'}, {self.looks.get(cs[0], {}).get('look') or 'unknown look'}), also where only hands, the back or other clothes are seen, unless somebody clearly different appears. Yellow boxes with the label were drawn afterwards and are not part of the film."
        return "Yellow boxes with labels were drawn over known faces afterwards and are not part of the film. " \
            + "; ".join(f"P{c} = {self.looks.get(c, {}).get('sex') or 'person'}, {self.looks.get(c, {}).get('look') or 'unknown look'}" for c in cs) + "."

    def stills(self, a, b):
        """The frames saved earlier, small, for watching a long run at once."""
        out = []
        for x in self.vis[a:b + 1]:
            out.append(self.title(x))
            if x.get("black"):
                out.append("(black screen)")
                continue
            for q in [q for q in range(len(x["times"]))][:3]:
                im = cv2.imread(str(self.ctx.path("frames") / f"{x['i']}_{q}.jpg"))
                if im is not None:
                    im = draw(im, self.faces(x, x["times"][q]))
                    out.append(cv2.resize(im, (512, round(512 * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA))
        return out

    def dense(self, b):
        """How many frames the close look gives this beat: more where things move fast, few where people only talk."""
        d = b["end"] - b["start"]
        if b.get("black"):
            return 0
        return max(2, min(3 if b.get("talking_only") else 8, round(d * (4 if d < 2.5 else 2.5))))


def stream(film, groups):
    """Yields (group, content) in order while decoding the film once from front to back."""
    m = film.ctx.meta
    h = round(640 * m["height"] / m["width"] / 2) * 2
    want = defaultdict(list)
    for n, (a, b) in enumerate(groups):
        for x in film.vis[a:b + 1]:
            k = film.dense(x)
            for q in range(k):
                t = x["start"] + (x["end"] - x["start"]) * (q + .5) / k
                want[int(t * FPS)].append((n, x["i"], t))
    got, last, n = defaultdict(list), max(want, default=-1), 0
    def pack(n):
        a, b = groups[n]
        return [p for x in film.vis[a:b + 1] for p in [film.title(x), *(got.pop((n, x["i"]), None) or ["(black screen)"])]]
    start = groups[0] and film.vis[groups[0][0]]["start"] if groups else 0
    skip = max(0, int(start * FPS) - 1)
    for i, f in frames(film.ctx.src, 640, h, fps=FPS, start=skip / FPS):
        i += skip
        while n < len(groups) and film.vis[groups[n][1]]["end"] * FPS + 1 < i:
            yield n, pack(n)
            n += 1
        for g, beat, t in want.get(i, ()):
            boxes = [(c, [v * 2 / 3 for v in box]) for c, box in film.faces(film.vis[beat], t)]  # tracked on 960-wide pictures
            got[g, beat].append(draw(cv2.cvtColor(f, cv2.COLOR_RGB2BGR), boxes))
        if i > last + 1:
            break
    while n < len(groups):
        yield n, pack(n)
        n += 1


def watch(film, llm, ck, progress):
    """Pass 1 -> parts over the whole film, props, and film.there filled in for people whose face is hidden."""
    vis, parts, a = film.vis, [], 0
    size = [1 if x.get("black") else min(3, len(x["times"])) for x in vis]
    while a < len(vis):
        b = a + windows(size[a:a + 45], MAX_IMAGES)[0][1]
        if a not in ck:
            cast = "; ".join(f"P{c} = {i.get('sex') or 'person'}, {i.get('look') or 'unknown look'}" for c, i in film.looks.items() if i.get("screen") and any(c in film.there[x] for x in range(a, b + 1)))
            known = (f"Yellow boxes with labels were drawn over known faces afterwards and are not part of the film: {cast}.\n" if cast else "") \
                + (f"What happened before: {' '.join(p['happens'] for p in parts[-3:])[-700:]} The last place was: {parts[-1]['place']}." if parts else "This is the start of the film.")
            r = llm.ask([*film.stills(a, b), WATCH.format(known=known, a=a, b=b)], obj(
                people=arr(obj(label=STR, shots=arr(INT, 60)), 8), props=arr(obj(name=STR, shots=arr(INT, 60)), 8),
                parts=arr(obj(first=INT, last=INT, place=STR, kind=enum("present", "imagined", "flashback"), people=arr(STR, 8), happens=STR), 16), story=STR), max_tokens=3000)
            ck.put(a, r or {"people": [], "props": [], "parts": [], "story": ""})
        r = ck[a]
        ps = tidy_parts(r["parts"], a, b)
        for p in r["people"]:
            m = re.fullmatch(r"P(\d+)", p["label"].strip())
            if m and int(m[1]) in film.looks:
                for s in p["shots"]:
                    if a <= s <= b:
                        film.there[s].add(int(m[1]))
        for p in ps:  # a shot without a known face shows whoever this part is about, when that is one person
            cs = {int(c) for t in [*p.get("people", []), p["happens"]] for c in re.findall(r"\bP(\d+)\b", t)} & set(film.looks)
            for s in range(p["first"], p["last"] + 1):
                if len(cs) == 1 and not film.there[s]:
                    film.there[s] |= cs
        whole = b == len(vis) - 1
        if not whole and len(ps) > 1 and ps[-1]["first"] > a + (b - a) // 2:  # its last part is cut short: watch it again with what follows
            b = ps.pop()["first"] - 1
        for p in ps:
            p["props"] = sorted({x["name"] for x in r["props"] if any(p["first"] <= s <= p["last"] for s in x["shots"])})
            p["story"] = r["story"]
            if parts and (parts[-1]["place"].lower(), parts[-1]["kind"]) == (p["place"].lower(), p["kind"]):
                parts[-1].update(last=p["last"], happens=(parts[-1]["happens"] + " " + p["happens"])[-900:], props=sorted({*parts[-1]["props"], *p["props"]}))
            else:
                parts.append(p)
        a = b + 1
        progress(a / len(vis))
    return parts


def divide(film, parts):
    """Groups of neighbouring beats inside one part, small enough for a close look."""
    out = []
    for n, p in enumerate(parts):
        size = [max(1, film.dense(x)) for x in film.vis[p["first"]:p["last"] + 1]]
        out += [(n, p["first"] + a, p["first"] + b) for a, b in windows(size, 40)]
    return out


def labels(text, film, a, b):
    """P12 -> {c12}. A label for somebody who is not there becomes plain words."""
    ok = {c for i in range(a, b + 1) for c in film.there[i]}
    plain = lambda c: {"man": "a man", "woman": "a woman", "boy": "a boy", "girl": "a girl"}.get(film.looks.get(c, {}).get("sex"), "someone")
    t = re.sub(r"\bP(\d+)\b", lambda m: "{c%s}" % m[1] if int(m[1]) in ok else plain(int(m[1])), text)
    t = re.sub(r"\b(a (man|woman|boy|girl)|someone) and \1\b", lambda m: {"man": "two men", "woman": "two women", "boy": "two boys", "girl": "two girls"}.get(m[2], "two people"), t)
    return t[:1].upper() + t[1:]


def for_model(text):
    return re.sub(r"\{c(\d+)\}", r"P\1", text)


def outline(parts, n):
    """Who, where and with what in this part, and what happens around it. What happens inside it is left for the close look to find:
    a wrong first guess would otherwise be repeated."""
    p = parts[n]
    return {**p, "around": (f"Before this: {parts[n - 1]['happens'][-300:]} " if n else "") + (f"After this: {parts[n + 1]['happens'][:300]} " if n + 1 < len(parts) else "")}


def write(film, llm, part, a, b, pics, before, settled=()):
    n, first = b - a + 1, a == part["first"]
    story = f"The place: {part['place'] or 'unknown'}. {part['around']}Props seen in this part: {', '.join(part['props']) or 'none'}."
    fixed = "".join(f"Settled: {s}\n" for s in settled)
    r = llm.ask([*pics, WRITE.format(who=film.who(a, b), story=story, settled=fixed, before=for_model(" ".join(before[-5:])) or "nothing", w=25 + 8 * n,
                                          first="These shots open a new part of the story, so write at least one line: who is there and what they do." if first else "No lines at all if nothing new happens.")],
                obj(facts={**arr(obj(shot=INT, seen=STR), n), "minItems": n}, lines={**arr(obj(shot=INT, text=STR), n + 2), "minItems": int(first)}), max_tokens=1800) or {"lines": []}
    out = []
    for l in r["lines"]:
        t = clean(l["text"])
        if t:
            out.append({"beat": min(b, max(a, l["shot"])), "text": t})
    return sorted(out, key=lambda l: l["beat"])


def silent(pics):
    """The same frames without what is heard, so that words cannot pass for something seen."""
    return [re.sub(r"^(SHOT \d+).*", r"\1", p, flags=re.S) if isinstance(p, str) else p for p in pics]


def check(film, llm, a, b, pics, lines, wrong=None):
    """-> the lines with contradicted claims taken out, each with a verdict and what was seen instead."""
    if not lines:
        return []
    r = llm.ask([*silent(pics), CHECK.format(who=film.who(a, b), lines="\n".join(f"[{i}] {l['text']}" for i, l in enumerate(lines)))],
                obj(lines=arr(obj(line=INT, claims=arr(obj(claim=STR, seen=STR, verdict=enum("yes", "no", "unsure")), 5), fixed=STR), len(lines))), max_tokens=2200) or {"lines": []}
    got, out = {x["line"]: x for x in r["lines"]}, []
    wrong = [] if wrong is None else wrong
    for i, l in enumerate(lines):
        x = got.get(i)
        bad = [c for c in x["claims"] if c["verdict"] == "no"] if x else []
        soft = [c for c in x["claims"] if c["verdict"] == "unsure"] if x else []
        t = clean(x["fixed"]) if bad else l["text"]
        if not t:
            wrong += [f"not true: {c['claim']} (seen: {c['seen']})" for c in bad]
        if t:
            wrong += [f"not true: {c['claim']} (seen: {c['seen']})" for c in bad]
            out.append({**l, "text": t, "verdict": "unsure" if soft or not x else "yes", "note": "; ".join(c["seen"] for c in soft)[:200], "removed": "; ".join(c["claim"] for c in bad)[:200]})
    return out


def compile_group(film, llm, part, a, b, pics, before, settled=(), draft=None):
    """Write, check, and when the check found something untrue, look again once knowing what it was."""
    wrong = []
    lines = check(film, llm, a, b, pics, write(film, llm, part, a, b, pics, before, settled) if draft is None else draft, wrong)
    if wrong:
        again, still = write(film, llm, part, a, b, pics, before, [*settled, *wrong[:4]]), []
        again = check(film, llm, a, b, pics, again, still)
        if again and len(still) <= len(wrong):
            lines = again
    return [{**l, "text": labels(l["text"], film, a, b)} for l in lines]


def fresh(lines, before):
    """Without lines that say again what one of the last few already said."""
    out, seen = [], [words(t) for t in before[-6:]]
    for l in lines:
        w = words(l["text"])
        if w and not any(len(w & s) / len(w | s) > .7 or w <= s for s in seen):
            out.append(l)
            seen.append(w)
    return out


def words(text):
    """What a line says, with word endings levelled and the small words left out."""
    return {re.sub(r"(?:ing|es|s|ed)$", "", w) for w in re.findall(r"\w+", for_model(text).lower())} - {"a", "the", "and", "is", "of", "in", "at", "to", "with", "hi", "her", "on", "it"}


def doubts(film, llm, parts, groups, written, pics_of, progress):
    """At most QUESTIONS points where the accounts disagree and the picture, asked twice, does not clearly back the script."""
    cand, things = [], {w for p in parts for x in p.get("props", []) for w in words(x)}
    busy = [n for n in range(len(groups)) if written[n]]
    for k in range(0, len(busy), 8):
        some = busy[k:k + 8]
        text = "\n\n".join(f"PASSAGE {n}\nScript: {for_model(' '.join(l['text'] for l in written[n]))}\nSummary: {parts[groups[n][0]]['happens']} Objects seen: {', '.join(parts[groups[n][0]].get('props', [])) or 'none noted'}.\nStills: "
                           + " / ".join(for_model(self_labels(film, x)) for x in film.vis[groups[n][1]:groups[n][2] + 1] if x.get("action")) for n in some)
        r = llm.ask(DOUBTS.format(passages=text), obj(points=arr(obj(passage=INT, kind=enum("who", "object", "doing"), say=STR, other=STR, word=STR), 3)), max_tokens=600) or {"points": []}
        for p in r["points"]:
            p["say"], p["other"] = (re.sub(r"\s*\([^)]*\)?", "", p[k]).strip() for k in ("say", "other"))
            if p["passage"] in some and len(p["other"].split()) < 26 and p["say"].strip().lower() != p["other"].strip().lower():
                w = p["word"].lower().strip()
                p["thing"] = bool(words(w) & things)  # a wrong object spoils every passage that names it, a wrong movement only its own
                p["reach"] = sum(w in l["text"].lower() for n in busy for l in written[n]) if p["thing"] else 1
                p["soft"] = any(l["verdict"] != "yes" or l["removed"] for l in written[p["passage"]])
                cand.append(p)
        progress(.4 * (k + 8) / max(8, len(busy)))
    cand.sort(key=lambda p: (-p["soft"], -p["reach"]))
    keep = []
    for p in cand:  # one question per subject
        if all(q["passage"] != p["passage"] and (q["word"].lower() != p["word"].lower()) for q in keep):
            keep.append(p)
    keep = sorted(keep[:QUESTIONS * 2], key=lambda p: p["passage"])
    out = []
    for i, (p, pics) in enumerate(zip(keep, pics_of([groups[p["passage"]][1:] for p in keep]))):
        _, a, b = groups[p["passage"]]
        votes = [(llm.ask([*pics, PICK.format(who=film.who(a, b), a=x, b=y)], obj(answer=enum("A", "B", "both", "neither")), max_tokens=20) or {}).get("answer")
                 for x, y in ((p["say"], p["other"]), (p["other"], p["say"]))]
        if "both" in votes:
            continue
        score = (votes[0] != "A") + (votes[1] != "B")  # 0: the picture backs the script whichever way it is asked
        score += p["soft"] and score < 2
        if words(p["other"]) & things - words(p["say"]) and not p["thing"]:
            score = max(score, 2)  # the whole film was seen with another object: ask, however sure the close look is
        if score:
            out.append({"score": score * 10 + min(9, p["reach"]), "kind": p["kind"], "group": p["passage"], "word": p["word"], "thing": p["thing"],
                        "say": sentence(labels(p["say"], film, a, b)), "other": sentence(labels(p["other"], film, a, b))})
        progress(.4 + .6 * (i + 1) / len(keep))
    for n, p in enumerate(parts):  # calling something imagined or past is a reading of the film, so it is always worth a question
        if p["kind"] != "present":
            g = next(i for i, x in enumerate(groups) if x[0] == n)
            out.append({"score": 25, "kind": "real", "group": g, "part": n, "word": "",
                        "say": "This part is only imagined; it is not really happening." if p["kind"] == "imagined" else "This part shows something from the past.",
                        "other": "This is really happening, at this point in the story." if p["kind"] == "imagined" else "This part is only imagined; it is not really happening."})
    first_real = next((d for d in out if d["kind"] == "real"), None)
    out = [d for d in out if d["kind"] != "real" or d is first_real]
    return sorted(sorted(out, key=lambda d: -d["score"])[:QUESTIONS], key=lambda d: d["group"])


def sentence(t):
    t = t.strip()
    return t[:1].upper() + t[1:] + ("" if t[-1:] in ".!?" else ".")


def self_labels(film, x):
    """What the first, still-by-still look wrote about a beat, with its face labels turned into character labels."""
    return re.sub(r"\bP(\d+)\b", lambda m: "{c%d}" % film.char[int(m[1])] if int(m[1]) in film.char else "someone", x["action"])


def answers(ctx):
    p = ctx.path("answers.json")
    return json.loads(p.read_text("utf-8")) if p.exists() else []


def settled_for(ctx, film, a, b):
    """What the person has already said about these beats."""
    s, e = film.vis[a]["start"], film.vis[b]["end"]
    return ["a person who knows the film says: " + for_model(x["fact"]) for x in answers(ctx) if any(t0 < e and t1 > s for t0, t1 in x["times"])]


def reader(film):
    return lambda spans: (pics for _, pics in stream(film, spans))


def stage(ctx):
    film = Film(ctx)
    if not film.vis:
        ctx.save("story", {"parts": [], "groups": [], "written": [], "there": {}, "doubts": []})
        return
    ck1, ck2 = ctx.checkpoint("story_watch"), ctx.checkpoint("story_write")
    with LLM(ctx, slots=2, ctx_per_slot=20480) as llm:
        parts = watch(film, llm, ck1, lambda f: ctx.progress(.3 * f, "Watching the film in order"))
        groups = divide(film, parts)
        todo = [n for n in range(len(groups)) if n not in ck2]
        before = [l["text"] for n in range(len(groups)) if n in ck2 for l in ck2[n]]
        with ThreadPoolExecutor(1) as second:  # while one group is checked, the next is being written
            waiting = None
            def settle():
                n, job = waiting
                last = [l["text"] for g in range(n) if groups[g][0] == groups[n][0] and g in ck2 for l in ck2[g]]
                ck2.put(n, fresh(job.result(), last))
                ctx.progress(.3 + .6 * len(ck2.done) / len(groups), f"Writing the action, {len(ck2.done):,} of {len(groups):,}")
            for k, pics in stream(film, [groups[n][1:] for n in todo]):
                n = todo[k]
                p, a, b = groups[n]
                raw = write(film, llm, outline(parts, p), a, b, pics, before, settled_for(ctx, film, a, b))
                before += [l["text"] for l in raw]
                if waiting:
                    settle()
                waiting = n, second.submit(compile_group, film, llm, outline(parts, p), a, b, pics, list(before[:-len(raw)] if raw else before), settled_for(ctx, film, a, b), raw)
            if waiting:
                settle()
        written = [ck2[n] for n in range(len(groups))]
        ds = [] if answers(ctx) else doubts(film, llm, parts, groups, written, reader(film), lambda f: ctx.progress(.9 + .1 * f, "Finding what it is least sure of"))
    for d in ds:
        near = {g for g in range(len(groups)) if g == d["group"] or d.get("thing") and any(d["word"].lower() in l["text"].lower() for l in written[g])}
        _, a, b = groups[d["group"]]
        at = next((l["beat"] for l in written[d["group"]] if d["word"] and d["word"].lower() in l["text"].lower()), a)
        s, after = film.vis[at]["start"], [l["beat"] for l in written[d["group"]] if l["beat"] > at and d["kind"] != "real"]
        stop = film.vis[after[0]]["start"] if after else film.vis[b]["end"]  # the clip ends where the next action begins
        d.update(groups=sorted(near), start=s, end=max(s + 1.5, min(stop, s + 8)), state="open")
    ctx.save("story", {"parts": parts, "groups": groups, "written": written, "there": {i: sorted(c) for i, c in film.there.items()}, "doubts": ds})
    ck1.finish()
    ck2.finish()


def corrections(ctx):
    """Rewrite only the passages that an answer proved wrong, and leave every line the person has edited alone."""
    from .screenplay import element_of
    st, film = ctx.load("story"), Film(ctx)
    for i, c in st["there"].items():
        film.there[int(i)] |= set(c)
    todo = sorted({g for d in st["doubts"] if d["state"] == "wrong" for g in d["groups"]})
    groups, parts = st["groups"], st["parts"]
    if todo:
        with LLM(ctx, slots=2, ctx_per_slot=20480) as llm:
            for k, pics in stream(film, [groups[g][1:] for g in todo]):
                g = todo[k]
                p, a, b = groups[g]
                before = [l["text"] for n in range(max(0, g - 2), g) for l in st["written"][n]]
                st["written"][g] = fresh(compile_group(film, llm, outline(parts, p), a, b, pics, before, settled_for(ctx, film, a, b)), before)
                ctx.progress((k + 1) / len(todo), f"{k + 1} of {len(todo)} passages rewritten")
    people = {r["id"]: json.loads(r["data"]) for r in ctx.db.execute("SELECT id,data FROM characters WHERE movie_id=?", (ctx.id,))}
    c = ctx.db
    c.execute("BEGIN IMMEDIATE")
    for g in todo:
        old = [dict(r) for r in c.execute("SELECT id,data,status FROM elements WHERE movie_id=? AND type='action' AND status!='user_verified'", (ctx.id,))]
        gone = [r for r in old if json.loads(r["data"]).get("group") == g]
        env = next((d["env"] for r in gone if (d := json.loads(r["data"])).get("env")), "")
        c.executemany("DELETE FROM elements WHERE id=?", [(r["id"],) for r in gone])
        met = {i for r in c.execute("SELECT data FROM elements WHERE movie_id=? AND type='action'", (ctx.id,)) for i in json.loads(r["data"]).get("intro", [])}
        mine = {json.loads(r["data"]).get("beat") for r in c.execute("SELECT data FROM elements WHERE movie_id=? AND type='action' AND status='user_verified'", (ctx.id,))}
        for e in element_of(st["written"][g], g, groups[g], film.vis, people, met):
            if e["data"]["beat"] in mine:
                continue
            if env:  # the description of the place that opened the scene
                e["text"], e["data"]["env"], env = env + e["text"], env, ""
            sc = c.execute("SELECT id FROM scenes WHERE movie_id=? AND start<=? ORDER BY start DESC LIMIT 1", (ctx.id, e["start"] + .001)).fetchone()
            lo = c.execute("SELECT max(ord) FROM elements WHERE scene_id=? AND (start<? OR type='heading')", (sc["id"], e["start"])).fetchone()[0] or 0
            hi = c.execute("SELECT min(ord) FROM elements WHERE movie_id=? AND ord>?", (ctx.id, lo)).fetchone()[0] or lo + 1
            c.execute('INSERT INTO elements(movie_id,scene_id,ord,type,start,"end",text,confidence,status,data) VALUES(?,?,?,?,?,?,?,?,?,?)',
                      (ctx.id, sc["id"], (lo + hi) / 2, "action", e["start"], e["end"], e["text"], .9, "auto_verified",
                       json.dumps({**e["data"], "checks": {"picture": .9}, "notes": ["Rewritten after your answer"]}, ensure_ascii=False)))
    for d in st["doubts"]:
        if d["state"] == "wrong" and d["kind"] == "real":  # the note after the scene heading goes
            s, e = film.vis[parts[d["part"]]["first"]]["start"], film.vis[parts[d["part"]]["last"]]["end"]
            kind = "imagined" if re.search(r"imagin|dream|fantas|in (?:his|her|their) (?:head|mind)", d["fact"], re.I) else "flashback" if re.search(r"past|flashback|memor|remember", d["fact"], re.I) else "present"
            c.execute("UPDATE elements SET text=replace(replace(text,' (IMAGINED)',''),' (FLASHBACK)','')||? WHERE movie_id=? AND type='heading' AND start>=? AND start<?",
                      ("" if kind == "present" else f" ({kind.upper()})", ctx.id, s - .01, e))
            parts[d["part"]]["kind"] = kind
        if d["state"] != "open":
            d["applied"] = True
    c.execute("COMMIT")
    ctx.save("story", st)
