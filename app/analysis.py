"""Film analysis. Stored apart from the screenplay and never written into it.
Measured things (dialogue shares, pacing, shots, score) are computed on request; structure is a model's reading and labelled so."""
import json
import re
from collections import Counter, defaultdict

from .core import row
from .llm import LLM, STR, arr, obj

INT = {"type": "integer"}


def fill(text, names):
    return re.sub(r"\{c(\d+)\}", lambda m: names.get(int(m[1]), "SOMEONE"), text or "")


def load_all(c, mid):
    names = {r["id"]: r["name"] for r in c.execute("SELECT id,name FROM characters WHERE movie_id=?", (mid,))}
    scenes = [row(r, "data") for r in c.execute("SELECT * FROM scenes WHERE movie_id=? ORDER BY n", (mid,))]
    els = [row(r, "data") for r in c.execute("SELECT * FROM elements WHERE movie_id=? ORDER BY ord", (mid,))]
    return names, scenes, els


def measure(c, mid, art):
    """art(name) loads a pipeline artifact or an empty list."""
    names, scenes, els = load_all(c, mid)
    talk = defaultdict(lambda: {"seconds": 0, "lines": 0, "words": 0, "scenes": set()})
    langs = Counter()
    for e in els:
        if e["type"] == "dialogue":
            d = talk[e["char_id"]]
            d["seconds"] += e["end"] - e["start"]
            d["lines"] += 1
            d["words"] += len((e["roman"] or "").split())
            d["scenes"].add(e["scene_id"])
            langs[e["lang"]] += e["end"] - e["start"]
    shots, info, snd, vis = art("shots"), art("shots_info"), art("sounds"), art("vision")
    pace = []
    for s in scenes:
        a, b = s["data"]["shots"]
        n = max(1, b - a)
        speech = sum(e["end"] - e["start"] for e in els if e["scene_id"] == s["id"] and e["type"] == "dialogue")
        d = s["end"] - s["start"]
        pace.append({"n": s["n"], "start": s["start"], "duration": d, "shots": n, "asl": d / n, "dialogue": min(1, speech / d) if d else 0})
    objs, where = Counter(), defaultdict(set)
    for b in vis:
        sc = next((s["n"] for s in scenes if s["start"] <= b["start"] < s["end"]), None)
        for o in {re.sub(r"[^a-z ]", "", o.lower()).strip() for o in b.get("objects", [])}:
            if o and sc:
                where[o].add(sc)
    motifs = sorted(({"object": o, "scenes": sorted(s)} for o, s in where.items() if len(s) >= 3), key=lambda m: -len(m["scenes"]))[:20]

    def spans(test):
        out = []
        for w in snd:
            if test(w):
                if out and w["start"] - out[-1]["end"] < .1:
                    out[-1]["end"] = w["end"]
                else:
                    out.append({"start": w["start"], "end": w["end"]})
        return out
    return {"dialogue": sorted(({"char": k, "name": names.get(k, "UNKNOWN"), **{**v, "scenes": len(v["scenes"])}} for k, v in talk.items()), key=lambda d: -d["seconds"]),
            "languages": dict(langs.most_common()), "pacing": pace, "shot_sizes": dict(Counter(i["size"] or "no face" for i in info).most_common()),
            "camera": dict(Counter(i["camera"] for i in info).most_common()), "motifs": motifs,
            "asl": sum(s["end"] - s["start"] for s in shots) / len(shots) if shots else 0,
            "music": spans(lambda w: w["music"] > .35), "silence": spans(lambda w: w["silent"])}


PROMPT = """Below is a scene list reconstructed from a film's footage. Analyse its structure using only this list.
- acts: three acts, each with first_scene, last_scene and a one-sentence reason. Together they cover every scene in order.
- turning_points: 2 to 6 scenes where the direction of the story changes; what changes, one sentence.
- arcs: for up to 5 most present characters, what observably changes for them between their first and last scenes, one sentence, with the scene numbers that show it.
Cite only scene numbers in the list. Say plainly if the material is too short to show a change.

{scenes}"""


def stage(ctx):
    names, scenes, els = load_all(ctx.db, ctx.id)
    if len(scenes) < 3:
        ctx.save("analysis", {"note": "Too few scenes for a structural reading."})
        return
    by = defaultdict(list)
    for e in els:
        by[e["scene_id"]].append(e)
    budget = max(120, min(600, 70000 // len(scenes)))
    txt = []
    for s in scenes:
        h = next((e["text"] for e in by[s["id"]] if e["type"] == "heading"), "")
        body = " ".join(fill(e["text"], names) if e["type"] == "action" else f"{names.get(e['char_id'], '?')}: {e['roman']}"
                        for e in by[s["id"]] if e["type"] in ("action", "dialogue"))
        txt.append(f"Scene {s['n']} ({s['end'] - s['start']:.0f}s) {h}: {body[:budget]}")
    schema = obj(acts=arr(obj(first_scene=INT, last_scene=INT, reason=STR), 3), turning_points=arr(obj(scene=INT, change=STR), 6),
                 arcs=arr(obj(character=STR, change=STR, scenes=arr(INT, 8)), 5))
    with LLM(ctx, slots=1, ctx_per_slot=32768) as llm:
        r = llm.ask(PROMPT.format(scenes="\n".join(txt)), schema, max_tokens=2500)
    if not r:
        raise RuntimeError("the model returned no usable analysis")
    ok = {s["n"] for s in scenes}
    r["turning_points"] = [t for t in r["turning_points"] if t["scene"] in ok]
    r["arcs"] = [{**a, "scenes": [n for n in a["scenes"] if n in ok]} for a in r["arcs"]]
    ctx.save("analysis", {**r, "model": llm.name})
