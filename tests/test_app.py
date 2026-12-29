"""Character linking, screenplay assembly, exports and the HTTP API, on a tiny hand-made film. No model is loaded.
Run: python -m tests.test_app"""
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
import xml.etree.ElementTree as ET

TMP = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
os.environ["WORKSTATION_DATA"] = TMP.name

from fastapi.testclient import TestClient

from app import characters as C, export as X, screenplay as S, server, sidebyside as B, story as T, verify as V
from app.analysis import load_all
from app.core import db, init_db
from app.media import probe


from app import pipeline


def utt(s, e, spk, who=None, **k):
    return {"start": s, "end": e, "spk": spk, "spk_conf": .8, "lips": [], "lang": "ta", "lang_p": .9, "native": "வா", "roman": "Vaa.", "roman_conf": .9, "words": [],
            "seg": 0, "engine": "x", "overlap": False, **k}


def test_voices_follow_lips():
    u = [utt(0, 2, 0, lips=[(1, 1.0)]), utt(3, 5, 0, lips=[(1, .9), (2, -1)]), utt(6, 7, 0), utt(8, 9, 1), utt(10, 11, None)]
    vf = C.link_voices(u)
    assert vf[0][0] == 1 and 1 not in vf
    C.attribute(u, vf)
    assert [x["who"] for x in u] == [("f", 1), ("f", 1), ("f", 1), ("v", 1), None]
    assert u[0]["seen"] and not u[2]["seen"] and u[2]["who_conf"] < u[0]["who_conf"]


def test_names_need_evidence():
    assert C.supported("Meera", "Meera, inga vaa!") and not C.supported("Meera", "Inga vaa!")
    class Fake:
        def ask(self, *a, **k):
            return {"names": [{"label": "C1", "name": "Meera", "line": 0, "how": "addressed"}, {"label": "C1", "name": "Meera", "line": 2, "how": "addressed"},
                              {"label": "C0", "name": "Arjun", "line": 1, "how": "addressed"}, {"label": "C0", "name": "Meera", "line": 0, "how": "addressed"}]}
    got = C.find_names(Fake(), [("C0", "Meera, vaa!", 1), ("C1", "Enna?", 2), ("C0", "Meera!", 3)], [], lambda f: None)
    assert set(got) == {"C1"} and got["C1"][0] == "MEERA"


def test_letter_gives_the_name():
    class Fake:
        def ask(self, *a, **k):
            return {"names": [{"label": "C0", "name": "Regina", "line": 0, "how": "letter"}, {"label": "C1", "name": "Regina", "line": 0, "how": "letter"}]}
    got = C.find_names(Fake(), [("C0", "My dear Regina, I hope you're well.", 1), ("C1", "And?", 2)], [], lambda f: None)
    assert set(got) == {"C0"} and got["C0"][0] == "REGINA", "only the one who reads it"
    Fake.ask = lambda *a, **k: {"names": [{"label": "letter", "name": "Regina", "line": 0, "how": "letter"}]}
    assert set(C.find_names(Fake(), [("C0", "My dear Regina, I hope you're well.", 1)], [], lambda f: None)) == {"C0"}
    assert C.sex_of("woman, 30s, with a man's hat") == "f" and C.sex_of("male, 40s") == "m" and C.sex_of("40s, hat") is None


def test_nameless_people_are_numbered():
    got = C.number([(("f", 5), "man", 40), (("f", 2), "man", 3), (("f", 1), "woman", 9), (("v", 7), "voice", 1), (("f", 8), "unknown", 2)])
    assert got == {("f", 2): "MAN 1", ("f", 5): "MAN 2", ("f", 1): "WOMAN 1", ("v", 7): "VOICE 1", ("f", 8): "PERSON 1"}


def shot(i, a, b, how="cut"):
    return {"i": i, "start": a, "end": b, "in": how, "luma": 90}


def beat(i, a, b, act, loc, ids=(), **k):
    return {"i": i, "shot": i, "start": a, "end": b, "action": act, "location": loc, "setting": "INT", "time_of_day": "NIGHT", "ids": list(ids), "environment": "", **k}


def test_scene_boundaries():
    shots = [shot(0, 0, 5), shot(1, 5, 9), shot(2, 9, 14), shot(3, 14, 20, "dissolve")]
    f = [{"over": False, "same": False}, {"over": True, "same": False}, {"over": False, "same": False}, {"over": True, "same": True}]
    assert S.split_scenes(shots, f, {0: {}, 1: {}, 2: {}, 3: {}}) == [(0, 2), (2, 3), (3, 4)]
    f[1]["look"], f[2]["look"] = True, False
    assert S.split_scenes(shots, f, {1: {}, 2: {}}) == [(0, 1), (1, 4)], "the pictures settle a cut under running speech"
    f[1]["same"] = True
    assert S.split_scenes(shots, f, {1: {}}) == [(0, 4)], "back at an earlier camera setup"


def test_filler_removed():
    assert S.tokens("P1 sits still, looking down with a neutral expression.", [1], {1: 5}) == "{c5} sits still, looking down."
    assert S.tokens("P1 stands still, expression neutral.", [1], {1: 5}) == "{c5} stands still."
    assert S.tokens("P1 runs. the camera follows her movement closely.", [1], {1: 5}) == "{c5} runs."
    assert S.tokens("P1 waves", [1], {1: 5}) == "{c5} waves."


class FakeFilm:
    there, looks = {i: {7} for i in range(9)}, {7: {"sex": "man", "look": "40s"}}
    vis = [beat(i, i * 2, i * 2 + 2, "P1 eats.", "x", [1]) for i in range(9)]
    who = lambda self, a, b: ""


def test_story_lines():
    assert T.clean("He taps the table. The camera moves in. She nods, emphasizing her anger.") == "He taps the table. She nods."
    assert T.clean("P3 asks P2 what she will do. P2 looks at the letter and speaks to P1. The old man slowly talks to her.") == "P2 looks at the letter."
    assert T.clean("P1 opens the bag while talking to P2. He tells her about it.") == "P1 opens the bag." and T.silent(['SHOT 3 (1.0 s) Heard: "a wallet"', 5]) == ["SHOT 3", 5]
    assert T.windows([3, 3, 3], 6) == [(0, 1), (2, 2)] and T.windows([9], 6) == [(0, 0)] and T.windows([], 6) == []
    p = lambda f, place, kind="present": {"first": f, "place": place, "kind": kind, "happens": "."}
    got = T.tidy_parts([p(2, "Kitchen"), p(4, "kitchen"), p(5, "Studio", "imagined"), p(3, "x"), p(99, "y")][:3], 0, 8)
    assert [(x["first"], x["last"], x["kind"]) for x in got] == [(0, 4, "present"), (5, 8, "imagined")], "no gaps, same place joined"
    line = lambda t: {"beat": 0, "text": t, "verdict": "yes", "note": "", "removed": ""}
    assert T.fresh([line("P7 is moving chopsticks."), line("P7 stands up.")], ["{c7} moves chopsticks."]) == [line("P7 stands up.")]


def test_wrong_claim_is_looked_at_again():
    said = iter([{"lines": [{"shot": 1, "text": "P7 eats with chopsticks."}]},
                 {"lines": [{"line": 0, "claims": [{"claim": "eats", "seen": "he taps the table", "verdict": "no"}], "fixed": ""}]},
                 {"lines": [{"shot": 1, "text": "P7 taps the table with P3."}]},
                 {"lines": [{"line": 0, "claims": [{"claim": "taps", "seen": "yes", "verdict": "yes"}], "fixed": ""}]}])
    asked = []
    class Fake:
        def ask(self, prompt, *a, **k):
            asked.append(prompt[-1])
            return next(said)
    got = T.compile_group(FakeFilm(), Fake(), {"first": 0, "place": "Kitchen", "around": "", "props": []}, 0, 2, [], [])
    assert [l["text"] for l in got] == ["{c7} taps the table with someone."] and "he taps the table" in asked[2]


def test_questions():
    """At most four, only where the picture does not back the script, one per subject."""
    n = 9
    film, groups = FakeFilm(), [(0, i, i) for i in range(n)]
    film.char = {1: 7}
    written = [[{"beat": i, "text": "{c7} taps a stick%d." % i, "verdict": "yes", "note": "", "removed": ""}] for i in range(n)]
    class Fake:
        def ask(self, prompt, schema, **k):
            if "points" in schema["properties"]:
                some = [int(x) for x in re.findall(r"PASSAGE (\d+)", prompt)]
                return {"points": [{"passage": i, "kind": "doing", "say": "P7 taps.", "other": "P7 eats.", "word": f"stick{i}"} for i in some][:3]}
            return {"answer": "B" if "SURE" in prompt[0] else "A"}
    pics = lambda spans: ([f"{a}"] for a, b in spans)
    got = T.doubts(film, Fake(), [{"kind": "present", "happens": ""}], groups, written, pics, lambda f: None)
    assert 0 < len(got) <= T.QUESTIONS and all(d["say"] == "{c7} taps." for d in got)
    class Sure(Fake):
        def ask(self, prompt, schema, **k):
            return super().ask(prompt, schema) if "points" in schema["properties"] else {"answer": "A" if "A: P7 taps." in prompt[-1] else "B"}
    assert T.doubts(film, Sure(), [{"kind": "present", "happens": ""}], groups, written, pics, lambda f: None) == [], "no question when the picture settles it"
    class Object(Sure):
        def ask(self, prompt, schema, **k):
            r = super().ask(prompt, schema)
            return {"points": [{**p, "word": "cigarette", "say": "P7 sits at the table and holds a cigarette.", "other": "P7 sits at the table and holds chopsticks."} for p in r["points"]]} if "points" in r else {"answer": "A" if "A: P7 sits at the table and holds a cig" in prompt[-1] else "B"}
    part = {"kind": "present", "happens": "", "props": ["chopsticks", "table"]}
    assert T.doubts(film, Object(), [part], groups, written, pics, lambda f: None), "an object the whole viewing never saw is always asked about"


def test_answers():
    m = seed()
    api = TestClient(server.app, base_url="http://127.0.0.1")
    d = Path(os.environ["WORKSTATION_DATA"]) / str(m)
    d.mkdir(exist_ok=True)
    (d / "vision.json").write_text(json.dumps([beat(0, 0, 10, "", "x")]))
    q = {"kind": "doing", "group": 0, "groups": [0], "word": "door", "say": "{c7} opens the door.", "other": "{c7} shuts the door.", "start": 0, "end": 8, "state": "open"}
    (d / "story.json").write_text(json.dumps({"parts": [], "groups": [[0, 0, 0]], "written": [[]], "there": {}, "doubts": [q, q]}))
    assert [x["i"] for x in api.get(f"/api/movies/{m}/doc").json()["questions"]] == [0, 1]
    post = lambda b: api.post(f"/api/movies/{m}/answers", json=b)
    assert post([{"i": 0}]).status_code == 400 and post([{"i": 5, "right": True}]).status_code == 400
    assert post([{"i": 0, "right": True}]).json() == {"rewriting": False}
    assert post([{"i": 1, "fact": "Meera paints the door"}]).json() == {"rewriting": True}
    said = json.loads((d / "answers.json").read_text("utf-8"))
    assert said[1]["fact"].startswith("{c7} paints the door") and said[1]["times"] == [[0, 10]] and api.get(f"/api/movies/{m}/doc").json()["questions"] == []
    assert [j["stage"] for j in api.get(f"/api/movies/{m}/jobs").json()] == ["corrections"]


def test_pronouns():
    assert S.pronouns("{c1} lifts a bag. {c1} smiles.", {1: "man"}) == "{c1} lifts a bag. He smiles."
    assert S.pronouns("Desk, chairs. {c1} stands. {c1} waves.", {1: "man"}) == "Desk, chairs. {c1} stands. He waves."
    assert S.pronouns("{c1} waves. {c2} waves.", {1: "man", 2: "man"}) == "{c1} waves. {c2} waves."


def test_one_cue_while_somebody_keeps_talking():
    e = lambda t, who=1, **k: {"type": "dialogue", "start": t, "end": t + 1, "char_id": who, "ext": None, "paren": None, "roman": f"Line {t}.", "scene_id": 1, "data": {}, **k}
    got = [b[:2] for b in X.script({1: "MAN 1", 2: "WOMAN 1"}, [{"id": 1, "n": 1}], [e(1), e(9, ext="O.S."), e(11, paren="whispering"), e(13, 2)])]
    assert got == [("character", "MAN 1"), ("dialogue", "Line 1. Line 9."), ("paren", "(whispering)"), ("dialogue", "Line 11."), ("character", "WOMAN 1"), ("dialogue", "Line 13.")]


def film():
    shots = [shot(0, 0, 10), shot(1, 10, 20, "dissolve"), shot(2, 20, 30)]
    vis = [beat(0, 0, 10, "P1 opens the door. P9 waits.", "kitchen", [1]), beat(1, 10, 20, "Rain falls on an empty street.", "street", setting="EXT", on_screen_text="GRAND HOTEL", text_kind="sign"),
           beat(2, 20, 30, "", "street", [1], setting="EXT")]
    lines = [utt(1, 2, 0, char=7, seen=True, who_conf=.9), utt(2.5, 3, 0, char=7, seen=True, who_conf=.9),
             utt(12, 13, 0, char=7, seen=False, who_conf=.6), utt(14, 15, 1, char=8, seen=False, who_conf=.5, lang="en", native="Stop!", roman="Stop!", lang_p=.9)]
    snd = [{"start": 16, "end": 18, "fx": {"THUNDER": .8}, "singing": 0, "voice": None, "silent": False, "music": 0}]
    story = {"parts": [{"first": 0, "kind": "present"}, {"first": 1, "kind": "imagined"}], "groups": [[0, 0, 0], [1, 1, 2]], "there": {"0": [7]},
             "written": [[{"beat": 0, "text": "{c7} opens the door. Someone waits.", "verdict": "yes", "note": ""}], [{"beat": 1, "text": "Rain falls on an empty street.", "verdict": "unsure", "note": "dark"}]]}
    return S.compose(None, shots, vis, lines, snd, [(0, 1), (1, 3)], {0: {"location": "Kitchen"}, 1: {"location": "Street"}}, {1: 7}, story)


def test_compose():
    (s1, e1), (s2, e2) = film()
    assert [e["type"] for e in e1] == ["heading", "action", "dialogue", "dialogue", "transition"]
    assert e1[0]["text"] == "INT. KITCHEN - NIGHT" and e1[-1]["text"] == "DISSOLVE TO:"
    assert e1[1]["text"] == "{c7} opens the door. Someone waits." and e1[1]["data"]["intro"] == [7]
    assert e2[0]["text"] == "EXT. STREET - NIGHT (IMAGINED)" and (e2[1]["end"], e2[1]["data"]["seen"]) == (30, False)
    d = [e for e in e2 if e["type"] == "dialogue"]
    assert d[1]["paren"] == "in English" and d[1]["ext"] is None
    assert d[0]["ext"] == "O.S.", d[0]["ext"]
    back = [beat(0, 0, 9, "", "x", [], people=[{"label": "", "look": "man from behind"}])]
    assert S.on_camera(utt(1, 2, 0, char=7), back, {1: 7}) and not S.on_camera(utt(1, 2, 0, char=7), [beat(0, 0, 9, "", "x")], {1: 7})
    assert any(e.get("text") == "SOUND: THUNDER." for e in e2) and any(e.get("text") == 'ON SCREEN: "GRAND HOTEL"' for e in e2)


def test_romanization_check():
    assert V.roman_score("ok", "ok", .9)[0] == 1 and V.roman_score("வா", "வா", .9)[0] == .1
    assert V.similar("epdi irukkinga", "eppadi irukkiinga") > .9 > .5 > V.similar("epdi irukkinga", "how are you")


def seed():
    init_db()
    with db() as c:
        m = c.execute("INSERT INTO movies(title,path,meta,created) VALUES('Test & <Film>','x.mp4','{\"duration\":30}',0)").lastrowid
        for i, n in ((7, "MEERA"), (8, "YOUNG MAN")):
            c.execute("INSERT OR REPLACE INTO characters(id,movie_id,name,named_by) VALUES(?,?,?,'x')", (i, m, n))
        o = 0
        for sc, els in film():
            sid = c.execute('INSERT INTO scenes(movie_id,n,start,"end",data) VALUES(?,?,?,?,?)', (m, sc["n"], sc["start"], sc["end"], json.dumps(sc))).lastrowid
            for e in els:
                o += 1
                c.execute('INSERT INTO elements(movie_id,scene_id,ord,type,start,"end",char_id,lang,native,roman,text,paren,ext,data) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                          (m, sid, o, e["type"], e["start"], e["end"], e.get("char"), e.get("lang"), e.get("native"), e.get("roman"), e.get("text"), e.get("paren"), e.get("ext"), json.dumps(e["data"])))
    return m


def test_wrap():
    assert X.wrap("one two three", 7) == ["one two", "three"]
    j = X.wrap("これはとても長い日本語の台詞です", 10)
    assert "".join(j) == "これはとても長い日本語の台詞です" and all(X.cols(l) <= 10 for l in j)


def test_exports():
    m = seed()
    api = TestClient(server.app, base_url="http://127.0.0.1")  # not entered as a context, so the queue worker stays off
    get = lambda f, q="": api.get(f"/api/movies/{m}/export/{f}{q}")
    fo = get("fountain").text
    assert "INT. KITCHEN - NIGHT" in fo and "@MEERA" in fo and "MEERA opens the door" in fo and "Vaa. Vaa." in fo and "> DISSOLVE TO:" in fo and "வா" not in fo
    assert "வா" in get("txt", "?native=true").text and "[00:00:01] MEERA" in get("txt", "?stamps=true").text
    root = ET.fromstring(get("fdx").content)
    assert [p.get("Type") for p in root.find("Content")][:4] == ["Scene Heading", "Action", "Character", "Dialogue"]
    for q in ("", "?native=true"):
        assert get("pdf", q).content.startswith(b"%PDF")
    j = get("json", "?annotations=true").json()
    assert j["elements"][2]["romanized"] == "Vaa." and j["elements"][2]["character"] == "MEERA" and "measured" in j["analysis"]
    assert "00:00:01,000 --> 00:00:02,000\nVaa." in get("srt").text and get("vtt").text.startswith("WEBVTT\n\n00:00:01.000")
    assert get("exe").status_code == 404


def test_side_by_side():
    m, d = seed(), Path(tempfile.mkdtemp())
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=320x136:r=10:d=30", "-f", "lavfi", "-i", "sine=d=30", "-c:a", "aac", str(d / "f.mp4")], check=True)
    with db() as c:
        names, scenes, els = load_all(c, m)
    rows, span, total = B.layout(X.script(names, scenes, els, join=False), False)
    path = list(B.follow(els, span, 10, 300))
    first, second = [e["id"] for e in els if e["type"] == "dialogue"][:2]
    assert first in path[15][0] and first not in path[21][0] and second in path[27][0], "lit exactly while spoken"
    assert abs(path[145][1] - (span[[e["id"] for e in els if e["type"] == "dialogue"][3]][0] - B.TOP) * B.ROW) < 200 and path[-1][1] > path[0][1]
    for native in (False, True):
        assert B.render(names, scenes, els, {"duration": 30, "fps": 10, "play": str(d / "f.mp4")}, d / "o.mp4", native)
        i = probe(d / "o.mp4")
        assert (i["width"], i["height"]) == (1920, 1080) and abs(i["duration"] - 30) < .15 and i["audio"]
    (d / "o.mp4").unlink()
    assert B.render(names, scenes, els, {"duration": 30, "fps": 10, "play": str(d / "f.mp4")}, d / "o.mp4", progress=lambda f: f < .3) is False and not list(d.glob("o*"))
    api = TestClient(server.app, base_url="http://127.0.0.1")
    assert api.post(f"/api/movies/{m}/sidebyside").status_code == 409 and api.get(f"/api/movies/{m}/sidebyside").json() == {"state": "none"}


def test_editing():
    m = seed()
    api = TestClient(server.app, base_url="http://127.0.0.1")
    doc = lambda: api.get(f"/api/movies/{m}/doc").json()
    act = next(e for e in doc()["elements"] if e["type"] == "action")
    r = api.patch(f"/api/elements/{act['id']}", json={"text": "Meera sees a young man."}).json()
    assert r["text"] == "{c7} sees a young man." and r["status"] == "user_verified"
    assert api.patch("/api/characters/7", json={"name": "Kaveri"}).json() == {"merged": False}
    assert "Kaveri sees" in api.get(f"/api/movies/{m}/export/txt").text or "KAVERI sees" in api.get(f"/api/movies/{m}/export/txt").text
    assert api.patch("/api/characters/8", json={"name": "kaveri"}).status_code == 409
    assert api.patch("/api/characters/8", json={"name": "kaveri", "merge": True}).json()["merged"]
    assert [c["id"] for c in doc()["characters"]] == [7] and all(e["char_id"] in (7, None) for e in doc()["elements"])
    r = api.post(f"/api/movies/{m}/process", json={"action": "rerun", "stage": "vision"})
    assert r.status_code == 409 and "1 line(s)" in r.json()["detail"] and "character name(s)" in r.json()["detail"], r.text
    b = api.post(f"/api/movies/{m}/bookmarks", json={"t": 3, "note": "x"}).json()["id"]
    assert len(doc()["bookmarks"]) == 1 and api.delete(f"/api/bookmarks/{b}").status_code == 200 and not doc()["bookmarks"]


def test_movies_from_before_the_story_stage():
    import sqlite3
    c = sqlite3.connect(":memory:")
    c.execute("CREATE TABLE jobs(movie_id, stage, seq, status, PRIMARY KEY(movie_id, stage))")
    old = [s for s in pipeline.NAMES if s != "story"]
    c.executemany("INSERT INTO jobs VALUES(?,?,?,?)", [(m, s, i, w) for m, w in ((1, "done"), (2, "queued"), (3, "failed")) for i, s in enumerate(old)])
    pipeline.upgrade(c)
    pipeline.upgrade(c)
    assert [r[0] for r in c.execute("SELECT status FROM jobs WHERE stage='story' ORDER BY movie_id")] == ["done", "queued", "paused"]
    assert [r[0] for r in c.execute("SELECT stage FROM jobs WHERE movie_id=2 ORDER BY seq")] == pipeline.NAMES


def test_other_sites_are_refused():
    api = TestClient(server.app, base_url="http://127.0.0.1")
    assert api.post("/api/movies/open", json={}, headers={"origin": "https://evil.example"}).status_code == 403
    assert api.get("/api/movies", headers={"host": "evil.example"}).status_code == 400
    assert api.post("/api/movies/open", json={"path": "C:/Windows/win.ini"}).status_code == 400
    assert api.get("/api/movies/1/face/..%2f..%2fapp.db").status_code in (404, 400)


if __name__ == "__main__":
    bad = 0
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            try:
                f()
                print("ok", n)
            except Exception:
                import traceback
                bad += 1
                print("FAIL", n)
                traceback.print_exc()
    raise SystemExit(bad > 0)
