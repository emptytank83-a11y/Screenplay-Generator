"""Local web server. Binds to 127.0.0.1 only: it can read any movie file the user points it at."""
import json
import re
import shutil
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote, unquote

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import analysis, export, pipeline, sidebyside
from .core import DATA, ROOT, db, init_db, movie_dir, row
from .media import probe

EXTS = {".mp4", ".mkv", ".mov", ".avi", ".m4v", ".webm"}


@asynccontextmanager
async def lifespan(_):
    init_db()
    threading.Thread(target=pipeline.worker, daemon=True).start()
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])  # blocks DNS rebinding


@app.middleware("http")
async def same_origin(req: Request, call):
    """Other websites open in the same browser must not be able to change or start anything here."""
    o = req.headers.get("origin")
    if req.method not in ("GET", "HEAD") and o and o.split("//")[-1] != req.headers.get("host"):
        return Response("cross-origin request refused", 403)
    return await call(req)


def movie(c, mid):
    r = c.execute("SELECT * FROM movies WHERE id=?", (mid,)).fetchone()
    if not r:
        raise HTTPException(404, "No such movie")
    return row(r, "meta", "options")


def art(mid):
    def load(name):
        p = movie_dir(mid) / f"{name}.json"
        return json.loads(p.read_text("utf-8")) if p.exists() else []
    return load


def register(path, title, options):
    try:
        meta = probe(path)
    except (ValueError, KeyError, StopIteration) as e:
        raise HTTPException(400, f"Cannot read this movie: {e}")
    with db() as c:
        mid = c.execute("INSERT INTO movies(title,path,meta,options,created) VALUES(?,?,?,?,?)",
                        (title, str(path), json.dumps(meta), json.dumps(options), time.time())).lastrowid
    pipeline.enqueue(mid)
    return {"id": mid}


def clean_options(o):
    langs = [l for l in o.get("languages", []) if re.fullmatch(r"[a-z]{2,3}", str(l))]
    return {**({"languages": langs} if langs else {}), **({"audio_track": int(o["audio_track"])} if o.get("audio_track") else {})}


@app.get("/api/movies")
def movies():
    with db() as c:
        out = [row(r, "meta", "options") for r in c.execute("SELECT * FROM movies ORDER BY created DESC")]
        for m in out:
            js = [dict(r) for r in c.execute("SELECT stage,status,progress FROM jobs WHERE movie_id=? ORDER BY seq", (m["id"],))]
            m["done"], m["stages"] = sum(j["status"] == "done" for j in js), len(js)
            m["state"] = next((s for s in ("failed", "running", "queued", "paused") if any(j["status"] == s for j in js)), "done")
            m["meta"] = {k: m["meta"].get(k) for k in ("duration", "width", "height")}
        return out


@app.post("/api/movies/open")
def open_path(body: dict = Body(...)):
    """Use a movie where it already is, without copying gigabytes."""
    p = Path(str(body.get("path", "")).strip().strip('"'))
    if not p.is_absolute() or p.suffix.lower() not in EXTS or not p.is_file():
        raise HTTPException(400, "Give the full path of an MP4, MKV, MOV, AVI or WebM file")
    return register(p, body.get("title") or p.stem, clean_options(body))


@app.put("/api/movies/upload")
async def upload(req: Request, name: str, languages: str = ""):
    name = Path(unquote(name)).name
    if Path(name).suffix.lower() not in EXTS:
        raise HTTPException(400, "Supported formats: MP4, MKV, MOV, AVI, WebM")
    size = int(req.headers.get("content-length") or 0)
    DATA.mkdir(parents=True, exist_ok=True)
    if size * 1.5 > shutil.disk_usage(DATA).free:
        raise HTTPException(507, "Not enough free disk space for this movie")
    d = DATA / "uploads"
    d.mkdir(exist_ok=True)
    dst = d / f"{int(time.time() * 1000)}_{re.sub(r'[^\w. -]', '_', name)}"
    try:
        with open(dst, "wb") as f:  # streamed to disk, so size is limited by the disk and not by memory
            async for chunk in req.stream():
                f.write(chunk)
        if size and dst.stat().st_size != size:
            raise HTTPException(400, "The upload was cut short")
        return register(dst, Path(name).stem, clean_options({"languages": [l for l in languages.split(",") if l]}))
    except BaseException:
        dst.unlink(missing_ok=True)
        raise


@app.delete("/api/movies/{mid}")
def remove(mid: int):
    with db() as c:
        m = movie(c, mid)
        pipeline.stop(mid)
        sidebyside.stop(mid)
        time.sleep(.3)
        c.execute("DELETE FROM movies WHERE id=?", (mid,))
    shutil.rmtree(movie_dir(mid), ignore_errors=True)
    if Path(m["path"]).parent == DATA / "uploads":  # only our own copy; a movie opened in place is never touched
        Path(m["path"]).unlink(missing_ok=True)
    return {}


@app.get("/api/movies/{mid}/jobs")
def jobs(mid: int):
    with db() as c:
        js = [dict(r) for r in c.execute("SELECT * FROM jobs WHERE movie_id=? ORDER BY seq", (mid,))]
    return [{**j, "label": pipeline.LABELS[j["stage"]]} for j in js]


@app.post("/api/movies/{mid}/process")
def process(mid: int, body: dict = Body({})):
    a, s = body.get("action"), body.get("stage")
    with db() as c:
        movie(c, mid)
        if a == "rerun":
            if s not in pipeline.NAMES:
                raise HTTPException(400, "Unknown stage")
            edited = c.execute("SELECT count(*) FROM elements WHERE movie_id=? AND status='user_verified'", (mid,)).fetchone()[0]
            named = c.execute("SELECT count(*) FROM characters WHERE movie_id=? AND named_by='user'", (mid,)).fetchone()[0]
            lost = [f"{edited} line(s) you edited or approved"] * (edited > 0 and pipeline.NAMES.index(s) <= pipeline.NAMES.index("screenplay")) \
                + [f"{named} character name(s) you gave"] * (named > 0 and pipeline.NAMES.index(s) <= pipeline.NAMES.index("characters"))
            if lost and not body.get("force"):
                raise HTTPException(409, f"This rebuilds the screenplay and discards {' and '.join(lost)}.")
    if a == "pause":
        pipeline.stop(mid)
    elif a == "resume":
        pipeline.enqueue(mid)
    elif a == "rerun":
        pipeline.enqueue(mid, s)
    else:
        raise HTTPException(400, "Unknown action")
    return {}


@app.get("/api/movies/{mid}/doc")
def doc(mid: int):
    with db() as c:
        m = movie(c, mid)
        names, scenes, els = analysis.load_all(c, mid)
        chars = [row(r, "data") for r in c.execute("SELECT * FROM characters WHERE movie_id=?", (mid,))]
        marks = [dict(r) for r in c.execute("SELECT * FROM bookmarks WHERE movie_id=? ORDER BY t", (mid,))]
    ids = {k: v for k, v in (art(mid)("char_ids") or {}).items()} if (movie_dir(mid) / "char_ids.json").exists() else {}
    seen = [{"char": ids.get(f"f{t['face']}"), "start": round(t["start"], 2), "end": round(t["end"], 2)} for t in art(mid)("tracks") if t["face"]]
    info = art(mid)("shots_info")
    shots = [{"start": s["start"], "end": s["end"], "in": s["in"], **(info[i] if i < len(info) else {})} for i, s in enumerate(art(mid)("shots"))]
    known = {c["id"] for c in chars}
    story = art(mid)("story") or {}
    asks = [{"i": i, **{k: d[k] for k in ("say", "other", "start", "end")}} for i, d in enumerate(story.get("doubts", [])) if d["state"] == "open"] if els else []
    return {"movie": {"id": mid, "title": m["title"], "duration": m["meta"].get("duration", 0), "fps": m["meta"].get("fps", 24), "ready": bool(m["meta"].get("play")),
                      "subs": [{"i": i, "lang": s.get("lang"), "title": s.get("title")} for i, s in enumerate(art(mid)("subs"))]},
            "characters": chars, "scenes": scenes, "elements": els, "bookmarks": marks, "questions": asks, "shots": shots, "appearances": [a for a in seen if a["char"] in known]}


@app.post("/api/movies/{mid}/answers")
def answer(mid: int, body: list = Body(...)):
    """[{i, right, fact}]: right confirms the script; otherwise fact is what the person says instead, and only those passages are written again."""
    with db() as c:
        movie(c, mid)
        if c.execute("SELECT 1 FROM jobs WHERE movie_id=? AND status IN ('running','queued')", (mid,)).fetchone():
            raise HTTPException(409, "Wait until processing has finished")
        names = [(r["id"], r["name"]) for r in c.execute("SELECT id,name FROM characters WHERE movie_id=?", (mid,))]
    p, q = movie_dir(mid) / "story.json", movie_dir(mid) / "answers.json"
    if not p.exists():
        raise HTTPException(404, "There are no questions for this movie")
    st, known = json.loads(p.read_text("utf-8")), json.loads(q.read_text("utf-8")) if q.exists() else []
    vis = art(mid)("vision")
    for a in body:
        i = a.get("i")
        if not isinstance(i, int) or not 0 <= i < len(st["doubts"]) or st["doubts"][i]["state"] != "open":
            raise HTTPException(400, "Unknown question")
        d, fact = st["doubts"][i], re.sub(r"[{}\s]+", " ", str(a.get("fact") or "")).strip()[:300]
        if a.get("skip"):
            d["state"] = "skipped"
            continue
        if not a.get("right") and not fact:
            raise HTTPException(400, "Say what is really happening")
        for cid, n in sorted(names, key=lambda x: -len(x[1])):
            fact = re.sub(rf"(?<!\w){re.escape(n)}(?!\w)", "{c%d}" % cid, fact, flags=re.I)
        d["fact"], d["state"] = fact, "right" if a.get("right") else "wrong"
        spans = [st["groups"][g] for g in d["groups"]]
        known.append({"fact": d["say"] if a.get("right") else f"{fact} It is wrong that: {d['say']}", "times": [[vis[x[1]]["start"], vis[x[2]]["end"]] for x in spans]})
    q.write_text(json.dumps(known, ensure_ascii=False), "utf-8")
    p.write_text(json.dumps(st, ensure_ascii=False), "utf-8")
    redo = any(d["state"] == "wrong" and not d.get("applied") for d in st["doubts"])
    if redo:
        pipeline.correct(mid)
    return {"rewriting": redo}


@app.patch("/api/elements/{eid}")
def edit(eid: int, body: dict = Body(...)):
    ok = {"roman", "native", "text", "paren", "ext", "char_id", "status"}
    sets = {k: v for k, v in body.items() if k in ok}
    if not sets or "status" in sets and sets["status"] not in ("user_verified", "needs_review"):
        raise HTTPException(400, "Nothing valid to change")
    with db() as c:
        e = c.execute("SELECT * FROM elements WHERE id=?", (eid,)).fetchone()
        if not e:
            raise HTTPException(404, "No such element")
        if sets.get("char_id") is not None and not c.execute("SELECT 1 FROM characters WHERE id=? AND movie_id=?", (sets["char_id"], e["movie_id"])).fetchone():
            raise HTTPException(400, "That character belongs to another movie")
        if "text" in sets:  # typed names become live references again, so later renames still reach this line
            for r in sorted(c.execute("SELECT id,name FROM characters WHERE movie_id=?", (e["movie_id"],)).fetchall(), key=lambda r: -len(r["name"])):
                names = "|".join(re.escape(n) for n in (r["name"], r["name"].title()))  # as the page shows them; "a young man" stays plain words
                sets["text"] = re.sub(rf"(?<![\w{{])(?:{names})(?!\w)", "{c%d}" % r["id"], sets["text"])
        sets.setdefault("status", "user_verified")  # a line a person has corrected is no longer the machine's guess
        c.execute(f"UPDATE elements SET {','.join(k + '=?' for k in sets)} WHERE id=?", (*sets.values(), eid))
        return row(c.execute("SELECT * FROM elements WHERE id=?", (eid,)).fetchone(), "data")


@app.patch("/api/characters/{cid}")
def rename(cid: int, body: dict = Body(...)):
    """Rename everywhere at once. Taking another character's name merges the two."""
    name = re.sub(r"[{}\s]+", " ", str(body.get("name", ""))).strip().upper()[:60]
    if not name:
        raise HTTPException(400, "A character needs a name")
    with db() as c:
        ch = c.execute("SELECT * FROM characters WHERE id=?", (cid,)).fetchone()
        if not ch:
            raise HTTPException(404, "No such character")
        other = c.execute("SELECT * FROM characters WHERE movie_id=? AND name=? AND id!=?", (ch["movie_id"], name, cid)).fetchone()
        if not other:
            c.execute("UPDATE characters SET name=?, named_by='user' WHERE id=?", (name, cid))
            return {"merged": False}
        if not body.get("merge"):
            raise HTTPException(409, f"{name} already exists. Merge the two characters?")
        c.execute("BEGIN IMMEDIATE")
        c.execute("UPDATE elements SET char_id=? WHERE char_id=?", (other["id"], cid))
        a, b = "{c%d}" % cid, "{c%d}" % other["id"]
        c.execute("UPDATE elements SET text=replace(text,?,?) WHERE movie_id=?", (a, b, ch["movie_id"]))
        c.execute("DELETE FROM characters WHERE id=?", (cid,))
        c.execute("UPDATE characters SET named_by='user' WHERE id=?", (other["id"],))
        c.execute("COMMIT")
    p = movie_dir(ch["movie_id"]) / "char_ids.json"
    if p.exists():
        p.write_text(json.dumps({k: other["id"] if v == cid else v for k, v in json.loads(p.read_text()).items()}))
    return {"merged": True}


@app.post("/api/movies/{mid}/characters")
def add_character(mid: int, body: dict = Body(...)):
    name = re.sub(r"[{}\s]+", " ", str(body.get("name", ""))).strip().upper()[:60]
    with db() as c:
        movie(c, mid)
        if not name or c.execute("SELECT 1 FROM characters WHERE movie_id=? AND name=?", (mid, name)).fetchone():
            raise HTTPException(400, "Choose a new, non-empty name")
        return {"id": c.execute("INSERT INTO characters(movie_id,name,named_by) VALUES(?,?,'user')", (mid, name)).lastrowid}


@app.post("/api/movies/{mid}/bookmarks")
def bookmark(mid: int, body: dict = Body(...)):
    with db() as c:
        movie(c, mid)
        return {"id": c.execute("INSERT INTO bookmarks(movie_id,t,note) VALUES(?,?,?)", (mid, float(body["t"]), str(body.get("note", ""))[:2000])).lastrowid}


@app.patch("/api/bookmarks/{bid}")
def edit_bookmark(bid: int, body: dict = Body(...)):
    with db() as c:
        c.execute("UPDATE bookmarks SET note=? WHERE id=?", (str(body.get("note", ""))[:2000], bid))
    return {}


@app.delete("/api/bookmarks/{bid}")
def drop_bookmark(bid: int):
    with db() as c:
        c.execute("DELETE FROM bookmarks WHERE id=?", (bid,))
    return {}


@app.get("/api/movies/{mid}/analysis")
def get_analysis(mid: int):
    with db() as c:
        movie(c, mid)
        return {"measured": analysis.measure(c, mid, art(mid)), "reading": art(mid)("analysis") or None}


@app.get("/api/movies/{mid}/video")
def video(mid: int):
    with db() as c:
        p = movie(c, mid)["meta"].get("play")
    if not p or not Path(p).is_file():
        raise HTTPException(404, "The playback copy is not ready")
    return FileResponse(p, media_type="video/webm" if p.lower().endswith(".webm") else "video/mp4")  # answers Range requests


@app.get("/api/movies/{mid}/subs.vtt")
def subs(mid: int, kind: str = "roman", i: int = 0):
    with db() as c:
        m = movie(c, mid)
        if kind == "embedded":
            s = art(mid)("subs")
            if not 0 <= i < len(s):
                raise HTTPException(404)
            body = "WEBVTT\n\n" + "".join(f"{export.tc(q['start'], '.')} --> {export.tc(q['end'], '.')}\n{q['text']}\n\n" for q in s[i]["cues"])
        else:
            body = export.export(c, m, "vtt", native=kind == "native")
    return Response(body, media_type="text/vtt; charset=utf-8", headers={"Cache-Control": "no-store"})


@app.get("/api/movies/{mid}/face/{name}")
def face(mid: int, name: str):
    if not re.fullmatch(r"\d+_\d+\.jpg", name) or not (movie_dir(mid) / "faces" / name).exists():
        raise HTTPException(404)
    return FileResponse(movie_dir(mid) / "faces" / name)


@app.get("/api/movies/{mid}/export/{fmt}")
def do_export(mid: int, fmt: str, native: bool = False, stamps: bool = False, annotations: bool = False):
    if fmt not in export.FORMATS:
        raise HTTPException(404, "Unknown format")
    with db() as c:
        m = movie(c, mid)
        extra = art(mid)("analysis") or {}
        if annotations and fmt == "json":
            extra = {"reading": extra, "measured": analysis.measure(c, mid, art(mid))}
        data = export.export(c, m, fmt, native, stamps, annotations, extra)
    return Response(data, media_type=export.FORMATS[fmt], headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(m['title'])}.{fmt}"})


@app.get("/api/movies/{mid}/sidebyside")
def side_status(mid: int):
    return sidebyside.status(mid)


@app.post("/api/movies/{mid}/sidebyside")
def side_start(mid: int, body: dict = Body({})):
    with db() as c:
        m = movie(c, mid)
        d = analysis.load_all(c, mid)
    play = m["meta"].get("play")
    if not d[2] or not play or not Path(play).is_file():
        raise HTTPException(409, "The screenplay has to be finished first")
    if m["meta"]["duration"] * 1e6 > shutil.disk_usage(DATA).free:  # about 1 MB a second at worst
        raise HTTPException(507, "Not enough free disk space for this video")
    if not sidebyside.start(mid, m["meta"], d, bool(body.get("native"))):
        raise HTTPException(409, "This video is already being made")
    return {}


@app.delete("/api/movies/{mid}/sidebyside")
def side_stop(mid: int):
    sidebyside.stop(mid)
    return {}


@app.get("/api/movies/{mid}/sidebyside.mp4")
def side_file(mid: int):
    with db() as c:
        m = movie(c, mid)
    if not sidebyside.file(mid).exists():
        raise HTTPException(404, "This video has not been made yet")
    return FileResponse(sidebyside.file(mid), media_type="video/mp4", filename=f"{m['title']} - film and script.mp4")


app.mount("/", StaticFiles(directory=ROOT / "web", html=True))


if __name__ == "__main__":
    import os
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8765)))
