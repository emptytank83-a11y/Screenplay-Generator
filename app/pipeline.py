"""Stage registry and the persistent queue.

Each stage runs in its own process (`python -m app.pipeline MOVIE STAGE`): GPU memory is really released between
models, a native crash cannot take the server down, and killing the process is a safe pause because stages checkpoint.
"""
import importlib
import json
import subprocess
import sys
import threading
import time
import traceback

from .core import ROOT, Ctx, db, movie_dir

# stage, label, module:function. Replace a model by pointing its stage at another function with the same artifact.
STAGES = [
    ("ingest", "Extracting audio, subtitles and metadata", "media:ingest"),
    ("shots", "Detecting shots", "media:shots"),
    ("sounds", "Tagging music, effects and silence", "sound:sounds"),
    ("language", "Detecting spoken languages", "speech:language"),
    ("transcribe", "Transcribing dialogue", "speech:transcribe"),
    ("speakers", "Separating speakers", "sound:speakers"),
    ("romanize", "Romanizing dialogue", "romanize:stage"),
    ("faces", "Tracking faces and lips", "faces:stage"),
    ("vision", "Describing what is on screen", "vision:stage"),
    ("characters", "Identifying characters", "characters:stage"),
    ("story", "Following the story and writing the action", "story:stage"),
    ("screenplay", "Reconstructing the screenplay", "screenplay:stage"),
    ("verify", "Verifying every element", "verify:stage"),
    ("analysis", "Analysing structure", "analysis:stage"),
]
EXTRA = [("corrections", "Rewriting with your answers", "story:corrections")]  # only queued on request, see correct()
NAMES = [s[0] for s in STAGES]
LABELS = {s[0]: s[1] for s in STAGES + EXTRA}

_proc, _current, _lock = None, None, threading.Lock()


def enqueue(movie_id, from_stage=None):
    """Queue every stage from `from_stage` on. Without it, only stages that are not already done."""
    stop(movie_id)
    if from_stage == "screenplay" and not (movie_dir(movie_id) / "story.json").exists():
        from_stage = "story"  # done by a version without this stage
    with db() as c:
        start = NAMES.index(from_stage) if from_stage else 0
        for i, s in enumerate(NAMES):
            old = c.execute("SELECT status FROM jobs WHERE movie_id=? AND stage=?", (movie_id, s)).fetchone()
            if old and i < start or old and not from_stage and old["status"] == "done":
                continue
            if from_stage:
                for p in movie_dir(movie_id).glob(f"{s}*.partial.jsonl"):
                    p.unlink()
            c.execute("INSERT INTO jobs(movie_id,stage,seq) VALUES(?,?,?) ON CONFLICT(movie_id,stage) DO UPDATE SET "
                      "status='queued', progress=0, message='', started=NULL, finished=NULL", (movie_id, s, i))
        if from_stage:
            c.execute("DELETE FROM jobs WHERE movie_id=? AND stage='corrections'", (movie_id,))
            if start <= NAMES.index("characters"):  # answers name people by number, and the numbers are about to change
                (movie_dir(movie_id) / "answers.json").unlink(missing_ok=True)
        else:
            c.execute("UPDATE jobs SET status='queued' WHERE movie_id=? AND stage='corrections' AND status!='done'", (movie_id,))


def upgrade(c):
    """Movies added before the story stage existed get it too: waiting if their screenplay still is, otherwise offered as a redo."""
    c.execute("INSERT INTO jobs(movie_id,stage,seq,status) SELECT movie_id,'story',0,CASE status WHEN 'failed' THEN 'paused' ELSE status END "
              "FROM jobs j WHERE stage='screenplay' AND NOT EXISTS (SELECT 1 FROM jobs WHERE movie_id=j.movie_id AND stage='story')")
    c.executemany("UPDATE jobs SET seq=? WHERE stage=?", [(i, s) for i, s in enumerate(NAMES)])


def correct(movie_id):
    with db() as c:
        c.execute("INSERT INTO jobs(movie_id,stage,seq) VALUES(?,'corrections',?) ON CONFLICT(movie_id,stage) DO UPDATE SET "
                  "status='queued', progress=0, message='', started=NULL, finished=NULL", (movie_id, len(NAMES)))


def stop(movie_id):
    """Pause: kill the running stage. Its checkpoint stays, so resuming continues from there."""
    with _lock:
        if _proc and _current and _current[0] == movie_id:
            kill_tree(_proc)
    with db() as c:
        c.execute("UPDATE jobs SET status='paused' WHERE movie_id=? AND status IN ('queued','running')", (movie_id,))


def kill_tree(p):
    if sys.platform == "win32":  # the vision stage owns a llama-server child
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
    else:
        p.kill()


def worker():
    global _proc, _current
    with db() as c:  # anything left running by a previous server crash goes back in the queue
        c.execute("UPDATE jobs SET status='queued' WHERE status='running'")
        upgrade(c)
    while True:
        with db() as c:
            j = c.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY movie_id, seq LIMIT 1").fetchone()
            if j:
                c.execute("UPDATE jobs SET status='running', started=?, message='Loading' WHERE movie_id=? AND stage=?",
                          (time.time(), j["movie_id"], j["stage"]))
        if not j:
            time.sleep(1)
            continue
        mid, stage = j["movie_id"], j["stage"]
        log = movie_dir(mid) / "log.txt"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", encoding="utf-8") as f:
            with _lock:
                _current = (mid, stage)
                _proc = subprocess.Popen([sys.executable, "-X", "utf8", "-m", "app.pipeline", str(mid), stage],
                                         cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
            code = _proc.wait()
        with _lock:
            _proc = _current = None
        with db() as c:
            if code == 0:
                c.execute("UPDATE jobs SET status='done', progress=1, finished=? WHERE movie_id=? AND stage=? AND status='running'",
                          (time.time(), mid, stage))
            else:
                r = c.execute("UPDATE jobs SET status='failed', finished=? WHERE movie_id=? AND stage=? AND status='running'",
                              (time.time(), mid, stage))
                if r.rowcount:  # a real failure, not a pause: hold the later stages
                    c.execute("UPDATE jobs SET status='paused' WHERE movie_id=? AND status='queued'", (mid,))


def run_stage(movie_id, stage):
    ctx = Ctx(movie_id, stage)
    mod, fn = dict((s[0], s[2]) for s in STAGES + EXTRA)[stage].split(":")
    t = time.time()
    try:
        getattr(importlib.import_module("app." + mod), fn)(ctx)
        note = f"{time.time() - t:.0f}s"
        old = json.loads(ctx.db.execute("SELECT meta FROM movies WHERE id=?", (movie_id,)).fetchone()[0])
        old.setdefault("timings", {})[stage] = round(time.time() - t, 1)
        ctx.db.execute("UPDATE movies SET meta=? WHERE id=?", (json.dumps(old), movie_id))
        print(f"[{stage}] done in {note}", flush=True)
    except Exception as e:
        traceback.print_exc()
        ctx.db.execute("UPDATE jobs SET message=? WHERE movie_id=? AND stage=?",
                       (f"{type(e).__name__}: {e}"[:500], movie_id, stage))
        sys.exit(1)


if __name__ == "__main__":
    run_stage(int(sys.argv[1]), sys.argv[2])
