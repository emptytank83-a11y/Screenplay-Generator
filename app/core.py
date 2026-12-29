"""Paths, SQLite schema, and the per-stage context (progress, checkpoints, artifacts)."""
import json
import os
import sqlite3
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
DATA = Path(os.environ.get("WORKSTATION_DATA", ROOT / "data"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS movies(
  id INTEGER PRIMARY KEY, title TEXT NOT NULL, path TEXT NOT NULL, meta TEXT NOT NULL DEFAULT '{}',
  options TEXT NOT NULL DEFAULT '{}', created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS jobs(
  movie_id INTEGER NOT NULL REFERENCES movies(id) ON DELETE CASCADE, stage TEXT NOT NULL, seq INTEGER NOT NULL,
  status TEXT NOT NULL DEFAULT 'queued', progress REAL NOT NULL DEFAULT 0, message TEXT NOT NULL DEFAULT '',
  started REAL, finished REAL, PRIMARY KEY(movie_id, stage));
CREATE TABLE IF NOT EXISTS characters(
  id INTEGER PRIMARY KEY, movie_id INTEGER NOT NULL REFERENCES movies(id) ON DELETE CASCADE,
  name TEXT NOT NULL, named_by TEXT NOT NULL, data TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS scenes(
  id INTEGER PRIMARY KEY, movie_id INTEGER NOT NULL REFERENCES movies(id) ON DELETE CASCADE,
  n INTEGER NOT NULL, start REAL NOT NULL, "end" REAL NOT NULL, data TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS elements(
  id INTEGER PRIMARY KEY, movie_id INTEGER NOT NULL REFERENCES movies(id) ON DELETE CASCADE,
  scene_id INTEGER REFERENCES scenes(id) ON DELETE CASCADE, ord REAL NOT NULL, type TEXT NOT NULL,
  start REAL NOT NULL, "end" REAL NOT NULL, char_id INTEGER REFERENCES characters(id) ON DELETE SET NULL,
  lang TEXT, native TEXT, roman TEXT, text TEXT, paren TEXT, ext TEXT,
  confidence REAL NOT NULL DEFAULT 0, status TEXT NOT NULL DEFAULT 'unverified', data TEXT NOT NULL DEFAULT '{}');
CREATE INDEX IF NOT EXISTS el_movie ON elements(movie_id, ord);
CREATE TABLE IF NOT EXISTS bookmarks(
  id INTEGER PRIMARY KEY, movie_id INTEGER NOT NULL REFERENCES movies(id) ON DELETE CASCADE,
  t REAL NOT NULL, note TEXT NOT NULL DEFAULT '');
"""


def db():
    DATA.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DATA / "app.db", timeout=30, isolation_level=None)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA foreign_keys=ON")
    return c


def init_db():
    with db() as c:
        c.executescript(SCHEMA)


def row(r, *json_cols):
    d = dict(r)
    for k in json_cols:
        d[k] = json.loads(d[k])
    return d


def movie_dir(movie_id):
    return DATA / str(int(movie_id))


class Ctx:
    """What a stage gets: its movie, artifacts of earlier stages, progress reporting, resumable checkpoints."""

    def __init__(self, movie_id, stage):
        self.id, self.stage = movie_id, stage
        self.db = db()
        m = row(self.db.execute("SELECT * FROM movies WHERE id=?", (movie_id,)).fetchone(), "meta", "options")
        self.movie, self.meta, self.options, self.src = m, m["meta"], m["options"], m["path"]
        self.dir = movie_dir(movie_id)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._last = 0

    def progress(self, frac, msg=""):
        if time.time() - self._last < 0.4 and frac < 1:
            return
        self._last = time.time()
        self.db.execute("UPDATE jobs SET progress=?, message=? WHERE movie_id=? AND stage=?",
                        (min(1.0, float(frac)), msg, self.id, self.stage))

    def path(self, name):
        return self.dir / name

    def load(self, name, default=None):
        p = self.path(name + ".json")
        if not p.exists():
            if default is not None:
                return default
            raise RuntimeError(f"missing artifact {name}: run its stage first")
        return json.loads(p.read_text("utf-8"))

    def save(self, name, obj):
        p = self.path(name + ".json")
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj, ensure_ascii=False, default=float), "utf-8")
        tmp.replace(p)

    def checkpoint(self, name):
        return Checkpoint(self.path(name + ".partial.jsonl"))


class Checkpoint:
    """Append-only {key: value} log. A crash loses at most the item in flight."""

    def __init__(self, path):
        self.path, self.done = path, {}
        good = 0
        if path.exists():
            raw = path.read_bytes()
            for line in raw.splitlines(keepends=True):
                try:
                    k, v = json.loads(line)
                    if not line.endswith(b"\n"):
                        break
                except ValueError:
                    break  # torn last write
                self.done[k] = v
                good += len(line)
            if good < len(raw):
                with open(path, "r+b") as f:
                    f.truncate(good)
        self.f = open(path, "ab")

    def __contains__(self, k):
        return str(k) in self.done

    def __getitem__(self, k):
        return self.done[str(k)]

    def put(self, k, v):
        self.done[str(k)] = v
        self.f.write((json.dumps([str(k), v], ensure_ascii=False, default=float) + "\n").encode("utf-8"))
        self.f.flush()

    def finish(self):
        self.f.close()
        self.path.unlink(missing_ok=True)
