# Screenplay Generator

An open-source application that converts any movie into a professionally formatted screenplay, capturing dialogue, character actions, expressions, scene descriptions and locations. Watch the movie alongside its screenplay, with each line highlighted as the corresponding scene plays. The application preserves dialogue in its original spoken language using English letters, without translating it. Designed for filmmakers, screenwriters and anyone interested in studying the art of cinema.

Everything runs on this computer; after the
one-time model download nothing is sent anywhere and no paid service is used.

![The movie on the left, its screenplay on the right with the current line highlighted, and a timeline below](docs/workspace.png)

| Characters | Analysis |
|---|---|
| ![List of characters with faces, editable names and line counts](docs/characters.png) | ![Dialogue share by character, scene lengths, shots and camera moves](docs/analysis.png) |

One of the at most four questions after a movie is done:

![The clip in question, the sentence from the script, and the buttons Correct and Wrong](docs/question.png)

The film and script exported as one video:

![A frame of the exported video: the film on the left, the moving screenplay on the right](docs/side_by_side.png)

Screenshots: automatic output, before any corrections, for a five-minute clip of *Charade* (1963).

## Install

Needs Python 3.12, [uv](https://docs.astral.sh/uv/), FFmpeg on the path, a `llama-server` from
[llama.cpp](https://github.com/ggml-org/llama.cpp) (on the path, or set `LLAMA_SERVER`), and an NVIDIA GPU with at least 10 GB of memory.

```
uv venv --python 3.12
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt
.venv/Scripts/python fetch_models.py
```

`fetch_models.py` downloads about 11 GB into `models/`.

## Run

```
.venv/Scripts/python -X utf8 -m app.server
```

Open http://127.0.0.1:8765, then drop in an MP4, MKV, MOV, AVI or WebM file, or give the path of one to use it where it
is. If you know the spoken languages, entering them (`ta, en`) prevents wrong guesses. You can close the page while it
works. Pausing, or a crash, loses at most the item being worked on.

- Click a line to jump there. Double-click to correct it. A corrected line is marked as approved by you.
- **Characters**: a new name replaces the old one everywhere; giving two entries the same name merges them.
- **Quick questions**: after a movie is done, the app asks up to four things it was least sure of, with the clip: correct or wrong. If its second
  answer is wrong too, you type what is happening. Only the passages concerned are written again.
- **Review** steps through lines the checks were not satisfied with. The panel under the script says why.
- **Export** gives PDF, Final Draft, Fountain, text, JSON and subtitles, or one MP4 with the film on the left and the script moving in step on the right.
- `?` lists the keyboard shortcuts.

## Data

One folder per movie in `data/`, plus `data/app.db`. Set `WORKSTATION_DATA` to keep it elsewhere. "Remove" deletes the
workstation's data and any uploaded copy, never a movie that was opened in place.

## Tests

```
.venv/Scripts/python -X utf8 -m tests.test_logic
.venv/Scripts/python -X utf8 -m tests.test_app
```

Design, model choices, licences and known limits are in [ARCHITECTURE.md](ARCHITECTURE.md).

## Licence

The code in this repository is under the [MIT licence](LICENSE). The models and libraries it downloads are not part of it
and keep their own licences; Hima-ASR also carries the Gemma terms. See [ARCHITECTURE.md](ARCHITECTURE.md).

It is made for one person on one computer and has no logins, so do not expose it to the internet as it is.
