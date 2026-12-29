"""Speech: voice activity, per-segment language detection, transcription, word timing.

Whisper large-v3 handles most languages. Hima-ASR handles 11 Indic languages, where Whisper is weak, and writes English
words inside them in Latin letters. Whisper then force-aligns Hima's text (word times) and transcribes the same audio on
its own (`alt`), which the verification stage compares against.
Nothing here ever uses Whisper's translate task.
"""
import re
from collections import defaultdict

import numpy as np

from .core import MODELS
from .media import SR, audio, clip

INDIC = {"as", "bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"}
UNSPACED = {"ja", "zh", "yue", "th", "lo", "km", "my"}


def whisper():
    import os
    import torch
    if torch.cuda.is_available():
        os.add_dll_directory(os.path.join(os.path.dirname(torch.__file__), "lib")) if os.name == "nt" else None
    from faster_whisper import WhisperModel
    gpu = torch.cuda.is_available()
    return WhisperModel(str(MODELS / "whisper-large-v3"), device="cuda" if gpu else "cpu",
                        compute_type="int8_float16" if gpu else "int8")


def speech_segments(pcm, progress):
    """Silero VAD in 10-minute windows. A segment touching a window's end is carried into the next one, never cut."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    opt = VadOptions(threshold=.4, min_speech_duration_ms=150, max_speech_duration_s=14, min_silence_duration_ms=350, speech_pad_ms=150)
    out, pos, win = [], 0, 600 * SR
    while pos < len(pcm):
        x = np.asarray(pcm[pos:pos + win], np.float32) / 32768
        segs = get_speech_timestamps(x, opt)
        final = pos + win >= len(pcm)
        nxt = pos + len(x)
        if segs and not final and segs[-1]["end"] > len(x) - SR and segs[-1]["start"] > 0:
            nxt = pos + segs.pop()["start"]
        out += [{"start": (pos + s["start"]) / SR, "end": (pos + s["end"]) / SR} for s in segs]
        pos = nxt
        progress(pos / len(pcm))
    return out


def song_segments(pcm, segs, windows):
    """Speech detectors reject singing. Add the parts of songs they skipped, cut at the quietest moment every 8 to 13 seconds."""
    gaps, pos = [], 0
    for s in sorted(segs, key=lambda s: s["start"]) + [{"start": len(pcm) / SR, "end": 0}]:
        if s["start"] - pos > 1.5:
            gaps.append((pos, s["start"]))
        pos = max(pos, s["end"])
    out = []
    for a, b in gaps:
        runs = []
        for w in windows:
            x, y = max(a, w["start"]), min(b, w["end"])
            if w["song"] and y > x:
                if runs and x - runs[-1][1] < .01:
                    runs[-1][1] = y
                else:
                    runs.append([x, y])
        for x, y in runs:
            while y - x > 14:
                hop = SR // 20
                z = np.asarray(pcm[int((x + 8) * SR):int((x + 13) * SR)], np.float32)
                z = z[:len(z) // hop * hop].reshape(-1, hop)
                cut = x + 8 + (int(np.argmin((z ** 2).mean(1))) + .5) * hop / SR
                out.append({"start": x, "end": cut, "sung": True})
                x = cut
            if y - x > 1.5:
                out.append({"start": x, "end": y, "sung": True})
    return sorted(segs + out, key=lambda s: s["start"])


def smooth_languages(probs, durations, allowed=None):
    """Two seconds of audio identify a language badly, so weigh each segment against the film as a whole. The shorter the
    segment the more the film's languages count; a long clear segment in a new language still wins."""
    film = defaultdict(float)
    for p, d in zip(probs, durations):
        for l, v in p.items():
            film[l] += v * v * d
    total = sum(film.values()) or 1
    out = []
    for p, d in zip(probs, durations):
        k = float(np.clip(2.5 / max(d, .3), .3, 1.5))
        post = {l: v * (film[l] / total + .002) ** k for l, v in p.items() if not allowed or l in allowed}
        if not post:
            post = {l: 1.0 for l in allowed}
        z = sum(post.values()) or 1
        best = max(post, key=post.get)
        out.append((best, post[best] / z))
    return out


def language(ctx):
    pcm = audio(ctx)
    segs = song_segments(pcm, speech_segments(pcm, lambda f: ctx.progress(.15 * f, "Finding speech")), ctx.load("sounds"))
    ck, probs = ctx.checkpoint("language"), []
    model = whisper() if segs else None
    for i, s in enumerate(segs):
        if i not in ck:
            _, _, allp = model.detect_language(clip(pcm, s["start"], s["end"]))
            ck.put(i, dict(allp[:6]))
        probs.append(ck[i])
        ctx.progress(.15 + .85 * (i + 1) / len(segs), f"{i + 1:,} of {len(segs):,} speech segments")
    allowed = ctx.options.get("languages") or None
    for s, (l, p) in zip(segs, smooth_languages(probs, [s["end"] - s["start"] for s in segs], allowed)):
        s["lang"], s["lang_p"] = l, round(p, 3)
    ctx.save("segments", segs)
    ck.finish()


class Hima:
    def __init__(self):
        import torch
        from transformers import AutoModel
        # The code in models/hima was reviewed and is pinned to one commit (models/hima/REVISION); nothing is fetched here.
        m = AutoModel.from_pretrained(str(MODELS / "hima"), trust_remote_code=True, local_files_only=True, dtype=torch.float32)
        self.torch, self.m = torch, m.to("cuda" if torch.cuda.is_available() else "cpu").eval()
        self.steps = []
        # The model returns text only. Watching its output layer recovers how sure it was of every piece.
        m.text_decoder.lm_head.register_forward_hook(
            lambda _m, _i, o: self.steps.append(o.float().softmax(-1).max(-1).values.detach().cpu().numpy()))

    def __call__(self, clips, lang):
        m, torch, tok = self.m, self.torch, self.m._get_helpers()[1]
        import sys
        names, clean = (getattr(sys.modules[type(m).__module__], n) for n in ("LANGUAGE_NAMES", "clean_text"))
        label = tok(f"<{names[lang]} mixed>", add_special_tokens=False)["input_ids"]
        self.steps.clear()
        with torch.no_grad(), torch.autocast(m.device.type, dtype=torch.bfloat16, enabled=m.device.type == "cuda"):
            fr, n = m._hear([np.ascontiguousarray(c) for c in clips])
            written = m._write(fr, n, labels=[label] * len(clips))
        out = []
        for c, ids in enumerate(written):
            words = []
            for step, (pid, piece) in enumerate(zip(ids, tok.convert_ids_to_tokens(ids))):
                p = float(self.steps[step][c])
                if piece.startswith("\u2581") or not words:
                    words.append([[], 1.0])
                words[-1][0].append(pid)
                words[-1][1] = min(words[-1][1], p)
            res = [(w, p) for ids_, p in words for w in clean(tok.decode(ids_)).split()]
            out.append(res)
        return out


def align(model, x, words, lang):
    """Word times and Whisper's own belief in someone else's transcript."""
    from faster_whisper.audio import pad_or_trim
    from faster_whisper.tokenizer import Tokenizer
    dur = len(x) / SR
    feats = model.feature_extractor(x)
    n = feats.shape[-1]
    tok = Tokenizer(model.hf_tokenizer, model.model.is_multilingual, task="transcribe", language=lang)
    ids = tok.encode(" " + " ".join(words))
    res = []
    if len(ids) < 440:
        r = model.find_alignment(tok, [ids], model.encode(pad_or_trim(feats)), n, 7)
        res = [w for w in (r[0] if r else []) if w["word"].strip()]
    if len(res) != len(words):  # fall back to spreading words by length
        c = np.cumsum([0] + [len(w) + 1 for w in words]) / max(1, sum(len(w) + 1 for w in words)) * dur
        return [(float(c[i]), float(c[i + 1]), None) for i in range(len(words))]
    return [(float(min(w["start"], dur)), float(min(max(w["end"], w["start"] + .04), dur)), float(w["probability"])) for w in res]


def whisper_words(model, x, lang):
    segs, _ = model.transcribe(x, language=lang, task="transcribe", beam_size=5, word_timestamps=True,
                               condition_on_previous_text=False, without_timestamps=False)
    out = []
    for s in segs:
        for i, w in enumerate(s.words or []):
            if i and lang not in UNSPACED and not w.word.startswith(" "):  # the rest of a word: "1" ",250", "P" ".S."
                out[-1].update(n=out[-1]["n"] + w.word.strip(), e=w.end, p=min(out[-1]["p"], round(w.probability, 3)))
                continue
            out.append({"n": w.word.strip() if lang not in UNSPACED else w.word, "s": w.start, "e": w.end, "p": round(w.probability, 3)})
    return out


def second_listen(model, x, lang):
    """An independent transcript, only ever compared with the main one. One attempt: Whisper's retries took up to 16 seconds
    a line on Tamil and agreed with the main transcript no better."""
    segs, _ = model.transcribe(x, language=lang, task="transcribe", beam_size=5, temperature=0.0, condition_on_previous_text=False)
    return "".join(s.text for s in segs).strip()


# Text Whisper is known to invent over music and noise. Kept only when the model is sure of every word.
PHANTOM = re.compile(r"(thank(s| you) for watching|subscribe|ご視聴|字幕|amara\.org|subtitles? by|sous-titr|untertitel|продолжение следует|субтитры)", re.I)


def transcribe(ctx):
    pcm, segs = audio(ctx), ctx.load("segments")
    ck = ctx.checkpoint("transcribe")
    done = lambda: ctx.progress(len(ck.done) / max(1, len(segs)), f"{len(ck.done):,} of {len(segs):,} speech segments")
    todo = [i for i in range(len(segs)) if i not in ck]
    model = whisper() if todo else None
    get = lambda i: clip(pcm, segs[i]["start"], segs[i]["end"])

    indic = defaultdict(list)
    for i in todo:
        if segs[i]["lang"] in INDIC:
            indic[segs[i]["lang"]].append(i)
    hima = Hima() if indic else None
    for lang, idx in indic.items():
        idx.sort(key=lambda i: segs[i]["end"] - segs[i]["start"])
        for b in range(0, len(idx), 8):
            part = idx[b:b + 8]
            clips = [get(i) for i in part]
            for i, x, res in zip(part, clips, hima([np.pad(c, (0, max(0, SR - len(c)))) for c in clips], lang)):
                words = []
                if res:
                    times = align(model, x, [w for w, _ in res], lang)
                    words = [{"n": w, "s": segs[i]["start"] + a, "e": segs[i]["start"] + z, "p": round(p, 3), "wp": wp}
                             for (w, p), (a, z, wp) in zip(res, times)]
                alt = second_listen(model, x, lang)
                ck.put(i, {"words": words, "alt": alt, "engine": "hima"})
                done()
    for i in todo:
        lang = segs[i]["lang"]
        if lang in INDIC:
            continue
        words = whisper_words(model, get(i), lang)
        text = " ".join(w["n"] for w in words)
        sure = np.mean([w["p"] for w in words]) if words else 0
        if PHANTOM.search(text) and sure < .85 or segs[i].get("sung") and sure < .5:  # a passage without real lyrics
            words = []
        for w in words:
            w["s"] += segs[i]["start"]
            w["e"] += segs[i]["start"]
        ck.put(i, {"words": words, "alt": None, "engine": "whisper"})
        done()
    ctx.save("transcript", [{**s, **ck[i]} for i, s in enumerate(segs)])
    ck.finish()
