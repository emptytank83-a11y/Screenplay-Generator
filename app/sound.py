"""Speakers (sherpa-onnx: pyannote segmentation 3.0 + CAM++ voice embeddings) and sound events (CED audio tagging)."""
import re

import numpy as np

from .core import MODELS
from .media import SR, audio, clip
from .speech import UNSPACED

CHUNK = 600  # seconds diarized at once; voices are then linked across chunks


def cluster(vecs, threshold, apart=()):
    """Average-linkage clustering on cosine distance. `apart` pairs were seen or heard at the same moment, so they are
    different people whatever they look like."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    n = len(vecs)
    if n < 2:
        return np.zeros(n, int)
    v = np.asarray(vecs, np.float32)
    v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
    d = np.clip(1 - v @ v.T, 0, 2)
    for a, b in apart:
        d[a, b] = d[b, a] = 4  # ponytail: penalty spread by average linkage, a strong but not absolute cannot-link
    np.fill_diagonal(d, 0)
    return fcluster(linkage(squareform(d, checks=False), "average"), threshold, "distance") - 1


def assign_words(words, turns):
    """Speaker of each word: the turn covering most of it, else the nearest turn within half a second."""
    out, k = [], 0
    for w in words:
        while k < len(turns) and turns[k]["end"] < w["s"] - 30:
            k += 1
        best, score, near, gap = None, 0, None, .5
        for t in turns[k:]:
            if t["start"] > w["e"] + .5:
                break
            o = min(t["end"], w["e"]) - max(t["start"], w["s"])
            if o > score:
                best, score = t["spk"], o
            elif o <= 0 and -o < gap:
                near, gap = t["spk"], -o
        out.append(best if best is not None else near)
    return out


def split_utterances(transcript, turns):
    """One utterance = one speaker without a long pause. Lone words between two of the same speaker are absorbed."""
    out = []
    for si, seg in enumerate(transcript):
        ws = seg["words"]
        if not ws:
            continue
        spk = assign_words(ws, turns)
        for i in range(1, len(spk) - 1):
            if spk[i] != spk[i - 1] and spk[i - 1] == spk[i + 1]:
                spk[i] = spk[i - 1]
        cur = None
        for w, s in zip(ws, spk):
            if cur and (s != cur["spk"] and s is not None or w["s"] - cur["words"][-1]["e"] > 1.2):
                cur = None
            if cur is None:
                cur = {"seg": si, "lang": seg["lang"], "lang_p": seg["lang_p"], "engine": seg["engine"], "spk": s, "words": []}
                out.append(cur)
            cur["words"].append(w)
    for u in out:
        u["start"], u["end"] = u["words"][0]["s"], max(w["e"] for w in u["words"])
        u["native"] = ("" if u["lang"] in UNSPACED else " ").join(w["n"] for w in u["words"]).strip()
        u["overlap"] = any(t["spk"] != u["spk"] and min(t["end"], u["end"]) - max(t["start"], u["start"]) > .4 for t in turns)
    return sorted(out, key=lambda u: u["start"])


def speakers(ctx):
    import sherpa_onnx as so
    pcm, transcript = audio(ctx), ctx.load("transcript")
    model = str(MODELS / "speaker.onnx")
    emb_cfg = so.SpeakerEmbeddingExtractorConfig(model=model, num_threads=8)
    diar = so.OfflineSpeakerDiarization(so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(MODELS / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"), window_shift_ratio=.25),
            num_threads=8),
        embedding=emb_cfg, clustering=so.FastClusteringConfig(num_clusters=-1, threshold=.6),
        min_duration_on=.2, min_duration_off=.3))
    ext = so.SpeakerEmbeddingExtractor(emb_cfg)

    def embed(x):
        s = ext.create_stream()
        s.accept_waveform(sample_rate=SR, waveform=x)
        s.input_finished()
        return np.array(ext.compute(s))

    ck, total = ctx.checkpoint("speakers"), len(pcm) / SR
    n = max(1, int(np.ceil(total / CHUNK)))
    for c in range(n):
        if c in ck:
            continue
        t0 = c * CHUNK
        x = clip(pcm, t0, min(total, t0 + CHUNK))
        turns, voices = [], {}
        if len(x) > SR and np.abs(x).max() > 1e-3:
            for t in diar.process(x).sort_by_start_time():
                turns.append({"start": t0 + t.start, "end": t0 + t.end, "spk": int(t.speaker)})
            for s in sorted({t["spk"] for t in turns}):
                own = sorted((t for t in turns if t["spk"] == s), key=lambda t: t["start"] - t["end"])[:8]
                y = np.concatenate([clip(pcm, t["start"], min(t["end"], t["start"] + 8)) for t in own])
                if len(y) >= SR // 2:
                    voices[s] = embed(y[:40 * SR]).tolist()
        ck.put(c, {"turns": turns, "voices": voices})
        ctx.progress((c + 1) / n * .95, f"{min(total, t0 + CHUNK) / 60:.0f} of {total / 60:.0f} minutes")
    keys = [(c, s) for c in range(n) for s in ck[c]["voices"]]
    # The JSON round trip makes voice ids strings on resume, so compare as strings
    keys = [(c, str(s)) for c, s in keys]
    vec = [np.array({str(k): v for k, v in ck[c]["voices"].items()}[s]) for c, s in keys]
    lab = cluster(vec, .45, [(i, j) for i in range(len(keys)) for j in range(i) if keys[i][0] == keys[j][0]])
    glob = {k: int(l) for k, l in zip(keys, lab)}
    turns = [{**t, "spk": glob.get((c, str(t["spk"])))} for c in range(n) for t in ck[c]["turns"]]
    turns = sorted((t for t in turns if t["spk"] is not None), key=lambda t: t["start"])
    cent = {}
    for l in set(glob.values()):
        m = np.mean([v / np.linalg.norm(v) for v, k in zip(vec, keys) if glob[k] == l], axis=0)
        cent[l] = m / np.linalg.norm(m)
    utts = split_utterances(transcript, turns)
    for u in utts:  # how clearly this voice is that speaker, against the runner-up
        u["spk_conf"] = None
        if u["spk"] is not None and u["end"] - u["start"] > .6:
            e = embed(clip(pcm, u["start"], u["end"]))
            sims = sorted(((float(e @ c / np.linalg.norm(e)), l) for l, c in cent.items()), reverse=True)
            own = next(s for s, l in sims if l == u["spk"])
            other = next((s for s, l in sims if l != u["spk"]), 0)
            u["spk_conf"] = round(float(np.clip(.5 + (own - other) * 1.6, 0, 1)), 3)
    ctx.save("turns", turns)
    ctx.save("utterances", utts)
    ck.finish()


# AudioSet label -> how a screenplay would name it. Anything not listed is not written into the script.
EFFECTS = {
    "Gunshot": "GUNSHOT", "Machine gun": "MACHINE-GUN FIRE", "Explosion": "EXPLOSION", "Doorbell": "DOORBELL", "Knock": "KNOCKING",
    "Slam": "a door SLAMS", "Door": "a DOOR", "Telephone": "a TELEPHONE", "Telephone bell ringing": "a PHONE RINGS",
    "Ringtone": "a PHONE RINGS", "Siren": "a SIREN", "Police car (siren)": "a POLICE SIREN", "Ambulance (siren)": "an AMBULANCE SIREN",
    "Fire alarm": "a FIRE ALARM", "Alarm": "an ALARM", "Alarm clock": "an ALARM CLOCK", "Thunder": "THUNDER", "Thunderstorm": "a THUNDERSTORM",
    "Rain": "RAIN", "Wind": "WIND", "Waves": "WAVES", "Shatter": "GLASS SHATTERS", "Smash": "a SMASH", "Applause": "APPLAUSE",
    "Cheering": "CHEERING", "Laughter": "LAUGHTER", "Baby cry": "a BABY CRIES", "Crying": "CRYING", "Screaming": "a SCREAM",
    "Dog": "a DOG", "Bark": "a DOG BARKS", "Horse": "a HORSE", "Clip-clop": "HOOFBEATS", "Neigh": "a HORSE NEIGHS", "Moo": "CATTLE LOWING",
    "Train": "a TRAIN", "Train whistle": "a TRAIN WHISTLE", "Train horn": "a TRAIN HORN", "Helicopter": "a HELICOPTER",
    "Aircraft": "an AIRCRAFT", "Vehicle horn": "a CAR HORN", "Tire squeal": "TIRES SQUEAL", "Skidding": "TIRES SQUEAL",
    "Motorcycle": "a MOTORCYCLE", "Car passing by": "a CAR PASSES", "Church bell": "CHURCH BELLS", "Bell": "a BELL", "Typewriter": "a TYPEWRITER",
    "Whip": "a WHIP CRACKS", "Slap": "a SLAP", "Fireworks": "FIREWORKS", "Splash": "a SPLASH", "Bird": "BIRDSONG", "Crowing": "a ROOSTER CROWS",
    "Steam whistle": "a STEAM WHISTLE", "Whistling": "WHISTLING", "Crowd": "CROWD NOISE",
}
WINDOW = 4.0


def label_window(tags, db):
    """tags: {AudioSet name: probability}. Returns what the window contains."""
    first = lambda n: re.split(r"[,(]", n)[0].strip()
    t = {}
    for k, v in tags.items():
        t[k] = v
        t[first(k)] = max(v, t.get(first(k), 0))
    music = max((v for k, v in t.items() if "music" in k.lower() or k in ("Song", "Orchestra", "Musical instrument")), default=0)
    sing = max((v for k, v in t.items() if "singing" in k.lower() or k in ("Choir", "Chant", "Song", "Vocal music")), default=0)
    fx = {EFFECTS[k]: round(v, 3) for k, v in t.items() if k in EFFECTS and v > .35}
    return {"db": round(db, 1), "silent": db < -50, "music": round(music, 3), "singing": round(sing, 3), "fx": fx,
            "voice": next((k.lower() for k in ("Whispering", "Shout", "Yell", "Screaming") if t.get(k, 0) > .4), None)}


def mark_songs(windows):
    """A song is singing that lasts: judged over 20 seconds, because the tagger scores single windows of old film songs low."""
    for i, w in enumerate(windows):
        near = windows[max(0, i - 2):i + 3]
        w["song"] = bool(w["music"] > .35 and np.mean([x["singing"] for x in near]) > .12)
    return windows


def sounds(ctx):
    import sherpa_onnx as so
    d = next(MODELS.glob("sherpa-onnx-ced-small*"))
    tagger = so.AudioTagging(so.AudioTaggingConfig(
        model=so.AudioTaggingModelConfig(ced=str(d / "model.int8.onnx"), num_threads=8),
        labels=str(d / "class_labels_indices.csv"), top_k=12))
    pcm, ck = audio(ctx), ctx.checkpoint("sounds")
    n = int(np.ceil(len(pcm) / SR / WINDOW))
    for i in range(n):
        if i not in ck:
            x = clip(pcm, i * WINDOW, (i + 1) * WINDOW)
            db = 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9) if len(x) else -99
            tags = {}
            if db > -60 and len(x) > SR:
                s = tagger.create_stream()
                s.accept_waveform(SR, x)
                tags = {e.name: float(e.prob) for e in tagger.compute(s)}
            ck.put(i, {"start": i * WINDOW, "end": (i + 1) * WINDOW, **label_window(tags, float(db))})
        ctx.progress((i + 1) / n, f"{(i + 1) * WINDOW / 60:.0f} of {n * WINDOW / 60:.0f} minutes")
    ctx.save("sounds", mark_songs([ck[i] for i in range(n)]))
    ck.finish()
