"""Rules that need no model. Run: python -m tests.test_logic"""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app import media, romanize as R, sound, speech
from app.core import Checkpoint


def test_korean():
    for k, v in {"잘 지냈어요?": "jal jinaesseoyo?", "안녕하세요": "annyeonghaseyo", "감사합니다": "gamsahamnida", "좋아요": "joayo",
                 "신라": "silla", "같이": "gachi", "뭐라고": "mworago", "한국말": "hangungmal", "좋다": "jota"}.items():
        assert R.korean(k)[0] == v, (k, R.korean(k)[0], v)


def test_everyday_words():
    said = lambda s, l: R.romanize(s.split(), l)[0]  # all of these are in the list, so the model stays unloaded
    assert said("तुम कैसे हो क्या कर रहे हो?", "hi") == "tum kaise ho kya kar rahe ho?"
    assert said("मैंने phone नहीं देखा", "hi") == "maine phone nahin dekha"
    assert said("تم کیسے ہو", "ur") == "tum kaise ho" and said("என்ன வாங்க", "ta") == "enna vaanga"


def test_arabic():
    assert R.arabic_letters("كَيْفَ حَالُكَ؟") == "kayfa haluk?"
    assert R.arabic_letters("مُحَمَّدٌ") == "muhammad"
    assert R.arabic_letters("شُكْرًا") == "shukran"


def test_latin_kept():
    assert R.romanize(["Mujhe", "office", "jaana"], "hi")[0] == "Mujhe office jaana"
    assert R.ascii_digits("५ बजे") == "5 बजे"
    assert R.finish("epdi irukka", "", "எப்படி இருக்க?") == "Epdi irukka?"
    assert R.finish("epdi irukka", "", None) == "Epdi irukka."


def test_language_smoothing():
    p = [{"ta": .9, "ml": .1}] * 8 + [{"ml": .55, "ta": .45}, {"en": .97, "ta": .03}]
    out = speech.smooth_languages(p, [6] * 8 + [1, 6])
    assert out[8][0] == "ta", "a one-second blip follows the film"
    assert out[9][0] == "en", "a long clear segment in another language is kept"
    assert speech.smooth_languages([{"fr": 1.0}], [3], ["ta", "en"])[0][0] in ("ta", "en")


def test_checkpoint_survives_torn_write():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.jsonl"
        c = Checkpoint(p)
        c.put(1, {"a": "தமிழ்"})
        c.put(2, 5)
        c.f.write(b'["3", {"tor')
        c.f.close()
        c = Checkpoint(p)
        assert 1 in c and c[1]["a"] == "தமிழ்" and 3 not in c
        c.put(3, 7)
        c.f.close()
        assert [json.loads(x)[0] for x in p.read_text("utf-8").splitlines()] == ["1", "2", "3"]


def test_shots():
    one, many = np.zeros(200), np.zeros(200)
    one[50] = many[50] = .9
    one[120] = .8
    many[110:131] = .9
    s = media.shots_from_predictions(one, many, 25)
    assert [(a, b) for a, b, _ in s] == [(0, 51), (51, 121), (121, 200)] and s[1][2] == 1 and s[2][2] == 21


def test_speakers():
    v = [[1, 0, 0], [.98, .1, 0], [0, 1, 0], [.99, .05, 0]]
    l = sound.cluster(v, .4)
    assert l[0] == l[1] == l[3] != l[2]
    assert sound.cluster(v[:2], .4, [(0, 1)])[0] != sound.cluster(v[:2], .4, [(0, 1)])[1]
    w = lambda n, s, e: {"n": n, "s": s, "e": e, "p": 1}
    seg = {"lang": "en", "lang_p": 1, "engine": "whisper", "words": [w("Hi", 0, .4), w("there", .4, .9), w("Hello", 1, 1.5)]}
    u = sound.split_utterances([seg], [{"start": 0, "end": .95, "spk": 0}, {"start": .95, "end": 2, "spk": 1}])
    assert [(x["spk"], x["native"]) for x in u] == [(0, "Hi there"), (1, "Hello")]


def test_sounds():
    r = sound.label_window({"Gunshot, gunfire": .8, "Music": .6, "Speech": .9}, -20)
    assert r["fx"] == {"GUNSHOT": .8} and r["music"] == .6 and not r["silent"]


def test_songs_are_not_lost():
    w = [{"start": i * 4, "end": i * 4 + 4, "music": .8, "singing": .2 * (4 <= i < 12)} for i in range(15)]
    sound.mark_songs(w)
    assert not w[0]["song"] and w[8]["song"]
    pcm = np.random.default_rng(0).integers(-3000, 3000, 60 * 16000).astype(np.int16)
    s = speech.song_segments(pcm, [{"start": 20, "end": 25}], w)
    sung = [x for x in s if x.get("sung")]
    assert sung and all(1.5 < x["end"] - x["start"] <= 14 for x in sung)
    assert all(x["end"] <= 20 or x["start"] >= 25 for x in sung), "never over speech that was already found"


def test_split_words_are_joined():
    seg = lambda *ws: SimpleNamespace(words=[SimpleNamespace(word=w, start=i, end=i + 1, probability=.9 - i / 10) for i, w in enumerate(ws)])
    said = lambda lang, *segs: speech.whisper_words(SimpleNamespace(transcribe=lambda *a, **k: (segs, None)), None, lang)
    w = said("en", seg(" paid", " 1", ",250", ",000", " francs."), seg("P", ".S."))
    assert [x["n"] for x in w] == ["paid", "1,250,000", "francs.", "P.S."]
    assert (w[1]["s"], w[1]["e"], w[1]["p"]) == (1, 4, .6), "covers all its parts and is as sure as the weakest"
    assert [x["n"] for x in said("fr", seg(" l", "'envers", " !"))] == ["l'envers", "!"]
    assert [x["n"] for x in said("ja", seg("東京", "に"))] == ["東京", "に"], "no spaces to go by"


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
