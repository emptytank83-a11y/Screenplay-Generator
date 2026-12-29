"""Native script -> readable Latin script. Never translation: every function here maps letters or readings, not meaning.

To add a language, write `fn(text) -> (roman, confidence)` and register it in MODULES. Languages without an entry go
through uroman, which covers every Unicode script.
"""
import re
import unicodedata
from functools import lru_cache

from .core import MODELS
from .speech import UNSPACED

XLIT = {"as", "bn", "gu", "hi", "kn", "ml", "mr", "ne", "or", "pa", "sa", "sd", "si", "ta", "te", "ur"}


def is_latin(s):
    return all(not c.isalpha() or "LATIN" in unicodedata.name(c, "") for c in s)


def ascii_digits(s):
    return "".join(str(unicodedata.digit(c)) if c.isdigit() and not c.isascii() and unicodedata.digit(c, None) is not None else c for c in s)


@lru_cache(1)
def _uroman():
    import uroman
    return uroman.Uroman()


def by_uroman(text, lang=None):
    # Scripts that do not write short vowels lose them here, so say so through the confidence
    conf = .45 if re.search(r"[\u0590-\u06ff]", text) else .75
    return str(_uroman().romanize_string(text)), conf


# ---- Indic: IndicXlit, learned from how people really type these languages in Latin letters ----
@lru_cache(1)
def _xlit():
    import ctranslate2
    return ctranslate2.Translator(str(MODELS / "indicxlit"), device="cpu", inter_threads=1, intra_threads=8)


# The model spells some of the commonest short words like English ones (हो "hoe", कर "curr"). These are as people type them.
# Add to a language by appending "native roman" pairs.
def _pairs(s):
    w = unicodedata.normalize("NFC", s).split()
    return dict(zip(w[::2], w[1::2]))


EVERYDAY = {
    "hi": _pairs("""हो ho है hai हैं hain हूँ hoon हूं hoon था tha थी thi थे the कर kar करो karo करना karna कैसे kaise कैसा kaisa कैसी kaisi क्या kya
        क्यों kyon कौन kaun कहाँ kahan कहां kahan यहाँ yahan यहां yahan वहाँ wahan वहां wahan कब kab नहीं nahin ना na मत mat मैं main मैंने maine मुझे mujhe
        मेरा mera मेरी meri मेरे mere तुम tum तुम्हें tumhen तू tu आप aap हम hum वह woh वो woh यह yeh ये ye में mein से se को ko का ka की ki के ke ने ne
        पर par और aur भी bhi तो to ही hi रहा raha रही rahi रहे rahe गया gaya गई gayi गए gaye देखा dekha देखो dekho बोलो bolo सुनो suno जा ja जाओ jao आ aa आओ aao
        अब ab सब sab कुछ kuch बहुत bahut माँ maa मां maa हाँ haan हां haan जी ji बेटा beta"""),
    "ur": _pairs("تم tum کیسے kaise ہو ho ہے hai ہیں hain ہوں hoon میں main نہیں nahin کیا kya اور aur کر kar یہ yeh وہ woh کو ko سے se کا ka کی ki کے ke نے ne آپ aap ہم hum"),
    "ta": _pairs("என்ன enna வாங்க vaanga போங்க ponga சொல்லுங்க sollunga போயிட்டு poyittu நான் naan நீ nee நீங்க neenga ஒரு oru இல்ல illa இல்லை illai"),
    "te": _pairs("ఏం em ఎలా ela నేను nenu నువ్వు nuvvu"),
}
_cache = {}


def indic_words(words, lang):
    """[(roman, confidence)] for native-script words."""
    core = [re.sub(r"[^\w\u0900-\u0dff\u200c\u200d]", "", w) for w in words]
    for c in core:
        easy = EVERYDAY.get(lang, {}).get(unicodedata.normalize("NFC", c))
        if easy:
            _cache[lang, c] = (easy, .98)
    need = sorted({c for c in core if c and not is_latin(c) and (lang, c) not in _cache})
    if need:
        res = _xlit().translate_batch([[f"__{lang}__", *c] for c in need], beam_size=4, return_scores=True, max_batch_size=256)
        for c, r in zip(need, res):
            _cache[lang, c] = ("".join(r.hypotheses[0]), float(min(1, 2.718281828 ** r.scores[0])))
    out = []
    for w, c in zip(words, core):
        if not c or is_latin(c):
            out.append((ascii_digits(w), 1.0))
        else:
            r, p = _cache[lang, c]
            out.append((w.replace(c, r) if c in w else r, p))
    return out


# ---- Korean: Revised Romanization with the sound changes that matter for reading aloud ----
_L = "g kk n d tt r m b pp s ss _ j jj ch k t p h".split()
_V = "a ae ya yae eo e yeo ye o wa wae oe yo u wo we wi yu eu ui i".split()
_T = ["", *"ㄱ ㄲ ㄳ ㄴ ㄵ ㄶ ㄷ ㄹ ㄺ ㄻ ㄼ ㄽ ㄾ ㄿ ㅀ ㅁ ㅂ ㅄ ㅅ ㅆ ㅇ ㅈ ㅊ ㅋ ㅌ ㅍ ㅎ".split()]
_LJ = "ㄱ ㄲ ㄴ ㄷ ㄸ ㄹ ㅁ ㅂ ㅃ ㅅ ㅆ ㅇ ㅈ ㅉ ㅊ ㅋ ㅌ ㅍ ㅎ".split()
_PAIR = {"ㄳ": "ㄱㅅ", "ㄵ": "ㄴㅈ", "ㄶ": "ㄴㅎ", "ㄺ": "ㄹㄱ", "ㄻ": "ㄹㅁ", "ㄼ": "ㄹㅂ", "ㄽ": "ㄹㅅ", "ㄾ": "ㄹㅌ", "ㄿ": "ㄹㅍ", "ㅀ": "ㄹㅎ", "ㅄ": "ㅂㅅ"}
_FIN = {**dict.fromkeys("ㄱㄲㅋ", "k"), **dict.fromkeys("ㄷㅌㅅㅆㅈㅊㅎ", "t"), **dict.fromkeys("ㅂㅍ", "p"),
        "ㄴ": "n", "ㄹ": "l", "ㅁ": "m", "ㅇ": "ng", "": ""}


def korean(text):
    def run(m):
        syl = []
        for c in m[0]:
            n = ord(c) - 0xAC00
            syl.append([_LJ[n // 588], _V[n % 588 // 28], _T[n % 28]])
        for a, b in zip(syl, syl[1:]):
            t = _PAIR.get(a[2], a[2])
            if t.endswith("ㅎ") and b[0] in "ㄱㄷㅈ":
                a[2], b[0] = t[:-1], {"ㄱ": "ㅋ", "ㄷ": "ㅌ", "ㅈ": "ㅊ"}[b[0]]
            elif t and t != "ㅇ" and b[0] == "ㅇ":  # the final consonant moves over to an empty onset
                last = t[-1]
                if last in "ㄷㅌ" and b[1] == "i":
                    last = {"ㄷ": "ㅈ", "ㅌ": "ㅊ"}[last]
                a[2], b[0] = t[:-1], ("ㅇ" if last == "ㅎ" else last)
        out = ""
        for i, (l, v, t) in enumerate(syl):
            t = _PAIR.get(t, t)[:1]
            fin, nxt = _FIN[t], syl[i + 1][0] if i + 1 < len(syl) else ""
            prev = _FIN[_PAIR.get(syl[i - 1][2], syl[i - 1][2])[:1]] if i else ""
            on = _L[_LJ.index(l)].replace("_", "")
            if l == "ㄹ":
                on = "l" if prev in ("l", "n") else "n" if prev in ("m", "ng", "k", "t", "p") else "r"
            elif l == "ㄴ" and prev == "l":
                on = "l"
            if nxt and nxt in "ㄴㅁㄹ" and fin in ("k", "t", "p"):
                fin = {"k": "ng", "t": "n", "p": "m"}[fin]
            elif nxt == "ㄹ" and fin == "n":
                fin = "l"
            out += on + v + fin
        return out
    return re.sub("[가-힣]+", run, text), .9


# ---- Arabic: restore the unwritten vowels (CATT), then map letters ----
_AR = dict(zip("بتثجحخدذرزسشصضطظعغفقكلمنهويءأإؤئآةى",
               "b t th j h kh d dh r z s sh s d t z ' gh f q k l m n h w y ' ' ' ' ' 'a a a".split()))
_H = {"\u064e": "a", "\u064f": "u", "\u0650": "i", "\u064b": "an", "\u064c": "un", "\u064d": "in", "\u0652": ""}


def arabic_letters(voweled):
    """Romanize fully vowelled Arabic. Short case endings before a pause are dropped, as speakers do."""
    words = []
    for w in voweled.split():
        out, i = "", 0
        while i < len(w):
            c, i = w[i], i + 1
            marks = ""
            while i < len(w) and (w[i] in _H or w[i] in "\u0651\u0670"):
                marks, i = marks + w[i], i + 1
            vowel = "".join(_H.get(m, "a" if m == "\u0670" else "") for m in marks)
            if c in "\u0627\u0671":  # alif: lengthens a preceding a, carries its own vowel at the start
                out += vowel if vowel else ("" if out.endswith("a") else "a")
            elif c == "و" and not marks.strip("\u0652") and out.endswith("u") or c == "ي" and not marks.strip("\u0652") and out.endswith("i"):
                pass
            elif c == "ى":
                out += "" if out.endswith("a") else "a"
            elif c in _AR:
                r = _AR[c]
                if c == "ة":
                    r = "t" if vowel and len(vowel) else ""
                    vowel = vowel if r else ""
                    out += "" if r or out.endswith("a") else "a"
                out += (r * 2 if "\u0651" in marks and len(r) == 1 else r) + vowel
            else:
                out += c
        words.append(re.sub(r"^'", "", out).replace("''", "'"))
    s = " ".join(words)
    s = re.sub(r"(?<=[^aiu\W])(a|i|u|un|in)(?=[.?!,\u061f\u060c]|$)", "", s)
    return s.replace("\u061f", "?").replace("\u060c", ",")


@lru_cache(1)
def _catt():
    from catt_tashkeel import CATTEncoderOnly
    return CATTEncoderOnly()


def arabic(text):
    tail = re.search(r"[.?!\u061f]*\s*$", text)[0]
    return arabic_letters(_catt().do_tashkeel(text, verbose=False) + tail), .7


# ---- Japanese and Mandarin ----
@lru_cache(1)
def _cutlet():
    import cutlet
    return cutlet.Cutlet(use_foreign_spelling=False)  # True would write loanwords as English, which is translation


def japanese(text):
    return _cutlet().romaji(text), .9


def mandarin(text):
    from pypinyin import lazy_pinyin
    s = " ".join(lazy_pinyin(text))
    return re.sub(r"\s+([,.?!])", r"\1", s.translate(str.maketrans("，。？！、：；", ",.?!,:;"))), .9


MODULES = {"ko": korean, "ar": arabic, "ja": japanese, "zh": mandarin}


def sentence_case(s):
    s = re.sub(r"\s+", " ", s).strip()
    return s[:1].upper() + s[1:]


def finish(roman, native, alt):
    """Hima writes no punctuation. Close the line, as a question only when Whisper independently heard one."""
    s = sentence_case(roman)
    if s and s[-1] not in ".?!…-\"'":
        s += "?" if (alt or "").rstrip().endswith(("?", "؟", "？")) else "."
    return s


def romanize(words, lang):
    """words: native tokens. Returns (line, confidence, per-word roman or None for languages written without spaces)."""
    joined = ("" if lang in UNSPACED else " ").join(words).strip()
    if is_latin(joined):
        return joined, 1.0, words if lang not in UNSPACED else None
    if lang in XLIT:
        r = indic_words(words, lang)
        return " ".join(x for x, _ in r), sum(p for _, p in r) / len(r), [x for x, _ in r]
    fn = MODULES.get(lang, by_uroman)
    line, conf = fn(joined)
    per = None
    if lang not in UNSPACED and lang not in ("ar",):
        per = [fn(w)[0] if not is_latin(w) else w for w in words]
    return ascii_digits(line), conf, per


def stage(ctx):
    utts, tr = ctx.load("utterances"), ctx.load("transcript")
    for i, u in enumerate(utts):
        ws = [w["n"] for w in u["words"]]
        line, conf, per = romanize(ws, u["lang"])
        for w, r in zip(u["words"], per or []):
            w["r"] = r
        last = i + 1 == len(utts) or utts[i + 1]["seg"] != u["seg"]  # the question mark belongs to the segment's last line
        u["roman"] = finish(line, u["native"], tr[u["seg"]].get("alt") if last else None)
        u["roman_conf"] = round(conf, 3)
        ctx.progress((i + 1) / len(utts), f"{i + 1:,} of {len(utts):,} lines")
    ctx.save("dialogue", utts)
