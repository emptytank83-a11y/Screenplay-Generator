"""Exports: PDF, Final Draft, Fountain, text, JSON, SRT, VTT. All read the same rows the editor shows."""
import json
import os
import re
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

from .analysis import fill, load_all

FORMATS = {"pdf": "application/pdf", "fdx": "application/xml", "fountain": "text/plain; charset=utf-8", "txt": "text/plain; charset=utf-8",
           "json": "application/json", "srt": "text/plain; charset=utf-8", "vtt": "text/vtt; charset=utf-8"}


def tc(t, sep=None):
    ms = round(t * 1000)
    h, m, s, ms = ms // 3600000, ms // 60000 % 60, ms // 1000 % 60, ms % 1000
    return f"{h:02}:{m:02}:{s:02}" + (f"{sep}{ms:03}" if sep else "")


def script(names, scenes, els, native=False, stamps=False, notes=None, join=True):
    """Flatten to printable blocks: (kind, text, element). First mention of a character in action is in capitals.
    A speaker who simply keeps talking keeps one cue; a speaker who resumes after action gets (CONT'D).
    join=False keeps each element in its own block, for callers that need its place on the page."""
    out, last_char, prev, scene = [], None, None, None
    num = {s["id"]: s["n"] for s in scenes}
    for e in els:
        st = f"[{tc(e['start'])}] " if stamps else ""
        if e["type"] == "heading":
            for n in (notes or {}).get(num.get(e["scene_id"]), []):
                out.append(("note", n, e))
            out.append(("heading", st + (e["text"] or "").upper(), e))
            last_char, scene = None, e["scene_id"]
        elif e["type"] == "dialogue":
            name = names.get(e["char_id"], "UNKNOWN SPEAKER")
            text = (e["native"] if native else e["roman"]) or ""
            if prev and prev["type"] == "dialogue" and prev["char_id"] == e["char_id"] and e["char_id"] is not None and out[-1][0] == "dialogue":
                if e["paren"] and e["paren"] != prev["paren"]:
                    out += [("paren", f"({e['paren']})", e), ("dialogue", text, e)]
                elif not join:
                    out.append(("dialogue", text, e))
                else:
                    out[-1] = ("dialogue", out[-1][1] + " " + text, out[-1][2])
            else:
                cue = name + (f" ({e['ext']})" if e["ext"] else "") + (" (CONT'D)" if last_char == e["char_id"] and e["char_id"] is not None else "")
                out.append(("character", st + cue, e))
                if e["paren"]:
                    out.append(("paren", f"({e['paren']})", e))
                out.append(("dialogue", text, e))
            last_char = e["char_id"]
        elif e["type"] == "transition":
            out.append(("transition", e["text"], e))
        else:
            intro = set(e["data"].get("intro", []))
            def cap(m):
                c = int(m[1])
                n = names.get(c, "SOMEONE")
                if c in intro:
                    intro.discard(c)
                    return n
                return n.title() if n.isupper() else n
            out.append(("action", st + re.sub(r"\{c(\d+)\}", cap, e["text"] or ""), e))
        prev = e
    return out


def structure_notes(analysis):
    n = {}
    for i, a in enumerate(analysis.get("acts", []), 1):
        n.setdefault(a["first_scene"], []).append(f"ACT {i}: {a['reason']}")
    for t in analysis.get("turning_points", []):
        n.setdefault(t["scene"], []).append(f"TURNING POINT: {t['change']}")
    return n


def fountain(title, blocks):
    out = [f"Title: {title}", "Credit: Reconstructed from the film", ""]
    for kind, t, _ in blocks:
        t = t.strip()
        if kind == "heading":
            out += ["", "." + t if not re.match(r"(INT|EXT|INT\./EXT)\.? ", t) else t, ""]
        elif kind == "action":
            out += ["!" + t if t.isupper() or re.match(r"[.@!>~=#]", t) else t, ""]
        elif kind == "character":
            out.append("@" + t)
        elif kind == "paren":
            out.append(t)
        elif kind == "dialogue":
            out += [t, ""]
        elif kind == "transition":
            out += ["> " + t, ""]
        elif kind == "note":
            out += [f"[[{t}]]", ""]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)) + "\n"


def cols(t):
    """Printed width in columns: Chinese, Japanese and Korean characters are wider than Latin ones."""
    return sum(0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in t)


def wrap(t, w):
    lines, cur = [], ""
    for word in t.split():
        if cur and cols(cur) + 1 + cols(word) > w:
            lines.append(cur)
            cur = ""
        cur = f"{cur} {word}".strip()
        while cols(cur) > w:  # no spaces to break at
            k = next(k for k in range(1, len(cur) + 1) if cols(cur[:k + 1]) > w)
            lines.append(cur[:k])
            cur = cur[k:]
    return lines + [cur] if cur or not lines else lines


# kind: (left indent in characters, width in characters) at 10 characters per inch, inside a 1.5 inch left margin
LAYOUT = {"heading": (0, 60), "action": (0, 60), "note": (0, 60), "character": (22, 38), "paren": (16, 25), "dialogue": (10, 35), "transition": (0, 60)}


def plain(title, blocks):
    out = [title.upper(), ""]
    for kind, t, _ in blocks:
        ind, w = LAYOUT[kind]
        if kind not in ("paren", "dialogue"):
            out.append("")
        if kind == "note":
            t = f"[{t}]"
        out += [(line.rjust(60) if kind == "transition" else " " * ind + line) for line in wrap(t, w)]
    return "\n".join(out) + "\n"


def fdx(title, blocks):
    kinds = {"heading": "Scene Heading", "action": "Action", "character": "Character", "paren": "Parenthetical", "dialogue": "Dialogue", "transition": "Transition"}
    root = ET.Element("FinalDraft", DocumentType="Script", Template="No", Version="5")
    body = ET.SubElement(root, "Content")
    waiting = []
    for kind, t, _ in blocks:
        t = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", t)
        if kind == "note":
            waiting.append(t)
            continue
        p = ET.SubElement(body, "Paragraph", Type=kinds[kind])
        for n in waiting:  # Final Draft shows these as script notes, not as script text
            sn = ET.SubElement(p, "ScriptNote")
            ET.SubElement(ET.SubElement(sn, "Paragraph"), "Text").text = n
        waiting = []
        ET.SubElement(p, "Text").text = t
    tp = ET.SubElement(ET.SubElement(root, "TitlePage"), "Content")
    ET.SubElement(ET.SubElement(tp, "Paragraph", Alignment="Center"), "Text").text = title
    return b'<?xml version="1.0" encoding="UTF-8" standalone="no" ?>\n' + ET.tostring(root, encoding="utf-8")


def fonts():
    win = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    mono = [win / "cour.ttf", Path("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"), Path("/System/Library/Fonts/Supplemental/Courier New.ttf")]
    bold = [win / "courbd.ttf", Path("/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"), Path("/System/Library/Fonts/Supplemental/Courier New Bold.ttf")]
    wide = [win / "Nirmala.ttf", win / "Nirmala.ttc", win / "YuGothM.ttc", win / "malgun.ttf", win / "msyh.ttc", win / "segoeui.ttf", win / "LeelawUI.ttf",
            *Path("/usr/share/fonts").glob("**/NotoSans*-Regular.*")]
    first = lambda ps: next((str(p) for p in ps if p.exists()), None)
    return first(mono), first(bold), [str(p) for p in wide if p.exists()]


def pdf(title, blocks, native):
    """US Letter, Courier 12: 1.5 inch left margin, 1 inch elsewhere, 54 lines, page numbers top right from page 2."""
    from fpdf import FPDF
    p = FPDF("P", "in", "Letter")
    p.set_auto_page_break(False)
    p.set_margins(0, 0, 0)
    mono, bold, wide = fonts()
    face = "Courier"
    if mono:
        face = "Mono"
        p.add_font(face, "", mono)
        p.add_font(face, "B", bold or mono)
        if native:
            for i, f in enumerate(wide):
                p.add_font(f"wide{i}", "", f)
                p.add_font(f"wide{i}", "B", f)
            p.set_fallback_fonts([f"wide{i}" for i in range(len(wide))], exact_match=False)
            p.set_text_shaping(True)
    clean = (lambda s: s) if mono else (lambda s: s.encode("latin-1", "replace").decode("latin-1"))
    p.set_title(title)
    p.add_page()
    p.set_font(face, "", 12)
    for i, t in enumerate([title.upper(), "", "Reconstructed from the film"]):
        p.set_xy(0, 4 + i / 6)
        p.cell(8.5, 1 / 6, clean(t), align="C")
    LH, MAX = 1 / 6, 54
    page, y = 0, MAX

    def new():
        nonlocal page, y
        p.add_page()
        page, y = page + 1, 0
        p.set_font(face, "", 12)
        if page > 1:
            p.set_xy(6.5, .5)
            p.cell(1, LH, f"{page}.", align="R")

    def put(t, ind, style="", right=False):
        nonlocal y
        p.set_font(face, style, 12)
        p.set_xy(1.5 + ind / 10, 1 + y * LH)
        p.cell(6 if right else 0, LH, clean(t), align="R" if right else "L")
        y += 1
    size = lambda k, t: wrap(t, LAYOUT[k][1] if not native or k != "dialogue" else 30)
    i = 0
    while i < len(blocks):
        kind, t, e = blocks[i]
        if kind == "note":
            t = f"[{t}]"
        lines = size(kind, t)
        gap = 0 if kind in ("paren", "dialogue") else 2 if kind == "heading" else 1
        # A heading or a character cue never sits alone at the foot of a page
        need = gap + len(lines) + (3 if kind == "heading" else 2 if kind == "character" else 0)
        if y and y + min(need, 6 if kind in ("action", "dialogue", "note") else need) > MAX:
            new()
        elif y:
            y += gap
        if y >= MAX:
            new()
        for k, line in enumerate(lines):
            if y >= MAX - (1 if kind == "dialogue" and k < len(lines) - 1 else 0):
                if kind == "dialogue":
                    put("(MORE)", 22)
                    new()
                    cue = next((b[1] for b in reversed(blocks[:i]) if b[0] == "character"), "")
                    put(re.sub(r" \(CONT'D\)$", "", cue) + " (CONT'D)", 22)
                else:
                    new()
            put(line, LAYOUT[kind][0], "B" if kind == "heading" else "", kind == "transition")
        i += 1
    return bytes(p.output())


def cues(names, els, native, vtt):
    out = ["WEBVTT", ""] if vtt else []
    d = [e for e in els if e["type"] == "dialogue"]
    for i, e in enumerate(d, 1):
        end = max(e["end"], e["start"] + .7)
        if i < len(d):
            end = max(min(end, d[i]["start"]), e["start"] + .3) if d[i]["start"] > e["start"] else end
        text = "\n".join(wrap(((e["native"] if native else e["roman"]) or "").replace("-->", "->"), 42))
        if vtt:
            text = text.replace("&", "&amp;").replace("<", "&lt;")
            out += [f"{tc(e['start'], '.')} --> {tc(end, '.')}", text, ""]
        else:
            out += [str(i), f"{tc(e['start'], ',')} --> {tc(end, ',')}", text, ""]
    return "\n".join(out) + "\n"


def export(c, movie, fmt, native=False, stamps=False, annotations=False, analysis=None):
    names, scenes, els = load_all(c, movie["id"])
    if fmt in ("srt", "vtt"):
        return cues(names, els, native, fmt == "vtt").encode("utf-8")
    if fmt == "json":
        chars = [dict(r) for r in c.execute("SELECT id,name,named_by FROM characters WHERE movie_id=?", (movie["id"],))]
        rows = [{"id": e["id"], "scene": next((s["n"] for s in scenes if s["id"] == e["scene_id"]), None), "type": e["type"], "start": e["start"], "end": e["end"],
                 "character": names.get(e["char_id"]), "character_id": e["char_id"], "language": e["lang"], "native": e["native"], "romanized": e["roman"],
                 "text": fill(e["text"], names) if e["text"] else None, "parenthetical": e["paren"], "extension": e["ext"], "confidence": e["confidence"],
                 "status": e["status"], "checks": e["data"].get("checks"), "notes": e["data"].get("notes"), "words": e["data"].get("words")} for e in els]
        d = {"title": movie["title"], "duration": movie["meta"].get("duration"), "characters": chars,
             "scenes": [{"n": s["n"], "start": s["start"], "end": s["end"], **{k: s["data"].get(k) for k in ("int_ext", "location", "tod", "montage")}} for s in scenes], "elements": rows}
        if annotations:
            d["analysis"] = analysis
        return json.dumps(d, ensure_ascii=False, indent=1).encode("utf-8")
    blocks = script(names, scenes, els, native, stamps, structure_notes(analysis or {}) if annotations else None)
    if fmt == "fdx":
        return fdx(movie["title"], blocks)
    if fmt == "pdf":
        return pdf(movie["title"], blocks, native)
    return (fountain if fmt == "fountain" else plain)(movie["title"], blocks).encode("utf-8")
