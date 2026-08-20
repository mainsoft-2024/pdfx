#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pdfx — a PDF triage & extraction toolkit built for *agents*, not humans.

WHY THIS EXISTS
---------------
Naive PDF handling burns a context window and produces confident nonsense. This
script encodes a specific strategy:

  1. CLASSIFY BEFORE EXTRACTING. A born-digital text PDF, a scanned bitmap, and a
     vector drawing (schematic/chart) need three different pipelines. Running
     text extraction on a scan yields "" and the wrong conclusion ("the PDF is
     empty"). `probe` decides which pipeline applies, per page.

  2. NEVER DUMP CONTENT TO STDOUT. Every command writes artifacts to a workdir
     and prints only a bounded summary plus explicit NEXT steps. Use `find` to
     aim at the few lines that matter instead of reading a 300-page dump.

  3. EXTRACT vs RENDER ARE DIFFERENT PROBLEMS. Raster XObjects embedded in the
     file can be *extracted* losslessly. Vector artwork (a schematic, a plot)
     has no image file to extract at all and must be *rendered*. Conflating the
     two is why agents report "this PDF has no images" about a page full of
     diagrams.

  4. LOOK AT THE PIXELS. An agent that cannot see an image cannot verify it.
     `sheet` + `serve` turn extracted/rendered PNGs into a single localhost URL
     that a screenshot tool can capture, putting the actual pixels in context.

  5. CROSS-VERIFY. `find` exists so a value read off a picture can be checked
     against the text layer. Agreement between two independent paths is the only
     cheap defence against hallucinated numbers.

DEPENDENCIES
------------
Required : PyMuPDF   (`pip install pymupdf`)   — text, render, images, fonts
Optional : pdfplumber (`pip install pdfplumber`) — only for `tables`
No system binaries needed (poppler/tesseract are NOT required).

QUICK START
-----------
    python3 pdfx.py probe   doc.pdf
    python3 pdfx.py auto    doc.pdf                 # probe + run the right pipeline
    python3 pdfx.py find    doc.pdf 'V(DD|CC)' -C 2
    python3 pdfx.py render  doc.pdf --pages 4-6 --dpi 200
    python3 pdfx.py crop    doc.pdf --page 5 --rect 0,0,50,40 --dpi 400
    python3 pdfx.py sheet   doc.pdf
    python3 pdfx.py serve   doc.pdf --daemon        # then screenshot the printed URL
    python3 pdfx.py selftest                        # check the heuristics still hold

Add --json to any command for machine-readable output.
Optional : Pillow (`pip install pillow`) — only for `selftest`
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# --------------------------------------------------------------------------------------
# dependency import (PyMuPDF renamed itself; support both spellings)
# --------------------------------------------------------------------------------------
try:
    import pymupdf as fitz  # PyMuPDF >= 1.24 preferred name
except ImportError:  # pragma: no cover
    try:
        import fitz  # legacy name
    except ImportError:  # pragma: no cover
        sys.stderr.write(
            "pdfx: PyMuPDF is required.\n"
            "      pip install pymupdf        (or: python3 -m pip install --user pymupdf)\n"
        )
        raise SystemExit(3)

__version__ = "1.0.0"

# --------------------------------------------------------------------------------------
# tunables / guard rails
# --------------------------------------------------------------------------------------
TEXT_CHARS_PER_PAGE = 120      # below this a page is not meaningfully "text"
GARBAGE_RATIO_MAX = 0.15       # PUA/replacement chars above this => broken ToUnicode
FULLPAGE_COVERAGE = 0.55       # image covering this fraction of the page => scan
VECTOR_PATHS_MIN = 40          # drawing ops above this => vector artwork page
TILE_GROUP_MIN = 3             # N same-width slices => a tiled (sliced) image
TILE_HEIGHT_MAX = 0.40         # each slice shorter than this fraction of the page
DEFAULT_DPI = 200              # sweet spot for legibility vs. size
MAX_DPI = 600                  # hard cap; beyond this is slow and rarely helps
MAX_RENDER_PAGES = 40          # refuse bigger batches without --force
DEFAULT_MIN_PX = 64            # ignore icons/rules/bullets when extracting images
PREVIEW_LINES = 30             # stdout budget for any preview block
DEFAULT_PORT = 8899

PAGE_MARK_RE = re.compile(r"^=== \[page (\d+)\] ===$")

# --------------------------------------------------------------------------------------
# tiny output layer — everything an agent reads goes through here
# --------------------------------------------------------------------------------------
class Out:
    """Bounded, mode-aware console output.

    In --json mode every human line is suppressed and a single JSON document is
    emitted at the end, so the caller can pipe it somewhere without scraping.
    """

    def __init__(self, as_json: bool = False, quiet: bool = False) -> None:
        self.as_json = as_json
        self.quiet = quiet
        self.payload: Dict[str, Any] = {}
        self._next: List[str] = []

    def say(self, line: str = "") -> None:
        if not self.as_json and not self.quiet:
            print(line)

    def head(self, title: str) -> None:
        self.say("")
        self.say(title)
        self.say("─" * max(8, min(len(title), 78)))

    def kv(self, key: str, value: Any) -> None:
        self.say("  {:<22} {}".format(key, value))

    def preview(self, lines: Sequence[str], limit: int = PREVIEW_LINES) -> None:
        """Print at most `limit` lines, then say how many were withheld."""
        shown = list(lines)[:limit]
        for ln in shown:
            self.say("  " + ln.rstrip())
        hidden = len(lines) - len(shown)
        if hidden > 0:
            self.say("  … {} more line(s) withheld (read the file, don't dump it)".format(hidden))

    def nxt(self, line: str) -> None:
        self._next.append(line)

    def finish(self, data: Optional[Dict[str, Any]] = None) -> None:
        if data:
            self.payload.update(data)
        if self._next:
            self.payload["next"] = list(self._next)
            self.head("NEXT")
            for line in self._next:
                self.say("  " + line)
        if self.as_json:
            json.dump(self.payload, sys.stdout, indent=2, ensure_ascii=False)
            sys.stdout.write("\n")
        else:
            self.say("")


def die(msg: str, code: int = 2) -> "NoReturn":  # type: ignore[valid-type]
    sys.stderr.write("pdfx: {}\n".format(msg))
    raise SystemExit(code)


# --------------------------------------------------------------------------------------
# workdir / manifest
# --------------------------------------------------------------------------------------
def workdir_for(pdf_path: str, override: Optional[str]) -> str:
    if override:
        wd = os.path.abspath(override)
    else:
        stem = os.path.splitext(os.path.basename(pdf_path))[0]
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem) or "doc"
        wd = os.path.abspath(os.path.join(".pdfx", stem))
    os.makedirs(wd, exist_ok=True)
    return wd


def sub(wd: str, *parts: str) -> str:
    p = os.path.join(wd, *parts)
    os.makedirs(p, exist_ok=True)
    return p


def manifest_path(wd: str) -> str:
    return os.path.join(wd, "manifest.json")


def load_manifest(wd: str) -> Dict[str, Any]:
    try:
        with open(manifest_path(wd), "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def save_manifest(wd: str, patch: Dict[str, Any]) -> None:
    data = load_manifest(wd)
    data.update(patch)
    with open(manifest_path(wd), "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)


def rel(path: str) -> str:
    """Path relative to cwd when that is shorter — keeps output readable."""
    try:
        r = os.path.relpath(path)
        return r if len(r) < len(path) else path
    except ValueError:
        return path


# --------------------------------------------------------------------------------------
# document helpers
# --------------------------------------------------------------------------------------
def open_doc(path: str) -> "fitz.Document":
    if not os.path.isfile(path):
        die("no such file: {}".format(path))
    try:
        doc = fitz.open(path)
    except Exception as exc:
        die("cannot open {}: {}".format(path, exc))
    if doc.needs_pass:
        die("{} is encrypted; supply a decrypted copy".format(path))
    return doc


def parse_pages(spec: Optional[str], n_pages: int) -> List[int]:
    """'1-5,8,12-' -> [1,2,3,4,5,8,12..n]. None/'all' -> every page. 1-based."""
    if not spec or spec.strip().lower() == "all":
        return list(range(1, n_pages + 1))
    out: List[int] = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        m = re.match(r"^(\d+)?\s*-\s*(\d+)?$", chunk)
        if m:
            start = int(m.group(1)) if m.group(1) else 1
            end = int(m.group(2)) if m.group(2) else n_pages
            if start > end:
                start, end = end, start
            out.extend(range(start, end + 1))
        elif chunk.isdigit():
            out.append(int(chunk))
        else:
            die("bad --pages value: {!r}".format(chunk))
    seen = set()
    result = []
    for p in out:
        if 1 <= p <= n_pages and p not in seen:
            seen.add(p)
            result.append(p)
    if not result:
        die("--pages selected nothing (document has {} page(s))".format(n_pages))
    return result


def garbage_ratio(text: str) -> float:
    """Fraction of chars that signal a broken/absent ToUnicode CMap.

    Private-use-area codepoints and U+FFFD are what you get when a PDF embeds a
    subset font without a reverse mapping: extraction "succeeds" but returns
    mojibake. Detecting this early prevents a fruitless text-parsing rabbit hole.
    """
    if not text:
        return 0.0
    bad = 0
    total = 0
    for ch in text:
        if ch.isspace():
            continue
        total += 1
        o = ord(ch)
        if ch == "\ufffd" or 0xE000 <= o <= 0xF8FF or 0xF0000 <= o <= 0xFFFFD:
            bad += 1
        elif unicodedata.category(ch) in ("Cc", "Co", "Cn"):
            bad += 1
    return (bad / total) if total else 0.0


# Word writes Symbol-font runs using Microsoft's private-use convention: the
# glyph's ToUnicode entry points into U+F000+code rather than at the real
# character. The PDF is self-consistent, so every extractor faithfully returns
# U+F06D and then drops it as unprintable -- "60<mu>s" becomes "60s", off by a
# factor of a million, still reading like a sane spec. Undoing that needs the
# Adobe Symbol encoding table below, offset by 0xF000.
#
# It also needs to be applied ONLY to Symbol runs. Wingdings, Webdings and the
# Korean HY/HCR dingbat fonts occupy the same U+F0xx block with completely
# different meanings -- Wingdings U+F06E is a bullet square, not Greek nu. In a
# 66-file sample of this user's PDFs, Symbol damage appeared once while non-
# Symbol PUA appeared four times, so a font-blind repair corrupts more documents
# than it rescues. That is why repair_pua() demands an explicit allow-set built
# from the page's own font evidence instead of trusting the codepoint alone.
SYMBOL_PUA: Dict[int, str] = {
    0x22: "\u2200", 0x24: "\u2203", 0x27: "\u220b", 0x2a: "\u2217", 0x2d: "\u2212",
    0x40: "\u2245",
    0x41: "\u0391", 0x42: "\u0392", 0x43: "\u03a7", 0x44: "\u0394", 0x45: "\u0395",
    0x46: "\u03a6", 0x47: "\u0393", 0x48: "\u0397", 0x49: "\u0399", 0x4a: "\u03d1",
    0x4b: "\u039a", 0x4c: "\u039b", 0x4d: "\u039c", 0x4e: "\u039d", 0x4f: "\u039f",
    0x50: "\u03a0", 0x51: "\u0398", 0x52: "\u03a1", 0x53: "\u03a3", 0x54: "\u03a4",
    0x55: "\u03a5", 0x56: "\u03c2", 0x57: "\u03a9", 0x58: "\u039e", 0x59: "\u03a8",
    0x5a: "\u0396", 0x5c: "\u2234", 0x5e: "\u22a5",
    0x61: "\u03b1", 0x62: "\u03b2", 0x63: "\u03c7", 0x64: "\u03b4", 0x65: "\u03b5",
    0x66: "\u03c6", 0x67: "\u03b3", 0x68: "\u03b7", 0x69: "\u03b9", 0x6a: "\u03d5",
    0x6b: "\u03ba", 0x6c: "\u03bb", 0x6d: "\u00b5", 0x6e: "\u03bd", 0x6f: "\u03bf",
    0x70: "\u03c0", 0x71: "\u03b8", 0x72: "\u03c1", 0x73: "\u03c3", 0x74: "\u03c4",
    0x75: "\u03c5", 0x76: "\u03d6", 0x77: "\u03c9", 0x78: "\u03be", 0x79: "\u03c8",
    0x7a: "\u03b6", 0x7e: "\u223c",
    0xa2: "\u2032", 0xa3: "\u2264", 0xa4: "\u2044", 0xa5: "\u221e", 0xa6: "\u0192",
    0xab: "\u2194", 0xac: "\u2190", 0xad: "\u2191", 0xae: "\u2192", 0xaf: "\u2193",
    0xb0: "\u00b0", 0xb1: "\u00b1", 0xb2: "\u2033", 0xb3: "\u2265", 0xb4: "\u00d7",
    0xb5: "\u221d", 0xb6: "\u2202", 0xb7: "\u2022", 0xb8: "\u00f7", 0xb9: "\u2260",
    0xba: "\u2261", 0xbb: "\u2248", 0xbc: "\u2026", 0xbf: "\u21b5",
    0xc6: "\u2205", 0xc7: "\u2229", 0xc8: "\u222a", 0xce: "\u2208", 0xcf: "\u2209",
    0xd0: "\u2220", 0xd1: "\u2207", 0xd2: "\u00ae", 0xd3: "\u00a9", 0xd4: "\u2122",
    0xd5: "\u220f", 0xd6: "\u221a", 0xd7: "\u22c5", 0xd8: "\u00ac", 0xd9: "\u2227",
    0xda: "\u2228", 0xdb: "\u21d4", 0xdc: "\u21d0", 0xdd: "\u21d1", 0xde: "\u21d2",
    0xdf: "\u21d3", 0xe5: "\u2211", 0xf2: "\u222b",
}


# Fonts that use the U+F0xx block but are NOT Symbol. Matching is on the base
# font name, which may carry a subset prefix ("ABCDEE+Symbol") or a vendor
# suffix ("SymbolMT"), so substring matching is deliberate.
def _is_symbol_font(name: str) -> bool:
    low = (name or "").lower()
    if "symbol" not in low:
        return False
    # "Wingdings"/"HYWingding"/"Webdings" never contain "symbol", but guard
    # against a hypothetical "WingdingsSymbol" claiming the Symbol encoding.
    return not any(bad in low for bad in ("wingding", "webding", "dingbat"))


def symbol_pua_codepoints(page) -> Set[int]:
    """PUA codepoints on this page that only a Symbol font produced.

    The allow-set is per page and evidence-based. A codepoint claimed by both a
    Symbol run and a dingbat run is dropped rather than guessed: leaving one
    micro sign broken is cheaper than turning someone's bullet list into Greek.
    """
    symbol: Set[int] = set()
    other: Set[int] = set()
    try:
        raw = page.get_text("rawdict")
    except Exception:
        return set()
    for blk in raw.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for line in blk.get("lines", []):
            for span in line.get("spans", []):
                bucket = symbol if _is_symbol_font(span.get("font", "")) else other
                for ch in span.get("chars", []):
                    o = ord(ch["c"])
                    if 0xF000 <= o <= 0xF0FF:
                        bucket.add(o)
    return symbol - other


def repair_pua(text: str, allowed: Set[int]) -> Tuple[str, int]:
    """Map Symbol-font PUA escapees back to real Unicode.

    `allowed` is the evidence: codepoints a Symbol run actually produced, from
    symbol_pua_codepoints(). It is required, not optional, because the tempting
    default -- repair anything in the Symbol range -- is what silently rewrites
    Wingdings bullets. Codepoints outside the table are left alone too: an
    unknown glyph should stay visibly broken rather than become a plausible
    wrong character.
    """
    if not text or not allowed:
        return text, 0
    out = []
    fixed = 0
    for ch in text:
        o = ord(ch)
        repl = SYMBOL_PUA.get(o - 0xF000) if o in allowed else None
        if repl is not None:
            out.append(repl)
            fixed += 1
        else:
            out.append(ch)
    return "".join(out), fixed


def fonts_missing_tounicode(doc: "fitz.Document", pno: int) -> int:
    """Count EMBEDDED fonts on a page that carry no ToUnicode CMap.

    Only embedded fonts are counted. The standard-14 fonts (Helvetica, Times,
    Courier, Symbol, ZapfDingbats) are never embedded and legitimately have no
    ToUnicode — their encoding is known to every reader. Counting those produced
    a warning on every ordinary well-behaved page, which trains the reader to
    ignore the warning entirely. The dangerous case, and the only one worth
    reporting, is an embedded SUBSET font with no reverse mapping: extraction
    then returns mojibake that looks like real output.
    """
    missing = 0
    try:
        # get_fonts tuples: (xref, ext, type, basefont, name, encoding)
        # `ext` is "n/a" when the font program is not embedded in the file.
        for finfo in doc[pno].get_fonts(full=False):
            xref = finfo[0]
            ext = finfo[1] if len(finfo) > 1 else ""
            if not ext or ext in ("n/a", ""):
                continue  # not embedded -> standard font, mapping is implicit
            try:
                key = doc.xref_get_key(xref, "ToUnicode")
            except Exception:
                continue
            if not key or key[0] in ("null", "unknown"):
                missing += 1
    except Exception:
        pass
    return missing


def image_infos(page: "fitz.Page") -> List[Dict[str, Any]]:
    """Placed raster XObjects with their on-page bbox (not just the raw list)."""
    infos: List[Dict[str, Any]] = []
    try:
        raw = page.get_image_info(xrefs=True)
    except Exception:
        raw = []
    for it in raw:
        bbox = it.get("bbox") or (0, 0, 0, 0)
        infos.append(
            {
                "xref": it.get("xref", 0),
                "width": int(it.get("width", 0)),
                "height": int(it.get("height", 0)),
                "bbox": [round(float(v), 2) for v in bbox],
                "area": max(0.0, (bbox[2] - bbox[0])) * max(0.0, (bbox[3] - bbox[1])),
            }
        )
    return infos


def detect_tiling(infos: Sequence[Dict[str, Any]], page_rect: "fitz.Rect") -> bool:
    """True when a page's images look like horizontal slices of one picture.

    Many producers (and most scanner drivers) split a big image into stripes.
    Extracting them yields a pile of unusable slivers; rendering the page is the
    correct move.

    The test is GEOMETRIC, on the placed bboxes, not on pixel dimensions: when
    every image on the page is a stripe, the tallest image *is* a stripe, so any
    heuristic that infers page height from the images themselves silently fails.
    Signature: N+ images sharing a pixel width, each bbox shorter than a fraction
    of the page, together covering most of it.
    """
    if len(infos) < TILE_GROUP_MIN:
        return False
    page_h = float(page_rect.height) or 1.0
    page_area = float(page_rect.width * page_rect.height) or 1.0
    groups: Dict[int, List[Dict[str, Any]]] = {}
    for i in infos:
        bbox = i["bbox"]
        bh = max(0.0, bbox[3] - bbox[1])
        if 0 < bh < page_h * TILE_HEIGHT_MAX:
            groups.setdefault(i["width"], []).append(i)
    for members in groups.values():
        if len(members) < TILE_GROUP_MIN:
            continue
        if sum(m["area"] for m in members) / page_area >= FULLPAGE_COVERAGE:
            return True
    return False


def analyse(doc: "fitz.Document", pages: Sequence[int]) -> List[Dict[str, Any]]:
    """Per-page classification — the heart of the strategy."""
    report: List[Dict[str, Any]] = []
    for pno1 in pages:
        page = doc[pno1 - 1]
        rect = page.rect
        text = page.get_text("text") or ""
        stripped = text.strip()
        gr = garbage_ratio(stripped)
        infos = image_infos(page)
        try:
            n_paths = len(page.get_drawings())
        except Exception:
            n_paths = 0
        page_area = float(rect.width * rect.height) or 1.0
        biggest_cov = max([i["area"] / page_area for i in infos], default=0.0)
        tiled = detect_tiling(infos, rect)
        # Stripes are one picture: judge coverage by their combined area, else a
        # sliced full-page scan looks like six small unrelated illustrations.
        if tiled:
            biggest_cov = max(biggest_cov,
                              min(1.0, sum(i["area"] for i in infos) / page_area))
        no_tounicode = fonts_missing_tounicode(doc, pno1 - 1)

        has_text = len(stripped) >= TEXT_CHARS_PER_PAGE and gr <= GARBAGE_RATIO_MAX
        if len(stripped) >= TEXT_CHARS_PER_PAGE and gr > GARBAGE_RATIO_MAX:
            kind = "cid_garbage"      # text present but unmappable -> render instead
        elif has_text:
            kind = "text"
        elif biggest_cov >= FULLPAGE_COVERAGE or tiled:
            kind = "scanned"          # a picture of a page -> render (+OCR/vision)
        elif n_paths >= VECTOR_PATHS_MIN:
            kind = "vector"           # schematic/plot: nothing to extract, render it
        elif infos:
            kind = "image"            # illustrations beside little text
        else:
            kind = "sparse"           # cover page, blank, or divider

        # `kind` is the PRIMARY pipeline, but a page is not one-or-the-other. A
        # datasheet page carries body text AND a pinout diagram; a KiCad export
        # carries a title block AND 800 vector paths. Classifying such a page as
        # "text" and stopping there silently discards the part a human actually
        # looks at. So track artwork independently of the text verdict.
        artwork = None
        if n_paths >= VECTOR_PATHS_MIN:
            artwork = "vector"
        elif infos:
            artwork = "raster"

        report.append(
            {
                "page": pno1,
                "kind": kind,
                "chars": len(stripped),
                "garbage_ratio": round(gr, 3),
                "fonts_without_tounicode": no_tounicode,
                "rotation": page.rotation,
                "size_pt": [round(rect.width, 1), round(rect.height, 1)],
                "raster_images": len(infos),
                "largest_image_coverage": round(biggest_cov, 3),
                "tiled_images": tiled,
                "vector_paths": n_paths,
                "artwork": artwork,
                # True when there is something worth LOOKING at, regardless of
                # whether the text layer already parsed fine.
                "needs_render": bool(artwork) or kind in ("scanned", "vector", "cid_garbage"),
            }
        )
    return report


def summarise(report: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    kinds: Dict[str, List[int]] = {}
    for r in report:
        kinds.setdefault(r["kind"], []).append(r["page"])
    total = len(report)
    text_like = len(kinds.get("text", []))
    sparse_like = len(kinds.get("sparse", []))
    if total and sparse_like / total >= 0.8:
        # Almost nothing detectable anywhere: a cover deck, a form, a mostly
        # blank export. Calling this "scanned_or_vector" sends the reader down a
        # rendering path for pages that have nothing on them either way, so name
        # it honestly instead.
        verdict = "sparse"
    elif total and text_like / total >= 0.8:
        verdict = "text"
    elif text_like == 0:
        verdict = "scanned_or_vector"
    else:
        verdict = "hybrid"
    artwork_pages = [r["page"] for r in report if r.get("artwork")]
    render_pages = [r["page"] for r in report if r.get("needs_render")]
    return {
        "verdict": verdict,
        "pages_by_kind": {k: v for k, v in sorted(kinds.items())},
        "counts": {k: len(v) for k, v in sorted(kinds.items())},
        # Pages carrying diagrams/figures — may overlap any kind, including "text".
        "artwork_pages": artwork_pages,
        # Everything that should be rasterised to be understood.
        "render_pages": render_pages,
    }


def fmt_ranges(pages: Sequence[int]) -> str:
    """[1,2,3,7,9,10] -> '1-3,7,9-10' (compact enough to paste back into --pages)."""
    if not pages:
        return "-"
    ps = sorted(set(pages))
    parts: List[str] = []
    start = prev = ps[0]
    for p in ps[1:]:
        if p == prev + 1:
            prev = p
            continue
        parts.append(str(start) if start == prev else "{}-{}".format(start, prev))
        start = prev = p
    parts.append(str(start) if start == prev else "{}-{}".format(start, prev))
    return ",".join(parts)


# --------------------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------------------
def cmd_probe(a: argparse.Namespace, out: Out) -> None:
    doc = open_doc(a.pdf)
    wd = workdir_for(a.pdf, a.workdir)
    pages = parse_pages(a.pages, doc.page_count)
    report = analyse(doc, pages)
    summary = summarise(report)
    meta = doc.metadata or {}

    out.head("DOCUMENT")
    out.kv("file", rel(os.path.abspath(a.pdf)))
    out.kv("pages", doc.page_count)
    out.kv("title", (meta.get("title") or "-")[:60])
    out.kv("producer", (meta.get("producer") or "-")[:60])
    out.kv("verdict", summary["verdict"])
    out.kv("workdir", rel(wd))

    out.head("PAGE KINDS")
    for kind, pgs in summary["pages_by_kind"].items():
        out.kv(kind, "{:>4}  pages {}".format(len(pgs), fmt_ranges(pgs)[:60]))
    art = summary["artwork_pages"]
    if art:
        out.kv("+ artwork on", "{:>4}  pages {}".format(len(art), fmt_ranges(art)[:60]))

    rotated = [r["page"] for r in report if r["rotation"]]
    broken = [r["page"] for r in report if r["fonts_without_tounicode"]]
    tiled = [r["page"] for r in report if r["tiled_images"]]
    if rotated or broken or tiled:
        out.head("WARNINGS")
        if rotated:
            out.kv("rotated pages", fmt_ranges(rotated) + "  (skews OCR/vision if ignored)")
        if broken:
            out.kv("no ToUnicode map", fmt_ranges(broken) + "  (text may be mojibake)")
        if tiled:
            out.kv("sliced images", fmt_ranges(tiled) + "  (render the page, don't extract)")

    if a.per_page:
        out.head("PER PAGE")
        lines = [
            "p{:<4} {:<12} chars={:<6} imgs={:<3} paths={:<5} cover={:.2f} {}".format(
                r["page"], r["kind"], r["chars"], r["raster_images"],
                r["vector_paths"], r["largest_image_coverage"],
                ("art:" + r["artwork"]) if r["artwork"] else "",
            )
            for r in report
        ]
        out.preview(lines, limit=a.max_lines)

    txt_pages = summary["pages_by_kind"].get("text", [])
    pix_pages = summary["render_pages"]
    img_pages = summary["pages_by_kind"].get("image", [])
    # Text pages that ALSO carry a diagram: the trap this tool exists to avoid.
    both = sorted(set(txt_pages) & set(summary["artwork_pages"]))

    if txt_pages:
        out.nxt("pdfx text   {} --pages {}".format(a.pdf, fmt_ranges(txt_pages)))
        out.nxt("pdfx find   {} '<regex>' -C 2".format(a.pdf))
    if pix_pages:
        out.nxt("pdfx render {} --pages {} --dpi {}".format(a.pdf, fmt_ranges(pix_pages), DEFAULT_DPI))
    if both:
        out.nxt("   └─ pages {} have text AND artwork — reading only the text".format(
            fmt_ranges(both)[:40]))
        out.nxt("      would miss the diagram; render them too (already included above)")
    if img_pages:
        out.nxt("pdfx images {} --pages {}".format(a.pdf, fmt_ranges(img_pages)))
    if not txt_pages and not pix_pages:
        # Everything came back sparse. There is still SOMETHING on these pages
        # (letterhead, a form, a stamp) that the heuristics scored below every
        # threshold, so give the reader a way to look instead of a dead end.
        sparse = summary["pages_by_kind"].get("sparse", [])
        out.nxt("no strong signal on any page — low-content document.")
        out.nxt("pdfx text   {} --show          # see the little text there is".format(a.pdf))
        out.nxt("pdfx render {} --pages {} --dpi 150   # then look at it".format(
            a.pdf, fmt_ranges(sparse[:8])))
    out.nxt("pdfx auto   {}   # do all of the above in one shot".format(a.pdf))

    save_manifest(wd, {"source": os.path.abspath(a.pdf), "probe": {"summary": summary}})
    out.finish({"summary": summary, "pages": report, "workdir": wd})
    doc.close()


# --- reading order -----------------------------------------------------------
#
# Datasheets are almost always multi-column. PyMuPDF's `sort=True` orders text by
# (y, x) over the whole page, which interleaves the columns line by line and
# produces sentences that read like two documents shuffled together. Worse, it is
# silent: the text looks plausible, so a downstream agent quotes a spec that was
# never written. Recursive XY-cut fixes it structurally -- find a whitespace gap
# that no text block crosses, split there, recurse. A gap only counts if it spans
# the full width/height of the region, which is exactly why paragraph spacing
# inside one column never triggers a cut across both columns.

GUTTER_MIN_PT = 10.0   # narrower than this is letter spacing, not a column gutter
ROWGAP_MIN_PT = 11.0   # narrower than this is line leading, not a section break
XYCUT_MAX_DEPTH = 12
TABULAR_GAPS_MIN = 2   # interior gutters that mean "grid of cells", not "columns"
CENTRAL_BAND = (0.30, 0.70)   # where a real column gutter can live, as a fraction


def _widest_gap(intervals: List[Tuple[float, float]], lo: float, hi: float,
                min_gap: float) -> Tuple[Optional[float], float]:
    """Widest empty span inside (lo, hi) not covered by any interval.

    Returns (cut coordinate, gap width), or (None, 0.0). Margins are excluded: a
    gap touching lo or hi is just whitespace at the edge of the region.
    """
    if not intervals:
        return None, 0.0
    merged: List[List[float]] = []
    for s, e in sorted(intervals):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    best = None
    best_w = min_gap
    for i in range(len(merged) - 1):
        gs, ge = merged[i][1], merged[i + 1][0]
        w = ge - gs
        if w > best_w and gs > lo and ge < hi:
            best_w = w
            best = (gs + ge) / 2.0
    return best, (best_w if best is not None else 0.0)


def _columnar_prefix(blocks: List[tuple]) -> int:
    """How many of the topmost blocks still form a cleanly two-column region.

    Answers "where does the columnar part of this region end" directly, instead
    of guessing at a gutter position. Scanning candidate x values and keeping the
    one crossed by fewest blocks does not work: on a real page some arbitrary
    line through the left column is crossed just as rarely as the true gutter,
    and ties are broken by accident.

    Returns the largest k < len(blocks) whose top-k blocks have a gutter in the
    central band, or 0 when no prefix qualifies.
    """
    order = sorted(blocks, key=lambda b: b[1])
    best = 0
    for k in range(2, len(order)):
        head = order[:k]
        hx0 = min(b[0] for b in head)
        hx1 = max(b[2] for b in head)
        cut, _ = _widest_gap([(b[0], b[2]) for b in head], hx0, hx1, GUTTER_MIN_PT)
        # A gutter hugging the margin is an indent, not a column boundary.
        if cut is not None and (hx0 + CENTRAL_BAND[0] * (hx1 - hx0)
                                <= cut <= hx0 + CENTRAL_BAND[1] * (hx1 - hx0)):
            best = k
    return best


def _gap_count(intervals: List[Tuple[float, float]], lo: float, hi: float,
                min_gap: float) -> int:
    """How many interior gaps of at least `min_gap` the projection has."""
    if not intervals:
        return 0
    merged: List[List[float]] = []
    for s, e in sorted(intervals):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    n = 0
    for i in range(len(merged) - 1):
        gs, ge = merged[i][1], merged[i + 1][0]
        if ge - gs >= min_gap and gs > lo and ge < hi:
            n += 1
    return n


def xy_cut(blocks: List[tuple], depth: int = 0) -> List[tuple]:
    """Order text blocks by recursive XY-cut. Blocks are PyMuPDF (x0,y0,x1,y1,text,...)."""
    if len(blocks) <= 1 or depth >= XYCUT_MAX_DEPTH:
        return sorted(blocks, key=lambda b: (round(b[1], 1), round(b[0], 1)))

    y0 = min(b[1] for b in blocks)
    y1 = max(b[3] for b in blocks)
    x0 = min(b[0] for b in blocks)
    x1 = max(b[2] for b in blocks)

    # Which axis to cut on. A full-width element (running title, section header,
    # table rule) covers the gutter, so when one is present there is simply no
    # x-gap to find and the y-cut is forced -- that is what peels headers off
    # before columns are considered.
    #
    # When both cuts exist the choice matters, and "take the wider gap" is wrong:
    # in two-column prose an aligned paragraph break can easily out-measure the
    # gutter, and cutting there interleaves the columns again. The structural
    # signal is how many interior gutters the region has. Exactly one means a
    # column boundary, and slicing a continuous two-column flow horizontally is
    # never right -- cut vertically. Two or more means a grid of cells, where
    # row-major order is what a reader wants, so cut horizontally first.
    ycut, _ = _widest_gap([(b[1], b[3]) for b in blocks], y0, y1, ROWGAP_MIN_PT)
    xcut, _ = _widest_gap([(b[0], b[2]) for b in blocks], x0, x1, GUTTER_MIN_PT)
    tabular = (_gap_count([(b[0], b[2]) for b in blocks], x0, x1, GUTTER_MIN_PT)
               >= TABULAR_GAPS_MIN)

    # No gutter across the whole region usually means something spans the full
    # width. Before accepting that and cutting horizontally, check how far down
    # the region stays cleanly columnar: the common shape is two-column prose
    # with a figure underneath whose labels straddle the gutter, separated by
    # less than a line of leading. Peel the columnar part off the top so it gets
    # cut properly and the figure is left to be read on its own. Without this the
    # cut falls back to (y, x) order and splices the columns back together -- and
    # the result still reads like prose, so nothing downstream ever notices.
    if xcut is None:
        k = _columnar_prefix(blocks)
        if k >= 2:
            order = sorted(blocks, key=lambda b: b[1])
            return xy_cut(order[:k], depth + 1) + xy_cut(order[k:], depth + 1)

    prefer_y = ycut is not None and (xcut is None or tabular)
    if prefer_y:
        top = [b for b in blocks if (b[1] + b[3]) / 2 < ycut]
        bot = [b for b in blocks if (b[1] + b[3]) / 2 >= ycut]
        if top and bot:
            return xy_cut(top, depth + 1) + xy_cut(bot, depth + 1)

    if xcut is not None:
        left = [b for b in blocks if (b[0] + b[2]) / 2 < xcut]
        right = [b for b in blocks if (b[0] + b[2]) / 2 >= xcut]
        if left and right:
            return xy_cut(left, depth + 1) + xy_cut(right, depth + 1)

    if ycut is not None:
        top = [b for b in blocks if (b[1] + b[3]) / 2 < ycut]
        bot = [b for b in blocks if (b[1] + b[3]) / 2 >= ycut]
        if top and bot:
            return xy_cut(top, depth + 1) + xy_cut(bot, depth + 1)

    return sorted(blocks, key=lambda b: (round(b[1], 1), round(b[0], 1)))


def count_columns(page) -> int:
    """How many body columns the page is set in (1 when it is not columnar).

    Full-width blocks are ignored -- a running title touches both columns by
    design and would otherwise hide the gutter.
    """
    blocks = [b for b in page.get_text("blocks") if len(b) > 6 and b[6] == 0]
    if not blocks:
        return 1
    pw = page.rect.width
    body = [b for b in blocks if (b[2] - b[0]) < 0.6 * pw]
    if len(body) < 4:
        return 1
    x0 = min(b[0] for b in body)
    x1 = max(b[2] for b in body)
    cut, _ = _widest_gap([(b[0], b[2]) for b in body], x0, x1, max(GUTTER_MIN_PT, 0.02 * pw))
    if cut is None:
        return 1
    left = [b for b in body if (b[0] + b[2]) / 2 < cut]
    right = [b for b in body if (b[0] + b[2]) / 2 >= cut]
    # A handful of stragglers on one side is a stray label, not a column.
    if min(len(left), len(right)) < max(2, 0.15 * len(body)):
        return 1
    return 2


def cmd_text(a: argparse.Namespace, out: Out) -> None:
    doc = open_doc(a.pdf)
    wd = workdir_for(a.pdf, a.workdir)
    pages = parse_pages(a.pages, doc.page_count)
    tdir = sub(wd, "text")
    dest = os.path.join(tdir, "full.txt")

    mode = a.mode
    buf = io.StringIO()
    per_page_chars: Dict[int, int] = {}
    suspicious: List[int] = []
    multicol: List[int] = []
    repaired_pages: List[int] = []
    recovered = 0
    for pno1 in pages:
        page = doc[pno1 - 1]
        ncols = count_columns(page)
        if ncols > 1:
            multicol.append(pno1)
        if mode == "columns":
            blocks = [b for b in page.get_text("blocks")
                      if len(b) > 6 and b[6] == 0 and isinstance(b[4], str)]
            body = "\n".join(b[4].rstrip() for b in xy_cut(blocks))
        elif mode == "blocks":
            blocks = sorted(page.get_text("blocks"), key=lambda b: (round(b[1], 1), round(b[0], 1)))
            body = "\n".join(b[4].rstrip() for b in blocks if len(b) > 4 and isinstance(b[4], str))
        else:
            body = page.get_text("text", sort=(mode == "layout")) or ""
        # Do this before any reporting: a dropped Symbol glyph is not cosmetic,
        # it changes the number the reader ends up quoting. The allow-set is
        # rebuilt per page so a dingbat run on one page cannot license a repair
        # on another.
        body, nfixed = repair_pua(body, symbol_pua_codepoints(page))
        recovered += nfixed
        if nfixed:
            repaired_pages.append(pno1)
        per_page_chars[pno1] = len(body.strip())
        if body.strip() and garbage_ratio(body) > GARBAGE_RATIO_MAX:
            suspicious.append(pno1)
        # Page markers are load-bearing: `find` maps line numbers back to pages.
        buf.write("=== [page {}] ===\n".format(pno1))
        buf.write(body.rstrip())
        buf.write("\n\n")

    content = buf.getvalue()
    with open(dest, "w", encoding="utf-8") as fh:
        fh.write(content)

    empty = [p for p, c in per_page_chars.items() if c < TEXT_CHARS_PER_PAGE]
    out.head("TEXT EXTRACTED")
    out.kv("file", rel(dest))
    out.kv("bytes", len(content.encode("utf-8")))
    out.kv("lines", content.count("\n"))
    out.kv("pages written", len(pages))
    out.kv("reading order", mode + ("  (XY-cut)" if mode == "columns" else ""))
    out.kv("multi-column pages", fmt_ranges(multicol) if multicol else "-")
    out.kv("thin/empty pages", fmt_ranges(empty) if empty else "-")
    if recovered:
        out.kv("glyphs repaired", "{} on pages {}  (Symbol-font mu/ohm/degree that "
               "other extractors silently drop)".format(recovered, fmt_ranges(repaired_pages)))
    if suspicious:
        out.kv("mojibake pages", fmt_ranges(suspicious) + "  <- text path is unreliable here")

    if a.show:
        out.head("HEAD PREVIEW (bounded)")
        out.preview(content.splitlines()[: a.max_lines], limit=a.max_lines)

    out.nxt("pdfx find {} '<regex>' -C 2      # aim, don't dump".format(a.pdf))
    out.nxt("grep -n '<kw>' {}".format(rel(dest)))
    if multicol and mode != "columns":
        out.nxt("pdfx text {} --mode columns   # pages {} are multi-column; this order".format(
            a.pdf, fmt_ranges(multicol)))
        out.nxt("   interleaves them and silently invents sentences")
    if empty:
        out.nxt("pdfx render {} --pages {}   # these pages have no usable text".format(
            a.pdf, fmt_ranges(empty)))
    save_manifest(wd, {"text": {"file": dest, "pages": pages, "empty_pages": empty,
                                "mode": mode, "multicolumn_pages": multicol}})
    out.finish({"file": dest, "pages": pages, "empty_pages": empty,
               "mojibake_pages": suspicious, "mode": mode, "multicolumn_pages": multicol})
    doc.close()


def cmd_find(a: argparse.Namespace, out: Out) -> None:
    """Regex search over the extracted text, reported as page + line + context.

    This is the cross-verification tool: a value read off a rendered image should
    be locatable here. Auto-extracts if the text file is missing.
    """
    wd = workdir_for(a.pdf, a.workdir)
    dest = os.path.join(wd, "text", "full.txt")
    if not os.path.isfile(dest):
        ns = argparse.Namespace(
            pdf=a.pdf, workdir=a.workdir, pages=None, mode="columns",
            show=False, max_lines=a.max_lines,
        )
        cmd_text(ns, Out(as_json=False, quiet=True))
    with open(dest, "r", encoding="utf-8") as fh:
        lines = fh.read().splitlines()

    flags = 0 if a.case_sensitive else re.IGNORECASE
    try:
        rx = re.compile(a.pattern, flags)
    except re.error as exc:
        die("bad regex {!r}: {}".format(a.pattern, exc))

    hits: List[Dict[str, Any]] = []
    page = 0
    for idx, line in enumerate(lines):
        m = PAGE_MARK_RE.match(line)
        if m:
            page = int(m.group(1))
            continue
        if rx.search(line):
            lo = max(0, idx - a.context)
            hi = min(len(lines), idx + a.context + 1)
            ctx = [l for l in lines[lo:hi] if not PAGE_MARK_RE.match(l)]
            hits.append({"page": page, "line": idx + 1, "text": line.strip(), "context": ctx})
            if len(hits) >= a.max_hits:
                break

    out.head("MATCHES for /{}/".format(a.pattern))
    out.kv("hits", len(hits))
    out.kv("pages", fmt_ranges([h["page"] for h in hits]))
    shown = 0
    for h in hits:
        if shown >= a.max_lines:
            out.say("  … output truncated; narrow the regex or raise --max-lines")
            break
        out.say("")
        out.say("  p{} L{}:".format(h["page"], h["line"]))
        for c in (h["context"] if a.context else [h["text"]]):
            out.say("      " + c.rstrip()[:160])
            shown += 1
    if not hits:
        out.say("  (nothing — the term may live in an image; render those pages and look)")
        out.nxt("pdfx probe {} --per-page   # check which pages have no text layer".format(a.pdf))
    out.finish({"pattern": a.pattern, "hits": hits})


def cmd_tables(a: argparse.Namespace, out: Out) -> None:
    try:
        import pdfplumber  # noqa: WPS433 (optional dep, imported on demand)
    except ImportError:
        die("tables needs pdfplumber:  pip install pdfplumber", 3)
    import csv

    wd = workdir_for(a.pdf, a.workdir)
    tdir = sub(wd, "tables")
    written: List[Dict[str, Any]] = []
    recovered = 0
    # pdfplumber gives cells but not the font behind each glyph, so the Symbol
    # evidence comes from the same page opened through PyMuPDF.
    evidence = open_doc(a.pdf)
    with pdfplumber.open(a.pdf) as pdf:
        pages = parse_pages(a.pages, len(pdf.pages))
        for pno1 in pages:
            allowed = symbol_pua_codepoints(evidence[pno1 - 1])
            try:
                tables = pdf.pages[pno1 - 1].extract_tables() or []
            except Exception as exc:
                out.say("  p{}: extraction failed ({})".format(pno1, exc))
                continue
            for ti, table in enumerate(tables):
                if not table or len(table) < a.min_rows:
                    continue
                path = os.path.join(tdir, "p{:03d}_t{}.csv".format(pno1, ti))
                # pdfplumber has the same Symbol-font blind spot as every other
                # extractor, and here it lands squarely on a units column: the
                # PD_SCK timing table reads "50 s" where the part means 50us.
                # A table is the most likely thing to be quoted verbatim into a
                # driver, so repair the cells rather than the prose only.
                rows = []
                for row in table:
                    cells = []
                    for c in row:
                        text = "" if c is None else str(c).replace("\n", " ").strip()
                        text, n = repair_pua(text, allowed)
                        recovered += n
                        cells.append(text)
                    rows.append(cells)
                with open(path, "w", encoding="utf-8", newline="") as fh:
                    csv.writer(fh).writerows(rows)
                written.append({"page": pno1, "index": ti,
                                "rows": len(table), "cols": max(len(r) for r in table),
                                "file": path})
    evidence.close()

    out.head("TABLES")
    out.kv("dir", rel(tdir))
    out.kv("tables found", len(written))
    if recovered:
        out.kv("glyphs repaired", "{}  (Symbol-font chars other extractors drop, "
               "e.g. a units column reading 's' for 'us')".format(recovered))
    out.preview(
        ["p{:<4} t{}  {}x{}  {}".format(w["page"], w["index"], w["rows"], w["cols"],
                                        os.path.basename(w["file"])) for w in written],
        limit=a.max_lines,
    )
    if not written:
        out.nxt("no ruled tables found — many datasheets draw tables as vector art;")
        out.nxt("  pdfx render {} --pages <p> --dpi 300   and read them visually".format(a.pdf))
    save_manifest(wd, {"tables": written})
    out.finish({"tables": written, "dir": tdir})


def cmd_images(a: argparse.Namespace, out: Out) -> None:
    """Extract embedded raster XObjects — and refuse to when rendering is correct."""
    doc = open_doc(a.pdf)
    wd = workdir_for(a.pdf, a.workdir)
    pages = parse_pages(a.pages, doc.page_count)
    idir = sub(wd, "images")

    saved: List[Dict[str, Any]] = []
    skipped_small = 0
    tiled_pages: List[int] = []
    seen_xrefs = set()
    for pno1 in pages:
        page = doc[pno1 - 1]
        infos = image_infos(page)
        if not infos:
            continue
        if detect_tiling(infos, page.rect):
            tiled_pages.append(pno1)
            if not a.force:
                continue  # sliced artwork: extracting produces useless slivers
        for info in infos:
            xref = info["xref"]
            if not xref or xref in seen_xrefs:
                continue
            if info["width"] < a.min_px or info["height"] < a.min_px:
                skipped_small += 1
                continue
            try:
                raw = doc.extract_image(xref)
            except Exception:
                continue
            seen_xrefs.add(xref)
            ext = raw.get("ext", "png")
            name = "p{:03d}_x{}.{}".format(pno1, xref, ext)
            path = os.path.join(idir, name)
            with open(path, "wb") as fh:
                fh.write(raw["image"])
            saved.append({"page": pno1, "xref": xref, "file": path,
                          "width": raw.get("width"), "height": raw.get("height"), "ext": ext})

    out.head("EMBEDDED IMAGES")
    out.kv("dir", rel(idir))
    out.kv("extracted", len(saved))
    out.kv("skipped (<{}px)".format(a.min_px), skipped_small)
    if tiled_pages:
        out.kv("sliced pages", fmt_ranges(tiled_pages) + ("  (skipped — render these)"
                                                          if not a.force else "  (forced)"))
    out.preview(
        ["p{:<4} {:>5}x{:<5} {}".format(s["page"], s["width"], s["height"],
                                        os.path.basename(s["file"])) for s in saved],
        limit=a.max_lines,
    )
    if tiled_pages and not a.force:
        out.nxt("pdfx render {} --pages {}".format(a.pdf, fmt_ranges(tiled_pages)))
    if saved:
        out.nxt("pdfx sheet {} --from images   # then screenshot it to actually see them".format(a.pdf))
    else:
        out.nxt("nothing raster here — vector artwork has no image to extract:")
        out.nxt("  pdfx render {} --pages {}".format(a.pdf, fmt_ranges(pages)[:40]))
    save_manifest(wd, {"images": saved})
    out.finish({"images": saved, "dir": idir, "tiled_pages": tiled_pages})
    doc.close()


def cmd_render(a: argparse.Namespace, out: Out) -> None:
    """Rasterise pages. The only way to see vector artwork or a scan."""
    doc = open_doc(a.pdf)
    wd = workdir_for(a.pdf, a.workdir)
    pages = parse_pages(a.pages, doc.page_count)
    dpi = min(max(int(a.dpi), 36), MAX_DPI)
    if len(pages) > MAX_RENDER_PAGES and not a.force:
        die("refusing to render {} pages at {} dpi (limit {}). Narrow --pages or pass --force."
            .format(len(pages), dpi, MAX_RENDER_PAGES))

    pdir = sub(wd, "pages")
    made: List[Dict[str, Any]] = []
    for pno1 in pages:
        page = doc[pno1 - 1]
        try:
            pix = page.get_pixmap(dpi=dpi, alpha=False)
        except Exception as exc:
            out.say("  p{}: render failed ({})".format(pno1, exc))
            continue
        path = os.path.join(pdir, "p{:03d}.png".format(pno1))
        pix.save(path)
        made.append({"page": pno1, "file": path, "w": pix.width, "h": pix.height,
                     "bytes": os.path.getsize(path)})

    total = sum(m["bytes"] for m in made)
    out.head("RENDERED")
    out.kv("dir", rel(pdir))
    out.kv("dpi", dpi)
    out.kv("pages", len(made))
    out.kv("total size", "{:.1f} MB".format(total / 1e6))
    out.preview(["p{:<4} {}x{}  {}".format(m["page"], m["w"], m["h"],
                                           os.path.basename(m["file"])) for m in made],
                limit=a.max_lines)
    out.nxt("pdfx sheet {}                    # one page you can screenshot".format(a.pdf))
    out.nxt("pdfx serve {} --daemon           # then screenshot http://localhost:{}/sheet.html"
            .format(a.pdf, DEFAULT_PORT))
    out.nxt("pdfx crop  {} --page N --rect 0,0,50,40 --dpi 400   # zoom fine print".format(a.pdf))
    save_manifest(wd, {"render": {"dpi": dpi, "pages": [m["page"] for m in made]}})
    out.finish({"pages": made, "dir": pdir, "dpi": dpi})
    doc.close()


def cmd_crop(a: argparse.Namespace, out: Out) -> None:
    """High-DPI zoom on a sub-rectangle — for fine print a full page render blurs.

    --rect is percentages of the page by default (0,0 = top-left, 100,100 =
    bottom-right), because that is how you describe a region after *looking* at a
    rendered page. Use --unit pt for absolute PDF points.
    """
    doc = open_doc(a.pdf)
    wd = workdir_for(a.pdf, a.workdir)
    if not (1 <= a.page <= doc.page_count):
        die("--page {} out of range (1..{})".format(a.page, doc.page_count))
    try:
        x0, y0, x1, y1 = [float(v) for v in a.rect.split(",")]
    except Exception:
        die("--rect must be 'x0,y0,x1,y1'")
    page = doc[a.page - 1]
    r = page.rect
    if a.unit == "pct":
        clip = fitz.Rect(r.x0 + r.width * x0 / 100.0, r.y0 + r.height * y0 / 100.0,
                         r.x0 + r.width * x1 / 100.0, r.y0 + r.height * y1 / 100.0)
    else:
        clip = fitz.Rect(x0, y0, x1, y1)
    clip = clip & r
    if clip.is_empty:
        die("--rect selects an empty region of page {}".format(a.page))

    dpi = min(max(int(a.dpi), 36), MAX_DPI)
    cdir = sub(wd, "crops")
    pix = page.get_pixmap(dpi=dpi, clip=clip, alpha=False)
    name = "p{:03d}_{}_{}_{}_{}@{}.png".format(
        a.page, int(x0), int(y0), int(x1), int(y1), dpi)
    path = os.path.join(cdir, name)
    pix.save(path)

    out.head("CROP")
    out.kv("file", rel(path))
    out.kv("page", a.page)
    out.kv("clip (pt)", "{:.1f},{:.1f} .. {:.1f},{:.1f}".format(clip.x0, clip.y0, clip.x1, clip.y1))
    out.kv("pixels", "{}x{} @ {} dpi".format(pix.width, pix.height, dpi))
    out.nxt("pdfx sheet {} --from crops".format(a.pdf))
    out.nxt("still unreadable? raise --dpi (cap {}) or shrink the rect".format(MAX_DPI))
    out.finish({"file": path, "page": a.page, "dpi": dpi,
                "clip": [clip.x0, clip.y0, clip.x1, clip.y1]})
    doc.close()


SHEET_CSS = """
*{box-sizing:border-box}
body{margin:0;padding:18px;background:#f4f5f7;font:13px/1.45 ui-sans-serif,-apple-system,Segoe UI,Roboto,sans-serif;color:#111}
h1{font-size:15px;margin:0 0 4px}
p.meta{margin:0 0 16px;color:#666;font-size:12px}
.grid{display:grid;gap:14px}
figure{margin:0;background:#fff;border:1px solid #d8dbe0;border-radius:6px;overflow:hidden;
       box-shadow:0 1px 2px rgba(0,0,0,.06)}
figure img{display:block;width:100%;height:auto;background:#fff}
figcaption{padding:6px 8px;font:11px ui-monospace,SFMono-Regular,Menlo,monospace;
           color:#444;border-top:1px solid #eceef1;background:#fafbfc}
.empty{padding:40px;text-align:center;color:#888;background:#fff;border:1px dashed #ccc;border-radius:6px}
"""


def cmd_sheet(a: argparse.Namespace, out: Out) -> None:
    """Build ONE html page showing every rendered image.

    Rationale: an agent verifying 12 pages does not want 12 screenshot round
    trips. A contact sheet collapses them into a single capture. `--cols 1`
    switches to full-width reading mode for detail work.
    """
    wd = workdir_for(a.pdf, a.workdir)
    src_dir = os.path.join(wd, a.source)
    if not os.path.isdir(src_dir):
        die("no {}/ in {} — run `render` or `images` first".format(a.source, rel(wd)))
    names = sorted(
        n for n in os.listdir(src_dir)
        if n.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".ppm", ".pbm"))
    )
    if a.pages:
        want = set(parse_pages(a.pages, 10_000))
        def pno(n: str) -> int:
            m = re.match(r"p(\d+)", n)
            return int(m.group(1)) if m else -1
        names = [n for n in names if pno(n) in want]

    cols = max(1, int(a.cols))
    cells = []
    for n in names:
        src = "{}/{}".format(a.source, n)
        cells.append(
            '<figure><img src="{src}" loading="eager" alt="{n}">'
            '<figcaption>{n}</figcaption></figure>'.format(src=src, n=n)
        )
    body = ('<div class="grid" style="grid-template-columns:repeat({},1fr)">{}</div>'
            .format(cols, "".join(cells))) if cells else \
           '<div class="empty">nothing in {}/ yet</div>'.format(a.source)

    html = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>pdfx sheet — {title}</title><style>{css}</style></head><body>"
        "<h1>{title}</h1><p class='meta'>{n} image(s) from {src}/ · {cols} column(s)</p>"
        "{body}</body></html>"
    ).format(title=os.path.basename(a.pdf), css=SHEET_CSS, n=len(names),
             src=a.source, cols=cols, body=body)

    dest = os.path.join(wd, a.out)
    with open(dest, "w", encoding="utf-8") as fh:
        fh.write(html)

    out.head("CONTACT SHEET")
    out.kv("file", rel(dest))
    out.kv("images", len(names))
    out.kv("columns", cols)
    out.nxt("pdfx serve {} --daemon".format(a.pdf))
    out.nxt("screenshot  http://localhost:{}/{}   (fullPage)".format(a.port, a.out))
    out.nxt("detail pass: pdfx sheet {} --cols 1".format(a.pdf))
    out.finish({"file": dest, "images": names, "url_path": "/" + a.out})


def pidfile_path(wd: str) -> str:
    return os.path.join(wd, "serve.pid")


def cmd_serve(a: argparse.Namespace, out: Out) -> None:
    """Serve the workdir on localhost so a screenshot tool can see the pixels.

    --daemon exists because "just background it with &" is not universally
    available: some agent shells wait on every child process, so a foreground
    server wedges the whole tool call. Double-forking here makes the server
    genuinely detached and lets the command return the URL immediately.
    """
    import http.server
    import socketserver

    wd = workdir_for(a.pdf, a.workdir)
    pidf = pidfile_path(wd)

    if a.stop:
        killed = []
        if os.path.isfile(pidf):
            try:
                with open(pidf) as fh:
                    pid = int(fh.read().strip())
                os.kill(pid, 15)
                killed.append(pid)
            except (OSError, ValueError):
                pass
            finally:
                try:
                    os.remove(pidf)
                except OSError:
                    pass
        out.head("STOPPED")
        out.kv("pids", killed or "none running")
        out.finish({"stopped": killed})
        return

    port = int(a.port)
    handler_cls = http.server.SimpleHTTPRequestHandler

    class Handler(handler_cls):  # type: ignore[misc,valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, directory=wd, **kwargs)  # type: ignore[call-arg]

        def log_message(self, fmt: str, *args: Any) -> None:  # keep stdout clean
            return

    class Server(socketserver.TCPServer):
        allow_reuse_address = True

    httpd = None
    for candidate in range(port, port + 20):
        try:
            httpd = Server(("127.0.0.1", candidate), Handler)
            port = candidate
            break
        except OSError:
            continue
    if httpd is None:
        die("no free port in {}..{}".format(a.port, a.port + 19))

    base = "http://localhost:{}".format(port)
    out.head("SERVING")
    out.kv("root", rel(wd))
    out.kv("url", base + "/")
    if os.path.isfile(os.path.join(wd, "sheet.html")):
        out.kv("sheet", base + "/sheet.html")
    out.kv("mode", "daemon" if a.daemon else "foreground (Ctrl-C to stop)")
    out.nxt("screenshot {}/sheet.html  (fullPage:true)".format(base))
    if a.daemon:
        out.nxt("pdfx serve {} --stop     # shut it down".format(a.pdf))
    out.finish({"url": base, "root": wd, "port": port, "daemon": bool(a.daemon)})
    sys.stdout.flush()
    sys.stderr.flush()

    if a.daemon:
        # Detach: fork twice so the listener is reparented to init and survives
        # the calling shell, then close the inherited stdio the parent may be
        # waiting on.
        if os.fork() > 0:
            os._exit(0)          # original process returns to the caller now
        os.setsid()
        if os.fork() > 0:
            os._exit(0)          # session leader exits; child cannot reacquire a tty
        with open(pidf, "w") as fh:
            fh.write(str(os.getpid()))
        devnull = os.open(os.devnull, os.O_RDWR)
        for fd in (0, 1, 2):
            try:
                os.dup2(devnull, fd)
            except OSError:
                pass

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        if a.daemon:
            try:
                os.remove(pidf)
            except OSError:
                pass


def cmd_auto(a: argparse.Namespace, out: Out) -> None:
    """probe -> run whichever pipelines the document actually needs -> sheet."""
    doc = open_doc(a.pdf)
    wd = workdir_for(a.pdf, a.workdir)
    all_pages = parse_pages(a.pages, doc.page_count)
    report = analyse(doc, all_pages)
    summary = summarise(report)
    by = summary["pages_by_kind"]
    doc.close()

    quiet = Out(as_json=False, quiet=True)
    did: Dict[str, Any] = {"verdict": summary["verdict"]}

    text_pages = by.get("text", [])
    if text_pages:
        cmd_text(argparse.Namespace(
            pdf=a.pdf, workdir=a.workdir, pages=fmt_ranges(text_pages),
            mode="columns", show=False, max_lines=0), quiet)
        did["text_pages"] = len(text_pages)

        # Tables, on the same pass. A datasheet's numbers live in ruled tables,
        # and they are what gets copied straight into firmware -- the HX711's
        # PD_SCK timing table is the whole reason this pipeline repairs glyphs.
        # Leaving tables to a separate command meant the highest-risk artifact
        # was the one nobody generated.
        try:
            cmd_tables(argparse.Namespace(
                pdf=a.pdf, workdir=a.workdir, pages=fmt_ranges(text_pages),
                min_rows=2, max_lines=0), quiet)
            did["tables"] = True
        except SystemExit:
            # pdfplumber is optional; its absence must not sink the whole run.
            did["tables"] = False

    # RENDER: everything worth looking at. `render_pages` deliberately includes
    # text pages that also carry a diagram — a pinout on an otherwise textual
    # page is exactly what a text-only pass throws away.
    pix_pages = list(summary["render_pages"])
    if not pix_pages and summary["verdict"] == "sparse":
        # Nothing scored above a threshold anywhere. Rendering a few pages beats
        # producing no artifact at all: whatever is actually on them becomes
        # visible, and the reader can judge instead of trusting the heuristics.
        pix_pages = all_pages[: min(a.max_pages, 6)]
    capped = pix_pages[: a.max_pages]
    if capped:
        cmd_render(argparse.Namespace(
            pdf=a.pdf, workdir=a.workdir, pages=fmt_ranges(capped), dpi=a.dpi,
            force=True, max_lines=0), quiet)
        did["rendered_pages"] = len(capped)

    # EXTRACT: rendering a page re-samples its photos at page DPI, which throws
    # away detail that is sitting right there losslessly. So for pages carrying a
    # genuine raster (and not a sliced scan, where the slices are useless), pull
    # the original bytes out as well. Render and extract are complements here,
    # not alternatives.
    raster_pages = [r["page"] for r in report
                    if r["artwork"] == "raster" and not r["tiled_images"]
                    and r["largest_image_coverage"] < FULLPAGE_COVERAGE]
    if raster_pages and not a.no_extract:
        cmd_images(argparse.Namespace(
            pdf=a.pdf, workdir=a.workdir, pages=fmt_ranges(raster_pages),
            min_px=DEFAULT_MIN_PX, force=False, max_lines=0), quiet)
        did["raster_pages"] = len(raster_pages)

    source = "pages" if capped else "images"
    if os.path.isdir(os.path.join(wd, source)):
        cmd_sheet(argparse.Namespace(
            pdf=a.pdf, workdir=a.workdir, source=source, pages=None,
            cols=a.cols, out="sheet.html", port=a.port, max_lines=0), quiet)
        did["sheet"] = os.path.join(wd, "sheet.html")

    out.head("AUTO PIPELINE")
    out.kv("verdict", summary["verdict"])
    out.kv("workdir", rel(wd))
    for kind, pgs in by.items():
        out.kv(kind, "{:>4}  {}".format(len(pgs), fmt_ranges(pgs)[:56]))
    if len(pix_pages) > len(capped):
        out.kv("render capped", "{} of {} (raise --max-pages)".format(len(capped), len(pix_pages)))

    out.head("PRODUCED")
    for label, path in (("text", os.path.join(wd, "text", "full.txt")),
                        ("pages/", os.path.join(wd, "pages")),
                        ("images/", os.path.join(wd, "images")),
                        ("tables/", os.path.join(wd, "tables")),
                        ("sheet", os.path.join(wd, "sheet.html"))):
        if os.path.exists(path):
            n = len(os.listdir(path)) if os.path.isdir(path) else ""
            out.kv(label, "{} {}".format(rel(path), "({} files)".format(n) if n != "" else ""))

    if text_pages:
        out.nxt("pdfx find {} '<regex>' -C 2        # cross-check values against text".format(a.pdf))
    if did.get("sheet"):
        out.nxt("pdfx serve {} --daemon  →  screenshot http://localhost:{}/sheet.html (fullPage)"
                .format(a.pdf, a.port))
        out.nxt("then: pdfx crop {} --page N --rect x0,y0,x1,y1 --dpi 400  for fine print".format(a.pdf))
    out.finish({"summary": summary, "did": did, "workdir": wd})



def cmd_selftest(a: argparse.Namespace, out: Out) -> None:
    """Build a PDF containing every page type and assert the classifier calls them.

    The heuristics in this file are thresholds, and thresholds rot: someone tunes
    TEXT_CHARS_PER_PAGE for one document and silently breaks scan detection for
    every other. This generates a fixture whose ground truth is known by
    construction and checks the whole chain, so a threshold change either still
    works or fails loudly here.
    """
    import math
    import tempfile
    try:
        from PIL import Image
    except ImportError:
        die("selftest needs Pillow:  pip install pillow", 3)

    tmp = tempfile.mkdtemp(prefix="pdfx-selftest-")
    path = os.path.join(tmp, "fixture.pdf")
    body = ("The ACME-1234 is a 24-bit sigma-delta converter for weigh scales. "
            "Supply voltage VDD ranges from 2.6 V to 5.5 V. Typical current is "
            "1.5 mA in normal mode and under 1 uA in power-down. ") * 6

    doc = fitz.open()
    # p1 pure text
    doc.new_page().insert_textbox(fitz.Rect(50, 50, 545, 780), body, fontsize=9)
    # p2 text AND a vector diagram (the case a text-only pass throws away)
    p = doc.new_page()
    p.insert_textbox(fitz.Rect(50, 50, 545, 300), body[:900], fontsize=9)
    p.draw_rect(fitz.Rect(220, 340, 380, 620), width=1.5)
    for i in range(60):
        p.draw_line(fitz.Point(60 + i * 2, 700), fitz.Point(60 + i * 2, 700 + (i % 9) * 4), width=0.4)
    # p3 scanned: a full-page bitmap of p1, no text layer
    png = doc[0].get_pixmap(dpi=100).tobytes("png")
    doc.new_page().insert_image(doc[-1].rect, stream=png)
    # p4 the same bitmap sliced into stripes (extraction trap)
    im = Image.open(io.BytesIO(png))
    p = doc.new_page()
    for i in range(5):
        strip = im.crop((0, im.height * i // 5, im.width, im.height * (i + 1) // 5))
        buf = io.BytesIO()
        strip.save(buf, format="PNG")
        p.insert_image(fitz.Rect(0, p.rect.height * i / 5, p.rect.width,
                                 p.rect.height * (i + 1) / 5), stream=buf.getvalue())
    # p5 pure vector artwork, zero text
    p = doc.new_page()
    for i in range(120):
        p.draw_line(fitz.Point(80 + i * 3.6, 560),
                    fitz.Point(80 + i * 3.6, 560 - (i % 40) * 10), width=1)
    # p6 text plus a genuine photo (lossless extraction is the right move)
    p = doc.new_page()
    p.insert_textbox(fitz.Rect(50, 50, 545, 260), body[:500], fontsize=9)
    photo = Image.new("RGB", (700, 460))
    px = photo.load()
    for y in range(460):
        for x in range(700):
            px[x, y] = ((x * 7) % 256, (y * 5) % 256, ((x + y) * 3) % 256)
    buf = io.BytesIO()
    photo.save(buf, format="PNG")
    p.insert_image(fitz.Rect(150, 300, 450, 500), stream=buf.getvalue())
    # p7 the reading-order trap: two columns of prose with a figure directly
    # underneath whose labels straddle the gutter. Naive (y, x) sorting reads
    # this as ALPHA1, BETA1, ALPHA2, BETA2 -- sentences from two different
    # sections spliced together, which looks like valid prose and is not.
    p = doc.new_page()
    p.insert_textbox(fitz.Rect(50, 40, 545, 62), "ACME-1234 SPEC SHEET", fontsize=13)
    fill = "and the converter continues operating within the stated range. " * 3
    p.insert_textbox(fitz.Rect(50, 90, 295, 190), "ALPHA1 " + fill, fontsize=8)
    p.insert_textbox(fitz.Rect(50, 200, 295, 300), "ALPHA2 " + fill, fontsize=8)
    p.insert_textbox(fitz.Rect(317, 90, 560, 190), "BETA1 " + fill, fontsize=8)
    p.insert_textbox(fitz.Rect(317, 200, 560, 300), "BETA2 " + fill, fontsize=8)
    # Figure labels start ~6pt below the prose -- under the line-leading
    # threshold, so no horizontal gap separates figure from text.
    p.insert_text(fitz.Point(255, 315), "GAMMA straddles the gutter here", fontsize=8)
    p.insert_text(fitz.Point(90, 340), "GAMMA left label", fontsize=8)
    p.insert_text(fitz.Point(400, 340), "GAMMA right label", fontsize=8)
    p.insert_text(fitz.Point(240, 365), "GAMMA also crossing the middle", fontsize=8)
    doc.save(path)
    doc.close()

    doc = open_doc(path)
    report = analyse(doc, list(range(1, 8)))
    expect = [
        (1, "text", None),
        (2, "text", "vector"),      # artwork must be seen even though text parsed
        (3, "scanned", "raster"),
        (4, "scanned", "raster"),   # stripes must read as one scan, not 5 pictures
        (5, "vector", "vector"),
        (6, "text", "raster"),
        (7, "text", None),           # two-column prose with a figure under it
    ]
    rows: List[str] = []
    failures = 0
    for (pno, kind, art), r in zip(expect, report):
        ok = r["kind"] == kind and r["artwork"] == art
        failures += 0 if ok else 1
        rows.append("p{}  want {:<9} art={:<7} got {:<9} art={:<7} {}".format(
            pno, kind, str(art), r["kind"], str(r["artwork"]), "OK" if ok else "FAIL"))

    # p4 is p1 sliced up: rendering it must reconstruct the original picture,
    # which is the entire justification for "render, don't extract slices".
    def thumb(pno: int) -> List[int]:
        pix = doc[pno - 1].get_pixmap(dpi=72, alpha=False)
        return list(Image.open(io.BytesIO(pix.tobytes("png"))).convert("L")
                    .resize((80, 105)).getdata())

    def corr(x: List[int], y: List[int]) -> float:
        n = len(x)
        mx, my = sum(x) / n, sum(y) / n
        vx = sum((v - mx) ** 2 for v in x)
        vy = sum((v - my) ** 2 for v in y)
        if vx == 0 or vy == 0:
            return 0.0
        return sum((v - mx) * (w - my) for v, w in zip(x, y)) / math.sqrt(vx * vy)

    t1 = thumb(1)
    r_scan = corr(t1, thumb(3))
    r_tile = corr(t1, thumb(4))
    r_ctrl = corr(t1, thumb(5))

    # p7: reading order. The sentinels must come out column by column. This also
    # checks the check: the naive (y, x) sort has to FAIL the same assertion,
    # otherwise the test would pass no matter what xy_cut() did.
    def order(seq: List[tuple]) -> List[str]:
        seen: List[str] = []
        for b in seq:
            for tag in ("ALPHA1", "ALPHA2", "BETA1", "BETA2", "GAMMA"):
                if tag in b[4] and tag not in seen:
                    seen.append(tag)
        return seen

    want = ["ALPHA1", "ALPHA2", "BETA1", "BETA2", "GAMMA"]
    p7 = [b for b in doc[6].get_text("blocks") if len(b) > 6 and b[6] == 0]
    got_xy = order(xy_cut(p7))
    got_naive = order(sorted(p7, key=lambda b: (round(b[1], 1), round(b[0], 1))))
    order_ok = got_xy == want
    naive_fails = got_naive != want
    failures += 0 if (order_ok and naive_fails) else 1
    doc.close()

    # Symbol-font repair. Checked as a unit rather than through a generated
    # fixture because PyMuPDF's own writer emits a correct ToUnicode map and so
    # cannot reproduce the damage; the inputs below are the byte sequences real
    # Word-produced datasheets hand back (verified against hx711.pdf p5, where
    # all of pdftotext, mutool, pdfplumber, pdfminer, pypdfium2 and pymupdf
    # return "60s").
    #
    # Each case carries its own allow-set, because that is the actual contract:
    # the same codepoint means micro in a Symbol run and a bullet in a Wingdings
    # run, and only page evidence can tell them apart.
    sym = {0xF06D, 0xF057, 0xF0B0, 0xF0B1, 0xF0A3}
    glyph_cases = [
        ("60\uf06ds", sym, "60\u00b5s", "microseconds, not seconds"),
        ("1\uf06dA", sym, "1\u00b5A", "microamps, not amps"),
        ("\uf057", sym, "\u03a9", "ohm"),
        ("25\uf0b0C", sym, "25\u00b0C", "degree"),
        ("\uf0b1\uf0a35", sym, "\u00b1\u22645", "plus-minus, less-or-equal"),
        ("plain ascii", sym, "plain ascii", "untouched"),
        # Outside Symbol's range: a genuinely unknown glyph must NOT be
        # invented, or the repair becomes its own corruption.
        ("\uf1ff", sym, "\uf1ff", "unknown PUA left visible"),
        # The regression that matters. U+F06E is Greek nu in Symbol and a bullet
        # square in Wingdings. With no Symbol evidence on the page, an earlier
        # version of this code rewrote real Wingdings bullets in the user's
        # documents into Greek letters -- inventing content, the exact failure
        # this tool exists to prevent.
        ("\uf06e \ud56d\ubaa9", set(), "\uf06e \ud56d\ubaa9", "Wingdings bullet spared"),
        ("\uf06d", set(), "\uf06d", "no evidence -> no repair"),
    ]
    glyph_rows = []
    for raw, allow, want_txt, why in glyph_cases:
        got_txt, _ = repair_pua(raw, allow)
        ok = got_txt == want_txt
        failures += 0 if ok else 1
        glyph_rows.append("{!r:<16} allow={:<2} -> {!r:<12} {:<26} {}".format(
            raw, len(allow), got_txt, why,
            "OK" if ok else "FAIL want {!r}".format(want_txt)))

    fidelity_ok = r_scan > 0.9 and r_tile > 0.9 and abs(r_ctrl) < 0.3
    failures += 0 if fidelity_ok else 1

    out.head("CLASSIFICATION")
    out.preview(rows, limit=20)
    out.head("RENDER FIDELITY")
    out.kv("p1 vs p3 (scan of p1)", "{:.3f}  (want > 0.90)".format(r_scan))
    out.kv("p1 vs p4 (sliced p1)", "{:.3f}  (want > 0.90)".format(r_tile))
    out.kv("p1 vs p5 (control)", "{:.3f}  (want |r| < 0.30)".format(r_ctrl))
    out.head("READING ORDER (p7: 2 columns + straddling figure labels)")
    out.kv("xy_cut", " ".join(got_xy) + ("   OK" if order_ok else "   FAIL"))
    out.kv("naive (y,x) sort", " ".join(got_naive) +
           ("   OK (must differ)" if naive_fails else "   FAIL: test has no teeth"))
    out.head("SYMBOL-FONT GLYPH REPAIR")
    out.preview(glyph_rows, limit=20)
    out.head("RESULT")
    out.kv("failures", failures)
    out.kv("verdict", "PASS" if failures == 0 else "FAIL")
    out.kv("fixture", tmp if a.keep else "(removed)")
    if not a.keep:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    out.finish({"failures": failures, "passed": failures == 0,
                "fidelity": {"scan": r_scan, "tiled": r_tile, "control": r_ctrl},
                "reading_order": {"xy_cut": got_xy, "naive": got_naive,
                                  "ok": order_ok, "naive_differs": naive_fails}})
    if failures:
        raise SystemExit(1)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pdfx",
        description="PDF triage & extraction for agents: classify first, extract to files, "
                    "render what cannot be extracted, then look at it.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="typical: pdfx probe doc.pdf  ->  pdfx auto doc.pdf  ->  pdfx serve doc.pdf &",
    )
    p.add_argument("--version", action="version", version="pdfx " + __version__)
    subs = p.add_subparsers(dest="cmd")

    def common(sp: argparse.ArgumentParser) -> argparse.ArgumentParser:
        sp.add_argument("pdf", help="path to the PDF")
        sp.add_argument("--workdir", help="output dir (default .pdfx/<stem>/)")
        sp.add_argument("--json", action="store_true", dest="as_json",
                        help="machine-readable output")
        sp.add_argument("--max-lines", type=int, default=PREVIEW_LINES,
                        help="stdout preview budget (default %(default)s)")
        return sp

    sp = common(subs.add_parser("probe", help="classify pages: text / scanned / vector / image"))
    sp.add_argument("--pages", help="e.g. 1-5,8,12-")
    sp.add_argument("--per-page", action="store_true", help="print the per-page table")
    sp.set_defaults(func=cmd_probe)

    sp = common(subs.add_parser("text", help="extract the text layer to a file"))
    sp.add_argument("--pages")
    sp.add_argument("--mode", choices=("columns", "layout", "raw", "blocks"), default="columns",
                    help="columns=XY-cut reading order (default, correct for multi-column), "
                         "layout=(y,x) sort, raw=stream order, blocks=grouped")
    sp.add_argument("--show", action="store_true", help="print a bounded head preview")
    sp.set_defaults(func=cmd_text)

    sp = common(subs.add_parser("find", help="regex search the extracted text (page+line+context)"))
    sp.add_argument("pattern")
    sp.add_argument("-C", "--context", type=int, default=1, help="context lines (default 1)")
    sp.add_argument("--case-sensitive", action="store_true")
    sp.add_argument("--max-hits", type=int, default=200)
    sp.set_defaults(func=cmd_find)

    sp = common(subs.add_parser("tables", help="extract ruled tables to CSV (needs pdfplumber)"))
    sp.add_argument("--pages")
    sp.add_argument("--min-rows", type=int, default=2)
    sp.set_defaults(func=cmd_tables)

    sp = common(subs.add_parser("images", help="extract embedded raster images"))
    sp.add_argument("--pages")
    sp.add_argument("--min-px", type=int, default=DEFAULT_MIN_PX,
                    help="ignore images smaller than this (default %(default)s)")
    sp.add_argument("--force", action="store_true", help="extract even sliced/tiled images")
    sp.set_defaults(func=cmd_images)

    sp = common(subs.add_parser("render", help="rasterise pages to PNG"))
    sp.add_argument("--pages")
    sp.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    sp.add_argument("--force", action="store_true", help="allow big batches")
    sp.set_defaults(func=cmd_render)

    sp = common(subs.add_parser("crop", help="high-DPI zoom on part of a page"))
    sp.add_argument("--page", type=int, required=True)
    sp.add_argument("--rect", required=True, help="x0,y0,x1,y1")
    sp.add_argument("--unit", choices=("pct", "pt"), default="pct",
                    help="pct=%% of page (default), pt=PDF points")
    sp.add_argument("--dpi", type=int, default=400)
    sp.set_defaults(func=cmd_crop)

    sp = common(subs.add_parser("sheet", help="build one HTML contact sheet of the PNGs"))
    sp.add_argument("--from", dest="source", default="pages", choices=("pages", "images", "crops"))
    sp.add_argument("--pages", help="filter by page number")
    sp.add_argument("--cols", type=int, default=3, help="1 = full-width reading mode")
    sp.add_argument("--out", default="sheet.html")
    sp.add_argument("--port", type=int, default=DEFAULT_PORT, help="port used in printed URLs")
    sp.set_defaults(func=cmd_sheet)

    sp = common(subs.add_parser("serve", help="serve the workdir on localhost"))
    sp.add_argument("--port", type=int, default=DEFAULT_PORT)
    sp.add_argument("--daemon", action="store_true",
                    help="detach and return immediately (recommended for agents)")
    sp.add_argument("--stop", action="store_true", help="stop a --daemon server")
    sp.set_defaults(func=cmd_serve)

    sp = common(subs.add_parser("auto", help="probe, then run the pipelines this PDF needs"))
    sp.add_argument("--pages")
    sp.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    sp.add_argument("--max-pages", type=int, default=24, help="cap on rendered pages")
    sp.add_argument("--cols", type=int, default=3)
    sp.add_argument("--no-extract", action="store_true",
                    help="skip lossless extraction of embedded photos (render only)")
    sp.add_argument("--port", type=int, default=DEFAULT_PORT)
    sp.set_defaults(func=cmd_auto)

    sp = subs.add_parser("selftest",
                         help="verify the classifier against a generated fixture")
    sp.add_argument("--json", action="store_true", dest="as_json")
    sp.add_argument("--max-lines", type=int, default=PREVIEW_LINES)
    sp.add_argument("--keep", action="store_true", help="keep the generated fixture")
    sp.set_defaults(func=cmd_selftest)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "cmd", None):
        parser.print_help()
        return 1
    out = Out(as_json=getattr(args, "as_json", False))
    try:
        args.func(args, out)
    except SystemExit:
        raise
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # surface the failure without a wall of traceback
        if os.environ.get("PDFX_DEBUG"):
            raise
        die("{}: {}".format(type(exc).__name__, exc), 1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
