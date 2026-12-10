"""Read a born-digital PDF into the same DocumentModel as the Word reader.

A PDF has no paragraphs, tables or equations, only positioned glyphs and drawn
lines. This reader rebuilds the structure deterministically:

* text lines are grouped into columns (one or two per page), rows and paragraphs;
  running headers, footers and page numbers are removed;
* headings come from numbering, size, weight and centring; the title, authors,
  abstract, keywords and references reuse the Word reader's front-matter rules;
* tables come from ruled regions (PyMuPDF's detector, or stacked horizontal rules
  for booktabs tables): rows are text lines, columns come from rules and from the
  most detailed row, and cells covering several columns become merged cells;
* figures are embedded images, or clusters of vector drawings rendered to PNG;
* displayed equations are regions of maths-font glyphs. ``math_layout`` rebuilds
  their LaTeX from glyph positions: baselines give sub/superscripts, drawn rules
  give fractions and radicals, stacked limits attach to big operators, and stacked
  rows inside large delimiters give matrices and cases. Inline maths in sentences
  is rebuilt the same way.

Every rebuilt equation keeps the multiset of its source glyphs (``Block.glyphs``)
so ``verify_equations`` can compile the LaTeX and compare what it prints with
what the PDF printed. Scanned PDFs (no text layer) are rejected: OCR is not
available.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import re
from statistics import median
from types import SimpleNamespace
import unicodedata

from src.latex.document import (
    Block, DocumentModel, Image, Run, _AFFILIATION_HINT, _assign_front_matter, _merge_code_lines,
)
from src.latex.math import FUNCTIONS, NARY, SYMBOLS, _greek

MATH_FONT = re.compile(
    r"CMMI|CMSY|CMEX|CMBSY|CMMIB|MSAM|MSBM|EUFM|EURM|EUSM|RSFS|LMMath|LatinModernMath|STIX.*Math|"
    r"STIXGeneral|Cambria.?Math|XITS|Asana|TeXGyre\w*Math|^Symbol|MTSY|MTMI|MTEX|Mathematica|"
    r"MathematicalPi|Euclid|NewCMMath|Fira.?Math|DejaVuMath|Libertinus.?Math", re.IGNORECASE)
# Roman/digit fonts that TeX uses inside maths when the text font is different.
TEX_ROMAN = re.compile(r"^(?:CMR|CMBX|CMSS|LMRoman|LMRoman\w*|CMTI)\d*", re.IGNORECASE)
MONO_FONT = re.compile(r"courier|consolas|mono|menlo|monaco|typewriter|CMTT|LMMono|SFTT|inconsolata",
                       re.IGNORECASE)
BOLD_FONT = re.compile(r"bold|black|heavy|semibold|demi|CMBX|-B\b|\.B\b", re.IGNORECASE)
ITALIC_FONT = re.compile(r"italic|oblique|CMTI|CMMI|-I\b|\.I\b", re.IGNORECASE)
EQUATION_NUMBER = re.compile(r"^\(\s*(?:\d+(?:\.\d+)*|[A-Z]\.\d+)[a-z]?\s*\)$")
CAPTION = re.compile(r"^(?:fig\.?|figure|table|algorithm|listing)\s*[\dIVXLC]+[a-z]?(?:\s*[.:—–|-]\s*|\s*$)",
                     re.IGNORECASE)
BULLET = re.compile(r"^\s*([•◦▪▫‣∙●○■□–—\-*])\s+")
ORDERED_ITEM = re.compile(r"^\s*(?:\(?\d{1,2}[.)]|\(?[a-z][.)]|\([ivx]+\))\s+(?=\S)")
SECTION_NUMBER = re.compile(r"^\s*(?:(\d+(?:\.\d+){0,3})\.?|([IVXLC]+)\.|([A-Z])\.)\s+(?=\S)")
MATH_SYMBOLS = set(SYMBOLS) | set("=+<>±×÷∑∏∫√∞∂∇≤≥≠≈≡∈∉⊂⊆∪∩→←⇒⇔∀∃^′") | {"−"}
ACCENT_GLYPHS = {"ˆ": "hat", "^": "hat", "̂": "hat", "˜": "tilde", "~": "tilde", "̃": "tilde",
                 "¯": "bar", "ˉ": "bar", "̄": "bar", "˙": "dot", "̇": "dot",
                 "¨": "ddot", "̈": "ddot", "→": "vec", "⃗": "vec", "ˇ": "check"}
LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st",
             "ﬆ": "st"}
LATEX_SPECIAL = {"{": r"\{", "}": r"\}", "%": r"\%", "#": r"\#", "&": r"\&", "_": r"\_", "$": r"\$",
                 "\\": r"\backslash "}
DELIMITER_LATEX = {"(": "(", ")": ")", "[": "[", "]": "]", "{": r"\{", "}": r"\}", "|": "|", "‖": r"\|",
                   "⟨": r"\langle ", "⟩": r"\rangle ", "⌈": r"\lceil ", "⌉": r"\rceil ", "⌊": r"\lfloor ",
                   "⌋": r"\rfloor "}
MIN_TEXT_CHARACTERS = 40


class ScannedPDFError(ValueError):
    """The PDF has no usable text layer."""


# ---------------------------------------------------------------- glyphs
@dataclass
class Glyph:
    c: str
    x0: float
    y0: float
    x1: float
    y1: float
    oy: float          # baseline
    size: float
    font: str
    flags: int = 0
    math: bool = False

    @property
    def cx(self):
        return (self.x0 + self.x1) / 2

    @property
    def cy(self):
        return (self.y0 + self.y1) / 2

    @property
    def width(self):
        return self.x1 - self.x0

    @property
    def height(self):
        return self.y1 - self.y0


@dataclass
class Line:
    glyphs: list
    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    size: float
    column: str = "full"

    @property
    def text(self):
        return _glyph_text(self.glyphs)

    @property
    def cy(self):
        return (self.y0 + self.y1) / 2


@dataclass
class Rule:
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def horizontal(self):
        return self.y1 - self.y0 <= 1.5 and self.x1 - self.x0 > 2

    @property
    def vertical(self):
        return self.x1 - self.x0 <= 1.5 and self.y1 - self.y0 > 2


@dataclass
class Item:
    """A positioned piece of a page in reading order: a row of text, a table or a figure."""
    kind: str                      # row, table, figure, equation
    x0: float
    y0: float
    x1: float
    y1: float
    column: str = "full"
    lines: list = field(default_factory=list)
    block: Block | None = None
    caption_side: str = ""


def _glyph_text(glyphs):
    # Without space characters, words are told apart by the gap alone. A tightly
    # justified TeX line shrinks its word spaces to ~0.17em, while letters inside a
    # word sit ~0 apart: 0.15em catches the tight lines too.
    limit = 0.22 if any(glyph.c == " " for glyph in glyphs) else 0.15
    out, previous = [], None
    for glyph in glyphs:
        if previous is not None and glyph.c != " " and previous.c != " ":
            gap = glyph.x0 - previous.x1
            if gap > limit * max(glyph.size, previous.size):
                out.append(" ")
        out.append(glyph.c)
        previous = glyph
    return re.sub(r"\s+", " ", "".join(out)).strip()


# Tall delimiters assembled from pieces in Symbol-encoded fonts (Adobe's private-use
# code points, also how TeX's extension pieces often extract): like the CMEX pieces,
# the top piece stands for the whole delimiter and the other pieces are dropped.
DELIMITER_PIECES = {"\uf8eb": "(", "\uf8ee": "[", "\uf8f1": "{", "\uf8f6": ")", "\uf8f9": "]", "\uf8fc": "}",
                    **{chr(code): "" for code in (0xF8E5, 0xF8E6, 0xF8E7, 0xF8EC, 0xF8ED, 0xF8EF, 0xF8F0, 0xF8F2,
                                                  0xF8F3, 0xF8F4, 0xF8F5, 0xF8F7, 0xF8F8, 0xF8FA, 0xF8FB, 0xF8FD,
                                                  0xF8FE)}}


def _normalize_char(char):
    if char in DELIMITER_PIECES:
        return DELIMITER_PIECES[char]
    if char in LIGATURES:
        return LIGATURES[char]
    if char in (" ", " ", " ", " ", " ", " "):
        return " "
    return char


# ---------------------------------------------------------------- reading
def read_pdf(path, authors=None) -> DocumentModel:
    """Parse ``path`` into a DocumentModel. ``authors`` overrides author detection."""
    import pymupdf

    model = DocumentModel()
    with pymupdf.open(str(path)) as document:
        if document.needs_pass:
            raise ValueError("the PDF is password-protected")
        pages = [_read_page(document, page, model) for page in document]
        total_text = sum(len(line.text) for page in pages for line in page["lines"])
        if total_text < MIN_TEXT_CHARACTERS:
            raise ScannedPDFError("this PDF has no text layer (it looks scanned); OCR is not available, so "
                                  "export a PDF with selectable text or convert the original Word file")
        _drop_running_lines(pages)
        context = _Context.measure(pages)
        raw = []
        for page in pages:
            raw.extend(_page_blocks(page, context, model))
        metadata_title = (document.metadata or {}).get("title", "") or ""
    raw = _merge_paragraphs_across_breaks(raw)
    raw = _attach_footnotes(raw)
    raw = _merge_code_lines(raw)
    _mark_front_matter(raw, context)
    _assign_front_matter(raw, model, SimpleNamespace(core_properties=SimpleNamespace(title=metadata_title)))
    if authors:
        model.authors = [a.strip() for a in authors if a.strip()]
        model.author_blocks = []
    _check_reader_kept_all_text(pages, model)
    return model


def printed_glyphs(pdf_bytes):
    """Canonical glyph multiset of every page of a PDF (used to verify equations)."""
    import pymupdf

    pages = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        for page in document:
            data = _read_page(document, page, DocumentModel())
            pages.append(_glyph_multiset([g for line in data["lines"] for g in line.glyphs if g.c.strip()]))
    return pages


def _font_is_math(font, body_font):
    if MATH_FONT.search(font):
        return True
    # TeX typesets digits and operators in maths with its roman font; that only
    # identifies maths when the running text uses a different font.
    family = lambda name: (re.match(r"[A-Za-z]+?(?=\d|-|$)", name or "") or re.match(r"", "")).group(0).upper()
    return bool(TEX_ROMAN.match(font)) and family(font) != family(body_font)


def _read_page(document, page, model):
    import pymupdf

    flags = pymupdf.TEXT_PRESERVE_WHITESPACE | pymupdf.TEXT_MEDIABOX_CLIP
    raw = page.get_text("rawdict", flags=flags)
    _decode_unmapped_glyphs(page, raw, flags)
    lines = []
    for block in raw["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block["lines"]:
            if abs(line.get("dir", (1, 0))[1]) > 0.1:
                continue                                    # rotated text (margins, watermarks)
            glyphs = []
            for span in line["spans"]:
                for char in span["chars"]:
                    text = _normalize_char(char["c"])
                    if not text:
                        continue
                    x0, y0, x1, y1 = char["bbox"]
                    for index, piece in enumerate(text):
                        width = (x1 - x0) / len(text)
                        glyphs.append(Glyph(piece, x0 + index * width, y0, x0 + (index + 1) * width, y1,
                                            char["origin"][1], span["size"], span["font"], span["flags"]))
            _share_ligature_widths(glyphs)
            _place_extension_glyphs(page, glyphs)
            glyphs = [g for g in glyphs if g.c.strip() or g.c == " "]
            if not any(g.c.strip() for g in glyphs):
                continue
            visible = [g for g in glyphs if g.c.strip()]
            lines.append(Line(glyphs, page.number, min(g.x0 for g in visible), min(g.y0 for g in visible),
                              max(g.x1 for g in visible), max(g.y1 for g in visible),
                              median(g.size for g in visible)))
    rules = []
    for drawing in page.get_drawings():
        for item in drawing["items"]:
            if item[0] == "l":
                p, q = item[1], item[2]
                rules.append(Rule(min(p.x, q.x), min(p.y, q.y), max(p.x, q.x), max(p.y, q.y)))
            elif item[0] == "re":
                rect = item[1]
                if rect.height <= 1.5 or rect.width <= 1.5:
                    rules.append(Rule(rect.x0, rect.y0, rect.x1, rect.y1))
    drawings = [d["rect"] for d in page.get_drawings() if d["rect"].width > 2 or d["rect"].height > 2]
    images = []
    for info in page.get_image_info(xrefs=True):
        x0, y0, x1, y1 = info["bbox"]
        if x1 - x0 < 24 or y1 - y0 < 24:
            continue
        images.append((pymupdf.Rect(info["bbox"]), info.get("xref", 0)))
    return {"number": page.number, "rect": page.rect, "lines": lines, "rules": rules, "drawings": drawings,
            "images": images, "page": page, "document": document}


def _cmex_table():
    table = {}
    for chars, codes in (("(", "00 10 12 20 30"), (")", "01 11 13 21 31"), ("[", "02 14 22 68 32"),
                         ("]", "03 15 23 69 33"), ("⌊", "04 16 24 6A"), ("⌋", "05 17 25 6B"),
                         ("⌈", "06 18 26 6C"), ("⌉", "07 19 27 6D"), ("{", "08 1A 28 6E 38"),
                         ("}", "09 1B 29 6F 39"), ("⟨", "0A 1C 2A 44"), ("⟩", "0B 1D 2B 45"),
                         ("|", "0C"), ("‖", "0D"), ("/", "0E 1E 2C 2E"), ("\\", "0F 1F 2D 2F"),
                         ("∑", "50 58"), ("∏", "51 59"), ("∫", "52 5A"), ("∪", "53 5B"), ("∩", "54 5C"),
                         ("⊎", "55 5D"), ("∧", "56 5E"), ("∨", "57 5F"), ("∐", "60 61"), ("∮", "48 49"),
                         ("⊙", "4A 4B"), ("⊕", "4C 4D"), ("⊗", "4E 4F"), ("⊔", "46 47"),
                         ("ˆ", "62 63 64"), ("˜", "65 66 67"), ("√", "70 71 72 73")):
        for code in codes.split():
            table[int(code, 16)] = chars
    # Middle, bottom and extension pieces of tall delimiters and radicals: the top
    # piece (or the radical's bottom hook) stands for the whole glyph.
    table[0x76] = "√"                                       # radical top piece (the overline starts there)
    for code in "34 35 36 37 3A 3B 3C 3D 3E 3F 40 41 42 43 74 75 77 78 79 7A 7B 7C 7D 7E 7F".split():
        table[int(code, 16)] = ""
    return table


CMEX_CODES = _cmex_table()
EXTENSION_FONT = re.compile(r"CMEX|EXTENSION|esint", re.IGNORECASE)   # big operators and delimiters


def _decode_unmapped_glyphs(page, raw, flags):
    """TeX's extension font (CMEX) often has no Unicode map: PyMuPDF prints U+FFFD.
    Read the page again with glyph codes for those characters and decode them."""
    import pymupdf

    def chars(data):
        for block in data["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    for char in span["chars"]:
                        yield span, char

    if not any(char["c"] == "\ufffd" for _, char in chars(raw)):
        return
    coded = page.get_text("rawdict", flags=flags | pymupdf.TEXT_CID_FOR_UNKNOWN_UNICODE)
    key = lambda span, char: (span["font"], tuple(round(v, 2) for v in char["bbox"]), tuple(
        round(v, 2) for v in char["origin"]))
    codes = {key(span, char): char["c"] for span, char in chars(coded)}
    for span, char in chars(raw):
        code = codes.get(key(span, char), "")
        if char["c"] != "\ufffd" or len(code) != 1:
            continue
        if re.search(r"CMEX|EXTENSION|esint", span["font"], re.IGNORECASE):
            char["c"] = CMEX_CODES.get(ord(code), "\ufffd")


def _place_extension_glyphs(page, glyphs):
    """Big operators and delimiters from an extension font (CMEX) hang below their
    origin, so the origin is not where they sit. Measure the glyph's ink and give
    it the baseline of an axis-centred symbol: ink centre + a quarter em."""
    import pymupdf

    for glyph in glyphs:
        if not glyph.c.strip() or not re.search(r"CMEX|Extension", glyph.font, re.IGNORECASE):
            continue
        size = glyph.size
        clip = pymupdf.Rect(glyph.x0 + 0.1, glyph.oy - 0.6 * size, glyph.x1 - 0.1, glyph.oy + 3.4 * size)
        if clip.is_empty:
            continue
        zoom = 4
        try:
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip, colorspace=pymupdf.csGRAY)
        except Exception:
            continue
        samples, width = pixmap.samples, pixmap.width
        start = int((glyph.oy - clip.y0) * zoom) - int(0.15 * size * zoom)
        rows = [min(samples[r * width:(r + 1) * width], default=255) < 128 for r in range(pixmap.height)]
        top = next((r for r in range(max(start, 0), len(rows)) if rows[r]), None)
        if top is None:
            continue
        bottom = top
        while bottom + 1 < len(rows) and rows[bottom + 1]:
            bottom += 1
        ink_top, ink_bottom = clip.y0 + top / zoom, clip.y0 + (bottom + 1) / zoom
        glyph.y0, glyph.y1 = ink_top, ink_bottom
        glyph.oy = (ink_top + ink_bottom) / 2 + 0.25 * size


def _share_ligature_widths(glyphs):
    """PyMuPDF expands a ligature (ﬁ) into 'f' with the whole width and a zero-width
    'i' at its right edge; give each letter its share so ordering stays stable."""
    index = 0
    while index < len(glyphs):
        end = index + 1
        while end < len(glyphs) and glyphs[end].x1 - glyphs[end].x0 < 0.01 and glyphs[end].c.strip():
            end += 1
        if end - index > 1 and glyphs[index].x1 - glyphs[index].x0 > 0.01:
            x0, x1 = glyphs[index].x0, glyphs[index].x1
            width = (x1 - x0) / (end - index)
            for offset, glyph in enumerate(glyphs[index:end]):
                glyph.x0, glyph.x1 = x0 + offset * width, x0 + (offset + 1) * width
        index = end


def _drop_running_lines(pages):
    """Remove running headers/footers (repeated near the top/bottom) and page numbers."""
    if not pages:
        return
    key = lambda line: re.sub(r"\d+", "#", line.text.lower())
    counts = Counter()
    for page in pages:
        height = page["rect"].height
        seen = {key(line) for line in page["lines"] if line.y1 < height * 0.09 or line.y0 > height * 0.91}
        counts.update(seen)
    repeated = {text for text, count in counts.items() if len(pages) >= 2 and count >= max(2, len(pages) // 2)}
    for page in pages:
        height = page["rect"].height
        kept = []
        for line in page["lines"]:
            edge = line.y1 < height * 0.09 or line.y0 > height * 0.91
            if edge and (key(line) in repeated or re.fullmatch(r"[-–—\s]*\d{1,4}[-–—\s]*|page \d+( of \d+)?",
                                                                line.text.strip().lower())):
                continue
            kept.append(line)
        # A lone page number below (or above) all the text, wherever the margin is.
        number = re.compile(r"[-–—\s]*(?:\d{1,4}|[ivxlc]{1,6})[-–—\s]*|page \d+( of \d+)?", re.IGNORECASE)
        if kept:
            lowest = max(kept, key=lambda l: l.y0)
            if lowest.y0 > height * 0.75 and number.fullmatch(lowest.text.strip()) and \
                    not any(l is not lowest and l.y1 > lowest.y0 - 1.5 * lowest.size for l in kept):
                kept.remove(lowest)
        page["lines"] = kept


@dataclass
class _Context:
    body_size: float
    body_font: str
    line_gap: float
    first_page_lines: int = 0
    page_rules: list = field(default_factory=list)     # horizontal rules of the page being read
    title_seen: bool = False
    front_done: bool = False                          # the body has started (no more author cards)
    title_open: bool = False                          # the previous block is the title (multi-line titles)

    @staticmethod
    def measure(pages):
        sizes, fonts, gaps = Counter(), Counter(), []
        for page in pages:
            for line in page["lines"]:
                for glyph in line.glyphs:
                    if glyph.c.strip():
                        sizes[round(glyph.size, 1)] += 1
                        fonts[glyph.font] += 1
        body_size = sizes.most_common(1)[0][0] if sizes else 10.0
        body_font = next((font for font, _ in fonts.most_common() if not MATH_FONT.search(font)), "")
        for page in pages:
            ordered = sorted((l for l in page["lines"] if abs(l.size - body_size) < 0.6), key=lambda l: (l.x0 // 50, l.y0))
            for a, b in zip(ordered, ordered[1:]):
                gap = b.y0 - a.y0
                if 0.8 * body_size < gap < 2.2 * body_size:
                    gaps.append(gap)
        return _Context(body_size, body_font, median(gaps) if gaps else body_size * 1.2)


# ----------------------------------------------------------- page layout
def _columns(page):
    """Assign lines to left/right/full columns when the page is set in two columns."""
    width = page["rect"].width
    mid = width / 2
    lines = page["lines"]
    left = [l for l in lines if l.x1 <= mid + 4]
    right = [l for l in lines if l.x0 >= mid - 4]
    total = sum(len(l.text) for l in lines) or 1
    halves = sum(len(l.text) for l in left + right)
    # A short two-column page may fill only its left column (title aside).
    two = len(left) >= 4 and halves > 0.5 * total and (
        len(right) >= 4 or sum(len(l.text) for l in left) > 0.7 * total)
    # Two columns leave a gutter that almost no text crosses; a single-column page
    # with short lines (lists, equation pieces) still has prose lines crossing it.
    spanning = sum(len(l.text) for l in lines if l.x0 < mid - 4 and l.x1 > mid + 4)
    two = two and spanning < 0.25 * total
    for line in lines:
        if not two:
            line.column = "full"
        elif line.x1 <= mid + 4:
            line.column = "left"
        elif line.x0 >= mid - 4:
            line.column = "right"
        else:
            line.column = "full"
    if two:
        # A sparse column (a last page, a short paper) gets the mirror of the other
        # column's extent so centring is judged against the real column.
        left_x0 = min((l.x0 for l in left), default=0)
        right_x1 = max((l.x1 for l in right), default=width - left_x0)
        right_x1 = max(right_x1, width - left_x0)
        left_x1 = max(max((l.x1 for l in left), default=mid), width - right_x1)
        bounds = {"left": (left_x0, left_x1),
                  "right": (min(min((l.x0 for l in right), default=mid), width - left_x1), right_x1),
                  "full": (min(l.x0 for l in lines), max(l.x1 for l in lines))}
    else:
        bounds = {"full": (min((l.x0 for l in lines), default=0), max((l.x1 for l in lines), default=width))}
    return two, bounds


def _inside(line, rect, margin=1.0):
    return (line.x0 >= rect[0] - margin and line.x1 <= rect[2] + margin
            and line.y0 >= rect[1] - margin and line.y1 <= rect[3] + margin)


def _page_blocks(page, context, model):
    two, bounds = _columns(page)
    tables = _find_tables(page, context)
    figures = _find_figures(page, tables, model)
    occupied = [t["bbox"] for t in tables] + [f["bbox"] for f in figures]
    free = [l for l in page["lines"] if not any(_inside(l, box, 2.0) for box in occupied)]
    items = []
    for table in tables:
        x0, y0, x1, y1 = table["bbox"]
        items.append(Item("table", x0, y0, x1, y1, _column_of(x0, x1, page, two),
                          block=Block("table", rows=table["rows"], spans=table["spans"])))
    for figure in figures:
        x0, y0, x1, y1 = figure["bbox"]
        column = _column_of(x0, x1, page, two)
        left, right = bounds.get(column, bounds.get("full", (x0, x1)))
        width = round(min(1.0, max(0.2, (x1 - x0) / max(right - left, 1.0))), 2)
        items.append(Item("figure", x0, y0, x1, y1, column,
                          block=Block("figure", image=figure["image"], width=width)))
    for column in ("left", "right", "full"):
        column_lines = [l for l in free if l.column == column]
        items.extend(_rows(column_lines, column))
    ordered = _reading_order(items, page, two)
    context.page_rules = [r for r in page["rules"] if r.horizontal]     # inline fraction bars
    return _classify(ordered, page, context, bounds)


def _column_of(x0, x1, page, two):
    if not two:
        return "full"
    mid = page["rect"].width / 2
    if x1 <= mid + 4:
        return "left"
    if x0 >= mid - 4:
        return "right"
    return "full"


def _rows(lines, column):
    """Group lines that share a vertical band (a visual row) within one column."""
    # Lines of prose first, then the pieces (maths, a tall sum, a fragment cut out
    # of a line), each to the row it sits on: a tall inline sum must not pull the
    # line above into its own line's row.
    ordered = sorted(lines, key=lambda l: (l.y0, l.x0))
    prose = [line for line in ordered if _prose_baseline(line) is not None]
    pieces = [line for line in ordered if _prose_baseline(line) is None]
    is_piece = {id(line) for line in pieces}
    rows = []
    for line in prose + pieces:
        candidates = []
        for row in (rows if id(line) in is_piece else rows[-3:]):
            overlap = min(row.y1, line.y1) - max(row.y0, line.y0)
            if overlap > 0.45 * min(row.y1 - row.y0, line.y1 - line.y0) \
                    and not _separate_prose_lines(row, line):
                candidates.append((overlap, row))
        if candidates:
            row = _best_row(line, candidates) if id(line) in is_piece else candidates[0][1]
            row.lines.append(line)
            row.x0, row.x1 = min(row.x0, line.x0), max(row.x1, line.x1)
            row.y0, row.y1 = min(row.y0, line.y0), max(row.y1, line.y1)
        else:
            rows.append(Item("row", line.x0, line.y0, line.x1, line.y1, column, [line]))
    rows.sort(key=lambda r: (r.y0, r.x0))
    for row in rows:
        row.lines.sort(key=lambda l: l.x0)
    return rows


def _best_row(line, candidates):
    """The row a piece belongs to: the one whose prose baseline is nearest the piece's
    own baseline, else (no baseline to compare) the one it overlaps most."""
    baseline = _fragment_baseline(line)
    scored = []
    for overlap, row in candidates:
        row_baselines = [b for b in (_prose_baseline(other) for other in row.lines) if b is not None]
        if baseline is not None and row_baselines:
            scored.append((abs(median(row_baselines) - baseline), -overlap, row))
        else:
            scored.append((float("inf"), -overlap, row))
    return min(scored, key=lambda item: item[:2])[2]


def _prose_baseline(line, minimum=8):
    """Baseline of a line's text-font letters, or None for maths and short fragments."""
    letters = [g for g in line.glyphs if g.c.isalpha() and not MATH_FONT.search(g.font)
               and g.size >= 0.85 * line.size]
    return median(g.oy for g in letters) if letters and len(letters) >= minimum else None


def _separate_prose_lines(row, line):
    """Tall inline maths (a sum with limits, a fraction) stretches a line's box over
    its neighbour: two lines of prose on clearly different baselines are two rows.
    One side must be a real line of prose (8+ letters); the other may be a fragment
    of one (PyMuPDF can cut a line with tall maths into pieces of a letter or two)."""
    for other in row.lines:
        for prose, fragment in ((line, other), (other, line)):
            baseline, other_baseline = _prose_baseline(prose), _fragment_baseline(fragment)
            if baseline is not None and other_baseline is not None \
                    and abs(other_baseline - baseline) > 0.6 * min(line.size, other.size):
                return True
    return False


def _fragment_baseline(line):
    """Baseline of any piece of a line: its full-size glyphs, maths included, but not
    big operators (whose origin is not the baseline) or smaller scripts."""
    glyphs = [g for g in line.glyphs if g.c.strip() and not EXTENSION_FONT.search(g.font)
              and g.size >= 0.85 * line.size]
    return median(g.oy for g in glyphs) if glyphs else None


def _reading_order(items, page, two):
    if not two:
        return sorted(items, key=lambda i: (i.y0, i.x0))
    full = sorted((i for i in items if i.column == "full"), key=lambda i: i.y0)
    ordered, top = [], -1.0
    for barrier in full + [None]:
        bottom = barrier.y0 if barrier is not None else float("inf")
        for column in ("left", "right"):
            ordered.extend(sorted((i for i in items if i.column == column and top <= i.y0 < bottom),
                                  key=lambda i: (i.y0, i.x0)))
        if barrier is not None:
            ordered.append(barrier)
            top = barrier.y0
    leftovers = [i for i in items if i not in ordered]
    return ordered + sorted(leftovers, key=lambda i: (i.y0, i.x0))


# ----------------------------------------------------------------- tables
def _find_tables(page, context):
    """Ruled tables: PyMuPDF's line detector, or groups of full-width horizontal rules."""
    candidates = []
    try:
        found = page["page"].find_tables(strategy="lines")
        candidates = [tuple(t.bbox) for t in found.tables]
    except Exception:  # noqa: BLE001 - the detector is best-effort
        candidates = []
    horizontal = sorted((r for r in page["rules"] if r.horizontal and r.x1 - r.x0 > 40), key=lambda r: r.y0)
    groups = []
    for rule in horizontal:
        for group in groups:
            if abs(group[0].x0 - rule.x0) < 4 and abs(group[0].x1 - rule.x1) < 4 and rule.y0 - group[-1].y0 < 12 * context.body_size:
                group.append(rule)
                break
        else:
            groups.append([rule])
    for group in groups:
        if len(group) >= 2:
            box = (group[0].x0, group[0].y0 - 1, group[0].x1, group[-1].y1 + 1)
            if not any(_overlap(box, c) > 0.5 for c in candidates):
                candidates.append(box)
    tables = []
    for box in candidates:
        lines = [l for l in page["lines"] if _inside(l, box, 2.0)]
        if len(lines) < 2:
            continue
        rows, spans = _table_cells(lines, [r for r in page["rules"] if r.vertical and _rule_in(r, box)], context)
        if len(rows) >= 2 and max(len(r) for r in rows) >= 2:
            tables.append({"bbox": box, "rows": rows, "spans": spans})
    return tables


def _overlap(a, b):
    x = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(1e-6, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))
    return x * y / area


def _rule_in(rule, box):
    return box[0] - 2 <= rule.x0 <= box[2] + 2 and box[1] - 2 <= rule.y0 and rule.y1 <= box[3] + 2


def _table_cells(lines, vertical_rules, context):
    """Rows from text lines; columns from rules and from the most detailed row."""
    rows = _rows(lines, "full")
    cut_points = sorted({round(r.x0, 0) for r in vertical_rules})
    row_words = []
    for row in rows:
        glyphs = sorted((g for line in row.lines for g in line.glyphs if g.c.strip()), key=lambda g: g.x0)
        words = []
        for glyph in glyphs:
            # A header set on two stacked lines ("train" over "steps"): a word continues
            # only on its own baseline, so the lines are not interleaved.
            word = next((w for w in reversed(words) if abs(w[-1].oy - glyph.oy) < 0.7 * glyph.size
                         and glyph.x0 - w[-1].x1 <= 0.25 * glyph.size), None)
            if word is not None:
                word.append(glyph)
            else:
                words.append([glyph])
        words.sort(key=lambda w: w[0].x0)
        row_words.append(words)

    def split(words, separators, by_gap):
        cells = []
        for word in words:
            if cells:
                right = max(g.x1 for g in cells[-1])
                gap = word[0].x0 - right
                crosses = any(right <= cut <= word[0].x0 + 0.5 for cut in separators)
                # A separator splits only at more than a word space: "Pass rate" spanning
                # two columns stays one (merged) cell.
                if (crosses and (by_gap or gap > 0.4 * word[0].size)) or (by_gap and gap > 0.9 * word[0].size):
                    cells.append(list(word))
                    continue
                cells[-1].extend(word)
            else:
                cells.append(list(word))
        return cells

    first_pass = [split(words, cut_points, True) for words in row_words]
    most = max(len(cells) for cells in first_pass)
    # Column separators: white gaps shared by every fully populated row. A cell
    # whose text runs close to the next column ("Ours + repair  88.1") still splits.
    intervals = sorted((min(g.x0 for g in c), max(g.x1 for g in c)) for cells in first_pass
                       if len(cells) == most for c in cells)
    union = []
    for x0, x1 in intervals:
        if union and x0 <= union[-1][1] + 0.5:
            union[-1][1] = max(union[-1][1], x1)
        else:
            union.append([x0, x1])
    gaps = [(a[1] + b[0]) / 2 for a, b in zip(union, union[1:]) if b[0] - a[1] > 2.0]
    if len(gaps) == most - 1:
        separators = sorted(set(cut_points) | set(gaps))
        cells_by_row = [split(words, separators, False) for words in row_words]
    else:
        separators, cells_by_row = cut_points, first_pass
    row_cells = [[(min(g.x0 for g in c), max(g.x1 for g in c), _cell_text(c)) for c in cells]
                 for cells in cells_by_row]
    widest = max(row_cells, key=len)
    columns = [(x0, x1) for x0, x1, _ in widest]
    # Column boundaries: midpoints between neighbouring columns, refined by rules.
    edges = [-1e9] + [(columns[i][1] + columns[i + 1][0]) / 2 for i in range(len(columns) - 1)] + [1e9]
    for cut in separators:
        for index in range(1, len(edges) - 1):
            if columns[index - 1][1] <= cut <= columns[index][0]:
                edges[index] = cut
    table_rows, table_spans = [], []
    for cells in row_cells:
        texts, spans, column = [], [], 0
        for x0, x1, text in cells:
            first = next(i for i in range(len(columns)) if x0 < edges[i + 1])
            last = max(first, next(i for i in range(len(columns)) if x1 <= edges[i + 1] + 1))
            # Centered header text can be narrower than the columns it covers.
            while last + 1 < len(columns) and first < last + 1 and x1 > columns[last + 1][0] - 1:
                last += 1
            while column < first:
                texts.append("")
                spans.append(1)
                column += 1
            if column > first:          # overlaps a previous cell: join the text
                texts[-1] = (texts[-1] + " " + text).strip()
                continue
            texts.append(text)
            spans.append(last - first + 1)
            column = last + 1
        while column < len(columns):
            texts.append("")
            spans.append(1)
            column += 1
        table_rows.append(texts)
        table_spans.append(spans)
    return table_rows, table_spans


def _cell_text(glyphs):
    """A cell's lines top to bottom; scripts (×10⁶) stay on their line."""
    lines = []
    for glyph in sorted(glyphs, key=lambda g: g.oy):
        if lines and glyph.oy - lines[-1][-1].oy < 0.7 * glyph.size:
            lines[-1].append(glyph)
        else:
            lines.append([glyph])
    return " ".join(_glyph_text(sorted(line, key=lambda g: g.x0)) for line in lines)


# ---------------------------------------------------------------- figures
def _find_figures(page, tables, model):
    import pymupdf

    figures = []
    table_boxes = [t["bbox"] for t in tables]
    document, pdf_page = page["document"], page["page"]
    for rect, xref in page["images"]:
        name = f"images/pdf-p{page['number'] + 1}-{len(model.images) + 1}"
        data, extension = None, "png"
        if xref:
            try:
                extracted = document.extract_image(xref)
                if extracted and extracted.get("ext") in ("png", "jpg", "jpeg"):
                    data, extension = extracted["image"], extracted["ext"]
            except Exception:  # noqa: BLE001 - fall back to rendering
                data = None
        if data is None:
            data = pdf_page.get_pixmap(clip=rect, dpi=200).tobytes("png")
        model.images.append(Image(f"{name}.{extension}", data))
        figures.append({"bbox": tuple(rect), "image": f"{name}.{extension}"})
    # Vector graphics: clusters of drawings that are not tables, rules or fraction bars.
    def within(r, box, margin=3.0):
        return (box[0] - margin <= r[0] and r[2] <= box[2] + margin
                and box[1] - margin <= r[1] and r[3] <= box[3] + margin)

    boxes = [tuple(r) for r in page["drawings"]
             if not any(_overlap(tuple(r), t) > 0.3 or within(tuple(r), t) for t in table_boxes)
             and not any(_overlap(tuple(r), f["bbox"]) > 0.3 for f in figures)]
    clusters = []
    for box in boxes:
        box = list(box)
        merged = True
        while merged:
            merged = False
            for cluster in clusters:
                if (box[0] <= cluster[2] + 8 and cluster[0] <= box[2] + 8
                        and box[1] <= cluster[3] + 8 and cluster[1] <= box[3] + 8):
                    box = [min(box[0], cluster[0]), min(box[1], cluster[1]),
                           max(box[2], cluster[2]), max(box[3], cluster[3])]
                    clusters.remove(cluster)
                    merged = True
                    break
        clusters.append(box)
    page_area = page["rect"].width * page["rect"].height
    for cluster in clusters:
        width, height = cluster[2] - cluster[0], cluster[3] - cluster[1]
        if width * height < 0.015 * page_area or height < 36 or width < 36:
            continue
        rect = pymupdf.Rect(cluster) + (-2, -2, 2, 2)
        name = f"images/pdf-p{page['number'] + 1}-{len(model.images) + 1}.png"
        model.images.append(Image(name, pdf_page.get_pixmap(clip=rect, dpi=200).tobytes("png")))
        figures.append({"bbox": tuple(rect), "image": name})
    return figures


# --------------------------------------------------------- classification
def _row_glyphs(row):
    return [g for line in row.lines for g in line.glyphs if g.c.strip()]


def _math_share(glyphs, body_font):
    if not glyphs:
        return 0.0
    count = sum(1 for g in glyphs if _font_is_math(g.font, body_font) or g.c in MATH_SYMBOLS)
    return count / len(glyphs)


def _prose_words(glyphs, body_font):
    words = []
    for line_glyphs in _by_baseline(glyphs):
        text = _glyph_text([g if not _font_is_math(g.font, body_font) else _blank(g) for g in line_glyphs])
        words.extend(re.findall(r"[A-Za-z]{4,}", text))
    return len(words)


def _by_baseline(glyphs):
    lines = {}
    for glyph in sorted(glyphs, key=lambda g: g.x0):
        lines.setdefault(round(glyph.oy), []).append(glyph)
    return list(lines.values())


def _blank(glyph):
    return SimpleNamespace(c=" ", x0=glyph.x0, x1=glyph.x1, size=glyph.size)


def _classify(items, page, context, bounds):
    """Turn rows into equation, heading, caption, list, code and paragraph blocks."""
    out = []
    index = 0
    rules = page["rules"]
    while index < len(items):
        item = items[index]
        if item.kind != "row":
            out.append(("Table" if item.kind == "table" else "Figure", item.block, item))
            index += 1
            continue
        glyphs = _row_glyphs(item)
        if _is_display_math(item, glyphs, context, bounds):
            group = [item]
            # Rows of the same displayed formula (limits, fraction parts, matrix rows,
            # big delimiters, a number centred on a stacked system) share its band.
            while out and out[-1][0] == "Text" and _joins_display(out[-1][2], group, context, bounds):
                group.insert(0, out.pop()[2])
            while (index + 1 < len(items) and items[index + 1].kind == "row"
                   and _joins_display(items[index + 1], group, context, bounds)):
                group.append(items[index + 1])
                index += 1
            out.extend(_equation_blocks(group, rules, context))
            index += 1
            continue
        out.append(("Text", None, item))
        index += 1
    return _text_blocks(out, context, bounds, page)


def _joins_display(row, group, context, bounds):
    """Whether ``row`` is another visual row of the displayed formula in ``group``."""
    if row.kind != "row" or row.column != group[0].column:
        return False
    top, bottom = min(r.y0 for r in group), max(r.y1 for r in group)
    gap = max(row.y0 - bottom, top - row.y1)
    if gap > 0.6 * context.body_size:
        return False
    glyphs = _row_glyphs(row)
    text = _glyph_text(glyphs).strip()
    if EQUATION_NUMBER.match(text):
        return True
    if _is_display_math(row, glyphs, context, bounds, continuation=True):
        return True
    left, _ = bounds.get(row.column, bounds.get("full", (row.x0, row.x1)))
    overlapping = gap < 0
    return row.x0 > left + 1.5 * context.body_size and _prose_words(glyphs, context.body_font) <= (
        1 if overlapping else 0)


def _is_display_math(row, glyphs, context, bounds, continuation=False):
    if not glyphs:
        return False
    content = [g for g in glyphs if not _is_equation_number(g, row, glyphs)]
    content = [g for g in content if g.c.strip()]
    if not content:
        return False
    share = _math_share(content, context.body_font)
    if not any(_font_is_math(g.font, context.body_font) or g.c in MATH_SYMBOLS for g in content):
        return False
    if _prose_words(content, context.body_font) > (3 if continuation else 2):
        return False
    left, right = bounds.get(row.column, bounds.get("full", (row.x0, row.x1)))
    centred = abs((row.x0 + row.x1) / 2 - (left + right) / 2) < 0.2 * (right - left) and row.x0 > left + 8
    numbered = any(_is_equation_number(g, row, glyphs) for g in glyphs)
    if numbered and centred and share >= 0.3:
        return True                                   # cases/text inside a numbered display
    return share >= 0.5 and (centred or numbered or share >= 0.85)


def _is_equation_number(glyph, row, glyphs):
    """Glyphs of a right-aligned '(n)' label belong to the equation number."""
    tail = [g for g in glyphs if g.x0 >= glyph.x0 - 0.5 and abs(g.oy - glyph.oy) < 2]
    candidate = "".join(g.c for g in sorted(tail, key=lambda g: g.x0)).strip()
    if not EQUATION_NUMBER.match(candidate):
        return False
    rest = [g for g in glyphs if g.x1 < glyph.x0 - 0.5]
    return bool(rest) and glyph.x0 - max(g.x1 for g in rest) > 3 * glyph.size


def _equation_blocks(group, rules, context):
    glyphs = [g for row in group for g in _row_glyphs(row)]
    numbers = []
    for row in group:
        row_glyphs = _row_glyphs(row)
        if EQUATION_NUMBER.match(_glyph_text(row_glyphs)) and len(group) > 1:
            numbers.append(row_glyphs)                              # a number centred on a stacked system
            continue
        for glyph in sorted(row_glyphs, key=lambda g: g.x0):
            if _is_equation_number(glyph, row, row_glyphs):
                label = [g for g in row_glyphs if g.x0 >= glyph.x0 - 0.5 and abs(g.oy - glyph.oy) < 2]
                numbers.append(label)
                break
    numbered = {id(g) for label in numbers for g in label}
    glyphs = [g for g in glyphs if id(g) not in numbered]
    for glyph in glyphs:
        glyph.math = True
    x0, x1 = min(g.x0 for g in glyphs), max(g.x1 for g in glyphs)
    y0, y1 = min(g.y0 for g in glyphs), max(g.y1 for g in glyphs)
    # Fraction bars and radical overlines may reach past the glyphs they cover.
    local_rules = [r for r in rules if r.horizontal and x0 - 6 <= r.x0 and r.x1 <= x1 + 6 and y0 - 2 <= r.y0 <= y1 + 2]
    # Several numbered rows stacked together are separate equations.
    group = [row for row in group if any(id(g) not in numbered for g in _row_glyphs(row))]
    if len(numbers) > 1 and len(group) == len(numbers):
        blocks = []
        for row in group:
            row_glyphs = [g for g in _row_glyphs(row) if id(g) not in numbered]
            latex = math_layout(row_glyphs, [r for r in local_rules if row.y0 - 2 <= r.y0 <= row.y1 + 2])
            blocks.append(("Equation", Block("equation", math=_glyph_text(row_glyphs), latex=latex, numbered=True),
                           row))
            blocks[-1][1].glyphs = _glyph_multiset(row_glyphs)
        return blocks
    latex = math_layout(glyphs, local_rules)
    block = Block("equation", math=_glyph_text(sorted(glyphs, key=lambda g: (round(g.oy), g.x0))), latex=latex,
                  numbered=bool(numbers))
    block.glyphs = _glyph_multiset(glyphs)
    return [("Equation", block, group[0])]


def _glyph_multiset(glyphs):
    return Counter(canonical_glyph(g.c) for g in glyphs if canonical_glyph(g.c))


def canonical_glyph(char):
    """Compare printed glyphs across fonts: one spelling per symbol, no spaces."""
    char = DELIMITER_PIECES.get(char, char)
    char = unicodedata.normalize("NFKC", char)
    char = {"−": "-", "–": "-", "∗": "*", "′": "'", "ˆ": "^", "̂": "^",
            "˜": "~", "̃": "~", "ˉ": "¯", "̄": "¯", "∣": "|",
            "‖": "|", "⋅": "·", "∶": ":", "…": "...", "⋯": "..."}.get(char, char)
    return "".join(ch for ch in char if not ch.isspace())


# ---------------------------------------------------------- text blocks
def _text_blocks(entries, context, bounds, page):
    """Group consecutive text rows into paragraphs, headings, captions, lists and code."""
    raw = []
    paragraph: list[Item] = []

    def flush():
        if paragraph:
            raw.append(_paragraph(paragraph, context))
            paragraph.clear()

    grid: list[dict] = []           # author cards being collected: columns of stacked short lines
    grid_bottom = [0.0]

    def flush_grid():
        for column in sorted(grid, key=lambda c: c["x0"]):
            lines = sorted(column["lines"], key=lambda line: line.y0)
            block = Block("paragraph", runs=_merge_runs(_runs(lines[0].glyphs, context)),
                          details=[_glyph_text(line.glyphs) for line in lines[1:]])
            raw.append(("AuthorCard", block))
        grid.clear()

    for style, block, item in entries:
        if style != "Text":
            flush()
            flush_grid()
            raw.append((style, block))
            continue
        row = item
        text = _glyph_text(_row_glyphs(row))
        if not text:
            continue
        if page["number"] == 0 and context.title_seen and not context.front_done:
            cells = _author_cells(row, context, bounds, after_cards=bool(grid) or any(s == "AuthorCard" for s, _ in raw))
            if cells is not None:
                flush()
                if grid and row.y0 - grid_bottom[0] > 0.8 * context.body_size:
                    flush_grid()                                    # the next block of author cards
                for line in cells:
                    column = next((c for c in grid if c["x0"] - 10 <= (line.x0 + line.x1) / 2 <= c["x1"] + 10), None)
                    if column is None:
                        grid.append({"x0": line.x0, "x1": line.x1, "lines": [line]})
                    else:
                        column["lines"].append(line)
                        column["x0"], column["x1"] = min(column["x0"], line.x0), max(column["x1"], line.x1)
                grid_bottom[0] = row.y1
                continue
            flush_grid()
        if _is_footnote(row, context, page, continuing=bool(raw) and raw[-1][0] == "Footnote" and not paragraph):
            flush()
            footnote = _paragraph([row], context)
            if raw and raw[-1][0] == "Footnote" and not re.match(r"^\s*[\d*†‡§¶]", text):
                raw[-1][1].runs.extend([Run(" ")] + footnote[1].runs)    # a footnote's next line
            else:
                raw.append(("Footnote", footnote[1]))
            continue
        context.title_open = bool(raw and raw[-1][0] == "Title")
        heading = _heading_level(row, text, context, bounds)
        if heading == 0:
            context.title_seen = True
        elif heading is not None or len(text.split()) > 30:
            context.front_done = context.title_seen
        if heading is not None:
            flush()
            runs = _runs(_row_glyphs(row), context)
            if heading == 0 and raw and raw[-1][0] == "Title":
                raw[-1][1].runs.extend([Run(" ")] + runs)           # a title set on several lines
                continue
            raw.append((f"Heading {heading}" if heading else "Title", Block("heading", runs=runs, level=heading,
                                                                           numbered=bool(SECTION_NUMBER.match(text)))))
            continue
        if paragraph and _starts_new_paragraph(paragraph, row, text, context, bounds):
            flush()
        paragraph.append(row)
    flush()
    flush_grid()
    for _, block in raw:
        block.page = page["number"]
    return raw


def _author_cells(row, context, bounds, after_cards=False):
    """Front-matter rows laid out as a grid of author cards: several short lines
    side by side (name, affiliation, e-mail stacked under each), or, once cards
    have started, a single short centred line (a last author on its own)."""
    lines = sorted(row.lines, key=lambda line: line.x0)
    texts = [_glyph_text(line.glyphs) for line in lines]
    if any(len(text.split()) > 8 for text in texts):
        return None
    if len(lines) == 1 and re.match(r"^\s*(?:abstract|keywords|index terms)\b", texts[0], re.IGNORECASE):
        return None
    if len(lines) >= 2:
        gaps = [b.x0 - a.x1 for a, b in zip(lines, lines[1:])]
        return lines if min(gaps) > context.body_size else None
    left, right = bounds.get(row.column, bounds.get("full", (row.x0, row.x1)))
    if after_cards and _centred_line(row, left, right, context) and len(_glyph_text(lines[0].glyphs).split()) <= 6:
        return lines
    return None


def _is_footnote(row, context, page, continuing=False):
    """Small text at the foot of a column that starts with a raised marker ("¹This
    is..."), or the next line of such a footnote. Kept apart from the body text."""
    glyphs = sorted((g for g in _row_glyphs(row) if g.c.strip()), key=lambda g: g.x0)
    if not glyphs or row.y0 < page["rect"].height * 0.6:
        return False
    size = median(g.size for g in glyphs)
    if size >= 0.92 * context.body_size:
        return False
    rest = glyphs[1:] or glyphs
    marker = glyphs[0].c in "0123456789*†‡§¶" and glyphs[0].oy < median(g.oy for g in rest) - 0.2 * size
    if not (marker or continuing):
        return False
    below = [l for l in page["lines"] if l.column == row.column and l.y0 > row.y1 + 1]
    return all(median(g.size for g in l.glyphs if g.c.strip()) < 0.92 * context.body_size
               for l in below if any(g.c.strip() for g in l.glyphs))


def _heading_level(row, text, context, bounds):
    glyphs = _row_glyphs(row)
    if len(text) > 120 or len(text.split()) > 14 or not re.search(r"[A-Za-z]", text):
        return None
    if re.match(r"^[^A-Za-z0-9]*[a-z]", text):
        return None                                                 # a heading never starts in lower case
    size = median(g.size for g in glyphs)
    bold = all(BOLD_FONT.search(g.font) or g.flags & 16 for g in glyphs if g.c.isalpha())
    italic = all(ITALIC_FONT.search(g.font) or g.flags & 2 for g in glyphs if g.c.isalpha())
    if row.lines and len(row.lines) > 1 and any(_font_is_math(g.font, context.body_font) for g in glyphs):
        return None
    number = SECTION_NUMBER.match(text)
    if number and (number.group(1) and int(number.group(1).split(".")[0]) > 30
                   or not text[number.end():number.end() + 1].isupper()):
        number = None                                               # "70 and at most..." is not a section
    words = text.split()
    left, right = bounds.get(row.column, bounds.get("full", (row.x0, row.x1)))
    centred = abs((row.x0 + row.x1) / 2 - (left + right) / 2) < 0.08 * (right - left) and row.x0 > left + 10
    upper = text.upper() == text and sum(c.isalpha() for c in text) >= 3
    first_page = getattr(row.lines[0], "page", 1) == 0
    if (row.column == "full" and size >= context.body_size * 1.45 and row.y0 < 320 and first_page and not number):
        return 0                                                    # document title
    if (row.column == "full" and size >= context.body_size * 1.3 and row.y0 < 160 and first_page and not number
            and len(words) >= 2 and (not context.title_seen or context.title_open)):
        return 0                                                    # a smaller title set at the top (ICLR)
    if text.rstrip().endswith((".", ",", ";", "-")) and not upper and not number:
        return None
    if re.match(r"^\s*(?:abstract|index terms|keywords|key words)\s*[—–:.-]\s*\S", text, re.IGNORECASE):
        return None                                                 # run-in "Abstract—..." paragraph
        return None
    if number and number.group(2) and upper:                        # "II. RESULTS" (IEEE)
        return 1
    if number and number.group(2) and centred and len(words) <= 8 and not italic \
            and not text.rstrip().endswith("."):
        return 1                                                    # "II. Results", "V. Results" in small capitals
    letter = number and (number.group(3) or (number.group(2) and len(number.group(2)) == 1))
    if letter and italic and not upper:                             # "A. Subsection", "C. ..." (IEEE)
        return 2
    if number and number.group(1) and (bold or size > context.body_size * 1.05):
        return min(3, number.group(1).count(".") + 1)
    if number and number.group(1) and upper and len(words) <= 10 and not text.rstrip().endswith("."):
        return min(3, number.group(1).count(".") + 1)                # "2.1 ADAM'S UPDATE RULE" (ICLR small capitals)
    if (upper or centred) and len(words) <= 4 and text.strip(" :.").lower() in ("references", "acknowledgment",
                                                                              "acknowledgments", "acknowledgement",
                                                                              "abstract", "appendix", "bibliography"):
        return 1
    if size >= context.body_size * 1.3 and len(words) <= 12:
        return 1
    if bold and size >= context.body_size * 1.1 and len(words) <= 12:
        return 2
    if bold and len(words) <= 8 and not text.rstrip().endswith("."):
        return 3 if not upper else 1
    return None


def _starts_new_paragraph(paragraph, row, text, context, bounds):
    previous = paragraph[-1]
    left, right = bounds.get(row.column, bounds.get("full", (row.x0, row.x1)))
    gap = row.y0 - previous.y1
    if row.column != previous.column:
        # A paragraph continues into the next column, but full-width front matter
        # (authors, affiliations) never runs on into the column text below it.
        first = _row_glyphs(paragraph[0])
        return "full" in (row.column, previous.column) or bool(first and CAPTION.match(_glyph_text(first)))
    first = _row_glyphs(paragraph[0])
    caption = bool(first and CAPTION.match(_glyph_text(first)))
    if not caption and _stacked_centred_lines(previous, row, left, right, context):
        return True                                   # stacked centred lines: authors, affiliations
    if gap > 0.9 * context.body_size:
        return True
    if BULLET.match(text) or (ORDERED_ITEM.match(text) and row.x0 > left + 2):
        return True
    if re.match(r"^\s*\[\d{1,3}\]\s", text):
        return True                                   # numbered reference entries
    previous_short = previous.x1 < right - 3 * context.body_size
    if CAPTION.match(text) and (previous_short or gap > 0.3 * context.body_size):
        return True                                   # not "... shown in / Table 1. ..." wrapped prose
    indented = row.x0 > left + 0.8 * context.body_size
    if indented and previous_short and not (caption and len(paragraph) == 1):
        return True
    if caption:
        return False
    if previous_short and _row_glyphs(previous) and _glyph_text(_row_glyphs(previous)).rstrip().endswith((".", ":", "?", "!")):
        return True
    mono_now = all(MONO_FONT.search(g.font) for g in _row_glyphs(row))
    mono_before = all(MONO_FONT.search(g.font) for g in _row_glyphs(previous))
    return mono_now != mono_before


def _centred_line(row, left, right, context):
    margin = 2 * context.body_size
    return (row.x0 > left + margin and row.x1 < right - margin
            and abs((row.x0 + row.x1) / 2 - (left + right) / 2) < 0.06 * (right - left))


def _stacked_centred_lines(previous, row, left, right, context):
    """Separate centred lines (authors, affiliations), not an indented justified block
    such as an article's abstract, whose lines share their left edge."""
    return (_centred_line(previous, left, right, context) and _centred_line(row, left, right, context)
            and abs(previous.x0 - row.x0) > 2)


def _paragraph(rows, context):
    glyphs_by_row = [_row_glyphs(row) for row in rows]
    text = " ".join(_glyph_text(g) for g in glyphs_by_row)
    if all(all(MONO_FONT.search(g.font) for g in glyphs) for glyphs in glyphs_by_row if glyphs):
        left = min(row.x0 for row in rows)
        width = median(g.width for glyphs in glyphs_by_row for g in glyphs) or context.body_size * 0.6
        lines = []
        for row, glyphs in zip(rows, glyphs_by_row):
            indent = int(round((row.x0 - left) / width))
            lines.append(" " * indent + _glyph_text(glyphs))
        return ("Code", Block("code", runs=[Run("\n".join(lines), mono=True)]))
    runs = []
    for number, glyphs in enumerate(glyphs_by_row):
        line_runs = _runs(glyphs, context)
        if number and runs and line_runs:
            last = runs[-1]
            if not last.math and last.text.endswith("-") and line_runs[0].text[:1].islower():
                last.text = last.text[:-1]               # re-join a hyphenated word
            elif not last.text.endswith(" ") and not line_runs[0].text.startswith(" "):
                line_runs[0] = Run(" " + line_runs[0].text, **_style(line_runs[0])) if not line_runs[0].math \
                    else line_runs[0]
                if line_runs[0].math:
                    runs.append(Run(" ", **_style(last)) if not last.math else Run(" "))
        runs.extend(line_runs)
    runs = _merge_runs(runs)
    if CAPTION.match(text) or (glyphs_by_row and CAPTION.match(_glyph_text(glyphs_by_row[0]))):
        return ("Caption", Block("caption", runs=runs))
    bullet = BULLET.match(text)
    if bullet:
        return ("List Bullet", Block("list_item", runs=_strip_prefix(runs, BULLET), ordered=False))
    sentence = text.rstrip().endswith((".", ";", ",", ":", "?", "!"))
    if ORDERED_ITEM.match(text) and len(rows) <= 6 and (sentence or not SECTION_NUMBER.match(text + " ")):
        return ("List Number", Block("list_item", runs=_strip_prefix(runs, ORDERED_ITEM), ordered=True))
    return ("Normal", Block("paragraph", runs=runs))


def _style(run):
    return dict(bold=run.bold, italic=run.italic, superscript=run.superscript, subscript=run.subscript,
                mono=run.mono, size=run.size)


def _strip_prefix(runs, pattern):
    if runs and not runs[0].math:
        runs[0] = Run(pattern.sub("", runs[0].text, count=1), **_style(runs[0]))
    return runs


def _merge_runs(runs):
    merged = []
    for run in runs:
        if merged and not run.math and not merged[-1].math and _style(run) == _style(merged[-1]):
            merged[-1] = Run(merged[-1].text + run.text, **_style(run))
        else:
            merged.append(run)
    return [run for run in merged if run.text]


def _runs(glyphs, context):
    """Text runs for one visual line; maths-font stretches become inline equations."""
    glyphs = sorted(glyphs, key=lambda g: g.x0)
    segments, current, current_math = [], [], None
    for glyph in glyphs:
        is_math = _font_is_math(glyph.font, context.body_font) or (
            glyph.c in MATH_SYMBOLS and glyph.c not in "-+" and current_math)
        # Sub/superscripts next to maths belong to it, whatever their font.
        if not is_math and current_math and abs(glyph.oy - current[-1].oy) > 0.12 * context.body_size \
                and glyph.size < 0.9 * context.body_size and glyph.x0 - current[-1].x1 < 0.3 * glyph.size \
                and glyph.size < 0.9 * max(g.size for g in current):     # a script is smaller than its base
            is_math = True
        if current and is_math != current_math:
            segments.append((current_math, current))
            current = []
        current.append(glyph)
        current_math = is_math
    if current:
        segments.append((current_math, current))
    # "α + β": a text-font operator between two maths stretches joins them.
    merged = []
    for is_math, segment in segments:
        if (is_math and len(merged) >= 2 and merged[-2][0] and not merged[-1][0]
                and all(g.c in "+-=<>±×÷·/−" for g in merged[-1][1] if g.c.strip())
                and any(g.c.strip() for g in merged[-1][1])):
            operator = merged.pop()[1]
            merged[-1] = (True, merged[-1][1] + operator + segment)
            continue
        merged.append((is_math, segment))
    segments = merged
    # A single digit or symbol in a maths font between words is still maths; a lone
    # space-separated operator in text font stays text.
    runs = []
    previous = None
    for is_math, segment in segments:
        if previous is not None and (segment[0].x0 - previous.x1 > 0.22 * context.body_size
                                     or _word_gap(previous, segment[0], glyphs)):
            if runs and not runs[-1].text.endswith(" "):
                runs.append(Run(" "))
        if is_math:
            x0, x1 = min(g.x0 for g in segment), max(g.x1 for g in segment)
            y0, y1 = min(g.y0 for g in segment), max(g.y1 for g in segment)
            bars = [r for r in context.page_rules if x0 - 2 <= r.x0 and r.x1 <= x1 + 2
                    and y0 <= r.y0 <= y1]
            latex = math_layout(segment, bars)
            text = _glyph_text(segment)
            if latex.strip():
                runs.append(Run(text, latex=latex))
        else:
            runs.extend(_text_runs(segment, context))
        previous = segment[-1]
    return _merge_runs(runs)


def _text_runs(glyphs, context):
    runs, current, style = [], [], None
    for glyph in glyphs:
        raised = glyph.size < 0.85 * context.body_size and glyph.oy < (glyphs[0].oy if glyphs else glyph.oy) - 0.2 * context.body_size
        lowered = glyph.size < 0.85 * context.body_size and glyph.oy > (glyphs[0].oy if glyphs else glyph.oy) + 0.15 * context.body_size
        key = (bool(BOLD_FONT.search(glyph.font) or glyph.flags & 16),
               bool(ITALIC_FONT.search(glyph.font) or glyph.flags & 2),
               raised, lowered, bool(MONO_FONT.search(glyph.font)))
        if current and key != style:
            runs.append(_make_run(current, style))
            # A word space where the style changes ("we propose *Adam*") lies between
            # two runs, so neither run's text has it: add it from the gap. Not before
            # or after a raised/lowered mark ("here¹").
            if not (style[2] or style[3] or key[2] or key[3]) and _word_gap(current[-1], glyph, glyphs):
                runs.append(Run(" "))
            current = []
        current.append(glyph)
        style = key
    if current:
        runs.append(_make_run(current, style))
    return runs


def _word_gap(left, right, line) -> bool:
    """Whether the space between two neighbouring glyphs is a word space (see _glyph_text)."""
    if left.c == " " or right.c == " ":
        return False
    limit = 0.22 if any(glyph.c == " " for glyph in line) else 0.15
    return right.x0 - left.x1 > limit * max(left.size, right.size)


def _make_run(glyphs, style):
    bold, italic, superscript, subscript, mono = style
    return Run(_glyph_text(glyphs), bold=bold, italic=italic, superscript=superscript, subscript=subscript,
               mono=mono, size=round(median(g.size for g in glyphs), 1))


def _merge_paragraphs_across_breaks(raw):
    """A paragraph cut by a column or page break continues when it does not end a sentence."""
    merged, body_started = [], False
    for style, block in raw:
        # A paragraph interrupted by footnotes at the foot of a column continues
        # after them: merge into the paragraph, the footnotes follow it.
        notes = 0
        while notes < len(merged) and merged[-1 - notes][0] == "Footnote":
            notes += 1
        previous = merged[-1 - notes][1] if len(merged) > notes else None
        if notes and style == "Normal" and previous is not None and merged[-1 - notes][0] == "Normal" \
                and previous.text and not previous.text.rstrip().endswith((".", ":", "?", "!", "”", '"')):
            footnotes = merged[len(merged) - notes:]
            del merged[len(merged) - notes:]
            merged.append((style, block))
            merged = _merge_paragraphs_across_breaks(merged)
            merged.extend(footnotes)
            continue
        previous = merged[-1][1] if merged else None
        body_started = body_started or style.startswith("Heading")
        if (body_started and previous is not None and block.kind == "paragraph" and previous.kind == "paragraph"
                and merged[-1][0] == "Normal" and style == "Normal"
                and previous.text and block.text
                and not previous.text.rstrip().endswith((".", ":", "?", "!", "”", '"'))
                and (block.text[:1].islower() or previous.text.rstrip().endswith((",", "-")))):
            last = previous.runs[-1]
            if not last.math and last.text.endswith("-") and block.text[:1].islower():
                previous.runs[-1] = Run(last.text[:-1], **_style(last))
            else:
                previous.runs.append(Run(" "))
            previous.runs.extend(block.runs)
            previous.runs[:] = _merge_runs(previous.runs)
            continue
        merged.append((style, block))
    return merged


_FOOTNOTE_MARKER = re.compile(r"^\s*([0-9]{1,2}|[*∗†‡§¶]{1,2})\s*")


def _attach_footnotes(raw):
    """Move each footnote into the paragraph whose raised marker it explains, as
    \\footnote{...}. A footnote whose marker is not found stays a paragraph."""
    result = list(raw)
    for entry in [e for e in raw if e[0] == "Footnote"]:
        block = entry[1]
        runs = [r for r in block.runs if r.text]
        if not runs:
            continue
        if runs[0].superscript or runs[0].latex is not None:
            marker, body = runs[0].text.strip(), runs[1:]
        else:
            match = _FOOTNOTE_MARKER.match(runs[0].text)
            if not match:
                continue
            marker = match.group(1)
            body = [Run(runs[0].text[match.end():], **_style(runs[0]))] + runs[1:]
        # Positions were measured against the raised marker: the footnote text itself
        # is neither a subscript nor a superscript.
        body = _merge_runs([Run(r.text, **{**_style(r), "superscript": False, "subscript": False}, latex=r.latex)
                            for r in body if r.text])
        if not marker or not body:
            continue
        position = result.index(entry)
        for index in range(position - 1, -1, -1):
            style, target = result[index]
            if style in ("Footnote", "Title", "Author", "AuthorCard", "Affiliation") or target.kind not in (
                    "paragraph", "list_item", "caption", "quote"):
                continue
            hit = next((i for i, r in enumerate(target.runs) if r.superscript and r.note is None
                        and r.text.strip() == marker), None)
            if hit is None:
                continue
            text = "".join(r.text for r in body).strip()
            target.runs[hit] = Run(text, note=body)
            after = target.runs[hit + 1] if hit + 1 < len(target.runs) else None
            if after is not None and after.latex is None and after.note is None and after.text[:1].isalnum():
                target.runs[hit + 1] = Run(" " + after.text, **_style(after))   # "here¹ in" keeps its space
            result.remove(entry)
            break
    return result


def _mark_front_matter(raw, context):
    """Label the lines between the title and the abstract as authors/affiliations."""
    title_seen, affiliation_seen, index = False, False, 0
    for index, (style, block) in enumerate(raw):
        if style == "Title":
            title_seen = True
            continue
        if not title_seen or style in ("Caption", "AuthorCard"):
            continue                                    # a float caption set above the abstract; author cards
        if block.kind in ("table", "figure"):
            continue
        text = block.text
        if block.kind != "paragraph" or len(text) > 300 or re.match(r"^\s*abstract", text, re.IGNORECASE):
            break
        if block.kind == "heading":
            break
        # Affiliations follow the author line(s): numbered/marked lines, addresses, e-mails.
        affiliation = (affiliation_seen or _AFFILIATION_HINT.search(text) or "@" in text
                       or re.match(r"^\s*(?:\d{1,2}|[*†‡§¶]|[a-z])\s+[A-Z]", text) or text.startswith("("))
        affiliation_seen = affiliation_seen or bool(affiliation)
        raw[index] = ("Affiliation" if affiliation else "Author", block)
    # A first page without a styled title: the largest text before the first heading.
    if not title_seen:
        for index, (style, block) in enumerate(raw[:8]):
            if block.kind == "paragraph" and block.runs and block.runs[0].size and \
                    block.runs[0].size >= context.body_size * 1.4 and len(block.text) < 200:
                raw[index] = ("Title", Block("heading", runs=block.runs, level=0))
                break


def _check_reader_kept_all_text(pages, model):
    source = "".join(line.text for page in pages for line in page["lines"])
    kept = [model.title, model.keywords, *model.authors, *model.affiliations, *model.references, *model.labels]
    for block in model.abstract + model.body:
        kept.append(block.text)
    alpha = lambda text: sum(ch.isalpha() for ch in text)
    missing = alpha(source) - alpha("".join(kept))
    if missing > 0.02 * max(1, alpha(source)):
        model.warnings.append(f"{missing} letters of the PDF were not placed in the converted document "
                              "(for example text inside figures). Compare the output with the original.")


# ============================================================ maths layout
# Character boxes from PDF text extraction span the font's full ascent and
# descent, not the visible glyph, so every vertical decision below uses
# baselines (Glyph.oy) and font sizes, never box tops and bottoms.
@dataclass
class _Node:
    """A built piece of an expression with a horizontal extent and a baseline."""
    latex: str
    x0: float
    x1: float
    oy: float
    size: float
    char: str = ""                # source glyph, for single glyphs
    roman: bool = False           # upright letters (function names, words)
    big: bool = False             # extensible delimiter / large operator glyph
    top: float = 0.0              # highest baseline inside (for stacked content)
    bottom: float = 0.0           # lowest baseline inside

    @property
    def cx(self):
        return (self.x0 + self.x1) / 2


def math_layout(glyphs, rules) -> str:
    """Rebuild LaTeX for positioned maths glyphs and the horizontal rules among them."""
    glyphs = [g for g in glyphs if g.c.strip()]
    if not glyphs:
        return ""
    nodes = [_glyph_node(g) for g in _join_delimiter_pieces(glyphs)]
    bars = sorted((r for r in rules if r.horizontal), key=lambda r: -(r.x1 - r.x0))
    return _clean(_build(nodes, bars))


def _join_delimiter_pieces(glyphs):
    """A tall | or ‖ is printed as a column of identical pieces: keep one glyph."""
    pieces = sorted((g for g in glyphs if g.c in "|‖" and re.search(r"CMEX|Extension", g.font, re.I)),
                    key=lambda g: (round(g.x0), g.y0))
    drop, joined = set(), []
    for glyph in pieces:
        if id(glyph) in drop:
            continue
        column = [glyph]
        for other in pieces:
            if other is glyph or id(other) in drop or other.c != glyph.c or abs(other.x0 - glyph.x0) > 1:
                continue
            if other.y0 - max(g.y1 for g in column) < 0.3 * glyph.size and other.y0 >= column[-1].y0:
                column.append(other)
        if len(column) > 1:
            drop.update(id(g) for g in column)
            y0, y1 = min(g.y0 for g in column), max(g.y1 for g in column)
            joined.append(Glyph(glyph.c, glyph.x0, y0, glyph.x1, y1, (y0 + y1) / 2 + 0.25 * glyph.size,
                                glyph.size, glyph.font, glyph.flags))
    return [g for g in glyphs if id(g) not in drop] + joined


def _glyph_node(glyph):
    big = bool(re.search(r"CMEX|Extension", glyph.font)) or glyph.c in NARY
    roman = (glyph.c.isascii() and glyph.c.isalpha() and not MATH_FONT.search(glyph.font)
             and not (ITALIC_FONT.search(glyph.font) or glyph.flags & 2))
    return _Node(glyph.c, glyph.x0, glyph.x1, glyph.oy, glyph.size, char=glyph.c, roman=roman, big=big,
                 top=glyph.oy, bottom=glyph.oy)


def _span(nodes):
    return min(n.x0 for n in nodes), max(n.x1 for n in nodes)


def _typical_size(nodes):
    sizes = [n.size for n in nodes if not n.big]
    return max(sizes) if sizes else max(n.size for n in nodes)


def _main_baseline(nodes):
    size = _typical_size(nodes)
    candidates = [n for n in nodes if not n.big and n.size >= 0.85 * size] or nodes
    return Counter(round(n.oy * 2) / 2 for n in candidates).most_common(1)[0][0]


def _composite(latex, members, oy, size):
    x0, x1 = _span(members)
    return _Node(latex, x0, x1, oy, size, top=min(n.top for n in members), bottom=max(n.bottom for n in members))


def _build(nodes, bars):
    if not nodes:
        return ""
    nodes = _attach_accents(nodes)
    nodes, bars = _fractions(nodes, bars)
    nodes, bars = _radicals(nodes, bars)
    nodes = _limits(nodes)
    stacked = _stacked(nodes)
    if stacked is not None:
        return stacked
    return _row_latex(nodes)


def _attach_accents(nodes):
    """An accent glyph drawn over a letter (same or raised baseline) decorates it."""
    accents = [n for n in nodes if n.char in ACCENT_GLYPHS]
    if not accents:
        return nodes
    rest = [n for n in nodes if n not in accents]
    for accent in accents:
        # Extension-font hats are placed from their measured ink, which can sit a
        # little below the letter's baseline estimate: allow a third of the size.
        under = [n for n in rest if n.char and n.char not in ACCENT_GLYPHS and n.x0 - 1 <= accent.cx <= n.x1 + 1
                 and accent.oy <= n.oy + 0.35 * n.size]
        if accent.char == "→":       # an arrow is a vector accent only when raised over a letter
            under = [n for n in under if accent.oy < n.oy - 0.3 * n.size]
        if not under:
            rest.append(accent)
            continue
        target = min(under, key=lambda n: abs(n.cx - accent.cx))
        decorated = _Node(f"\\{ACCENT_GLYPHS[accent.char]}{{{_token(target).strip()}}}", min(target.x0, accent.x0),
                          max(target.x1, accent.x1), target.oy, target.size, top=min(target.top, accent.oy),
                          bottom=target.bottom)
        rest[rest.index(target)] = decorated
    return rest


def _fractions(nodes, bars):
    """A horizontal rule with content directly above and below is a fraction bar."""
    remaining = list(bars)
    for bar in list(bars):
        if bar not in remaining or bar.x1 - bar.x0 < 3:
            continue
        size = _typical_size(nodes)
        within = [n for n in nodes if bar.x0 - 1.5 <= n.cx <= bar.x1 + 1.5]
        above = [n for n in within if n.oy <= bar.y0 - 0.05 * n.size and n.oy >= bar.y0 - 2.8 * size]
        below = [n for n in within if n.oy >= bar.y1 + 0.4 * n.size and n.oy <= bar.y1 + 2.8 * size]
        if not above or not below:
            continue
        inner = [b for b in remaining if b is not bar and bar.x0 - 1 <= b.x0 and b.x1 <= bar.x1 + 1]
        numerator = _build(above, [b for b in inner if b.y0 < bar.y0])
        denominator = _build(below, [b for b in inner if b.y0 > bar.y0])
        members = set(map(id, above + below))
        nodes = [n for n in nodes if id(n) not in members]
        node = _composite(f"\\frac{{{numerator}}}{{{denominator}}}", above + below, bar.y0 + 0.28 * size, size)
        node.x0, node.x1 = min(node.x0, bar.x0), max(node.x1, bar.x1)
        nodes.append(node)
        remaining = [b for b in remaining if b is not bar and b not in inner]
    return nodes, remaining


def _radicals(nodes, bars):
    """A radical sign followed by an overline: everything under the line is the radicand."""
    remaining = list(bars)
    for root in [n for n in nodes if n.char == "√"]:
        cover = next((b for b in remaining if abs(b.x0 - root.x1) < 3 and b.y0 < root.oy), None)
        if cover is None:
            continue
        radicand = [n for n in nodes if n is not root and cover.x0 - 0.5 <= n.cx <= cover.x1 + 0.5
                    and n.oy > cover.y0]
        degree = [n for n in nodes if n is not root and n not in radicand and n.x1 <= root.cx
                  and n.size < 0.9 * root.size and n.oy < root.oy and root.x0 - n.x1 < root.size]
        if not radicand:
            continue
        inner = _build(radicand, [b for b in remaining if b is not cover and cover.x0 - 1 <= b.x0 and b.x1 <= cover.x1 + 1])
        index = _build(degree, []) if degree else ""
        members = set(map(id, radicand + degree + [root]))
        nodes = [n for n in nodes if id(n) not in members]
        latex = f"\\sqrt[{index}]{{{inner}}}" if index else f"\\sqrt{{{inner}}}"
        node = _composite(latex, radicand + degree + [root], _main_baseline(radicand), _typical_size(radicand))
        node.x1 = max(node.x1, cover.x1)
        nodes.append(node)
        remaining.remove(cover)
    return nodes, remaining


LIMIT_WORDS = ("lim", "max", "min", "sup", "inf", "liminf", "limsup", "argmax", "argmin")


def _limits(nodes):
    """Attach stacked limits to big operators (∑, ∏, ∫ ...) and to lim/max/min/sup/inf."""
    size = _typical_size(nodes)
    baseline = _main_baseline(nodes)
    operators = [n for n in nodes if n.char in NARY]
    for word in _roman_words(nodes):
        name = "".join(n.char for n in word)
        if name in LIMIT_WORDS:
            latex = f"\\{name}" if name not in ("argmax", "argmin") else f"\\operatorname*{{arg\\,{name[3:]}}}"
            merged = _composite(latex, word, word[0].oy, word[0].size)
            merged.char = name
            nodes = [n for n in nodes if n not in word] + [merged]
            operators.append(merged)
    for operator in sorted(operators, key=lambda n: n.x0):
        width = operator.x1 - operator.x0
        margin = min(0.5 * max(width, 0.5 * size), 0.6 * size)          # wide "arg max": not its neighbours
        lo, hi = operator.x0 - margin, operator.x1 + margin
        others = [o for o in operators if o is not operator and o in nodes]
        # In a multi-line derivation each operator sits on its own line's baseline.
        line = _local_baseline(operator, nodes, size, baseline)
        candidates = [n for n in nodes if n is not operator and lo <= n.cx <= hi and n.size < 0.92 * size
                      and abs(n.oy - line) < 1.8 * size
                      and not any(abs(o.cx - n.cx) < abs(operator.cx - n.cx) for o in others)]
        upper = [n for n in candidates if n.oy < line - 0.75 * size] if operator.char in NARY else []
        lower = [n for n in candidates if n.oy > line + 0.45 * size]
        # A limit wider than its operator ("θ ∈ Θ" under arg max) continues sideways.
        small = [n for n in nodes if n is not operator and n.size < 0.92 * size]
        upper, lower = _grow_limit(upper, small), _grow_limit(lower, small)
        if not upper and not lower:
            continue
        command = NARY.get(operator.char, operator.latex)
        latex = command
        if lower:
            latex += "_{" + _build(lower, []) + "}"
        if upper:
            latex += "^{" + _build(upper, []) + "}"
        members = set(map(id, upper + lower + [operator]))
        nodes = [n for n in nodes if id(n) not in members]
        node = _composite(latex, upper + lower + [operator], line, size)
        node.char = operator.char if operator.char in NARY else ""
        nodes.append(node)
    return nodes


def _local_baseline(operator, nodes, size, baseline):
    """Baseline of the full-size glyphs beside an operator (its own line of a derivation)."""
    near = [n for n in nodes if n is not operator and not n.big and n.size >= 0.85 * size
            and abs(n.oy - operator.oy) < 0.9 * size and abs(n.cx - operator.cx) < 6 * size]
    if not near:
        return baseline
    return Counter(round(n.oy * 2) / 2 for n in near).most_common(1)[0][0]


def _grow_limit(limit, small):
    """Add small glyphs on the limit's baseline that touch it on either side."""
    if not limit:
        return limit
    limit = list(limit)
    grown = True
    while grown:
        grown = False
        for node in small:
            if node in limit:
                continue
            for member in limit:
                gap = max(node.x0 - member.x1, member.x0 - node.x1)
                if abs(node.oy - member.oy) < 0.35 * member.size and gap < 0.4 * member.size:
                    limit.append(node)
                    grown = True
                    break
    return limit


def _roman_words(nodes):
    """Runs of adjacent upright letters on one baseline (function names, \\mathrm words)."""
    letters = sorted((n for n in nodes if n.roman and len(n.char) == 1), key=lambda n: (round(n.oy), n.x0))
    words, current = [], []
    for node in letters:
        if current and abs(node.oy - current[-1].oy) < 0.5 and node.x0 - current[-1].x1 < 0.25 * node.size:
            current.append(node)
        else:
            if len(current) >= 2:
                words.append(current)
            current = [node]
    if len(current) >= 2:
        words.append(current)
    return words


def _stacked(nodes):
    """Matrices, cases and aligned systems: full-size content stacked on several baselines."""
    size = _typical_size(nodes)
    full = [n for n in nodes if not n.big and n.size >= 0.85 * size]
    stacked_pairs = [(a, b) for a in full for b in full if a is not b and b.oy - a.oy > 0.7 * size
                     and min(a.x1, b.x1) - max(a.x0, b.x0) > 0.2 * min(a.x1 - a.x0, b.x1 - b.x0, size)]
    if not stacked_pairs:
        return None
    region_nodes = {id(n) for pair in stacked_pairs for n in pair}
    region = [n for n in full if id(n) in region_nodes]
    rx0, rx1 = _span(region)
    delimiters = sorted((n for n in nodes if n.char in DELIMITER_LATEX and (n.big or n.char in "{}")), key=lambda n: n.x0)
    left = next((n for n in reversed(delimiters) if n.x1 <= rx0 + 1 and n.char in "([{|‖⟨⌈⌊"), None)
    right = next((n for n in delimiters if n.x0 >= rx1 - 1 and n.char in ")]}|‖⟩⌉⌋" and n is not left), None)
    lo = left.x1 if left else min(n.x0 for n in region)
    hi = right.x0 if right else (1e9 if left else max(n.x1 for n in region))
    if not left and not right:
        lo, hi = -1e9, 1e9
    inside = [n for n in nodes if n is not left and n is not right and lo - 0.5 <= n.cx <= hi + 0.5]
    before = [n for n in nodes if n not in inside and n is not left and n is not right and n.cx < lo]
    after = [n for n in nodes if n not in inside and n is not left and n is not right and n.cx > hi]
    lines = []
    for node in sorted((n for n in inside if n.size >= 0.85 * size), key=lambda n: n.oy):
        if lines and node.oy - lines[-1][-1] < 0.7 * size:
            lines[-1].append(node.oy)
        else:
            lines.append([node.oy])
    baselines = [median(line) for line in lines]
    if len(baselines) < 2:
        return None
    rows = [[] for _ in baselines]
    for node in inside:
        nearest = min(range(len(baselines)), key=lambda i: abs(node.oy - baselines[i]))
        # Small glyphs are scripts of the row whose baseline they sit next to.
        if node.size < 0.85 * size and node.oy < baselines[nearest] and nearest > 0 \
                and abs(node.oy - baselines[nearest]) > 0.6 * size:
            nearest -= 1
        rows[nearest].append(node)
    cells = [_split_cells(row, size) for row in rows if row]
    body = " \\\\ ".join(" & ".join(_build(cell, []) for cell in row_cells) for row_cells in cells)
    if left or right:
        pair = (left.char if left else "", right.char if right else "")
        environment = {("(", ")"): "pmatrix", ("[", "]"): "bmatrix", ("|", "|"): "vmatrix",
                       ("‖", "‖"): "Vmatrix", ("{", "}"): "Bmatrix"}.get(pair)
        if environment:
            core = f"\\begin{{{environment}}} {body} \\end{{{environment}}}"
        elif pair == ("{", ""):
            core = "\\begin{cases} " + " \\\\ ".join(_case_row(row_cells, size) for row_cells in cells) + " \\end{cases}"
        else:
            opening = DELIMITER_LATEX.get(left.char, ".") if left else "."
            closing = DELIMITER_LATEX.get(right.char, ".") if right else "."
            core = f"\\left{opening} \\begin{{matrix}} {body} \\end{{matrix}} \\right{closing}"
        return " ".join(part for part in (_build(before, []), core, _build(after, [])) if part)
    aligned = " \\\\ ".join(_align_row(row_cells) for row_cells in cells)
    return f"\\begin{{aligned}} {aligned} \\end{{aligned}}"


def _case_row(row_cells, size):
    parts = [_build(cell, []) for cell in row_cells]
    return parts[0] + (" & " + " ".join(parts[1:]) if len(parts) > 1 else "")


_RELATION = re.compile(r"(?<![<>!\\])=|\\le\b|\\ge\b|\\neq\b|\\approx\b|\\equiv\b|<|>")


def _align_row(row_cells):
    latex = " ".join(_build(cell, []) for cell in row_cells)
    # Align at the first relation outside any group: "=" inside a limit (t_{=1})
    # or a fraction is not the row's relation, and "&" there is invalid LaTeX.
    depth = 0
    for index, char in enumerate(latex):
        if char == "{" and (index == 0 or latex[index - 1] != "\\"):
            depth += 1
        elif char == "}" and (index == 0 or latex[index - 1] != "\\"):
            depth -= 1
        elif depth == 0 and _RELATION.match(latex, index) and (index == 0 or latex[index - 1] not in "<>!\\"):
            return latex[:index] + "&" + latex[index:]
    return latex


def _split_cells(nodes, size):
    """Split one matrix row into cells at wide horizontal gaps."""
    nodes = sorted(nodes, key=lambda n: n.x0)
    cells, current = [], []
    for index, node in enumerate(nodes):
        gap = node.x0 - max(n.x1 for n in current) if current else 0
        following = nodes[index + 1].x0 - node.x1 if index + 1 < len(nodes) else 0
        # A sign right before its operand ("−sin θ") after a wide gap starts a cell;
        # a binary operator has space on both sides.
        unary = _is_operator(node) and following < 0.3 * size
        if current and (gap > 1.6 * size or (gap > 0.9 * size and (unary or not _is_operator(node))
                                              and not _is_operator(current[-1]))):
            cells.append(current)
            current = []
        current.append(node)
    if current:
        cells.append(current)
    return cells or [[]]


def _is_operator(node):
    return node.char in set("=+-−<>±×·,") or node.char in ("≤", "≥", "≠")


def _has_scripts(token: str) -> bool:
    """Whether a token carries a sub/superscript of its own (outside any group): a
    second one straight after it is a "Double subscript" error."""
    depth = 0
    for ch in token:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif ch in "_^" and depth == 0:
            return True
    return False


def _row_latex(nodes):
    """One line of maths: sub/superscripts from baselines, tokens from glyphs."""
    if not nodes:
        return ""
    size = _typical_size(nodes)
    baseline = _main_baseline(nodes)
    ordered = sorted(nodes, key=lambda n: (n.x0, n.oy))
    opening = sum(1 for n in ordered if n.big and n.char in "([{|‖⟨⌈⌊")
    closing = sum(1 for n in ordered if n.big and n.char in ")]}|‖⟩⌉⌋")
    sized = opening == closing and opening > 0
    out, index = [], 0
    while index < len(ordered):
        node = ordered[index]
        position = _script_position(node, baseline, size)
        if position and out:
            scripts = {"sup": [], "sub": []}
            while index < len(ordered) and _script_position(ordered[index], baseline, size):
                scripts[_script_position(ordered[index], baseline, size)].append(ordered[index])
                index += 1
            if _has_scripts(out[-1]):
                out.append("{}")                            # \sum_{t=1}^{T} already has its limits
            if scripts["sub"]:
                out.append("_{" + _row_latex(scripts["sub"]) + "}")
            if scripts["sup"]:
                out.append("^{" + _row_latex(scripts["sup"]) + "}")
            continue
        count = _consumed(ordered, index)
        token = _token_from(ordered, index, count)
        if sized and node.big and node.char in DELIMITER_LATEX:
            token = ("\\left" if node.char in "([{⟨⌈⌊" or (node.char in "|‖" and index == 0) else "\\right") \
                + DELIMITER_LATEX[node.char]
        out.append(token)
        index += count
    return "".join(_space_tokens(out))


def _script_position(node, baseline, size):
    if node.size >= 0.92 * size or (node.big and node.char in DELIMITER_LATEX):
        return None
    if node.oy < baseline - 0.18 * size:
        return "sup"
    if node.oy > baseline + 0.08 * size:
        return "sub"
    return None


def _consumed(ordered, index):
    node = ordered[index]
    if not (node.roman and len(node.char) == 1):
        return 1
    count = 1
    while (index + count < len(ordered) and ordered[index + count].roman and len(ordered[index + count].char) == 1
           and ordered[index + count].x0 - ordered[index + count - 1].x1 < 0.25 * node.size
           and abs(ordered[index + count].oy - node.oy) < 0.5):
        count += 1
    return count


def _token_from(ordered, index, count):
    if count > 1:
        word = "".join(n.char for n in ordered[index:index + count])
        if word in FUNCTIONS:
            return f"\\{word} "
        if word.isupper() and len(word) <= 4:
            return f"\\mathrm{{{word}}}"                            # acronyms, units
        first, last = ordered[index], ordered[index + count - 1]
        gap = 0.15 * first.size
        before = "\\ " if index > 0 and first.x0 - ordered[index - 1].x1 > gap else ""
        after = "\\ " if index + count < len(ordered) and ordered[index + count].x0 - last.x1 > gap else ""
        return f"{before}\\text{{{word}}}{after}"                    # words inside maths: "if", "otherwise"
    return _token(ordered[index])


EXTRA_SYMBOLS = {"⊤": r"\top ", "⊥": r"\perp ", "ϕ": r"\phi ", "φ": r"\varphi ", "ϵ": r"\epsilon ",
                 "ε": r"\varepsilon ", "ϑ": r"\vartheta ", "ϱ": r"\varrho ", "ς": r"\varsigma ",
                 "ϖ": r"\varpi ", "‖": r"\| ", "∥": r"\| ", "∣": r"\mid ", "ℓ": r"\ell ", "ℏ": r"\hbar ",
                 "†": r"\dagger ", "⋆": r"\star ", "∘": r"\circ ", "∅": r"\emptyset ", "ℝ": r"\mathbb{R}",
                 "ℕ": r"\mathbb{N}", "ℤ": r"\mathbb{Z}", "ℚ": r"\mathbb{Q}", "ℂ": r"\mathbb{C}"}


def _token(node):
    if not node.char or len(node.char) > 1:
        return node.latex
    char = node.char
    if char in EXTRA_SYMBOLS:
        return EXTRA_SYMBOLS[char]
    if char in NARY:
        if node.latex.startswith(NARY[char]) and node.latex != NARY[char]:
            return node.latex + " "                                 # operator with its limits
        return NARY[char] + " "
    if char in SYMBOLS:
        value = SYMBOLS[char]
        return value + (" " if value.startswith("\\") else "")
    if char in LATEX_SPECIAL:
        return LATEX_SPECIAL[char]
    if not char.isascii() and unicodedata.category(char).startswith("L"):
        return _greek(char)
    if char in ("∗",):
        return "*"
    if node.roman and char.isalpha():
        return f"\\mathrm{{{char}}}"
    return char


def _space_tokens(tokens):
    out = []
    for token in tokens:
        if out and re.search(r"\\[A-Za-z]+$", out[-1]) and re.match(r"[A-Za-z]", token):
            out.append(" ")
        out.append(token)
    return out


def _clean(latex):
    latex = re.sub(r"\s+", " ", latex).strip()
    latex = re.sub(r"\{ +", "{", latex)
    latex = re.sub(r"(?<!\\) +\}", "}", latex)
    return latex
