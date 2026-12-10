"""Read a .docx file into an ordered, structured document model.

The model keeps exactly what the source contains, in reading order. It is the
ground truth for conversion: the content checks in ``graders`` are built from it,
so no language model is involved in deciding what the output must contain.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from lxml import etree

from src.latex.math import omml_to_latex, omml_to_text  # noqa: F401  (omml_to_text re-exported)

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
    "v": "urn:schemas-microsoft-com:vml",
}
W = "{%s}" % NS["w"]

SUPPORTED_IMAGE_TYPES = {"png", "jpg", "jpeg", "pdf"}
REFERENCE_HEADINGS = {"references", "reference", "bibliography", "works cited"}
_ABSTRACT_INLINE = re.compile(r"^\s*abstract\s*[—–\-:.]\s*", re.IGNORECASE)
_KEYWORDS_INLINE = re.compile(r"^\s*(index terms|keywords|key words)\s*[—–\-:.]\s*", re.IGNORECASE)
_HEADING_NUMBER = re.compile(r"^\s*(?:\d+(?:\.\d+)*\.?|[IVXLC]+\.|[A-Z]\.)\s+(?=\S)")
_REFERENCE_NUMBER = re.compile(r"^\s*(?:\[\d+\]|\d+\.)\s*")
_MONO_FONT = re.compile(r"courier|consolas|mono|menlo|monaco|typewriter|lucida console", re.IGNORECASE)
MAX_ABSTRACT_WORDS = 400
_AFFILIATION_HINT = re.compile(
    r"\b(universit\w*|department|dept\.|institut\w*|laborator\w*|lab|college|school|faculty|"
    r"cent(?:er|re)|inc\.|ltd\.?|corporation)\b|@", re.IGNORECASE)


@dataclass
class Run:
    text: str
    bold: bool = False
    italic: bool = False
    superscript: bool = False
    subscript: bool = False
    mono: bool = False          # typewriter font (Courier, Consolas, ...)
    size: float | None = None   # font size in points, when the document states it
    latex: str | None = None    # an inline equation: its exact LaTeX (text holds the linear form)
    note: list | None = None    # a footnote at this point: its runs (text holds the footnote's plain text)

    @property
    def math(self) -> bool:
        return self.latex is not None


@dataclass
class Block:
    """One unit of content. ``kind`` is heading, paragraph, list_item, table,
    figure, caption, equation, quote or code."""

    kind: str
    runs: list[Run] = field(default_factory=list)
    level: int = 0                 # heading level, or list nesting level
    ordered: bool = False          # list items only
    rows: list[list[str]] = field(default_factory=list)  # tables only
    spans: list[list[int]] = field(default_factory=list)  # tables: columns each cell covers (merged cells)
    image: str | None = None       # figures: path relative to the output folder
    math: str | None = None        # equations: linear text of the Word equation
    latex: str | None = None       # equations: exact LaTeX translation of the Word equation
    numbered: bool = False         # inferred headings: had a "2.1"-style number
    width: float | None = None     # figures read from a PDF: share of the column/text width they used
    details: list[str] = field(default_factory=list)  # author cards: affiliation/e-mail lines under the name

    @property
    def text(self) -> str:
        if self.kind == "table":
            return " ".join(cell for row in self.rows for cell in row)
        if self.kind == "equation":
            return self.math or ""
        if self.kind == "code":
            return "".join(run.text for run in self.runs).rstrip()   # indentation is meaningful
        return "".join(run.text for run in self.runs).strip()


@dataclass
class Image:
    name: str      # e.g. images/image1.png
    data: bytes


@dataclass
class DocumentModel:
    title: str = ""
    authors: list[str] = field(default_factory=list)
    affiliations: list[str] = field(default_factory=list)
    author_blocks: list[Block] = field(default_factory=list)       # formatted author lines
    affiliation_blocks: list[Block] = field(default_factory=list)  # formatted affiliation lines
    author_details: list[list[str]] = field(default_factory=list)  # per author (grids of author cards)
    abstract: list[Block] = field(default_factory=list)
    keywords: str = ""
    body: list[Block] = field(default_factory=list)
    references: list[str] = field(default_factory=list)
    images: list[Image] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)   # "Abstract", "References"...: the template prints its own


def strip_heading_number(text: str) -> str:
    """'2.1 Method' -> 'Method'; LaTeX numbers sections itself."""
    return _HEADING_NUMBER.sub("", text, count=1).strip()


def read_docx(path, authors=None) -> DocumentModel:
    """Parse ``path`` into a DocumentModel. ``authors`` overrides author detection."""
    import docx  # imported lazily so the rest of SkillForge works without python-docx

    document = docx.Document(str(path))
    model = DocumentModel()
    numbering = _numbering_formats(document)
    raw: list[tuple[str, Block]] = []   # (style name, block) in reading order

    for element in document.element.body.iterchildren():
        if element.tag == W + "p":
            raw.extend(_paragraph_blocks(element, document, numbering, model))
        elif element.tag == W + "tbl":
            rows, spans = _table_rows(element)
            if rows:
                raw.append(("Table", Block("table", rows=rows, spans=spans)))

    if not any(block.kind == "heading" for _, block in raw):
        raw = _reflow_unstyled(raw, model)
    raw = _merge_code_lines(raw)
    _assign_front_matter(raw, model, document)
    _check_reader_kept_all_text(document, model)
    if authors:
        model.authors = [a.strip() for a in authors if a.strip()]
        model.author_blocks = []            # supplied names replace the document's lines
    return model


# ---------------------------------------------------------------- paragraphs

def _paragraph_blocks(p, document, numbering, model):
    style = _style_name(p, document)
    lower = style.lower()
    blocks = []

    runs = _runs(p)
    has_text = any(not run.math and run.text.strip() for run in runs)
    # A Word equation on its own line is displayed; one inside a sentence stays inline.
    for omath in _xpath(p, "./m:oMathPara"):
        blocks.append(("Equation", _equation_block(omath)))
    if not has_text:
        blocks.extend(("Equation", Block("equation", math=run.text.strip(), latex=run.latex))
                      for run in runs if run.math and run.text.strip())
        runs = []
    blocks = [item for item in blocks if item[1].math]

    for embed in _xpath(p, ".//a:blip/@r:embed"):
        image = _save_image(document, embed, model)
        if image:
            blocks.append(("Figure", Block("figure", image=image)))

    if not has_text:
        return blocks

    if lower == "title":
        kind_block = Block("heading", runs=runs, level=0)  # level 0 = document title
    elif lower.startswith("heading") or lower.startswith("heading "):
        level = _heading_level(style)
        kind_block = Block("heading", runs=runs, level=level)
    elif lower == "caption":
        kind_block = Block("caption", runs=runs)
    elif all(run.mono for run in runs if run.text.strip()):
        kind_block = Block("code", runs=[Run("".join(run.text for run in runs).rstrip(), mono=True)])
    elif "quote" in lower:
        kind_block = Block("quote", runs=runs)
    else:
        num = _xpath(p, "./w:pPr/w:numPr")
        if num or lower.startswith("list"):
            ilvl = _int_attr(num[0], "w:ilvl/@w:val") if num else 0
            num_id = _int_attr(num[0], "w:numId/@w:val") if num else None
            ordered = numbering.get((num_id, ilvl), "number" in lower) if num else "number" in lower
            kind_block = Block("list_item", runs=runs, level=ilvl, ordered=ordered)
        else:
            kind_block = Block("paragraph", runs=runs)
    return [(style, kind_block)] + blocks


def _runs(p) -> list[Run]:
    runs: list[Run] = []
    for r in _xpath(p, "./w:r | ./w:hyperlink/w:r | ./w:ins/w:r | ./w:smartTag/w:r | ./m:oMath"):
        if r.tag == "{%s}oMath" % NS["m"]:
            linear = omml_to_text(r).strip()
            if linear:
                runs.append(Run(linear, latex=omml_to_latex(r).strip()))
            continue
        text = ""
        for child in r.iterchildren():
            if child.tag == W + "t":
                text += child.text or ""
            elif child.tag == W + "tab":
                text += " "
            elif child.tag in (W + "br", W + "cr"):
                text += " "
        if not text:
            continue
        props = _first(r, "./w:rPr")
        vert = _first(r, "./w:rPr/w:vertAlign/@w:val")
        font = _first(r, "./w:rPr/w:rFonts/@w:ascii") or _first(r, "./w:rPr/w:rFonts/@w:hAnsi") or ""
        half_points = _first(r, "./w:rPr/w:sz/@w:val")
        run = Run(
            text=text,
            bold=_on(props, "w:b"),
            italic=_on(props, "w:i"),
            superscript=vert == "superscript",
            subscript=vert == "subscript",
            mono=bool(_MONO_FONT.search(font)),
            size=int(half_points) / 2 if half_points and half_points.isdigit() else None,
        )
        previous = runs[-1] if runs and not runs[-1].math else None
        if previous and (previous.bold, previous.italic, previous.superscript, previous.subscript, previous.mono,
                         previous.size) == (run.bold, run.italic, run.superscript, run.subscript, run.mono, run.size):
            previous.text += run.text
        else:
            runs.append(run)
    return runs


def _on(props, tag):
    if props is None:
        return False
    found = _first(props, f"./{tag}")
    if found is None:
        return False
    val = found.get(W + "val")
    return val not in ("0", "false", "off")


def _heading_level(style: str) -> int:
    match = re.search(r"(\d+)", style)
    return max(1, int(match.group(1))) if match else 1


def _style_name(p, document) -> str:
    style_id = _first(p, "./w:pPr/w:pStyle/@w:val")
    if not style_id:
        return "Normal"
    try:
        for style in document.styles:
            if style.style_id == style_id:
                return style.name or style_id
    except Exception:  # pragma: no cover - malformed styles part
        pass
    return style_id


def _numbering_formats(document):
    """Map (numId, level) -> True when that list level is numbered, False for bullets."""
    try:
        root = document.part.numbering_part.element
    except Exception:
        return {}
    abstract_formats = {}
    for abstract in _xpath(root, "./w:abstractNum"):
        aid = abstract.get(W + "abstractNumId")
        for lvl in _xpath(abstract, "./w:lvl"):
            fmt = _first(lvl, "./w:numFmt/@w:val") or "decimal"
            abstract_formats[(aid, int(lvl.get(W + "ilvl", "0")))] = fmt != "bullet"
    result = {}
    for num in _xpath(root, "./w:num"):
        num_id = int(num.get(W + "numId"))
        aid = _first(num, "./w:abstractNumId/@w:val")
        for (a, level), ordered in abstract_formats.items():
            if a == aid:
                result[(num_id, level)] = ordered
    return result


def _equation_block(omath):
    return Block("equation", math=omml_to_text(omath).strip(), latex=omml_to_latex(omath).strip())


# -------------------------------------------------------------------- tables

def _table_rows(tbl):
    """(rows, spans): each row's cell texts and how many grid columns each cell covers."""
    rows, spans = [], []
    for tr in _xpath(tbl, "./w:tr"):
        cells, widths = [], []
        for tc in _xpath(tr, "./w:tc"):
            span = _int_attr(tc, "./w:tcPr/w:gridSpan/@w:val") or 1
            if _first(tc, "./w:tcPr/w:vMerge") is not None and _first(tc, "./w:tcPr/w:vMerge/@w:val") != "restart":
                cells.append("")  # continuation of a vertically merged cell
                widths.append(span)
                continue
            text = " ".join(
                "".join(_xpath(p, ".//w:t/text()")).strip() for p in _xpath(tc, "./w:p")
            ).strip()
            cells.append(re.sub(r"\s+", " ", text))
            widths.append(span)
        if any(cells):
            rows.append(cells)
            spans.append(widths)
    return rows, spans


# -------------------------------------------------------------------- images

def _save_image(document, rel_id, model):
    try:
        part = document.part.related_parts[rel_id]
    except KeyError:
        return None
    ext = Path(part.partname).suffix.lstrip(".").lower()
    if ext not in SUPPORTED_IMAGE_TYPES:
        model.warnings.append(f"Skipped an image in an unsupported format (.{ext}); convert it to PNG to include it.")
        return None
    name = f"images/image{len(model.images) + 1}.{ext}"
    model.images.append(Image(name=name, data=part.blob))
    return name


# -------------------------------------------------------------- front matter

def _assign_front_matter(raw, model, document):
    """Pull title, authors, abstract, keywords and references out of the body."""
    body: list[Block] = []
    in_abstract = False
    in_references = False
    numbered_references = False
    seen_heading = False

    for style, block in raw:
        lower = style.lower()
        text = block.text

        if block.kind == "heading" and block.level == 0:
            if not model.title:
                model.title = text
                continue
            block.level = 1
        if "affiliation" in lower:
            model.affiliations.append(text)
            model.affiliation_blocks.append(block)
            continue
        if "author" in lower and _AFFILIATION_HINT.search(text):
            model.affiliations.append(text)        # an author-styled affiliation line
            model.affiliation_blocks.append(block)
            continue
        if style == "AuthorCard":                  # name with its own affiliation lines (PDF grids)
            model.authors.append(text)
            model.author_blocks.append(block)
            model.author_details.append(list(block.details))
            continue
        if "author" in lower:
            model.authors.append(text)
            model.author_blocks.append(block)
            continue

        if block.kind == "heading":
            seen_heading = True
            name = strip_heading_number(text).lower().strip(" :.")
            in_abstract = name == "abstract"
            in_references = name in REFERENCE_HEADINGS
            if in_abstract or in_references:
                model.labels.append(text)
                continue
            block.runs = _strip_runs_prefix(block.runs, _HEADING_NUMBER)

        if block.kind in ("paragraph", "list_item"):
            if _KEYWORDS_INLINE.match(text):
                model.labels.append(_KEYWORDS_INLINE.match(text).group(0))
                model.keywords = _KEYWORDS_INLINE.sub("", text, count=1).strip()
                in_abstract = False      # keywords always close the abstract
                continue
            if not seen_heading and not model.abstract and _ABSTRACT_INLINE.match(text):
                model.labels.append(_ABSTRACT_INLINE.match(text).group(0))
                block.runs = _strip_runs_prefix(block.runs, _ABSTRACT_INLINE)
                block.kind = "paragraph"
                model.abstract.append(block)
                in_abstract = True
                continue

        if in_references and block.kind in ("paragraph", "list_item"):
            starts_entry = _REFERENCE_NUMBER.match(text) is not None
            if not model.references:
                numbered_references = starts_entry
            if numbered_references and not starts_entry and model.references:
                model.references[-1] += " " + text.strip()   # wrapped line of the previous entry
                continue
            reference = _REFERENCE_NUMBER.sub("", text, count=1).strip()
            if reference:
                model.references.append(reference)
            continue
        if in_abstract and block.kind == "paragraph" and _word_count(model.abstract) < MAX_ABSTRACT_WORDS:
            model.abstract.append(block)
            continue
        in_abstract = False
        body.append(block)

    if not model.title:
        model.title = (document.core_properties.title or "").strip() or "Untitled document"
    # The file's metadata author is often the template's or last editor's name,
    # so it is never used as the paper's author.
    model.body = body


def _check_reader_kept_all_text(document, model):
    """Safety net for the reader itself: every letter in the Word file must end up
    somewhere in the model (page numbers and bullet glyphs are digits/symbols)."""
    source = "".join(_xpath(document.element.body, ".//w:t/text() | .//m:t/text()"))
    squeeze = lambda text: "".join(text.split()).lower()
    # The title may be a placeholder or come from file metadata; count it only if it is document text.
    title = model.title if squeeze(model.title) in squeeze(source) else ""
    kept = [title, model.keywords, *model.authors, *model.affiliations, *model.references, *model.labels]
    kept += [b.text for b in model.abstract + model.body]
    def alpha(text):
        return sorted(ch for ch in text.lower() if ch.isalpha())
    missing = len(alpha(source)) - len(alpha("".join(kept)))
    if missing > 0:
        model.warnings.append(f"{missing} letters of the Word file were not placed in the converted "
                              "document (for example text in text boxes or shapes). Compare the PDF with the original.")


def _merge_code_lines(raw):
    """Consecutive code paragraphs form one code block."""
    merged = []
    for style, block in raw:
        if block.kind == "code" and merged and merged[-1][1].kind == "code":
            merged[-1][1].runs.append(Run("\n" + block.text, mono=True))
            continue
        merged.append((style, block))
    return merged


def _word_count(blocks):
    return sum(len(block.text.split()) for block in blocks)


# ------------------------------------------------- documents without styles

_BULLET_CHARS = "\u2022\u25aa\u25cf\u25e6\u00b7\u2023\u2043\uf0b7\uf0a7\uf076\uf0d8\uf0fc\uf0a8"
_LEADING_BULLET = re.compile(r"^\s*[%s]\s*" % _BULLET_CHARS)
_PRIVATE_USE = re.compile("[\ue000-\uf8ff]")       # symbol-font glyphs with no Unicode meaning
_SENTENCE_END = re.compile(r"[.!?:;][\"'\u201d\u2019)\]]*$")
_NEW_ITEM = re.compile(r"^(?:[*\u2020\u2021]|\[\d+\]|\d+\.?\s+[A-Z(])")
_NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+\S")
MAX_HEADING_WORDS = 15
MAX_WRAPPED_LINE = 140      # characters; real paragraphs are usually much longer


def _reflow_unstyled(raw, model):
    """Recover structure from a document that uses no heading styles.

    Such files are common after PDF-to-Word conversion: every visual line is a
    separate paragraph and headings are only bold text. General rules, no
    document-specific text:
      * a short, entirely bold line that does not end like a sentence is a heading
        ("2.1 Method" -> level 2); leading unnumbered bold lines form the title;
      * lines between the title and the abstract/first heading are the author block
        (first line: names, later lines: affiliations);
      * bullet glyphs start list items; lines that are only a page number are dropped;
      * consecutive lines are joined into paragraphs unless the previous line is a
        short line ending a sentence, or the next line starts a footnote/numbered item
        or a bold run-in heading (only when most paragraphs look like wrapped lines);
        consecutive code lines form one code block.
    """
    model.warnings.append(
        "The document uses no Word heading styles, so headings and paragraphs were inferred "
        "from bold text and line layout. Check the structure in the PDF."
    )
    items = []
    pending_bullet = False
    page_numbers: set[int] = set()
    for style, block in raw:
        if block.kind in ("paragraph", "code"):
            bullet = _LEADING_BULLET.match(block.text) is not None
            for run in block.runs:
                run.text = _PRIVATE_USE.sub("", run.text)
            block.runs = [run for run in _strip_runs_prefix(block.runs, _LEADING_BULLET) if run.text]
            text = block.text
            if not text:
                pending_bullet = pending_bullet or bullet
                continue
            if re.fullmatch(r"\d{1,4}", text):
                page_numbers.add(int(text))
                continue                                  # page number
            if bullet or pending_bullet:
                block.kind, block.level, block.ordered = "list_item", 0, False
                pending_bullet = False
            elif block.kind == "paragraph" and _looks_like_heading(block):
                block.kind = "heading"
                numbered = _NUMBERED.match(text)
                block.level = min(numbered.group(1).count(".") + 1, 4) if numbered else 1
                block.numbered = bool(numbered)
        else:
            pending_bullet = False
        items.append((style, block))

    kinds = [block.kind for _, block in items]
    for index, (_, block) in enumerate(items):
        isolated = "code" not in kinds[max(index - 1, 0):index] + kinds[index + 1:index + 2]
        if block.kind == "code" and isolated and not any(ch.isspace() for ch in block.text):
            block.kind = "paragraph"   # a lone URL, e-mail or identifier in a typewriter font
    items = _take_title_and_authors(items)
    return _join_lines(items, page_numbers)


def _looks_like_heading(block):
    text = block.text
    words = text.split()
    return (
        all(run.bold for run in block.runs if run.text.strip())
        and 0 < len(words) <= MAX_HEADING_WORDS
        and any(ch.isalpha() for ch in text)
        and not text.rstrip().endswith((".", ",", ";"))
    )


def _take_title_and_authors(items):
    """Leading unnumbered bold lines become the title; then the author block."""
    title_lines, index = [], 0
    while index < len(items):
        block = items[index][1]
        if block.kind == "heading" and not getattr(block, "numbered", False):
            title_lines.append(block.text)
            index += 1
        else:
            break
    if not title_lines:
        return items
    result = [("Title", Block("heading", runs=[Run(" ".join(title_lines))], level=0))]
    author_lines = []
    while index < len(items):
        style, block = items[index]
        text = block.text
        if block.kind == "heading" or _ABSTRACT_INLINE.match(text) or _KEYWORDS_INLINE.match(text):
            break
        if len(text.split()) > 40:                 # a real paragraph: no author block
            author_lines = []
            break
        author_lines.append(text)
        index += 1
    if author_lines:
        first = len(title_lines)
        for offset, (_, block) in enumerate(items[first:index]):
            block.kind = "paragraph"
            result.append(("Author" if offset == 0 else "Affiliation", block))
        return result + items[index:]
    return result + items[len(title_lines):]


def _hard_wrapped(lengths):
    """True when paragraphs look like visual lines: short and of similar length."""
    if len(lengths) < 5:
        return False
    full_line = lengths[int(len(lengths) * 0.75)]
    near_full = sum(1 for n in lengths if n >= 0.7 * full_line) / len(lengths)
    return full_line <= MAX_WRAPPED_LINE and near_full >= 0.4


def _join_lines(items, page_numbers=frozenset()):
    lengths = sorted(len(b.text) for _, b in items if b.kind in ("paragraph", "list_item"))
    full_line = lengths[int(len(lengths) * 0.75)] if lengths else 80
    wrapped = _hard_wrapped(lengths)
    joined = []
    last_line = {}            # id(paragraph) -> length of its last visual line
    last_size = {}            # id(paragraph) -> font size of its last visual line
    for style, block in items:
        previous = joined[-1][1] if joined else None
        if previous is not None and style not in ("Author", "Affiliation", "Title"):
            if block.kind == "code" and previous.kind == "code":
                previous.runs[-1].text += "\n" + block.text
                continue
            if wrapped and block.kind == "paragraph" and previous.kind in ("paragraph", "list_item") \
                    and joined[-1][0] not in ("Author", "Affiliation", "Title") \
                    and _same_size(last_size.get(id(previous), _font_size(previous)), _font_size(block)) \
                    and _continues(previous, block, last_line.get(id(previous), len(previous.text)), full_line):
                glue = "" if previous.text.endswith(("-", "/")) else " "
                if _strip_glued_page_number(previous, block, page_numbers):
                    glue = ""                             # "pub6" + "lished" -> "published"
                previous.runs = previous.runs + [Run(glue)] + block.runs
                last_line[id(previous)] = len(block.text)
                last_size[id(previous)] = _font_size(block)
                continue
        joined.append((style, block))
    return joined


def _strip_glued_page_number(previous, block, page_numbers):
    """PDF conversion can put the page number where a hyphenated word was split
    ("pub6" / "lished"). Remove it only when it fits the page numbers that appear on
    their own lines (e.g. 6 between 5 and 7) and the next line continues the word."""
    match = re.search(r"[A-Za-z]{2,}(\d{1,4})$", previous.text)
    if not match or not block.text[:1].islower():
        return False
    number = int(match.group(1))
    if number in page_numbers or not ({number - 1, number + 1} & set(page_numbers)):
        return False
    last = next(run for run in reversed(previous.runs) if run.text.strip())
    if not last.text.rstrip().endswith(match.group(1)):
        return False
    last.text = last.text.rstrip()[:-len(match.group(1))]
    return True


def _font_size(block):
    """Font size covering most of the block's characters, or None if unstated."""
    weights = {}
    for run in block.runs:
        if run.text.strip():
            weights[run.size] = weights.get(run.size, 0) + len(run.text)
    return max(weights, key=weights.get) if weights else None


def _same_size(a, b):
    """Lines in a different font size (captions, footnotes, figure labels) start a new block."""
    return a is None or b is None or abs(a - b) <= 0.5


def _continues(previous, block, previous_line, full_line):
    """Is ``block`` a wrapped continuation of ``previous`` (whose last line is ``previous_line`` long)?"""
    text, before = block.text, previous.text
    first = next((run for run in block.runs if run.text.strip()), None)
    run_in_heading = first is not None and first.bold and not all(r.bold for r in block.runs if r.text.strip())
    if (run_in_heading or _NEW_ITEM.match(text) or _LEADING_BULLET.match(text)
            or _KEYWORDS_INLINE.match(text) or _ABSTRACT_INLINE.match(text)):
        return False
    if not _SENTENCE_END.search(before):
        return True                                   # the sentence is not finished yet
    if text[:1].islower():
        return True
    return previous_line >= 0.85 * full_line          # a full line: the paragraph goes on


def _strip_runs_prefix(runs, pattern):
    """Remove a matched prefix (e.g. 'Abstract—') from the start of a run list."""
    full = "".join(r.text for r in runs)
    match = pattern.match(full)
    if not match:
        return runs
    remove = match.end()
    result = []
    for run in runs:
        if remove >= len(run.text):
            remove -= len(run.text)
            continue
        result.append(Run(run.text[remove:], run.bold, run.italic, run.superscript, run.subscript, run.mono,
                          run.size, run.latex))
        remove = 0
    return result


# ------------------------------------------------------------------- helpers

def _xpath(element, expr):
    return etree.XPath(expr, namespaces=NS)(element)


def _first(element, expr):
    found = _xpath(element, expr)
    return found[0] if found else None


def _int_attr(element, expr):
    value = _first(element, expr)
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0
