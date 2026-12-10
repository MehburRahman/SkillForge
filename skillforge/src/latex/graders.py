"""Deterministic graders for document-to-LaTeX conversion.

These mirror SkillForge's code graders:

* runtime grader   -> does the LaTeX compile?            (compiler.py)
* functional grader-> is every piece of source text in the PDF, in order,
                      and is no unexpected text added?   (check_content)
* constraint grader-> structure and format rules         (check_structure)

The expected content comes from the source document itself, so no model is
trusted to decide what a correct conversion contains.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum

from src.latex.math import FUNCTIONS

EXTRA_TOKEN_FAIL_RATIO = 0.02
FLOATING_KINDS = {"table cell", "caption", "footnote"}   # placed by LaTeX, not in reading order
ORDER_MIN_LETTERS = 20            # only distinctive text is used to check order
# "Table 1:", "Fig. 2.", "Figure 3 -": LaTeX numbers floats itself, so the label is optional.
CAPTION_LABEL = re.compile(r"^\s*(?:table|fig\.?|figure|algorithm)\s*[\dIVXLC]+\s*[:.\-—–]?\s*", re.IGNORECASE)
_TEMPLATE_WORDS = {
    "abstract", "references", "index", "terms", "keywords", "fig", "figure", "table",
    "contents", "and", "the",
}


class ConversionFailure(str, Enum):
    LATEX_COMPILE_ERROR = "LATEX_COMPILE_ERROR"
    MISSING_CONTENT = "MISSING_CONTENT"
    HALLUCINATED_CONTENT = "HALLUCINATED_CONTENT"
    OUT_OF_ORDER = "OUT_OF_ORDER"
    FORMAT_VIOLATION = "FORMAT_VIOLATION"
    TABLE_STRUCTURE = "TABLE_STRUCTURE"
    FIGURE_MISSING = "FIGURE_MISSING"
    EQUATION_MISMATCH = "EQUATION_MISMATCH"


@dataclass
class ContentUnit:
    """A piece of source text that must appear in the output."""
    chunk: int | None          # None = front matter / references (template-rendered)
    kind: str
    text: str
    marker: str = ""           # a footnote's printed mark ("2"), just before its text in the PDF

    @property
    def key(self) -> str:
        return letters(self.text)


@dataclass
class Issue:
    category: ConversionFailure
    message: str
    chunk: int | None = None
    hard: bool = True


@dataclass
class Grade:
    verdict: str                      # PASS, FAIL or REVIEW
    compiled: bool
    coverage: float                   # share of content units found in the PDF
    extra_ratio: float
    issues: list[Issue] = field(default_factory=list)

    def issues_for(self, chunk: int) -> list[Issue]:
        return [issue for issue in self.issues if issue.chunk == chunk]

    @property
    def failing_chunks(self) -> set[int]:
        return {i.chunk for i in self.issues if i.chunk is not None and i.hard}

    @property
    def categories(self) -> list[str]:
        return sorted({i.category.value for i in self.issues})

    def rank(self):
        """Higher is better; used to keep the best attempt."""
        hard = sum(1 for i in self.issues if i.hard)
        return (self.verdict == "PASS", self.compiled, round(self.coverage, 4), -hard, -self.extra_ratio)


# ------------------------------------------------------------------- content

MEANINGFUL_SYMBOLS = set("*%&$#@+=")   # symbols that carry meaning and extract reliably from PDFs


def letters(text: str) -> str:
    """Lowercase letters, digits and a few meaningful symbols: robust to fonts,
    hyphenation, spacing and case, but a lost "%", "+" or "*" still shows up."""
    text = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in text.lower()
                   if (ch.isalnum() or ch in MEANINGFUL_SYMBOLS) and not unicodedata.combining(ch))


def words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text)
    # Accents printed on their own (the hat of \hat{v} reads "ˆv") are not letters of a word.
    text = "".join(" " if unicodedata.category(ch) in ("Lm", "Sk") else ch for ch in text)
    text = re.sub(r"-\s*\n\s*", "", text)          # join words hyphenated at line ends
    return [w for w in re.findall(r"[^\W_]+", text.lower()) if len(w) >= 3]


def content_units(model, chunks) -> list[ContentUnit]:
    units: list[ContentUnit] = []

    def add(chunk, kind, text, marker=""):
        if len(letters(text)) >= 3:
            units.append(ContentUnit(chunk, kind, text, marker))

    notes = 0
    add(None, "title", model.title)
    for line in [*model.authors, *model.affiliations,
                 *(line for card in getattr(model, "author_details", []) for line in card)]:
        add(None, "author line", line)
    for block in model.abstract:
        add(None, "abstract", block.text)
    if model.keywords:
        add(None, "keywords", model.keywords)
    for chunk in chunks:
        for block in chunk.blocks:
            if block.kind == "table":
                for row in block.rows:
                    for cell in row:
                        add(chunk.index, "table cell", cell)
            elif block.kind in ("equation", "figure"):
                continue  # rendered math/graphics cannot be compared as text
            elif block.kind == "code":
                for line in block.text.split("\n"):
                    add(chunk.index, "code line", line)
            elif block.kind == "caption" and not any(getattr(run, "latex", None) is not None for run in block.runs):
                add(chunk.index, "caption", CAPTION_LABEL.sub("", block.text, count=1))
            elif any(getattr(run, "latex", None) is not None or getattr(run, "note", None) is not None
                     for run in block.runs):
                # Text around inline equations and footnotes; equations are checked term by
                # term, and a footnote's text is printed at the foot of the page.
                segment = ""
                for run in block.runs + [None]:
                    if run is None or getattr(run, "latex", None) is not None or getattr(run, "note", None) is not None:
                        if block.kind == "caption":
                            segment = CAPTION_LABEL.sub("", segment, count=1)
                        add(chunk.index, block.kind.replace("_", " "), segment)
                        segment = ""
                        if run is not None and getattr(run, "note", None) is not None:
                            piece = ""                              # the footnote's text around its maths
                            notes += 1                              # LaTeX numbers footnotes 1, 2, 3...
                            marker = str(notes)                     # printed before the first piece only
                            for note in run.note + [None]:
                                if note is None or getattr(note, "latex", None) is not None:
                                    add(chunk.index, "footnote", piece, marker)
                                    piece, marker = "", ""
                                else:
                                    piece += note.text
                    else:
                        segment += run.text
            else:
                add(chunk.index, block.kind.replace("_", " "), block.text)
    for reference in model.references:
        add(None, "reference", reference)
    return units


def pdf_text(pdf: bytes) -> str:
    import pymupdf

    with pymupdf.open(stream=pdf, filetype="pdf") as document:
        pages = []
        for page in document:
            lines = page.get_text().splitlines()
            # Drop the page number only: a first or last line equal to this page's number.
            # Any other number-only line is content (e.g. a table cell).
            number = str(page.number + 1)
            if lines and lines[-1].strip() == number:
                lines.pop()
            elif lines and lines[0].strip() == number:
                lines.pop(0)
            pages.append("\n".join(lines))
    return "\n".join(pages)


def check_content(units, text) -> tuple[float, list[Issue]]:
    """Find every unit in the PDF text, in order. Returns (coverage, issues)."""
    stream = letters(text)
    issues: list[Issue] = []
    found = 0
    position = 0
    # Footnotes print at the foot of the page, possibly inside a paragraph that
    # continues on the next column: find them first, then take them out of the stream.
    located = set()
    for index, unit in enumerate(units):
        # Only footnote text long enough to be unique is cut out; a short piece (between
        # two bits of maths) is checked for presence below, like any floating text.
        if unit.kind == "footnote" and len(unit.key) >= ORDER_MIN_LETTERS and stream.find(unit.key) >= 0:
            at = stream.find(unit.key)
            start = at
            if unit.marker and stream[:at].endswith(unit.marker):
                start -= len(unit.marker)                           # the footnote's printed number
            stream = stream[:start] + stream[at + len(unit.key):]
            located.add(index)
        elif unit.kind == "caption" and len(unit.key) >= ORDER_MIN_LETTERS and stream.count(unit.key) == 1:
            # A figure or table floats to where it fits, possibly mid-paragraph: take
            # the caption out, with its "Figure 2" label, so the paragraph reads whole.
            at = stream.find(unit.key)
            label = re.search(r"(figure|fig|table|algorithm)\d{0,3}$", stream[max(0, at - 12):at])
            start = at - len(label.group(0)) if label else at
            stream = stream[:start] + stream[at + len(unit.key):]
            located.add(index)
    for index, unit in enumerate(units):
        if index in located:
            found += 1
            continue
        key = unit.key
        if unit.kind in FLOATING_KINDS or len(key) < ORDER_MIN_LETTERS:
            # Floats move by design, and short text may also occur elsewhere, which would
            # make an order check unreliable: check presence only.
            if stream.find(key) >= 0:
                found += 1
            else:
                issues.append(Issue(ConversionFailure.MISSING_CONTENT,
                                    f"{unit.kind} is missing or altered: \"{_preview(unit.text)}\"", unit.chunk))
            continue
        at = stream.find(key, position)
        if at >= 0:
            found += 1
            position = at + len(key)
            continue
        if stream.find(key) >= 0:
            found += 1
            issues.append(Issue(ConversionFailure.OUT_OF_ORDER,
                                f"{unit.kind} appears out of order: \"{_preview(unit.text)}\"", unit.chunk))
            continue
        issues.append(Issue(ConversionFailure.MISSING_CONTENT,
                            f"{unit.kind} is missing or altered: \"{_preview(unit.text)}\"", unit.chunk))
    coverage = found / len(units) if units else 1.0
    return coverage, issues


def check_extra(model, text, chunk_latex) -> tuple[float, list[Issue]]:
    """Words in the output that never occur in the source suggest invented content."""
    source_text = _source_text(model)
    source = set(words(source_text))
    # "non-stationary" broken at its own hyphen at a line end reads "nonstationary".
    tokens = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", source_text).lower())
    compounds = {a + b for a, b in zip(tokens, tokens[1:])}
    output = words(text)
    runs = _equation_glyph_runs(model)
    allowed = source | _TEMPLATE_WORDS | {w for w in set(output) if _printed_by_equation(w, runs) or w in compounds}
    extra = [w for w in output if w not in allowed and not _is_numbering(w)]
    ratio = len(extra) / len(output) if output else 0.0
    issues = []
    if ratio > EXTRA_TOKEN_FAIL_RATIO:
        for index, latex in enumerate(chunk_latex):
            chunk_extra = sorted({w for w in words(detex(latex)) if w not in allowed and not _is_numbering(w)})
            if chunk_extra:
                issues.append(Issue(ConversionFailure.HALLUCINATED_CONTENT,
                                    "text not in the source document: " + ", ".join(chunk_extra[:12]), index))
        if not issues:
            issues.append(Issue(ConversionFailure.HALLUCINATED_CONTENT,
                                f"{len(extra)} words not found in the source document"))
    return ratio, issues


# ----------------------------------------------------------------- structure

_FORBIDDEN = (r"\documentclass", r"\usepackage", r"\begin{document}", r"\end{document}",
              r"\maketitle", r"\title{", r"\author{", r"thebibliography", r"\bibliography")
_HEADING_COMMANDS = {1: "section", 2: "subsection", 3: "subsubsection", 4: "paragraph"}


def check_structure(chunk, latex: str, fmt: str) -> list[Issue]:
    issues: list[Issue] = []
    code = strip_comments(latex)

    def fail(category, message, hard=True):
        issues.append(Issue(category, message, chunk.index, hard))

    for token in _FORBIDDEN:
        if token in code:
            fail(ConversionFailure.FORMAT_VIOLATION,
                 f"{token} must not appear in a body part; the template already provides it")

    for level, command in _HEADING_COMMANDS.items():
        expected = sum(1 for b in chunk.blocks if b.kind == "heading" and min(max(b.level, 1), 4) == level)
        actual = len(re.findall(r"\\%s\*?\s*\{" % command, code))
        if expected != actual:
            fail(ConversionFailure.FORMAT_VIOLATION,
                 f"expected {expected} \\{command} heading(s), found {actual}")

    tables = sum(1 for b in chunk.blocks if b.kind == "table")
    tabulars = len(re.findall(r"\\begin\{(?:tabular|tabularx|tabular\*|longtable)\}", code))
    if tables != tabulars:
        fail(ConversionFailure.TABLE_STRUCTURE, f"expected {tables} tabular environment(s), found {tabulars}")

    if tables == tabulars:
        issues.extend(check_tables(chunk, code))
    issues.extend(check_equations(chunk, code))

    for block in chunk.blocks:
        if block.kind == "figure" and block.image not in code:
            fail(ConversionFailure.FIGURE_MISSING, f"figure {block.image} is not included with \\includegraphics")
    for path in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", code):
        if not any(b.kind == "figure" and b.image == path for b in chunk.blocks):
            fail(ConversionFailure.FORMAT_VIOLATION, f"\\includegraphics refers to an unknown file: {path}")

    code_blocks = sum(1 for b in chunk.blocks if b.kind == "code")
    listings = len(re.findall(r"\\begin\{(?:verbatim|lstlisting|minted)\}", code))
    if listings < code_blocks:
        fail(ConversionFailure.FORMAT_VIOLATION,
             f"expected {code_blocks} verbatim code block(s), found {listings}")
    if any(b.kind == "list_item" for b in chunk.blocks) and not re.search(r"\\begin\{(itemize|enumerate)\}", code):
        fail(ConversionFailure.FORMAT_VIOLATION, "list items must use itemize or enumerate", hard=False)
    if any(b.kind == "equation" for b in chunk.blocks) and not re.search(
            r"\\begin\{(equation|align|gather|multline)\*?\}|\\\[|\$", code):
        fail(ConversionFailure.FORMAT_VIOLATION, "equations must be written in a math environment")

    prose = re.sub(r"\\begin\{(verbatim|lstlisting|minted)\}.*?\\end\{\1\}", "", code, flags=re.S)
    if "**" in prose or re.search(r"</?(sup|sub)>", prose):
        fail(ConversionFailure.FORMAT_VIOLATION,
             "Markdown markers (** or <sup>/<sub>) appear in the output; use the LaTeX from the description")

    stack = []
    for kind, name in re.findall(r"\\(begin|end)\{([^}]+)\}", code):
        if kind == "begin":
            stack.append(name)
        elif not stack or stack.pop() != name:
            fail(ConversionFailure.FORMAT_VIOLATION, f"\\end{{{name}}} does not match an open environment")
            break
    if stack:
        fail(ConversionFailure.FORMAT_VIOLATION, f"unclosed environment(s): {', '.join(stack)}")

    if fmt == "ieee" and re.search(r"\\begin\{figure\}(?:\[[^\]]*\])?(?:(?!\\end\{figure\}).)*?width=\s*\\textwidth", code, re.S):
        fail(ConversionFailure.FORMAT_VIOLATION,
             "single-column IEEE figures should use width=\\columnwidth (or figure* for full width)", hard=False)
    return issues


# ------------------------------------------------------------- equations

_MATH_PIECE = re.compile(
    r"\\begin\{(equation|align|gather|multline|eqnarray|displaymath|math)\*?\}(.*?)\\end\{\1\*?\}"
    r"|\\\[(.*?)\\\]|\\\((.*?)\\\)|(?<!\\)\$\$(.*?)(?<!\\)\$\$|(?<!\\)\$(.+?)(?<!\\)\$", re.S)
_VERBATIM = re.compile(r"\\begin\{(verbatim|lstlisting|minted)\}.*?\\end\{\1\}", re.S)


def math_pieces(latex: str) -> list[str]:
    """Every display and inline math expression in a LaTeX fragment, in order."""
    code = _VERBATIM.sub(" ", strip_comments(latex))
    return [next(g for g in match.groups()[1:] if g is not None) for match in _MATH_PIECE.finditer(code)]


def source_equations(chunk) -> list[str]:
    """Exact LaTeX of every equation in a part (display and inline), in document order."""
    pieces = []
    for block in chunk.blocks:
        if block.kind == "equation":
            pieces.append(block.latex or block.math or "")
        else:
            for run in block.runs:
                if getattr(run, "latex", None) is not None:
                    pieces.append(run.latex)
                for note in getattr(run, "note", None) or []:              # maths inside a footnote
                    if getattr(note, "latex", None) is not None:
                        pieces.append(note.latex)
    return pieces


def check_equations(chunk, code) -> list[Issue]:
    from src.latex.math import math_signature
    expected = source_equations(chunk)
    if not expected:
        return []
    found = math_pieces(code)
    if len(found) != len(expected):
        return [Issue(ConversionFailure.EQUATION_MISMATCH,
                      f"expected {len(expected)} equation(s) in this part, found {len(found)}; keep every "
                      "equation, each in its own math, in the original order", chunk.index)]
    issues = []
    for number, (source, written) in enumerate(zip(expected, found), 1):
        if math_signature(source) != math_signature(written):
            issues.append(Issue(ConversionFailure.EQUATION_MISMATCH,
                                f"equation {number} differs from the original: expected {_preview(source, 120)} "
                                f"but found {_preview(written, 120)}", chunk.index))
    return issues


# ---------------------------------------------------------------- tables

_TABULAR = re.compile(r"\\begin\{(tabular\*?|tabularx|longtable|tabulary)\}")
_RULES = re.compile(r"\\(?:hline|toprule|midrule|bottomrule|endhead|endfirsthead|endfoot|endlastfoot)\b(?:\[[^\]]*\])?"
                    r"|\\(?:cline|cmidrule)(?:\([^)]*\))?\{[^{}]*\}")
_ROW_END = re.compile(r"\\\\(?:\[[^\]]*\])?|\\tabularnewline")


def _skip_groups(text, position, count):
    """Skip ``count`` balanced {...} arguments (and optional [...]) from ``position``."""
    while count:
        while position < len(text) and text[position].isspace():
            position += 1
        if position < len(text) and text[position] == "[":
            position = text.find("]", position) + 1 or len(text)
            continue
        if position >= len(text) or text[position] != "{":
            break
        depth = 0
        for index in range(position, len(text)):
            depth += {"{": 1, "}": -1}.get(text[index], 0)
            if depth == 0:
                position = index + 1
                break
        count -= 1
    return position


def _argument(text, position):
    """(content, end) of the balanced {...} group starting at ``position``."""
    start = text.index("{", position)
    depth = 0
    for index in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[index], 0)
        if depth == 0:
            return text[start + 1:index], index + 1
    return text[start + 1:], len(text)


def latex_cell_text(cell: str) -> str:
    text = _symbols_back(cell)
    for escaped, plain in ((r"\&", "&"), (r"\%", "%"), (r"\$", "$"), (r"\#", "#"), (r"\_", "_"),
                           (r"\{", "{"), (r"\}", "}")):
        text = text.replace(escaped, plain)
    text = re.sub(r"\\[A-Za-z]+\*?(\[[^\]]*\])?", " ", text)
    return text.replace("{", " ").replace("}", " ")


def tabular_grids(code: str) -> list[list[list[tuple[int, str]]]]:
    """Each tabular as rows of (columns covered, cell letters)."""
    grids = []
    for match in _TABULAR.finditer(code):
        environment = match.group(1)
        body_start = _skip_groups(code, match.end(), 2 if environment in ("tabular*", "tabularx", "tabulary") else 1)
        end = code.find("\\end{" + environment + "}", body_start)
        body = _RULES.sub(" ", code[body_start:end if end >= 0 else len(code)])
        grid = []
        for row in _ROW_END.split(body):
            cells = []
            for cell in re.split(r"(?<!\\)&", row):
                span, content = 1, cell.strip()
                multi = re.match(r"\\multicolumn\s*\{(\d+)\}", content)
                if multi:
                    span = int(multi.group(1))
                    _, after = _argument(content, multi.end())          # column spec
                    content, _ = _argument(content, after)
                multirow = re.match(r"\\multirow\s*\{[^{}]*\}\s*(\[[^\]]*\])?\s*\{[^{}]*\}", content)
                if multirow:
                    content, _ = _argument(content, multirow.end())
                cells.append((span, letters(latex_cell_text(content))))
            if any(text for _, text in cells):
                grid.append(cells)
        grids.append(grid)
    return grids


def check_tables(chunk, code) -> list[Issue]:
    from src.latex.render import cell_spans
    issues = []
    tables = [b for b in chunk.blocks if b.kind == "table"]
    for number, (block, grid) in enumerate(zip(tables, tabular_grids(code)), 1):
        expected = [[(span, letters(cell)) for cell, span in zip(row, cell_spans(block, r))]
                    for r, row in enumerate(block.rows)]
        if len(grid) != len(expected):
            issues.append(Issue(ConversionFailure.TABLE_STRUCTURE,
                                f"table {number}: expected {len(expected)} rows, found {len(grid)}", chunk.index))
            continue
        for r, (want, got) in enumerate(zip(expected, grid), 1):
            if want != got:
                cells = " | ".join(block.rows[r - 1])
                issues.append(Issue(ConversionFailure.TABLE_STRUCTURE,
                                    f"table {number}, row {r}: the cells must be [{cells}] "
                                    f"in {len(want)} cell(s) (merged cells as \\multicolumn); found {len(got)} "
                                    f"cell(s): [{' | '.join(text or '(empty)' for _, text in got)}] "
                                    f"(letters only; spans {[span for span, _ in got]})", chunk.index))
                break
    return issues


# ------------------------------------------------------------------- verdict

def grade(model, chunks, chunk_latex, fmt, compile_result, units) -> Grade:
    issues: list[Issue] = []
    for chunk, latex in zip(chunks, chunk_latex):
        issues.extend(check_structure(chunk, latex, fmt))

    if not compile_result.success:
        for error in compile_result.errors:
            issues.append(Issue(ConversionFailure.LATEX_COMPILE_ERROR,
                                error.message + (f" (at: {error.context})" if error.context else ""),
                                error.chunk))
        return Grade("FAIL", False, 0.0, 0.0, issues)

    text = pdf_text(compile_result.pdf)
    coverage, content_issues = check_content(units, text)
    for char in getattr(compile_result, "missing_chars", []):
        # The PDF silently lacks this character: the font has no glyph for it.
        owner = next((i for i, latex in enumerate(chunk_latex) if char in latex), None)
        content_issues.append(Issue(
            ConversionFailure.MISSING_CONTENT,
            f'the character "{char}" was dropped because the font cannot print it; '
            "write it as a LaTeX command (for example \\bar{y}, \\alpha or \\le)", owner))
    ratio, extra_issues = check_extra(model, text, chunk_latex)
    issues.extend(content_issues + extra_issues)

    if any(i.hard for i in issues):
        verdict = "FAIL"
    elif issues:
        verdict = "REVIEW"
    else:
        verdict = "PASS"
    return Grade(verdict, True, coverage, ratio, issues)


# ------------------------------------------------------------------- helpers

def strip_comments(latex: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", latex)


def _symbols_back(latex: str) -> str:
    """\\ensuremath{\\epsilon} (how running text spells a Greek letter) back to ϵ."""
    from src.latex.render import _SYMBOLS
    if "\\ensuremath" not in latex:
        return latex
    for symbol, command in _SYMBOLS.items():
        if command.startswith("\\ensuremath"):
            latex = latex.replace(command, symbol)
    return latex


def detex(latex: str) -> str:
    """Rough LaTeX-to-text, good enough to attribute extra words to a chunk."""
    text = _symbols_back(strip_comments(latex))
    text = re.sub(r"\\(begin|end)\{[^}]*\}(\{[^}]*\}|\[[^\]]*\])*", " ", text)
    text = re.sub(r"\\(includegraphics|label|ref|cite|hspace|vspace|setlength|cline)\*?(\[[^\]]*\])?\{[^}]*\}", " ", text)
    text = re.sub(r"\\[a-zA-Z@]+\*?(\[[^\]]*\])?", " ", text)
    return re.sub(r"[{}$&\\^_~]", " ", text)


def _source_text(model) -> str:
    parts = [model.title, model.keywords, *model.authors, *model.affiliations, *model.references]
    parts += [line for card in getattr(model, "author_details", []) for line in card]   # affiliations, emails
    parts += [b.text for b in model.abstract]
    parts += [b.text for b in model.body]
    # Words printed by the source's equations (\operatorname{arg\,max}, \text{if}) as
    # they read once typeset: "arg max", not the glyph run "argmax".
    for latex in _all_equation_latex(model):
        parts.append(detex(latex))
        parts += [name for name in re.findall(r"\\([a-z]+)", latex) if name in FUNCTIONS]   # \cos, \log
    return "\n".join(parts)


def _all_equation_latex(model) -> list[str]:
    """The LaTeX of every equation, displayed or inline (footnotes included)."""
    found = []
    for block in [*model.abstract, *model.body]:
        if block.kind == "equation" and block.latex:
            found.append(block.latex)
        for run in block.runs:
            for piece in [run, *(getattr(run, "note", None) or [])]:
                if getattr(piece, "latex", None):
                    found.append(piece.latex)
    return found


def _equation_glyph_runs(model) -> list[str]:
    """What each source equation prints, as one run of letters and digits: text
    extraction joins neighbouring maths glyphs (e^{-x^2}dx reads "ex2dx")."""
    return ["".join(ch for ch in detex(latex).lower() if ch.isalnum()) for latex in _all_equation_latex(model)]


def _printed_by_equation(word: str, runs) -> bool:
    # Short tokens only: a long invented word is not excused by a coincidental match.
    return len(word) <= 8 and any(word in run for run in runs)


def _is_numbering(word: str) -> bool:
    return word.isdigit() or re.fullmatch(r"[ivxlc]{1,6}", word) is not None


def _preview(text: str, length=90) -> str:
    text = " ".join(text.split())
    return text if len(text) <= length else text[:length - 3] + "..."
