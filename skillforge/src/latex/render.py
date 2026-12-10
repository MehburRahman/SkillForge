"""Templates, escaping and chunking for document-to-LaTeX conversion.

The template (preamble, title block, abstract, keywords, references) is produced
deterministically here. The language model writes only the body chunks, which
keeps every request small enough for a local 7B/14B model's context window.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

FORMATS = ("article", "ieee")
MAX_CHUNK_CHARS = 4500
CHUNK_MARKER = "% ==== SKILLFORGE CHUNK {index} ===="

_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


# Greek letters and maths symbols in running text: the T1 text font has no glyph
# for them, so they are typeset as maths (\\ensuremath works in text and maths).
_SYMBOLS = {
    **{ch: rf"\ensuremath{{\{name}}}" for ch, name in zip(
        "αβγδεϵζηθικλμνξπρστυφϕχψωΓΔΘΛΞΠΣΥΦΨΩ",
        "alpha beta gamma delta varepsilon epsilon zeta eta theta iota kappa lambda mu nu xi pi rho sigma "
        "tau upsilon varphi phi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega".split())},
    "∆": r"\ensuremath{\Delta}", "∞": r"\ensuremath{\infty}", "≤": r"\ensuremath{\le}", "≥": r"\ensuremath{\ge}", "≠": r"\ensuremath{\neq}",
    "≈": r"\ensuremath{\approx}", "→": r"\ensuremath{\rightarrow}", "←": r"\ensuremath{\leftarrow}",
    "∈": r"\ensuremath{\in}", "∑": r"\ensuremath{\sum}", "∏": r"\ensuremath{\prod}", "√": r"\ensuremath{\surd}",
    "∂": r"\ensuremath{\partial}", "∇": r"\ensuremath{\nabla}", "∗": "*", "−": "-", "⋅": r"\ensuremath{\cdot}",
    "∼": r"\ensuremath{\sim}", "⊤": r"\ensuremath{\top}", "∀": r"\ensuremath{\forall}", "∃": r"\ensuremath{\exists}",
}


def latex_escape(text: str) -> str:
    escaped = "".join(_ESCAPES.get(ch) or _SYMBOLS.get(ch, ch) for ch in text)
    # Straight double quotes would both render as closing quotes; use ``...'' instead.
    escaped = re.sub(r'(^|(?<=[\s(\[{]))"', "``", escaped)
    return escaped.replace('"', "''")


def render_runs(runs) -> str:
    """Deterministic rendering of formatted runs (used for front matter)."""
    out = []
    for run in runs:
        if getattr(run, "note", None) is not None:
            out.append(f"\\footnote{{{render_runs(run.note)}}}")
            continue
        if getattr(run, "latex", None) is not None:
            out.append(f"${run.latex}$")        # an inline Word equation, translated exactly
            continue
        text = latex_escape(run.text)
        if run.superscript:
            text = rf"\textsuperscript{{{text}}}"
        if run.subscript:
            text = rf"\textsubscript{{{text}}}"
        if run.italic:
            text = rf"\emph{{{text}}}"
        if run.bold:
            text = rf"\textbf{{{text}}}"
        out.append(text)
    return "".join(out).strip()


# ------------------------------------------------------------------ chunking

@dataclass
class Chunk:
    index: int
    blocks: list = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(describe_blocks(self.blocks))


def make_chunks(blocks, max_chars=MAX_CHUNK_CHARS) -> list[Chunk]:
    """Split the body at top-level headings, then at block boundaries if too big."""
    sections: list[list] = []
    for block in blocks:
        if block.kind == "heading" and block.level <= 1 or not sections:
            sections.append([])
        sections[-1].append(block)

    chunks: list[Chunk] = []
    for section in sections:
        current: list = []
        for block in section:
            candidate = current + [block]
            if current and len(describe_blocks(candidate)) > max_chars:
                chunks.append(Chunk(len(chunks), current))
                current = [block]
            else:
                current = candidate
        if current:
            chunks.append(Chunk(len(chunks), current))
    return chunks


def describe_runs(runs) -> str:
    """Text as ready-to-use LaTeX: special characters escaped and bold, italic,
    superscript and subscript already applied, so the model only copies it."""
    return render_runs(runs)


def cell_spans(block, row_index):
    """Columns each cell of a table row covers (1 unless merged)."""
    spans = block.spans[row_index] if row_index < len(getattr(block, "spans", []) or []) else []
    return [spans[i] if i < len(spans) and spans[i] > 0 else 1 for i in range(len(block.rows[row_index]))]


def table_columns(block) -> int:
    return max(sum(cell_spans(block, r)) for r in range(len(block.rows)))


def describe_blocks(blocks) -> str:
    """Plain, line-based description of blocks that the model converts to LaTeX."""
    lines = []
    has_float = any(block.kind in ("table", "figure") for block in blocks)
    for block in blocks:
        if block.kind == "heading":
            lines.append(f"[H{min(block.level, 4)}] {latex_escape(block.text)}")   # headings: plain text
        elif block.kind == "paragraph":
            lines.append(f"[P] {describe_runs(block.runs)}")
        elif block.kind == "quote":
            lines.append(f"[QUOTE] {describe_runs(block.runs)}")
        elif block.kind == "list_item":
            tag = "OL" if block.ordered else "UL"
            lines.append(f"[{tag} level={block.level}] {describe_runs(block.runs)}")
        elif block.kind == "caption":
            text = describe_runs(block.runs)
            if has_float:
                # LaTeX numbers tables and figures itself: "Fig. 1." would be printed twice.
                text = re.sub(r"^\s*(?:table|fig\.?|figure)\s*[\dIVXLC]+\s*[:.\-—–]?\s*", "", text, flags=re.I)
            lines.append(f"[CAPTION] {text}")
        elif block.kind == "equation":
            lines.append(f"[EQ] {block.latex or latex_escape(block.math or '')}")
        elif block.kind == "figure":
            lines.append(f"[FIGURE] {block.image}")
        elif block.kind == "code":
            lines.append("[CODE]")
            lines.extend("  " + line for line in block.text.split("\n"))
            lines.append("[END CODE]")
        elif block.kind == "table":
            columns = table_columns(block)
            lines.append(f"[TABLE columns={columns}]")
            for r, row in enumerate(block.rows):
                spans = cell_spans(block, r)
                cells = [(f"[span={span}] " if span > 1 else "") + latex_escape(cell) for cell, span in zip(row, spans)]
                lines.append("  | " + " | ".join(cells) + " |")
            lines.append("[END TABLE]")
    return "\n".join(lines)


# ----------------------------------------------------------------- templates

# A table wider than the column is scaled down to fit (a narrow one keeps its size):
# a wide table would otherwise run off the page and lose its last columns.
_FIT_OPEN = "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%\n"
_FIT_CLOSE = "}"


def _preamble(fmt: str) -> str:
    common = (
        "\\usepackage{iftex}\n"
        "\\usepackage{amsmath,amssymb}\n"
        "\\usepackage{graphicx}\n"
        "\\usepackage{booktabs}\n"
        "\\usepackage{array}\n"
        "\\usepackage{url}\n"
    )
    if fmt == "ieee":
        return (
            "\\documentclass[conference]{IEEEtran}\n" + common
            + "\\ifXeTeX\n  \\usepackage{fontspec}\n"
              "  \\setmainfont{texgyretermes}[Extension=.otf,UprightFont=*-regular,"
              "BoldFont=*-bold,ItalicFont=*-italic,BoldItalicFont=*-bolditalic]\n"
              "\\else\n  \\usepackage[T1]{fontenc}\n  \\usepackage{mathptmx}\n\\fi\n"
            + "\\usepackage{cite}\n"
        )
    return (
        "\\documentclass[11pt]{article}\n" + common
        + "\\ifXeTeX\n  \\usepackage{fontspec}\n\\else\n  \\usepackage[T1]{fontenc}\n  \\usepackage{lmodern}\n\\fi\n"
        + "\\usepackage[margin=1in]{geometry}\n"
        + "\\usepackage[hidelinks]{hyperref}\n"
    )


def assemble(model, chunk_latex: list[str], fmt: str) -> str:
    """Combine the deterministic template with the model-written body chunks."""
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of: {', '.join(FORMATS)}")
    parts = [_preamble(fmt)]
    parts.append(f"\\title{{{latex_escape(model.title)}}}")
    affiliation_lines = ([render_runs(b.runs) for b in model.affiliation_blocks]
                         or [latex_escape(a) for a in model.affiliations])
    affiliations = "\\\\ ".join(affiliation_lines)
    cards = (model.author_details if len(model.author_details) == len(model.authors) and any(model.author_details)
             else None)
    if cards and fmt == "ieee":
        blocks = [f"\\IEEEauthorblockN{{{name}}}\n\\IEEEauthorblockA{{{'\\\\ '.join(latex_escape(l) for l in lines)}}}"
                  for name, lines in zip(_author_names(model), cards)]
        parts.append("\\author{" + "\n\\and\n".join(blocks) + "}")
    elif cards:
        blocks = [name + "".join(f"\\\\ \\small {latex_escape(line)}" for line in lines)
                  for name, lines in zip(_author_names(model), cards)]
        parts.append("\\author{" + " \\and ".join(blocks) + "}")
        parts.append("\\date{}")
    elif model.affiliations and fmt == "ieee":
        names = ", ".join(_author_names(model))
        parts.append(f"\\author{{\\IEEEauthorblockN{{{names}}}\n\\IEEEauthorblockA{{{affiliations}}}}}")
    elif model.affiliations:
        names = " \\and ".join(_author_names(model))
        lines = "".join(f"\\\\ \\small {line}" for line in affiliation_lines)
        parts.append(f"\\author{{{names}{lines}}}")   # no braces around \\ inside \\author
        parts.append("\\date{}")
    elif fmt == "ieee":
        authors = "\n\\and\n".join(
            f"\\IEEEauthorblockN{{{name}}}" for name in _author_names(model)
        ) or "\\IEEEauthorblockN{}"
        parts.append(f"\\author{{{authors}}}")
    else:
        parts.append(f"\\author{{{' \\and '.join(_author_names(model))}}}")
        parts.append("\\date{}")
    parts.append("\n\\begin{document}\n\\maketitle")

    if model.abstract:
        abstract = "\n\n".join(render_runs(b.runs) for b in model.abstract)
        parts.append(f"\\begin{{abstract}}\n{abstract}\n\\end{{abstract}}")
    if model.keywords:
        keywords = latex_escape(model.keywords)
        if fmt == "ieee":
            parts.append(f"\\begin{{IEEEkeywords}}\n{keywords}\n\\end{{IEEEkeywords}}")
        else:
            parts.append(f"\\noindent\\textbf{{Keywords:}} {keywords}")

    for index, latex in enumerate(chunk_latex):
        parts.append(CHUNK_MARKER.format(index=index))
        parts.append(latex.strip())
    parts.append(CHUNK_MARKER.format(index="end"))

    if model.references:
        items = "\n".join(
            f"\\bibitem{{ref{i}}} {latex_escape(text)}" for i, text in enumerate(model.references, 1)
        )
        parts.append(f"\\begin{{thebibliography}}{{{len(model.references)}}}\n{items}\n\\end{{thebibliography}}")
    parts.append("\\end{document}\n")
    return "\n\n".join(parts)


def _author_names(model):
    if model.author_blocks and len(model.author_blocks) == len(model.authors):
        return [render_runs(b.runs) for b in model.author_blocks]    # keeps superscripts
    return [latex_escape(a) for a in model.authors]


def chunk_for_line(tex: str, line_number: int) -> int | None:
    """Return the chunk index that contains a 1-based line of the assembled file."""
    current = None
    for number, line in enumerate(tex.splitlines(), 1):
        if line.startswith("% ==== SKILLFORGE CHUNK "):
            label = line.split()[-2]
            current = int(label) if label.isdigit() else None
        if number == line_number:
            return current
    return None


# ------------------------------------------------------------------ fallback

_HEADING_COMMANDS = {1: "section", 2: "subsection", 3: "subsubsection", 4: "paragraph"}


def _position(blocks, block):
    """Index by identity: two blocks with equal content are still different blocks."""
    return next(i for i, other in enumerate(blocks) if other is block)


def figure_width(block, default):
    """The source's figure width when the reader measured it (PDF), else the default."""
    if getattr(block, "width", None):
        return f"{block.width:.2f}\\linewidth"
    return default


_CAPTION_LABEL = re.compile(r"^\s*(?:table|fig\.?|figure)\s*[\dIVXLC]+\s*[:.\-—–]?\s*", re.I)


def _caption_owner(chunk, caption):
    """The table or figure a caption sits next to (tables: above first; figures: below first)."""
    blocks = chunk.blocks
    index = _position(blocks, caption)
    label = caption.text.strip().lower()
    wanted = "table" if label.startswith("table") else "figure" if label.startswith("fig") else None
    order = (1, -1) if wanted == "table" else (-1, 1)
    for step in order:
        other = index + step
        if 0 <= other < len(blocks) and blocks[other].kind in ("table", "figure") \
                and (wanted is None or blocks[other].kind == wanted):
            if _float_caption_block(chunk, blocks[other]) is caption:
                return blocks[other]
    return None


def _float_caption_block(chunk, float_block):
    blocks = chunk.blocks
    index = _position(blocks, float_block)
    order = (-1, 1) if float_block.kind == "table" else (1, -1)
    for step in order:
        other = index + step
        if 0 <= other < len(blocks) and blocks[other].kind == "caption":
            label = blocks[other].text.strip().lower()
            if label.startswith(float_block.kind[:3]) or not re.match(r"^(table|fig)", label):
                return blocks[other]
    return None


def _float_caption(chunk, float_block):
    caption = _float_caption_block(chunk, float_block)
    if caption is None:
        return ""
    text = _CAPTION_LABEL.sub("", render_runs(caption.runs), count=1)
    return f"\n\\caption{{{text}}}"


def source_figure_widths(latex, chunk):
    """Give each figure the width it had in the source PDF, whatever the model wrote."""
    for block in chunk.blocks:
        if block.kind == "figure" and getattr(block, "width", None) and block.image:
            latex = re.sub(r"\\includegraphics(\[[^\]]*\])?\{" + re.escape(block.image) + r"\}",
                           lambda m: f"\\includegraphics[width={block.width:.2f}\\linewidth]{{{block.image}}}", latex)
    return latex


def fallback_latex(chunk, fmt) -> str:
    """Rule-based LaTeX for one part, used only when the model could not produce a
    part that passes the checks. Every text run is escaped, so it always compiles;
    it keeps all content but none of the model's judgement (e.g. equations stay text)."""
    width = r"\columnwidth" if fmt == "ieee" else r"0.8\textwidth"
    out: list[str] = []
    open_list = None
    for block in chunk.blocks:
        if block.kind == "list_item":
            env = "enumerate" if block.ordered else "itemize"
            if open_list != env:
                if open_list:
                    out.append(f"\\end{{{open_list}}}")
                out.append(f"\\begin{{{env}}}")
                open_list = env
            out.append(f"\\item {render_runs(block.runs)}")
            continue
        if open_list:
            out.append(f"\\end{{{open_list}}}")
            open_list = None
        if block.kind == "heading":
            command = _HEADING_COMMANDS[min(max(block.level, 1), 4)]
            out.append(f"\\{command}{{{latex_escape(block.text)}}}")
        elif block.kind == "quote":
            out.append(f"\\begin{{quote}}\n{render_runs(block.runs)}\n\\end{{quote}}")
        elif block.kind == "code":
            out.append("\\begin{verbatim}\n" + block.text.replace("\\end{verbatim}", "\\end {verbatim}") + "\n\\end{verbatim}")
        elif block.kind == "equation":
            math = block.latex or f"\\text{{{latex_escape(block.math or '')}}}"
            out.append(f"\\begin{{equation}}\n{math}\n\\end{{equation}}")
        elif block.kind == "figure":
            out.append(f"\\begin{{figure}}[htbp]\n\\centering\n\\includegraphics[width={figure_width(block, width)}]"
                       f"{{{block.image}}}{_float_caption(chunk, block)}\n\\end{{figure}}")
        elif block.kind == "table":
            columns = table_columns(block)
            spec = "|" + "l|" * columns
            lines = []
            for r, row in enumerate(block.rows):
                cells = [latex_escape(cell) if span == 1 else f"\\multicolumn{{{span}}}{{|l|}}{{{latex_escape(cell)}}}"
                         for cell, span in zip(row, cell_spans(block, r))]
                cells += [""] * (columns - sum(cell_spans(block, r)))
                lines.append(" & ".join(cells) + r" \\ \hline")
            rows = "\n".join(lines)
            out.append(f"\\begin{{table}}[htbp]{_float_caption(chunk, block)}\n\\centering\n{_FIT_OPEN}\\begin{{tabular}}{{{spec}}}\n"
                       f"\\hline\n{rows}\n\\end{{tabular}}{_FIT_CLOSE}\n\\end{{table}}")
        elif block.kind == "caption" and _caption_owner(chunk, block) is not None:
            continue                                   # written inside its table or figure
        else:  # paragraph, caption
            text = render_runs(block.runs)
            position = _position(chunk.blocks, block)
            previous = chunk.blocks[position - 1] if position else None
            if block.kind == "paragraph" and previous is not None and previous.kind == "equation" \
                    and block.text[:1].islower():
                text = "\\noindent " + text            # the sentence continues after the equation
            out.append(text)
        out.append("")
    if open_list:
        out.append(f"\\end{{{open_list}}}")
    return "\n".join(out).strip()



# ------------------------------------------------------------ math words

_MATH_ENV = re.compile(
    r"(\\begin\{(equation|align|gather|multline)\*?\})(.*?)(\\end\{\2\*?\})|(\\\[)(.*?)(\\\])", re.S)
# Functions with a standard LaTeX command; others (argmax, ...) use \operatorname.
LATEX_FUNCTIONS = {"sin", "cos", "tan", "cot", "sec", "csc", "log", "ln", "exp", "max", "min", "lim",
                   "sup", "inf", "det", "arg", "deg", "dim", "gcd", "sinh", "cosh", "tanh",
                   "arcsin", "arccos", "arctan"}
OTHER_FUNCTIONS = {"argmax", "argmin", "softmax"}
_FUNCTION_NAMES = "|".join(sorted(LATEX_FUNCTIONS | OTHER_FUNCTIONS, key=len, reverse=True))
_MATH_TOKEN = re.compile(
    r"\\(?:begin|end)\{[^{}]*\}"                      # environment names (matrix, aligned) are not words
    r"|\\(?:text|mathrm|operatorname|mathit|mathbf|textbf|textit|mbox|label|tag)\*?\{[^{}]*\}"
    r"|\\[A-Za-z]+"
    rf"|(?<![A-Za-z])(?:{_FUNCTION_NAMES})(?![A-Za-z])"
    r"|[A-Za-z]{4,}")


def upright_math_words(latex: str) -> str:
    """Inside display math, a bare word of four or more letters is text, not a product
    of variables: Accuracy -> \text{Accuracy}; function names become operators
    (log -> \log). Commands, \text{...} and short variables (TP, N, x) are left alone."""
    def fix_token(match):
        token = match.group(0)
        if token.startswith("\\"):
            return token
        if token in LATEX_FUNCTIONS:
            return "\\" + token
        if token in OTHER_FUNCTIONS:
            return f"\\operatorname{{{token}}}"
        return f"\\text{{{token}}}"

    def fix_env(match):
        if match.group(1):
            return match.group(1) + _MATH_TOKEN.sub(fix_token, match.group(3)) + match.group(4)
        return match.group(5) + _MATH_TOKEN.sub(fix_token, match.group(6)) + match.group(7)

    return _MATH_ENV.sub(fix_env, latex)



_TABLE_ENV = re.compile(r"(\\begin\{table\*?\}(?:\[[^\]]*\])?)(.*?)(\\end\{table\*?\})", re.S)


def captions_above_tables(latex: str) -> str:
    """Table captions belong above the table (IEEE and common style): move a \caption
    that follows the tabular to just before it. Content is unchanged."""
    def fix(match):
        body = match.group(2)
        tabular = re.search(r"\\begin\{(tabular\*?|tabularx|tabulary)\}", body)
        if not tabular:
            return match.group(0)
        end = body.find("\\end{" + tabular.group(1) + "}", tabular.end())
        caption = re.search(r"\\caption\{", body[end:]) if end >= 0 else None
        if not caption:
            return match.group(0)
        start = end + caption.start()
        depth, stop = 0, len(body)
        for index in range(end + caption.end() - 1, len(body)):
            depth += {"{": 1, "}": -1}.get(body[index], 0)
            if depth == 0:
                stop = index + 1
                break
        label = re.match(r"\s*\\label\{[^{}]*\}", body[stop:])
        if label:
            stop += label.end()
        moved = body[start:stop].strip()
        body = body[:start] + body[stop:]
        body = body[:tabular.start()] + moved + "\n" + body[tabular.start():]
        return match.group(1) + body + match.group(3)

    return _TABLE_ENV.sub(fix, latex)
