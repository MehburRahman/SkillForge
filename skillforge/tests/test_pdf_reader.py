"""PDF -> DocumentModel: structure, tables and equations rebuilt from glyph positions.

The example PDFs were compiled from LaTeX sources kept next to them (main.tex), so
every expected value below can be checked against the source.
"""
from collections import Counter
from pathlib import Path

import pytest

pymupdf = pytest.importorskip("pymupdf")

from src.latex import read_document  # noqa: E402
from src.latex.compiler import find_engine  # noqa: E402
from src.latex.pdf_reader import ScannedPDFError, canonical_glyph, read_pdf  # noqa: E402
from src.latex.pdf_verify import summary, verify_equations  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
MATH_PAPER = EXAMPLES / "test_paper_math_tables_latex" / "main.pdf"
RICH_PAPER = EXAMPLES / "pdf_rich_test" / "main.pdf"
SPRINGER = EXAMPLES / "springer_proceedings_test_latex" / "main.pdf"
needs_engine = pytest.mark.skipif(find_engine()[1] is None, reason="no LaTeX engine installed")


def blocks(model, kind):
    return [b for b in model.body if b.kind == kind]


@pytest.fixture(scope="module")
def math_paper():
    return read_pdf(MATH_PAPER)


@pytest.fixture(scope="module")
def rich_paper():
    return read_pdf(RICH_PAPER)


def test_displayed_equations_are_rebuilt_from_glyph_baselines_and_rules(math_paper):
    assert [b.latex for b in blocks(math_paper, "equation")] == [
        r"\lim_{n\to \infty}\left(1+\frac{1}{n}\right)",                 # limit below a text-font "lim"
        r"A= \begin{pmatrix} a & b \\ c & d \end{pmatrix}",             # rows inside big delimiters
        r"\begin{aligned} x+y&=2 \\ x-y&=0 \end{aligned}",              # one number centred on two rows
        r"MSE=\frac{1}{n}\sum_{i=1}^{n} (y_{i}-\hat{y}_{i})^{2}",       # stacked limits, accent, scripts
    ]
    assert all(b.numbered for b in blocks(math_paper, "equation"))


def test_extension_font_symbols_roots_integrals_and_cases(rich_paper):
    assert [b.latex for b in blocks(rich_paper, "equation")] == [
        r"x=\frac{-b\pm \sqrt{b^{2}-4ac}}{2a}",
        r"\int _{-\infty}^{\infty}e^{-x^{2}}dx=\sqrt{\pi}",
        r"|x|= \begin{cases} x & \text{if}\ x\ge 0 \\ -x & \text{otherwise} \end{cases}",
        r"P=\prod_{k=1}^{K} p_{k},\| v\| _{2}=\sqrt{\sum_{j=1}^{d} v_{j}^{2}}",
        r"\sigma (z)_{i}=\frac{e^{z_{i}}}{\sum _{j}e^{z_{j}}}",
    ]


def test_inline_maths_stays_in_the_sentence_with_text_font_operators_joined(rich_paper):
    paragraph = next(b for b in rich_paper.body if b.kind == "paragraph" and b.text.startswith("Let"))
    maths = [r.latex for r in paragraph.runs if r.math]
    assert maths[:2] == [r"\alpha +\beta =\gamma", r"x^{2}+y^{2}=r^{2}"]
    assert r"\eta" in maths


def test_ruled_tables_keep_merged_cells_and_close_columns(math_paper, rich_paper):
    merged = blocks(math_paper, "table")[0]
    assert merged.rows == [["Model", "Pass rate"], ["Qwen 7B", "77.5%", "84.2%"], ["", "80.8%", "83.0%"],
                           ["Qwen 14B", "90.0%", "91.5%"]]
    assert merged.spans[0] == [1, 2]
    booktabs = blocks(rich_paper, "table")[0]
    # "Ours + repair" runs close to the next column but is still its own cell.
    assert booktabs.rows[-1] == ["Ours + repair", "88.1", "4.2"]
    assert [b.text for b in blocks(rich_paper, "caption")] == ["TABLE I Scores by method"]


def test_front_matter_headings_and_references(math_paper, rich_paper):
    assert math_paper.title == "Equations and Merged Tables in Verified Conversion"
    assert math_paper.abstract[0].text.startswith("This test paper checks inline and displayed equations")
    assert math_paper.references == ["A. Author, “A paper about verified conversion,” 2026."]
    assert rich_paper.authors == ["Jane Doe"]
    assert rich_paper.affiliations == ["Department of Computer Science, Example University", "jane@example.edu"]
    assert rich_paper.keywords == "PDF, LaTeX, equations, tables"
    # IEEE headings set in small capitals ("I. Introduction"); the number is LaTeX's job.
    assert [b.text for b in blocks(rich_paper, "heading")] == ["Introduction", "Equations", "Results", "Conclusion"]
    assert len(rich_paper.references) == 2


def test_two_line_title_affiliations_ligatures_and_numbered_references():
    model = read_pdf(SPRINGER)
    assert model.title == "Author Guidelines for the Preparation of Contributions to Springer Proceedings (Title)"
    assert model.authors == ["Alfred Hofmann1,*, Ralf Gerstner1, Anna Kramer1, and Frank Holzwarth2"]
    assert "frank.holzwarth@springer.com" in model.affiliations
    assert len(model.references) == 6 and model.references[0].startswith("Smith, T.F.")
    text = " ".join(b.text for b in model.body)
    assert "significant scientific content" in text and "scientifci" not in text      # ﬁ ligature order
    headings = [b.text for b in blocks(model, "heading")]
    assert "Page Numbering and Running Heads" in headings and "Plagiarism" in headings
    captions = [b.text for b in blocks(model, "caption")]
    assert all(not c.startswith("Table 1. Kindly") for c in captions)     # wrapped prose is not a caption


def test_dispatch_and_rejections(tmp_path):
    assert read_document(MATH_PAPER).title.startswith("Equations")
    with pytest.raises(ValueError, match="unsupported document type"):
        read_document(tmp_path / "notes.txt")
    document = pymupdf.open()
    page = document.new_page()
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 32, 32), False)
    pixmap.clear_with(180)
    page.insert_image(pymupdf.Rect(40, 40, 300, 300), pixmap=pixmap)
    scan = tmp_path / "scan.pdf"
    document.save(scan)
    with pytest.raises(ScannedPDFError, match="no text layer"):
        read_pdf(scan)


def test_canonical_glyphs_unify_fonts():
    assert canonical_glyph("−") == canonical_glyph("-")
    assert canonical_glyph("ˆ") == canonical_glyph("̂") == "^"
    assert canonical_glyph(" ") == ""


class FixingClient:
    model = "fake"

    def __init__(self, answer):
        self.answer, self.prompts = answer, []

    def generate(self, prompt, system=None, temperature=0.0, **kwargs):
        self.prompts.append(prompt)
        return f"```latex\n\\[{self.answer}\\]\n```"


@needs_engine
def test_every_rebuilt_equation_prints_the_source_symbols():
    model = read_pdf(RICH_PAPER)
    checks = verify_equations(model)
    assert [c.verified for c in checks] == [True] * 5
    assert all(b.verified for b in blocks(model, "equation"))


@needs_engine
def test_a_wrong_equation_is_caught_and_repaired_by_the_model():
    model = read_pdf(MATH_PAPER)
    mse = blocks(model, "equation")[3]
    correct = mse.latex
    mse.latex = correct.replace("_{i=1}^{n}", "")            # lost the limits, as the first reader version did
    client = FixingClient(correct)
    checks = verify_equations(model, client)
    assert checks[3].repaired and checks[3].verified and mse.latex == correct
    assert "missing" in client.prompts[0] and "1" in client.prompts[0]
    assert summary(checks)["repaired"] == 1 and summary(checks)["verified"] == 4


@needs_engine
def test_an_unrepairable_equation_is_reported_not_hidden():
    model = read_pdf(MATH_PAPER)
    first = blocks(model, "equation")[0]
    first.latex = r"\lim_{n\to \infty}\left(1+\frac{2}{n}\right)"
    checks = verify_equations(model)                         # no model: report only
    assert not checks[0].verified and checks[0].missing == {"1": 1} and checks[0].extra == {"2": 1}
    assert any("equation 1 could not be verified" in w for w in model.warnings)
    assert summary(checks)["unverified"][0]["problem"] == "missing 1; extra 2"


def test_glyph_multisets_ignore_spacing_and_order():
    a = Counter(canonical_glyph(c) for c in "x + y" if canonical_glyph(c))
    b = Counter(canonical_glyph(c) for c in "y+x" if canonical_glyph(c))
    assert a == b


ARTICLE = EXAMPLES / "pdf_article_test" / "main.pdf"


def test_single_column_article_structure_and_equations():
    model = read_pdf(ARTICLE)
    assert model.title == "Single Column Article for Reader Tests"
    assert model.authors == ["Alex Smith"]
    assert model.affiliations == ["School of Engineering, Sample Institute", "alex@sample.org"]
    assert [b.text for b in model.abstract] == [
        "This article checks a single-column layout with numbered lists, aligned equations, bracket matrices "
        "and a figure drawn with vector graphics."]
    assert [b.latex for b in blocks(model, "equation")] == [
        r"R(\theta )= \begin{bmatrix} \cos \theta & -\sin \theta \\ \sin \theta & \cos \theta \end{bmatrix}",
        r"\det \begin{vmatrix} a & b \\ c & d \end{vmatrix} =ad-bc",          # | built from pieces
        r"L(w)=\frac{1}{2}\| y-Xw\| ^{2}",                                     # align rows become equations
        r"\nabla L(w)=X^{\top}(Xw-y)",
        r"\phi =1+\frac{1}{1+\frac{1}{1+\frac{1}{x}}}",                        # nested fractions
        r"\hat{\theta}=\operatorname*{arg\,max}_{\theta \in \Theta}\sum_{i=1}^{n} \log p(x_{i}|\theta )",
    ]
    variance = next(b for b in model.body if b.kind == "paragraph" and "variance" in b.text)
    assert [r.latex for r in variance.runs if r.math] == [r"s^{2}=\frac{1}{n-1}\sum _{i=1}^{n}(x_{i}-\bar{x})^{2}"]
    assert [b.text for b in blocks(model, "list_item")] == ["Collect the data.", "Fit the model.", "Report the error."]
    assert [b.ordered for b in blocks(model, "list_item")] == [True, True, True]
    assert blocks(model, "table")[0].rows[-1] == ["Gamma long name", "0.31", "0.33", "0.35"]
    assert len(blocks(model, "figure")) == 1                      # the TikZ chart, rendered to PNG
    # Page numbers at the foot of each page are not text of the paper.
    assert not any(b.kind == "paragraph" and b.text.strip().isdigit() for b in model.body)
    assert [b.text for b in blocks(model, "heading")] == ["Background", "Linear algebra", "Derivations",
                                                          "Experiments", "Discussion"]


def test_rule_rendering_keeps_captions_in_their_floats_and_source_figure_widths():
    from src.latex.document import Block, Run
    from src.latex.render import Chunk, fallback_latex, source_figure_widths

    blocks = [
        Block("equation", latex="x=1", math="x=1"),
        Block("paragraph", runs=[Run("and the rest follows.")]),
        Block("figure", image="images/a.png", width=0.39),
        Block("caption", runs=[Run("Figure 1: Scores of three methods")]),
        Block("caption", runs=[Run("Table 1: Error by dataset")]),
        Block("table", rows=[["a", "b"]], spans=[[1, 1]]),
        Block("caption", runs=[Run("Table 9: A caption with no table next to it")]),
        Block("paragraph", runs=[Run("End.")]),
    ]
    latex = fallback_latex(Chunk(0, blocks), "article")
    assert "\\noindent and the rest follows." in latex
    assert "\\includegraphics[width=0.39\\linewidth]{images/a.png}\n\\caption{Scores of three methods}" in latex
    assert "\\begin{table}[htbp]\n\\caption{Error by dataset}" in latex
    assert "Table 9: A caption with no table next to it" in latex          # stays a paragraph
    assert latex.count("\\caption{") == 2
    model_output = "\\includegraphics[width=\\textwidth]{images/a.png}"
    assert source_figure_widths(model_output, Chunk(0, blocks)) == "\\includegraphics[width=0.39\\linewidth]{images/a.png}"


def test_long_two_column_paper_keeps_paragraphs_whole_across_breaks():
    import re

    model = read_pdf(EXAMPLES / "pdf_twocol_long_test" / "main.pdf")
    source = (EXAMPLES / "pdf_twocol_long_test" / "main.tex").read_text()
    expected = [len(p.split()) for section in re.split(r"\\section\{[^}]*\}", source)[1:]
                for p in section.split("\n\n") if p.strip()[:1].isalpha()]
    expected[-1] -= 1                                           # "\end{document}" ends the last one
    paragraphs = [len(b.text.split()) for b in model.body if b.kind == "paragraph"
                  and not b.text.startswith("Footnotes")]
    assert paragraphs == expected                               # no paragraph split or merged at breaks
    assert [b.text for b in blocks(model, "heading")] == [f"Section Number {n}" for n in range(1, 6)]
    assert blocks(model, "table")[0].rows[0] == ["Model", "Python", "JS", "Java", "C++", "Scala", "Mean"]
    assert [b.latex for b in blocks(model, "equation")] == [r"E=\sum_{k=0}^{\infty} \frac{x^{k}}{k!}"]
    # The footnote becomes \\footnote{...} at its marker, not a separate paragraph.
    from src.latex.render import render_runs
    paragraph = next(b for b in model.body if b.text.startswith("Footnotes"))
    assert render_runs(paragraph.runs) == ("Footnotes are used here\\footnote{This is a footnote at the bottom "
                                           "of the column.} in the text.")


def test_equation_glyph_runs_are_not_reported_as_invented_words(rich_paper):
    from src.latex.graders import check_extra
    # Text extraction of the compiled output joins maths glyphs: e^{-x^2}dx and e^{z_i}.
    ratio, issues = check_extra(rich_paper, "The integral x2dx and softmax ezi ezj.", [])
    assert ratio == 0 and not issues
    ratio, _ = check_extra(rich_paper, "The integral x2dx and a fabricated hippopotamus.", [])
    assert ratio > 0


def test_alignment_marker_never_lands_inside_a_group(monkeypatch):
    from src.latex import pdf_reader
    monkeypatch.setattr(pdf_reader, "_build", lambda cell, bars: cell)
    assert pdf_reader._align_row([r"\sum_{t=1}^{T} a \le b"]) == r"\sum_{t=1}^{T} a &\le b"
    assert pdf_reader._align_row([r"\frac{a=1}{b} = 2"]) == r"\frac{a=1}{b} &= 2"


def test_symbol_font_delimiter_pieces_count_as_one_delimiter():
    pieces = ""                 # a tall ] printed as top, extenders, bottom
    assert [canonical_glyph(c) for c in pieces] == ["]", "", "", ""]


def test_prose_lines_on_different_baselines_are_separate_rows():
    from src.latex.pdf_reader import Glyph, Line, _rows

    def line(y, text, tall=False):
        glyphs = [Glyph(c, 10 + 6 * i, y - 8, 16 + 6 * i, y + 2, y, 10, "Times-Roman", 0) for i, c in enumerate(text)]
        if tall:                                        # an inline sum whose limits stretch the line's box
            glyphs.append(Glyph("∑", 200, y - 9, 210, y + 13, y, 10, "CMEX10", 0))
        return Line(glyphs, 0, 10, min(g.y0 for g in glyphs), 210, max(g.y1 for g in glyphs), 10)
    rows = _rows([line(100, "where the regret is bounded", tall=True), line(112, "and the result follows now")], "full")
    assert len(rows) == 2


def test_a_tall_sum_in_the_next_line_does_not_pull_its_pieces_into_the_line_above():
    from src.latex.pdf_reader import Glyph, Line, _rows

    def piece(x, y, text, font="Times-Roman", y0=None, y1=None):
        glyphs = [Glyph(c, x + 6 * i, (y - 8) if y0 is None else y0, x + 6 + 6 * i, (y + 2) if y1 is None else y1,
                        y, 10, font, 0) for i, c in enumerate(text)]
        return Line(glyphs, 0, glyphs[0].x0, glyphs[0].y0, glyphs[-1].x1, glyphs[0].y1, 10)
    above = piece(10, 100, "Our theorem implies when the data are sparse")
    # The next line, cut by PyMuPDF into fragments around a tall sum: a lone letter,
    # the sum (reaching up into the line above) and a norm sign.
    fragments = [piece(10, 113, "i"), piece(60, 113, "∑", "CMEX10", y0=95, y1=125), piece(80, 113, "∥", "CMSY10"),
                 piece(100, 113, "mation term can be much smaller")]
    rows = _rows([above, *fragments], "full")
    assert len(rows) == 2
    assert rows[0].lines == [above]


def test_word_spaces_from_gaps_when_the_pdf_has_no_space_characters():
    from src.latex.pdf_reader import Glyph, _Context, _glyph_text, _text_runs

    def glyphs(spec):
        out, x = [], 10.0
        for text, gap, font in spec:                   # each word, the gap after it, its font
            for c in text:
                out.append(Glyph(c, x, 92, x + 5, 102, 100, 10, font, 0))
                x += 5
            x += gap
        return out
    # A tightly justified line: word spaces shrunk to 0.2em, letters touching.
    assert _glyph_text(glyphs([("Many", 2.0, "T"), ("problems", 2.0, "T"), ("in", 0, "T")])) == "Many problems in"
    context = _Context(body_size=10, body_font="Times-Roman", line_gap=12)
    runs = _text_runs(glyphs([("we", 2.0, "Times-Roman"), ("propose", 2.0, "Times-Roman"),
                              ("Adam", 0, "Times-Italic")]), context)
    assert "".join(r.text for r in runs) == "we propose Adam"


def test_symbols_in_text_are_typeset_as_maths_and_read_back_by_the_grader():
    from src.latex.graders import detex, latex_cell_text, letters
    from src.latex.render import latex_escape
    assert latex_escape("ϵls ∆t") == r"\ensuremath{\epsilon}ls \ensuremath{\Delta}t"
    assert letters(latex_cell_text(latex_escape("ϵls"))) == letters("ϵls")
    assert "ϵ" in detex(latex_escape("ϵ = 0.1"))


def test_a_script_after_a_sum_with_limits_gets_an_empty_base():
    from src.latex.pdf_reader import _has_scripts
    assert _has_scripts(r"\sum_{t=1}^{T}")
    assert not _has_scripts(r"\frac{a_{1}}{b}")


def test_footnotes_and_floats_are_taken_out_before_the_order_check():
    from src.latex.graders import ContentUnit, check_content, words
    paragraph = "The model reaches the best score while keeping the cost low across every setting we tried"
    note = "We used values of 2.8 and 3.7 TFLOPS for these GPUs"
    caption = "Training cost of convolutional networks on the benchmark"
    units = [ContentUnit(0, "paragraph", paragraph), ContentUnit(0, "footnote", note, "1"),
             ContentUnit(0, "caption", caption), ContentUnit(0, "table cell", "213")]
    # The page break puts the footnote (numbered 1) and then a figure in the middle of
    # the paragraph, right after a table cell ending in a digit.
    printed = ("213 The model reaches the best score while keeping 1" + note
               + " Figure 2: " + caption + " the cost low across every setting we tried")
    coverage, issues = check_content(units, printed)
    assert coverage == 1.0 and issues == []
    # An accent printed on its own and a compound broken at its own hyphen are not words.
    assert words("ˆvt non-\nstationary") == ["nonstationary"]
