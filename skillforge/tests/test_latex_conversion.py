import base64
import json
import re

import pytest

docx = pytest.importorskip("docx")
from docx.shared import Inches  # noqa: E402

from src.latex import graders  # noqa: E402
from src.latex.compiler import CompileError, CompileResult, find_engine, parse_errors  # noqa: E402
from src.latex.converter import convert_document, write_outputs  # noqa: E402
from src.latex.document import read_docx, strip_heading_number  # noqa: E402
from src.latex.graders import ConversionFailure, check_content, check_structure, content_units, letters  # noqa: E402
from src.latex.render import assemble, chunk_for_line, latex_escape, make_chunks  # noqa: E402

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="
)

CHUNK0 = r"""\section{Introduction}
Local models write LaTeX \& tables.

\begin{itemize}
\item First point
\item Second point
\end{itemize}
\begin{enumerate}
\item Numbered point
\end{enumerate}

\subsection{Background}
Background text with 50\% coverage."""

CHUNK1 = r"""\section{Results}
\begin{table}[htbp]
\centering
\caption{Table 1: Main results}
\begin{tabular}{|l|l|}
\hline
Metric & Value \\
\hline
Coverage & 100\% \\
\hline
\end{tabular}
\end{table}
\begin{figure}[htbp]
\centering
\includegraphics[width=\columnwidth]{images/image1.png}
\end{figure}

Closing paragraph."""


@pytest.fixture
def sample_docx(tmp_path):
    document = docx.Document()
    document.add_paragraph("Verified Conversion of Documents", style="Title")
    document.add_paragraph("Abstract—This paper studies 50% faster conversion.")
    document.add_paragraph("Index Terms—LaTeX, conversion")
    document.add_heading("1. Introduction", level=1)
    paragraph = document.add_paragraph("Local models write LaTeX ")
    paragraph.add_run("& tables.").bold = True
    document.add_paragraph("First point", style="List Bullet")
    document.add_paragraph("Second point", style="List Bullet")
    document.add_paragraph("Numbered point", style="List Number")
    document.add_heading("1.1 Background", level=2)
    document.add_paragraph("Background text with 50% coverage.")
    document.add_heading("2. Results", level=1)
    table = document.add_table(rows=2, cols=2)
    for r, row in enumerate([["Metric", "Value"], ["Coverage", "100%"]]):
        for c, text in enumerate(row):
            table.cell(r, c).text = text
    document.add_paragraph("Table 1: Main results", style="Caption")
    image = tmp_path / "dot.png"
    image.write_bytes(PNG)
    document.add_picture(str(image), width=Inches(1))
    document.add_paragraph("Closing paragraph.")
    document.add_heading("References", level=1)
    document.add_paragraph("[1] A. Author, Some paper, 2024.")
    path = tmp_path / "paper.docx"
    document.save(path)
    return path


# ---------------------------------------------------------------- reader

def test_reader_extracts_front_matter_body_and_references(sample_docx):
    model = read_docx(sample_docx, authors=["Mehbur Rahman"])

    assert model.title == "Verified Conversion of Documents"
    assert model.authors == ["Mehbur Rahman"]
    assert [b.text for b in model.abstract] == ["This paper studies 50% faster conversion."]
    assert model.keywords == "LaTeX, conversion"
    assert model.references == ["A. Author, Some paper, 2024."]

    kinds = [(b.kind, b.text) for b in model.body if b.kind != "figure"]
    assert kinds[0] == ("heading", "Introduction")            # "1." numbering removed
    assert ("heading", "Background") in kinds
    assert ("caption", "Table 1: Main results") in kinds
    bullets = [b for b in model.body if b.kind == "list_item"]
    assert [(b.text, b.ordered) for b in bullets] == [
        ("First point", False), ("Second point", False), ("Numbered point", True)]
    table = next(b for b in model.body if b.kind == "table")
    assert table.rows == [["Metric", "Value"], ["Coverage", "100%"]]
    assert model.images and model.images[0].name == "images/image1.png"
    bold = next(b for b in model.body if b.kind == "paragraph").runs
    assert [(r.text, r.bold) for r in bold] == [("Local models write LaTeX ", False), ("& tables.", True)]


def test_reader_keeps_word_equations_as_blocks(tmp_path):
    document = docx.Document()
    document.add_heading("Math", level=1)
    paragraph = document.add_paragraph()
    from lxml import etree
    m = "http://schemas.openxmlformats.org/officeDocument/2006/math"
    omath = etree.SubElement(paragraph._p, f"{{{m}}}oMath")
    run = etree.SubElement(omath, f"{{{m}}}r")
    etree.SubElement(run, f"{{{m}}}t").text = "E=mc2"
    path = tmp_path / "math.docx"
    document.save(path)

    model = read_docx(path)
    assert [(b.kind, b.text) for b in model.body] == [("heading", "Math"), ("equation", "E=mc2")]


def test_heading_numbers_are_removed():
    assert strip_heading_number("2.1 Method") == "Method"
    assert strip_heading_number("IV. RESULTS") == "RESULTS"
    assert strip_heading_number("Results") == "Results"


# ---------------------------------------------------------------- render

def test_escape_and_ieee_template(sample_docx):
    assert latex_escape("50% & $5_x") == r"50\% \& \$5\_x"
    assert latex_escape('J. Liu, "Is it correct?" (2023)') == "J. Liu, ``Is it correct?'' (2023)"
    model = read_docx(sample_docx, authors=["A", "B"])
    chunks = make_chunks(model.body)
    assert [c.blocks[0].text for c in chunks] == ["Introduction", "Results"]

    tex = assemble(model, ["BODY0", "BODY1"], "ieee")
    assert r"\documentclass[conference]{IEEEtran}" in tex
    assert r"\begin{IEEEkeywords}" in tex and r"\IEEEauthorblockN{A}" in tex
    assert r"50\% faster" in tex and r"\bibitem{ref1}" in tex
    line = next(i for i, text in enumerate(tex.splitlines(), 1) if text == "BODY1")
    assert chunk_for_line(tex, line) == 1
    assert r"\documentclass[11pt]{article}" in assemble(model, ["", ""], "article")


# ---------------------------------------------------------------- graders

def test_letters_ignore_case_spacing_hyphenation_and_accents():
    assert letters("Café  Con-\nversion, I. INTRO") == letters("cafe conversion i intro")


def test_content_check_reports_missing_and_out_of_order_text(sample_docx):
    model = read_docx(sample_docx)
    chunks = make_chunks(model.body)
    units = [u for u in content_units(model, chunks) if u.chunk == 0]
    # The two long paragraphs swap places, the short list items swap places and
    # the numbered item is lost.
    pdf = ("INTRODUCTION Background text with 50% coverage. Second point First point "
           "Local models write LaTeX & tables. Background")
    coverage, issues = check_content(units, pdf)

    categories = [(i.category, i.hard) for i in issues]
    assert (ConversionFailure.OUT_OF_ORDER, True) in categories           # moved text is an error
    assert (ConversionFailure.MISSING_CONTENT, True) in categories        # list item lost
    assert not any("First point" in i.message for i in issues)            # short text: presence only
    assert 0 < coverage < 1


def test_lost_meaningful_symbols_count_as_altered_text():
    from src.latex.graders import ContentUnit
    units = [ContentUnit(0, "paragraph", "* No academic titles may appear in 50% of the addresses.")]
    assert check_content(units, "* No academic titles may appear in 50% of the addresses.")[0] == 1.0
    coverage, issues = check_content(units, "No academic titles may appear in 50 of the addresses.")
    assert coverage == 0 and issues[0].category is ConversionFailure.MISSING_CONTENT


def test_caption_label_is_optional_because_latex_numbers_floats(sample_docx):
    model = read_docx(sample_docx)
    chunks = make_chunks(model.body)
    captions = [u for u in content_units(model, chunks) if u.kind == "caption"]
    assert [u.text for u in captions] == ["Main results"]
    coverage, issues = check_content(captions, "TABLE I\nMAIN RESULTS")
    assert coverage == 1.0 and issues == []


def test_structure_check_counts_headings_tables_and_figures(sample_docx):
    model = read_docx(sample_docx)
    results = make_chunks(model.body)[1]
    assert check_structure(results, CHUNK1, "ieee") == []

    broken = CHUNK1.replace(r"\section{Results}", "Results").replace(r"\begin{tabular}{|l|l|}", "")
    messages = [i.message for i in check_structure(results, broken + r"\usepackage{x}", "ieee")]
    assert any("\\section" in m for m in messages)
    assert any("tabular" in m for m in messages)
    assert any("\\usepackage" in m for m in messages)


def test_parse_errors_reads_tex_log_line_numbers():
    tex = "a\nb\n\\badcmd{x}\n"
    log = "! Undefined control sequence.\nl.3 \\badcmd\n           {x}\n"
    errors = parse_errors(log, tex)
    assert [(e.message, e.line, e.context) for e in errors] == [("Undefined control sequence.", 3, "\\badcmd{x}")]


# ---------------------------------------------------------------- loop

class ScriptedClient:
    model = "fake-coder"

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def generate(self, prompt, system=None, temperature=0.2, **kwargs):
        self.prompts.append(prompt)
        return "```latex\n" + self.responses.pop(0) + "\n```"


def fake_compile(tex, images=()):
    """Stand-in for a LaTeX engine: fails on \\badcmd, otherwise 'renders' plain text."""
    for number, line in enumerate(tex.splitlines(), 1):
        if "\\badcmd" in line:
            return CompileResult(False, errors=[CompileError("Undefined control sequence.", number, line)])
    # Like a PDF: title and author block are printed; packages and citation keys are not.
    front, body = tex[tex.index("\\title{"):].split(r"\begin{document}", 1)
    text = front + "\n" + re.sub(r"\\bibitem\{[^}]*\}", "", body)
    escaped = {r"\&": "\x01", r"\%": "\x02", r"\$": "\x03", r"\#": "\x04"}   # printed as symbols
    for command, mark in escaped.items():
        text = text.replace(command, mark)
    text = graders.detex(text)
    for symbol, mark in zip("&%$#", escaped.values()):
        text = text.replace(mark, symbol)
    return CompileResult(True, pdf=text.encode())


def test_loop_stops_when_only_template_text_is_wrong(sample_docx, plain_pdf_text):
    model = read_docx(sample_docx)
    client = ScriptedClient([CHUNK0, CHUNK1])

    def lose_title(tex, images=()):
        return fake_compile(tex.replace(r"\title{Verified Conversion of Documents}", r"\title{}"))

    result = convert_document(model, client, "article", compile_fn=lose_title, mode="model")

    assert result.verdict == "FAIL" and result.stop_reason == "no_repairable_part"
    assert result.model_calls == 2        # no wasted repair calls


@pytest.fixture
def plain_pdf_text(monkeypatch):
    monkeypatch.setattr(graders, "pdf_text", lambda pdf: pdf.decode())


def test_loop_repairs_only_the_part_that_lost_text(sample_docx, plain_pdf_text):
    model = read_docx(sample_docx)
    unescaped = CHUNK0.replace(r"50\%", "50%")       # % starts a comment and hides text
    client = ScriptedClient([unescaped, CHUNK1, CHUNK0])

    result = convert_document(model, client, "ieee", compile_fn=fake_compile, mode="model")

    assert result.verdict == "PASS"
    assert result.model_calls == 3
    assert [a.chunks_written for a in result.attempts] == [[0, 1], [0]]
    assert result.attempts[0].verdict == "FAIL" and "MISSING_CONTENT" in result.attempts[0].categories
    assert "[MISSING_CONTENT]" in client.prompts[2] and "unescaped %" in client.prompts[2]
    assert result.best_attempt == 2


def test_loop_routes_compiler_errors_to_the_failing_part(sample_docx, plain_pdf_text):
    model = read_docx(sample_docx)
    client = ScriptedClient([CHUNK0, CHUNK1 + "\n\\badcmd{x}", CHUNK1])

    result = convert_document(model, client, "article", compile_fn=fake_compile, mode="model")

    assert result.verdict == "PASS"
    assert result.attempts[0].compiled is False
    assert result.attempts[1].chunks_written == [1]
    assert "Undefined control sequence" in client.prompts[2]


def test_loop_keeps_the_best_attempt_when_budget_runs_out(sample_docx, plain_pdf_text, tmp_path):
    model = read_docx(sample_docx)
    worse = CHUNK1 + "\n\\badcmd{x}"
    client = ScriptedClient([CHUNK0.replace(r"50\%", "50%"), CHUNK1, worse])

    result = convert_document(model, client, "article", max_attempts=2, compile_fn=fake_compile, mode="model")

    # Attempt 2 broke compilation, so attempt 1 stays the base; its one failing part is
    # then rendered by rule, and the model's correct part 2 is kept.
    assert [a.verdict for a in result.attempts] == ["FAIL", "FAIL", "REVIEW"]
    assert result.attempts[1].compiled is False
    assert result.verdict == "REVIEW" and result.stop_reason == "fallback_used"
    assert result.fallback_parts == [1] and result.best_attempt == 3
    assert "\\caption{Table 1: Main results}" in result.tex        # model-written part kept
    out = write_outputs(result, model, tmp_path / "out", fmt="article", source=sample_docx, model_name="fake")
    report = json.loads((out / "report.json").read_text())
    assert report["verdict"] == "REVIEW" and report["fallback_parts"] == [1]
    assert (out / "images" / "image1.png").read_bytes() == PNG


# ------------------------------------------------------- real LaTeX engine

@pytest.mark.skipif(find_engine()[1] is None, reason="no LaTeX engine installed")
@pytest.mark.parametrize("fmt", ["article", "ieee"])
def test_real_compile_passes_all_checks(sample_docx, fmt):
    model = read_docx(sample_docx, authors=["Mehbur Rahman", "Tesha Akter"])
    width = r"0.8\textwidth" if fmt == "article" else r"\columnwidth"
    client = ScriptedClient([CHUNK0, CHUNK1.replace(r"\columnwidth", width)])

    result = convert_document(model, client, fmt, mode="model")

    assert result.grade.compiled, [i.message for i in result.grade.issues]
    assert result.verdict == "PASS", [i.message for i in result.grade.issues]
    assert result.pdf.startswith(b"%PDF")
    assert re.search(r"\\includegraphics\[width=[^\]]+\]\{images/image1.png\}", result.tex)


# ------------------------------------------- documents without Word styles

def _line(document, text, bold=False, font=None):
    paragraph = document.add_paragraph()
    run = paragraph.add_run(text)
    run.bold = bold
    if font:
        run.font.name = font
    return paragraph


@pytest.fixture
def wrapped_docx(tmp_path):
    """A PDF-to-Word style file: Normal style only, one paragraph per visual line."""
    d = docx.Document()
    d.core_properties.author = "Template Owner"            # metadata must not become the author
    _line(d, "Learning to Repair Programs with", bold=True)
    _line(d, "Local Language Models", bold=True)
    _line(d, "Ada Lovelace1 and Alan Turing2")
    _line(d, "1 Analytical Engines Lab, London, UK")
    _line(d, "ada@example.org", font="Courier New")
    _line(d, "Abstract. We study how execution feedback helps a small model repair")
    _line(d, "programs without retraining.")
    _line(d, "Keywords: program repair, testing")
    _line(d, "1 Introduction", bold=True)
    body = [
        "Language models write code that is often almost correct, and the remaining",
        "errors are found only when the program runs against real tests on the",
        "machine. We therefore execute every candidate before trusting it at all.",
        "Each candidate is compiled and run, its output is compared with the expected",
        "answer, and the result is turned into structured feedback for the next try,",
        "which keeps the loop bounded and lets the best attempt be selected at the",
        "end of the run instead of simply returning whatever came last from it.",
        "Short closing line.",
        "A second paragraph starts after a short line that ends a sentence, and it",
        "continues on this line.",
    ]
    for text in body[:3]:
        _line(d, text)
    _line(d, "2")                                            # page number between lines
    for text in body[3:]:
        _line(d, text)
    _line(d, "1.1 Method", bold=True)
    _line(d, " First bullet point of the list", font="Symbol")
    _line(d, " Second bullet point of the list", font="Symbol")
    for code in ["for i in range(3):", "begin", "    print(i)", "end"]:
        _line(d, code, font="Courier New")
    _line(d, "Read the full guide at the following page:")
    _line(d, "https://example.org/guides/", font="Courier New")
    _line(d, "repair-loop.html for the details of every step.")
    _line(d, "References", bold=True)
    _line(d, "1. Smith, J.: Testing Programs. J. Softw.")
    _line(d, "Eng. 12, 1-10 (2020)")
    _line(d, "2. Doe, A.: Repair Loops. In: Proc. ICSE, pp. 5-9 (2021)")
    path = tmp_path / "wrapped.docx"
    d.save(path)
    return path


def test_unstyled_wrapped_document_structure_is_inferred(wrapped_docx):
    model = read_docx(wrapped_docx)

    assert model.title == "Learning to Repair Programs with Local Language Models"
    assert model.authors == ["Ada Lovelace1 and Alan Turing2"]
    assert model.affiliations == ["1 Analytical Engines Lab, London, UK", "ada@example.org"]
    assert [b.text for b in model.abstract] == [
        "We study how execution feedback helps a small model repair programs without retraining."]
    assert model.keywords == "program repair, testing"
    assert model.references == ["Smith, J.: Testing Programs. J. Softw. Eng. 12, 1-10 (2020)",
                                "Doe, A.: Repair Loops. In: Proc. ICSE, pp. 5-9 (2021)"]
    assert any("no Word heading styles" in w for w in model.warnings)

    kinds = [(b.kind, b.level, b.text) for b in model.body]
    assert kinds[0] == ("heading", 1, "Introduction")
    paragraphs = [b.text for b in model.body if b.kind == "paragraph"]
    assert paragraphs[0].startswith("Language models write code") and paragraphs[0].endswith(
        "instead of simply returning whatever came last from it. Short closing line.")
    assert "2" not in paragraphs[0].split()                  # page number dropped
    assert paragraphs[1] == ("A second paragraph starts after a short line that ends a sentence, "
                             "and it continues on this line.")
    assert ("heading", 2, "Method") in kinds
    assert [b.text for b in model.body if b.kind == "list_item"] == [
        "First bullet point of the list", "Second bullet point of the list"]
    assert [b.text for b in model.body if b.kind == "code"] == ["for i in range(3):\nbegin\n    print(i)\nend"]
    assert paragraphs[2] == ("Read the full guide at the following page: "
                             "https://example.org/guides/repair-loop.html for the details of every step.")


def test_unstyled_document_with_real_paragraphs_is_not_merged(tmp_path):
    d = docx.Document()
    d.core_properties.author = "Template Owner"
    long_paragraphs = [
        ("This report describes the first phase of the project in detail. " * 4).strip(),
        ("The second paragraph is separate and discusses the evaluation plan. " * 4).strip(),
        ("Finally, the third paragraph lists the remaining work for next term. " * 4).strip(),
        ("A fourth paragraph covers risks and how the team will handle them. " * 4).strip(),
        ("The fifth paragraph summarises the budget and the timeline for delivery. " * 4).strip(),
    ]
    for text in long_paragraphs:
        _line(d, text)
    path = tmp_path / "plain.docx"
    d.save(path)

    model = read_docx(path)
    assert [b.text for b in model.body] == long_paragraphs    # nothing merged
    assert model.authors == []                                 # metadata author ignored
    assert model.title == "Untitled document"


def test_unstyled_conversion_renders_affiliations_and_code(wrapped_docx, plain_pdf_text):
    model = read_docx(wrapped_docx)
    chunks = make_chunks(model.body)
    tex = assemble(model, ["" for _ in chunks], "ieee")
    assert r"\IEEEauthorblockN{Ada Lovelace1 and Alan Turing2}" in tex
    assert r"\IEEEauthorblockA{1 Analytical Engines Lab, London, UK\\ ada@example.org}" in tex
    code_chunk = next(c for c in chunks if any(b.kind == "code" for b in c.blocks))
    issues = check_structure(code_chunk, "no verbatim here", "ieee")
    assert any("verbatim code block" in i.message for i in issues)


def test_styled_documents_group_code_lines_into_one_block(tmp_path):
    d = docx.Document()
    d.add_heading("Code", level=1)
    for code in ["def f(x):", "    return x + 1"]:
        _line(d, code, font="Consolas")
    _line(d, "Normal text after the code.")
    path = tmp_path / "code.docx"
    d.save(path)
    model = read_docx(path)
    assert [(b.kind, b.text) for b in model.body] == [
        ("heading", "Code"), ("code", "def f(x):\n    return x + 1"), ("paragraph", "Normal text after the code.")]
    assert model.warnings == []          # styled documents are not restructured


# ------------------------------------------------------------ rule fallback

@pytest.mark.skipif(find_engine()[1] is None, reason="no LaTeX engine installed")
@pytest.mark.parametrize("fixture", ["sample_docx", "wrapped_docx"])
def test_rule_fallback_alone_converts_documents_that_pass_every_check(fixture, request):
    from src.latex.compiler import compile_latex
    from src.latex.render import fallback_latex

    model = read_docx(request.getfixturevalue(fixture))
    chunks = make_chunks(model.body)
    for fmt in ("article", "ieee"):
        latex = [fallback_latex(chunk, fmt) for chunk in chunks]
        for chunk, part in zip(chunks, latex):
            assert check_structure(chunk, part, fmt) == []
        compiled = compile_latex(assemble(model, latex, fmt), model.images)
        result = graders.grade(model, chunks, latex, fmt, compiled, content_units(model, chunks))
        assert result.verdict == "PASS", [i.message for i in result.issues]


def test_loop_falls_back_by_rule_only_for_the_part_the_model_keeps_breaking(sample_docx, plain_pdf_text):
    model = read_docx(sample_docx)
    invented = CHUNK1 + "\n\\includegraphics{path/to/figure9}"     # an image that does not exist
    client = ScriptedClient([CHUNK0, invented, invented, invented])

    result = convert_document(model, client, "ieee", compile_fn=fake_compile, mode="model", max_attempts=3)

    assert result.verdict == "REVIEW" and result.stop_reason == "fallback_used"
    assert result.fallback_parts == [2]
    assert result.model_calls == 4
    assert result.attempts[-1].fallback and result.attempts[-1].chunks_written == [1]
    assert "Local models write LaTeX" in result.tex and "\\begin{itemize}" in result.tex   # model's part 1 kept
    assert "path/to/figure9" not in result.tex
    assert result.grade.coverage == 1.0


def test_font_size_changes_split_wrapped_lines(tmp_path):
    from docx.shared import Pt
    d = docx.Document()

    def sized(text, size, bold=False):
        run = d.add_paragraph().add_run(text)
        run.font.size = Pt(size)
        run.bold = bold

    sized("1 Results", 12, bold=True)
    body = "The evaluation ran every candidate on the visible tests and recorded each outcome in"
    for _ in range(6):
        sized(body, 10)
    sized("the history database, which the next step reads", 10)
    sized("Fig. 1. Pass rate per attempt across all of the training tasks in the", 9)
    sized("benchmark (Source: our runs)", 9)
    sized("after the repair round finished for the last of the tasks in the run.", 10)
    path = tmp_path / "sizes.docx"
    d.save(path)

    texts = [b.text for b in read_docx(path).body if b.kind == "paragraph"]
    assert texts[1] == "Fig. 1. Pass rate per attempt across all of the training tasks in the benchmark (Source: our runs)"
    assert texts[2] == "after the repair round finished for the last of the tasks in the run."
    assert texts[0].endswith("which the next step reads")


def test_author_lines_keep_superscripts_and_descriptions_are_ready_latex(tmp_path):
    d = docx.Document()
    _line(d, "A Short Title", bold=True)
    names = d.add_paragraph()
    names.add_run("Ada Lovelace")
    names.add_run("1").font.superscript = True
    _line(d, "1 Engines Lab & Co., London")
    _line(d, "Abstract. Costs fell by 50% for ~2 runs.")
    _line(d, "1 Intro", bold=True)
    p = d.add_paragraph()
    p.add_run("Use ")
    p.add_run("bold").bold = True
    p.add_run(" and 100% of R&D_x.")
    path = tmp_path / "front.docx"
    d.save(path)

    model = read_docx(path)
    tex = assemble(model, [""], "ieee")
    assert r"\IEEEauthorblockN{Ada Lovelace\textsuperscript{1}}" in tex
    assert r"\IEEEauthorblockA{1 Engines Lab \& Co., London}" in tex
    from src.latex.render import describe_blocks
    description = describe_blocks(model.body)
    assert "[H1] Intro" in description
    assert r"[P] Use \textbf{bold} and 100\% of R\&D\_x." in description
    assert "**" not in description


def test_markdown_markers_in_output_are_a_format_violation(sample_docx):
    model = read_docx(sample_docx)
    results = make_chunks(model.body)[1]
    issues = check_structure(results, CHUNK1 + "\n**Closing** paragraph.", "ieee")
    assert any("Markdown markers" in i.message for i in issues)
    verbatim = CHUNK1 + "\n\\begin{verbatim}\nx = a ** 2\n\\end{verbatim}"
    assert not any("Markdown" in i.message for i in check_structure(results, verbatim, "ieee"))


def test_a_part_that_breaks_compilation_does_not_hide_other_parts_problems(sample_docx, plain_pdf_text):
    model = read_docx(sample_docx)
    dropped = CHUNK0.replace("Background text with 50\\% coverage.", "")       # part 1 loses a paragraph
    broken = CHUNK1 + "\n\\badcmd{x}"                                          # part 2 breaks compilation
    client = ScriptedClient([dropped, broken, CHUNK0, CHUNK1])

    result = convert_document(model, client, "article", compile_fn=fake_compile, mode="model")

    first = result.attempts[0]
    assert first.compiled is False
    assert any(p.startswith("part 1: [MISSING_CONTENT]") for p in first.problems)        # found in round 1
    assert any(p.startswith("part 2: [LATEX_COMPILE_ERROR]") for p in first.problems)
    assert result.attempts[1].chunks_written == [0, 1]                                    # both repaired together
    assert result.verdict == "PASS" and result.model_calls == 4 and result.fallback_parts == []


def test_fallback_repeats_until_no_part_has_a_blocking_problem(sample_docx, plain_pdf_text):
    model = read_docx(sample_docx)
    dropped = CHUNK0.replace("Background text with 50\\% coverage.", "")
    broken = CHUNK1 + "\n\\badcmd{x}"
    client = ScriptedClient([dropped, broken] * 3)

    result = convert_document(model, client, "ieee", compile_fn=fake_compile, mode="model")

    assert result.fallback_parts == [1, 2]
    assert result.verdict == "REVIEW" and result.grade.coverage == 1.0
    assert "\\badcmd" not in result.tex and "Background text with 50\\% coverage." in result.tex


def test_page_numbers_glued_into_split_words_are_removed_only_when_they_fit_the_page_sequence(tmp_path):
    d = docx.Document()
    _line(d, "1 Notes", bold=True)
    line = "The results were measured on every machine in the laboratory and they were"
    lines = [line] * 3 + ["2", line, "reported as pub3", "lished numbers, while the MP7", "players were not part", "4"]
    for text in lines:
        _line(d, text)
    path = tmp_path / "pages.docx"
    d.save(path)

    text = next(b.text for b in read_docx(path).body if b.kind == "paragraph")
    assert "reported as published numbers" in text          # 3 sits between pages 2 and 4
    assert "MP7 players" in text                              # 7 is not next to a known page


def test_conversion_keeps_a_large_model_loaded_between_parts(sample_docx, plain_pdf_text):
    from src.agents.llm_client import LLMClient

    class Backend:
        def __init__(self):
            self.requests = []

        def show(self, model):
            return {"details": {"parameter_size": "14.8B"}}

        def chat(self, **request):
            self.requests.append(request)
            return {"message": {"content": [CHUNK0, CHUNK1][len(self.requests) - 1]}}

    client = LLMClient("qwen2.5-coder:14b")
    client._backend = Backend()
    result = convert_document(read_docx(sample_docx), client, "ieee", compile_fn=fake_compile, mode="model")

    assert result.verdict == "PASS"
    assert len(client._backend.requests) == 2
    assert all("keep_alive" not in request for request in client._backend.requests)


def test_reader_safety_net_warns_only_when_text_is_really_lost(sample_docx, wrapped_docx, tmp_path):
    for path in (sample_docx, wrapped_docx):
        assert not any("letters of the Word file" in w for w in read_docx(path).warnings)
    d = docx.Document()
    d.add_heading("Shapes", level=1)
    _line(d, "Normal paragraph.")
    from lxml import etree
    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    paragraph = d.paragraphs[-1]._p
    # text inside a text box, which the reader does not place
    box = etree.SubElement(etree.SubElement(paragraph, f"{{{w}}}r"), f"{{{w}}}pict")
    etree.SubElement(etree.SubElement(box, f"{{{w}}}r"), f"{{{w}}}t").text = "Hidden note"
    path = tmp_path / "box.docx"
    d.save(path)
    assert any("10 letters of the Word file" in w for w in read_docx(path).warnings)


# ------------------------------------------------------------ hybrid mode

def test_hybrid_sends_only_parts_with_tables_equations_or_figures_to_the_model(sample_docx, plain_pdf_text):
    model = read_docx(sample_docx)
    client = ScriptedClient([CHUNK1])               # only part 2 (table + figure) reaches the model

    result = convert_document(model, client, "ieee", compile_fn=fake_compile)

    assert result.mode == "hybrid" and result.rule_parts == [1]
    assert result.model_calls == 1 and len(client.prompts) == 1 and "[TABLE" in client.prompts[0]
    assert result.verdict == "PASS" and result.fallback_parts == []
    assert "Local models write LaTeX" in result.tex and "\\begin{itemize}" in result.tex


def test_hybrid_converts_a_plain_document_without_any_model_call(wrapped_docx, plain_pdf_text):
    model = read_docx(wrapped_docx)
    client = ScriptedClient([])                     # would fail if the model were asked

    result = convert_document(model, client, "article", compile_fn=fake_compile)

    assert result.model_calls == 0 and result.verdict == "PASS"
    assert result.rule_parts == list(range(1, result.chunk_count + 1))
    assert result.attempts[0].chunks_written == [] and result.stop_reason == "passed"


def test_hybrid_still_repairs_and_falls_back_for_model_parts(sample_docx, plain_pdf_text):
    model = read_docx(sample_docx)
    broken = CHUNK1 + "\n\\badcmd{x}"
    client = ScriptedClient([broken, broken, broken])

    result = convert_document(model, client, "ieee", compile_fn=fake_compile, max_attempts=3)

    assert result.model_calls == 3 and result.rule_parts == [1]
    assert result.fallback_parts == [2]              # the model part, not the rule part
    assert result.verdict == "REVIEW" and result.grade.coverage == 1.0


def test_unknown_mode_is_rejected(sample_docx):
    with pytest.raises(ValueError, match="mode must be one of"):
        convert_document(read_docx(sample_docx), ScriptedClient([]), "ieee", mode="fast")


def test_word_equations_keep_fractions_powers_sums_and_roots():
    from lxml import etree
    from src.latex.document import omml_to_text
    m = "http://schemas.openxmlformats.org/officeDocument/2006/math"
    xml = f"""<m:oMath xmlns:m="{m}">
      <m:r><m:t>P=</m:t></m:r>
      <m:f><m:num><m:r><m:t>TP</m:t></m:r></m:num><m:den><m:r><m:t>TP+FP</m:t></m:r></m:den></m:f>
      <m:r><m:t>,  E=</m:t></m:r>
      <m:sSup><m:e><m:r><m:t>m</m:t></m:r></m:e><m:sup><m:r><m:t>2</m:t></m:r></m:sup></m:sSup>
      <m:r><m:t>, S=</m:t></m:r>
      <m:nary><m:naryPr><m:chr m:val="∑"/></m:naryPr>
        <m:sub><m:r><m:t>i=1</m:t></m:r></m:sub><m:sup><m:r><m:t>n</m:t></m:r></m:sup>
        <m:e><m:sSub><m:e><m:r><m:t>x</m:t></m:r></m:e><m:sub><m:r><m:t>i</m:t></m:r></m:sub></m:sSub></m:e></m:nary>
      <m:r><m:t>, r=</m:t></m:r>
      <m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e><m:r><m:t>v</m:t></m:r></m:e></m:rad>
      <m:d><m:e><m:r><m:t>a</m:t></m:r></m:e><m:e><m:r><m:t>b</m:t></m:r></m:e></m:d>
    </m:oMath>"""
    text = omml_to_text(etree.fromstring(xml))
    assert "".join(text.split()) == "P=(TP)/(TP+FP),E=m^(2),S=∑_(i=1)^(n)x_(i),r=sqrt(v)(a,b)"


@pytest.mark.skipif(find_engine()[1] is None, reason="no LaTeX engine installed")
def test_numeric_table_cells_are_kept_while_page_numbers_are_dropped():
    from src.latex.compiler import compile_latex
    tex = (r"\documentclass{article}\begin{document}"
           r"\begin{tabular}{|l|l|}\hline Stage & Count \\ \hline Repair & 101 \\ \hline Hidden & 97 \\ \hline"
           r"\end{tabular}\end{document}")
    text = graders.pdf_text(compile_latex(tex).pdf)
    assert "101" in text.split() and "97" in text.split()
    assert not text.strip().endswith("\n1")          # the article page number is dropped


@pytest.mark.skipif(find_engine()[1] is None, reason="no LaTeX engine installed")
def test_characters_the_font_cannot_print_are_reported_for_the_part_that_used_them(sample_docx):
    from src.latex.compiler import compile_latex
    model = read_docx(sample_docx)
    chunks = make_chunks(model.body)
    latex = [CHUNK0, CHUNK1 + "\n\\begin{equation} ȳ = 1 \\end{equation}"]   # ȳ in math mode
    compiled = compile_latex(assemble(model, latex, "ieee"), model.images)
    assert "ȳ" in compiled.missing_chars
    result = graders.grade(model, chunks, latex, "ieee", compiled, content_units(model, chunks))
    issue = next(i for i in result.issues if "cannot print" in i.message)
    assert issue.chunk == 1 and issue.hard and result.verdict == "FAIL"


def test_caption_labels_are_not_shown_to_the_model_next_to_a_float(sample_docx):
    from src.latex.render import describe_blocks
    blocks = make_chunks(read_docx(sample_docx).body)[1].blocks
    description = describe_blocks(blocks)
    assert "[CAPTION] Main results" in description and "Table 1" not in description
    caption_only = [b for b in blocks if b.kind == "caption"]          # no float: keep the text as written
    assert "[CAPTION] Table 1: Main results" in describe_blocks(caption_only)


def test_author_styled_affiliation_lines_become_affiliations(tmp_path):
    from docx.enum.style import WD_STYLE_TYPE
    d = docx.Document()
    d.styles.add_style("Author", WD_STYLE_TYPE.PARAGRAPH)
    d.add_paragraph("A Title", style="Title")
    d.add_paragraph("Ada Lovelace, Alan Turing", style="Author")
    d.add_paragraph("Department of Computing, Example University", style="Author")
    d.add_paragraph("ada@example.org", style="Author")
    d.add_heading("Intro", level=1)
    _line(d, "Text.")
    path = tmp_path / "authors.docx"
    d.save(path)
    model = read_docx(path)
    assert model.authors == ["Ada Lovelace, Alan Turing"]
    assert model.affiliations == ["Department of Computing, Example University", "ada@example.org"]


def test_words_inside_equations_are_set_as_upright_text():
    from src.latex.render import upright_math_words
    latex = (r"Text with Accuracy outside math."
             "\n\\begin{equation} Accuracy=\\frac{TP+TN}{TP+TN+FP+FN} \\end{equation}"
             "\n\\[ Loss = log(p) + \\text{Penalty} + \\alpha x \\]"
             "\n\\begin{equation*} F1=\\frac{2PR}{P+R} \\end{equation*}")
    fixed = upright_math_words(latex)
    assert "Text with Accuracy outside math." in fixed                      # prose untouched
    assert r"\text{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN}" in fixed            # word -> text, TP stays math
    assert r"\text{Loss} = \log(p) + \text{Penalty} + \alpha x" in fixed     # log -> operator, commands kept
    assert r"F1=\frac{2PR}{P+R}" in fixed                                   # short symbols unchanged
    assert upright_math_words(fixed) == fixed                               # applying twice changes nothing


def test_attempt_budget_is_chosen_per_part_from_its_content(tmp_path, plain_pdf_text):
    from src.latex.converter import part_difficulty
    from src.latex.document import Block
    simple = make_chunks([Block("table", rows=[["a", "b"], ["1", "2"]])])[0]
    many = make_chunks([Block("equation", math=f"x_{i}=1") for i in range(3)])[0]
    assert part_difficulty(simple) == (False, "contains only 1 table")
    assert part_difficulty(many) == (True, "contains 3 equations")

    d = docx.Document()
    d.add_heading("Maths", level=1)
    from lxml import etree
    m = "http://schemas.openxmlformats.org/officeDocument/2006/math"
    for i in range(3):
        p = d.add_paragraph()
        omath = etree.SubElement(p._p, f"{{{m}}}oMath")
        etree.SubElement(etree.SubElement(omath, f"{{{m}}}r"), f"{{{m}}}t").text = f"x{i}=1"
    path = tmp_path / "maths.docx"
    d.save(path)
    broken = "\\section{Maths}\n\\badcmd{x}"
    result = convert_document(read_docx(path), ScriptedClient([broken] * 3), "article", compile_fn=fake_compile)
    assert result.budget_plan == [{"part": 1, "attempts": 3, "reason": "contains 3 equations: 3 attempts"}]
    assert result.model_calls == 3                   # the complex part got three attempts


def test_auto_conversion_escalates_a_failed_part_to_the_larger_model(sample_docx, plain_pdf_text):
    from src.agents.model_router import ModelRouter, RoutedClient

    class Named(ScriptedClient):
        def __init__(self, name, responses):
            super().__init__(responses)
            self.model, self.released = name, 0

        def release(self):
            self.released += 1

    small = Named("qwen2.5-coder:7b", [CHUNK1 + "\n\\badcmd{x}"])
    large = Named("qwen2.5-coder:14b", [CHUNK1])

    result = convert_document(read_docx(sample_docx), RoutedClient(ModelRouter(small, large)), "ieee",
                              compile_fn=fake_compile)

    assert result.verdict == "PASS"
    assert [(r["kind"], r["model"]) for r in result.model_route] == [
        ("selected", "qwen2.5-coder:7b"), ("escalated", "qwen2.5-coder:14b")]
    assert [a.models for a in result.attempts] == [{"2": "qwen2.5-coder:7b"}, {"2": "qwen2.5-coder:14b"}]
    assert small.released == 1                  # the 7B is unloaded before the 14B runs


def test_upright_words_leave_environment_names_alone():
    from src.latex.render import upright_math_words
    latex = ("\\begin{equation}A=\\left(\\begin{matrix}a & b \\\\ c & d\\end{matrix}\\right)\\end{equation}"
             "\n\\[\\begin{aligned}Cost &= 1 \\\\ y &= 2\\end{aligned}\\]")
    fixed = upright_math_words(latex)
    assert "\\begin{matrix}" in fixed and "\\end{aligned}" in fixed
    assert "\\text{Cost}" in fixed and "\\text{matrix}" not in fixed
