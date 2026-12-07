import pytest
from lxml import etree

docx = pytest.importorskip("docx")

from src.latex import graders  # noqa: E402
from src.latex.compiler import compile_latex, find_engine  # noqa: E402
from src.latex.document import read_docx  # noqa: E402
from src.latex.graders import ConversionFailure, check_structure, content_units, tabular_grids  # noqa: E402
from src.latex.math import math_signature, omml_to_latex  # noqa: E402
from src.latex.render import assemble, describe_blocks, fallback_latex, make_chunks, render_runs  # noqa: E402

M = "http://schemas.openxmlformats.org/officeDocument/2006/math"


def r(t): return f"<m:r><m:t xml:space='preserve'>{t}</m:t></m:r>"
def frac(a, b): return f"<m:f><m:num>{a}</m:num><m:den>{b}</m:den></m:f>"
def sub(e, s): return f"<m:sSub><m:e>{e}</m:e><m:sub>{s}</m:sub></m:sSub>"
def sup(e, s): return f"<m:sSup><m:e>{e}</m:e><m:sup>{s}</m:sup></m:sSup>"


def omath(body, para=False):
    inner = f"<m:oMath xmlns:m='{M}'>{body}</m:oMath>"
    return etree.fromstring(f"<m:oMathPara xmlns:m='{M}'>{inner}</m:oMathPara>" if para else inner)


MATRIX = ("<m:d><m:e><m:m><m:mr><m:e>" + r("a") + "</m:e><m:e>" + r("b") + "</m:e></m:mr>"
          "<m:mr><m:e>" + r("c") + "</m:e><m:e>" + r("d") + "</m:e></m:mr></m:m></m:e></m:d>")
LIMIT = ("<m:limLow><m:e>" + r("lim") + "</m:e><m:lim>" + r("n→∞") + "</m:lim></m:limLow>"
         + "<m:d><m:e>" + r("1+") + frac(r("1"), r("n")) + "</m:e></m:d>")
ARRAY = "<m:eqArr><m:e>" + r("x+y=2") + "</m:e><m:e>" + r("x−y=0") + "</m:e></m:eqArr>"
ACCENT = "<m:acc><m:accPr><m:chr m:val='̂'/></m:accPr><m:e>" + r("θ") + "</m:e></m:acc>" + r("=")
ROOT = "<m:rad><m:deg>" + r("3") + "</m:deg><m:e>" + r("x") + "</m:e></m:rad>"


def test_word_equations_translate_to_exact_latex():
    cases = {
        frac(r("TP+TN"), r("TP+FP")): r"\frac{TP+TN}{TP+FP}",
        MATRIX: r"\left(\begin{matrix}a & b \\ c & d\end{matrix}\right)",
        LIMIT: r"\lim _{n\to \infty }\left(1+\frac{1}{n}\right)",
        ARRAY: r"\begin{aligned}x+y=2 \\ x-y=0\end{aligned}",
        ACCENT + r("1"): r"\hat{\theta }=1",
        ROOT: r"\sqrt[3]{x}",
        "<m:func><m:fName>" + r("sin") + "</m:fName><m:e>" + r("x") + "</m:e></m:func>": r"\sin{x}",
        "<m:bar><m:barPr><m:pos m:val='top'/></m:barPr><m:e>" + r("z") + "</m:e></m:bar>": r"\overline{z}",
        r("Accuracy=") + sup(r("x"), r("2")): r"\text{Accuracy}={x}^{2}",
    }
    for body, expected in cases.items():
        assert omml_to_latex(omath(body)) == expected


def test_signature_ignores_layout_but_not_terms():
    exact = omml_to_latex(omath(LIMIT))
    assert math_signature(exact) == math_signature(r"\lim_{n \rightarrow \infty} \left( 1 + \frac{1}{n} \right)")
    assert math_signature(exact) != math_signature(r"\lim_{n \to \infty} \left( 1 + \frac{2}{n} \right)")
    assert math_signature(omml_to_latex(omath(ARRAY))) == math_signature(r"x + y &= 2 \\ x - y &= 0")


@pytest.fixture
def rich_docx(tmp_path):
    d = docx.Document()
    d.add_heading("Model", level=1)
    p = d.add_paragraph("We write ")
    p._p.append(omath(sub(r("s"), r("i"))))
    p.add_run(" for the score of task i and ")
    p._p.append(omath(ACCENT + r("0.5")))
    p.add_run(" for the estimate.")
    d.add_paragraph()._p.append(omath(LIMIT, para=True))
    d.add_paragraph()._p.append(omath(MATRIX))           # alone on its line: displayed
    d.add_heading("Results", level=1)
    table = d.add_table(rows=3, cols=3)
    table.style = "Table Grid"
    for i, row in enumerate([["Model", "Pass rate", ""], ["7B", "77.5%", "84.2%"], ["14B", "80.0%", "90.0%"]]):
        for j, value in enumerate(row):
            table.cell(i, j).text = value
    table.cell(0, 1).merge(table.cell(0, 2)).text = "Pass rate"     # header spans two columns
    path = tmp_path / "rich.docx"
    d.save(path)
    return path


def test_reader_keeps_inline_equations_inline_and_reads_merged_cells(rich_docx):
    model = read_docx(rich_docx)
    paragraph = model.body[1]
    assert paragraph.kind == "paragraph"
    assert render_runs(paragraph.runs) == (r"We write ${s}_{i}$ for the score of task i and "
                                           r"$\hat{\theta }=0.5$ for the estimate.")
    equations = [b for b in model.body if b.kind == "equation"]
    assert [b.latex for b in equations] == [omml_to_latex(omath(LIMIT)), omml_to_latex(omath(MATRIX))]
    table = next(b for b in model.body if b.kind == "table")
    assert table.rows[0] == ["Model", "Pass rate"] and table.spans[0] == [1, 2]
    description = describe_blocks(make_chunks(model.body)[1].blocks)
    assert "| Model | [span=2] Pass rate |" in description


def test_content_check_splits_paragraphs_around_inline_equations(rich_docx):
    model = read_docx(rich_docx)
    units = [u.text for u in content_units(model, make_chunks(model.body)) if u.kind == "paragraph"]
    assert units == ["We write ", " for the score of task i and ", " for the estimate."]


def test_equation_check_finds_changed_missing_and_reordered_equations(rich_docx):
    model = read_docx(rich_docx)
    part = make_chunks(model.body)[0]
    good = fallback_latex(part, "ieee")
    assert not [i for i in check_structure(part, good, "ieee") if i.category is ConversionFailure.EQUATION_MISMATCH]

    changed = good.replace(r"\frac{1}{n}", r"\frac{2}{n}")
    issues = [i.message for i in check_structure(part, changed, "ieee")]
    assert any("equation 3 differs from the original" in m for m in issues)

    dropped = good.replace(r"$\hat{\theta }=0.5$", "theta")
    issues = [i.message for i in check_structure(part, dropped, "ieee")]
    assert any("expected 4 equation(s) in this part, found 3" in m for m in issues)


def test_table_check_reads_cells_rows_and_merged_columns(rich_docx):
    model = read_docx(rich_docx)
    part = make_chunks(model.body)[1]
    good = fallback_latex(part, "ieee")
    assert r"\multicolumn{2}{|l|}{Pass rate}" in good
    assert not [i for i in check_structure(part, good, "ieee") if i.category is ConversionFailure.TABLE_STRUCTURE]

    booktabs = (r"\begin{table}[htbp]\centering\begin{tabular}{lcc}\toprule Model & \multicolumn{2}{c}{\textbf{Pass rate}}"
                r" \\ \midrule 7B & 77.5\% & 84.2\% \\ 14B & 80.0\% & 90.0\% \\ \bottomrule\end{tabular}\end{table}")
    assert tabular_grids(booktabs)[0][0] == [(1, "model"), (2, "passrate")]
    assert not check_structure(part, r"\section{Results}" + booktabs, "ieee")

    swapped = good.replace("77.5\\% & 84.2\\%", "84.2\\% & 77.5\\%")
    messages = [i.message for i in check_structure(part, swapped, "ieee")]
    assert any("table 1, row 2" in m for m in messages)
    unmerged = good.replace(r"\multicolumn{2}{|l|}{Pass rate}", "Pass rate & ")
    assert any("table 1, row 1" in i.message for i in check_structure(part, unmerged, "ieee"))


@pytest.mark.skipif(find_engine()[1] is None, reason="no LaTeX engine installed")
@pytest.mark.parametrize("fmt", ["article", "ieee"])
def test_rule_conversion_of_equations_and_merged_tables_compiles_and_passes(rich_docx, fmt):
    model = read_docx(rich_docx)
    chunks = make_chunks(model.body)
    latex = [fallback_latex(chunk, fmt) for chunk in chunks]
    compiled = compile_latex(assemble(model, latex, fmt), model.images)
    result = graders.grade(model, chunks, latex, fmt, compiled, content_units(model, chunks))
    assert result.verdict == "PASS", [i.message for i in result.issues]



def test_table_captions_are_moved_above_the_tabular():
    from src.latex.render import captions_above_tables
    below = ("\\begin{table}[htbp]\n\\centering\n\\begin{tabular}{|l|}\n\\hline A \\\\ \\hline\n\\end{tabular}\n"
             "\\caption{Pass rates {by} model}\\label{tab:x}\n\\end{table}")
    fixed = captions_above_tables(below)
    assert fixed.index("\\caption{Pass rates {by} model}\\label{tab:x}") < fixed.index("\\begin{tabular}")
    assert fixed.count("\\caption") == 1
    above = fixed
    assert captions_above_tables(above) == above                      # already correct: unchanged
