"""Check every equation rebuilt from a PDF by printing it again.

``pdf_reader`` rebuilds displayed equations from glyph positions and keeps the
multiset of glyphs the source PDF printed for each one (``Block.glyphs``). Here
all rebuilt equations are compiled in one LaTeX document, one per page; the
result is read back with the same reader and each page's glyphs are compared
with the source. An equation passes when both print exactly the same symbols
(order and spacing aside). A mismatch is either repaired by the model, with the
missing and extra symbols as evidence, or reported as a reader warning.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import re

from src.latex.compiler import compile_latex

PREAMBLE = r"""\documentclass{article}
\usepackage{amsmath,amssymb}
\pagestyle{empty}
\begin{document}
"""
MAX_REPAIRS = 2
REPAIR_SYSTEM = ("You fix LaTeX for one displayed equation. Reply with only the corrected LaTeX math "
                 "(no $, no \\[ \\], no equation environment, no explanation).")


@dataclass
class EquationCheck:
    index: int                    # position among the document's displayed equations (1-based)
    latex: str
    verified: bool
    missing: dict = field(default_factory=dict)   # printed by the PDF, absent from the LaTeX
    extra: dict = field(default_factory=dict)     # printed by the LaTeX, absent from the PDF
    repaired: bool = False
    error: str = ""


def verify_equations(document, client=None, *, max_repairs=MAX_REPAIRS, compile_fn=compile_latex,
                     progress=None, seed=None):
    """Verify (and, with ``client``, repair) the document's rebuilt equations in place."""
    say = progress or (lambda message: None)
    blocks = [b for b in document.body if b.kind == "equation" and getattr(b, "glyphs", None)]
    if not blocks:
        return []
    say(f"verifying {len(blocks)} rebuilt equation(s) by compiling them")
    printed = _print_all([b.latex for b in blocks], compile_fn)
    checks = []
    for number, (block, output) in enumerate(zip(blocks, printed), start=1):
        check = _compare(number, block.latex, block.glyphs, output)
        attempt = 0
        while not check.verified and client is not None and attempt < max_repairs:
            attempt += 1
            say(f"equation {number}: repairing (attempt {attempt}): {_describe(check)}")
            candidate = _repair(client, block, check, seed=seed, attempt=attempt)
            if not candidate or candidate == check.latex:
                continue
            retry = _compare(number, candidate, block.glyphs, _print_all([candidate], compile_fn)[0])
            if retry.verified or _distance(retry) < _distance(check):
                retry.repaired = True
                check = retry
                block.latex = candidate
        block.verified = check.verified
        if not check.verified:
            document.warnings.append(f"equation {number} could not be verified against the PDF "
                                     f"({_describe(check)}); check it: {block.latex}")
        checks.append(check)
    good = sum(c.verified for c in checks)
    say(f"equations verified: {good}/{len(checks)}" + (f", repaired {sum(c.repaired for c in checks)}"
                                                       if any(c.repaired for c in checks) else ""))
    return checks


def _print_all(latex_list, compile_fn):
    """Glyph multisets printed by each equation (one page each); None marks a compile error."""
    from src.latex.pdf_reader import printed_glyphs

    body = "".join(f"\\[\n{latex}\n\\]\n\\newpage\n" for latex in latex_list)
    result = compile_fn(PREAMBLE + body + "\\end{document}\n")
    if result.success and result.pdf:
        pages = printed_glyphs(result.pdf)
        if len(pages) == len(latex_list):
            return pages
    if len(latex_list) == 1:
        message = result.errors[0].message if getattr(result, "errors", None) else "compilation failed"
        return [message]
    # One bad equation stops the shared document: print them one at a time.
    return [_print_all([latex], compile_fn)[0] for latex in latex_list]


def _compare(number, latex, expected, output):
    if isinstance(output, str):
        return EquationCheck(number, latex, False, error=output)
    missing = dict(expected - output)
    extra = dict(output - expected)
    return EquationCheck(number, latex, not missing and not extra, missing, extra)


def _distance(check):
    if check.error:
        return float("inf")
    return sum(check.missing.values()) + sum(check.extra.values())


def _describe(check):
    if check.error:
        return f"does not compile: {check.error}"
    parts = []
    if check.missing:
        parts.append("missing " + " ".join(_symbols(check.missing)))
    if check.extra:
        parts.append("extra " + " ".join(_symbols(check.extra)))
    return "; ".join(parts)


def _symbols(counts):
    return [f"{char}×{count}" if count > 1 else char for char, count in sorted(counts.items())]


def _repair(client, block, check, *, seed=None, attempt=1):
    prompt = (
        "An equation was rebuilt from a PDF, but printing the LaTeX gives different symbols than the PDF.\n"
        f"Symbols of the PDF equation in reading order: {block.math}\n"
        f"Current LaTeX: {check.latex}\n"
        f"Problem: {_describe(check)}.\n"
        "Write the corrected LaTeX so it prints exactly the PDF's symbols: keep the structure "
        "(fractions, scripts, limits, roots, matrices) and change only what is wrong."
    )
    kwargs = {"max_output_tokens": 400}
    if seed is not None:
        from src.experiments import request_seed
        kwargs["seed"] = request_seed(seed, "pdf-equations", f"equation-{check.index}", attempt)
    try:
        raw = client.generate(prompt, system=REPAIR_SYSTEM, temperature=0.0, **kwargs)
    except Exception:
        return ""
    return _strip_math(raw)


def _strip_math(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:latex|tex)?\s*|\s*```$", "", text).strip()
    for opening, closing in ((r"\[", r"\]"), ("$$", "$$"), ("$", "$")):
        if text.startswith(opening) and text.endswith(closing) and len(text) > len(opening) + len(closing):
            text = text[len(opening):-len(closing)].strip()
    text = re.sub(r"^\\begin\{(equation|align|gather)\*?\}|\\end\{(equation|align|gather)\*?\}$", "", text).strip()
    return text.replace("\n", " ").strip()


def summary(checks):
    return {"equations": len(checks), "verified": sum(c.verified for c in checks),
            "repaired": sum(c.repaired for c in checks),
            "unverified": [{"equation": c.index, "latex": c.latex, "problem": _describe(c)}
                           for c in checks if not c.verified]}


__all__ = ["EquationCheck", "verify_equations", "summary", "Counter"]
