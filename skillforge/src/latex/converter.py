"""Generate -> compile -> grade -> repair loop for document-to-LaTeX conversion.

This is the same bounded refinement loop SkillForge uses for code:
the model writes LaTeX for each body chunk, the document is compiled and graded
against the source, and only failing chunks are repaired. The best attempt is kept.
Model weights never change.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from src.agents.model_router import router_of
from src.latex.compiler import compile_latex
from src.latex.graders import Grade, check_structure, content_units, grade
from src.latex.render import (FORMATS, assemble, chunk_for_line, describe_blocks, fallback_latex, make_chunks,
                              source_figure_widths,
                              captions_above_tables, upright_math_words)
from src.utils.parsing import strip_markdown_fence

DEFAULT_MAX_ATTEMPTS = 3
MODES = ("hybrid", "model")
# Parts with these blocks need the model's judgement (real LaTeX math, table layout,
# attaching captions). Text, headings, lists and code have one exact LaTeX form,
# which the rules produce directly.
MODEL_KINDS = {"table", "equation", "figure"}
HARD_PART_EQUATIONS = 3          # a part with this many equations starts on the larger model
LONG_EQUATION_CHARACTERS = 120
LARGE_TABLE_CELLS = 40
MAX_OUTPUT_TOKENS = 4096

_FORMAT_NAMES = {"article": "standard article", "ieee": "IEEE conference paper (IEEEtran)"}
_FIGURE_WIDTH = {"article": r"0.8\textwidth", "ieee": r"\columnwidth"}

SYSTEM_PROMPT = r"""You convert a structured description of part of a document into LaTeX body code.

Output rules:
- Return only LaTeX for the given part, inside one ```latex code block.
- Never write \documentclass, \usepackage, \begin{document}, \end{document}, \maketitle, \title, \author or a bibliography. The template provides them.
- Copy every word of the source text exactly and in the same order. Do not summarize, shorten, reword, translate, explain or add any text.
- Create structure only where the description marks it. Never add a heading without [H1]-[H4], a table without [TABLE],
  a figure or \includegraphics without [FIGURE], or a list without [UL]/[OL]. Text that mentions "Table 1" or "Fig. 2"
  inside a [P] is an ordinary paragraph.
- Text after a tag is ordinary text even when it starts with *, - or a number: keep those characters.
- The text in the description is already valid LaTeX: special characters are escaped and \textbf, \emph,
  \textsuperscript and \textsubscript are applied. Copy it exactly as given. Do not escape it again,
  do not remove its commands and do not add Markdown such as ** or *.

Block mapping:
- [H1] -> \section{...}, [H2] -> \subsection{...}, [H3] -> \subsubsection{...}, [H4] -> \paragraph{...}
- [P] -> the paragraph text followed by a blank line
- [QUOTE] -> \begin{quote} ... \end{quote}
- [UL level=n] -> \item inside itemize; [OL level=n] -> \item inside enumerate. Nest a new list for a higher level.
- [TABLE columns=n] ... [END TABLE] -> \begin{table}[htbp] \centering, then a tabular with exactly n columns,
  one row per "| ... |" line in the same order, cells separated by &, each row ended by \\, \hline between rows,
  then \end{table}. Keep every cell in its row and column. A cell starting with [span=k] covers k columns:
  write \multicolumn{k}{|c|}{text}. An empty cell stays empty. If a [CAPTION] next to the table describes it,
  write \caption{...} above the tabular.
- [FIGURE path] -> \begin{figure}[htbp] \centering \includegraphics[width=WIDTH]{path} \end{figure}.
  If a [CAPTION] next to the figure describes it, write \caption{...} after \includegraphics.
- In \caption{...} leave out a leading label such as "Table 1:" or "Figure 2." because LaTeX numbers captions itself.
- A [CAPTION] that belongs to no table or figure is a normal paragraph.
- [EQ] gives a displayed equation already written in LaTeX math: put it unchanged in
  \begin{equation} ... \end{equation}. Do not change, add or drop any term.
- Text may contain inline equations as $...$: keep them exactly where they are.
- [CODE] ... [END CODE] -> \begin{verbatim} with the lines exactly as given, without escaping, then \end{verbatim}."""


@dataclass
class AttemptRecord:
    number: int
    verdict: str
    compiled: bool
    coverage: float
    extra_ratio: float
    categories: list[str]
    chunks_written: list[int]
    model_calls: int
    compile_seconds: float
    problems: list[str] = field(default_factory=list)   # what the graders reported
    fallback: bool = False                              # parts rendered by rules, not the model
    models: dict = field(default_factory=dict)          # part number -> model that wrote it


@dataclass
class ConversionResult:
    verdict: str
    tex: str
    pdf: bytes | None
    grade: Grade
    attempts: list[AttemptRecord] = field(default_factory=list)
    best_attempt: int = 1
    stop_reason: str = ""
    model_calls: int = 0
    seconds: float = 0.0
    chunk_count: int = 0
    fallback_parts: list[int] = field(default_factory=list)   # 1-based: the model failed, rules took over
    rule_parts: list[int] = field(default_factory=list)       # 1-based: converted by rules by design
    model_route: list[dict] = field(default_factory=list)     # per part: model chosen / escalated, and why
    budget_plan: list[dict] = field(default_factory=list)     # per part: attempt budget and why
    mode: str = "hybrid"


def system_prompt(fmt: str) -> str:
    return SYSTEM_PROMPT.replace("WIDTH", _FIGURE_WIDTH[fmt])


def generation_prompt(chunk, total, fmt) -> str:
    return (
        f"Convert part {chunk.index + 1} of {total} of a document. Target: {_FORMAT_NAMES[fmt]}.\n\n"
        f"{describe_blocks(chunk.blocks)}\n\n"
        "Return the LaTeX for this part only."
    )


def repair_prompt(chunk, total, fmt, previous, issues) -> str:
    problems = "\n".join(f"- [{i.category.value}] {i.message}" for i in issues)
    hints = []
    categories = {i.category.value for i in issues}
    if "MISSING_CONTENT" in categories:
        hints.append("Missing text is often caused by an unescaped % (it starts a comment) "
                     "or by shortening the text. Copy the source text exactly.")
    if "HALLUCINATED_CONTENT" in categories:
        hints.append("Remove any words that are not in the source description.")
    if "LATEX_COMPILE_ERROR" in categories:
        hints.append("Check special characters (& % $ # _ { }) and that every \\begin has a matching \\end.")
    return (
        f"Your LaTeX for part {chunk.index + 1} of {total} ({_FORMAT_NAMES[fmt]}) has problems. "
        "Fix all of them and return the complete corrected LaTeX for this part only.\n\n"
        f"Source description:\n{describe_blocks(chunk.blocks)}\n\n"
        f"Your previous LaTeX:\n```latex\n{previous}\n```\n\n"
        f"Problems found by the compiler and checkers:\n{problems}\n"
        + ("\n" + "\n".join(hints) + "\n" if hints else "")
        + "\nKeep everything that was already correct."
    )


def needs_model(chunk) -> bool:
    # An equation rebuilt from a PDF and verified by recompiling it (pdf_verify) is
    # already exact LaTeX: the model could only change it, so it does not need one.
    return any(block.kind in MODEL_KINDS and not (block.kind == "equation" and getattr(block, "verified", False))
               for block in chunk.blocks)


def part_difficulty(chunk):
    """(hard, reason) for a part that needs the model, from what it contains."""
    equations = [b for b in chunk.blocks if b.kind == "equation"]
    tables = [b for b in chunk.blocks if b.kind == "table"]
    figures = [b for b in chunk.blocks if b.kind == "figure"]
    reasons = []
    if len(equations) >= HARD_PART_EQUATIONS:
        reasons.append(f"{len(equations)} equations")
    if any(len(b.math or "") > LONG_EQUATION_CHARACTERS for b in equations):
        reasons.append("a long equation")
    if any(len(b.rows) * max(len(r) for r in b.rows) > LARGE_TABLE_CELLS for b in tables):
        reasons.append("a large table")
    if len(tables) + len(figures) >= 3:
        reasons.append(f"{len(tables) + len(figures)} tables and figures")
    if reasons:
        return True, "contains " + ", ".join(reasons)
    found = [f"{n} {kind}{'s' if n != 1 else ''}" for n, kind in
             ((len(equations), "equation"), (len(tables), "table"), (len(figures), "figure")) if n]
    return False, ("contains only " + ", ".join(found)) if found else "contains only text"


def convert_document(model, client, fmt="article", *, max_attempts=None,
                     temperature=0.2, seed=None, compile_fn=compile_latex, progress=None,
                     mode="hybrid") -> ConversionResult:
    """Convert a DocumentModel to LaTeX with bounded, feedback-driven repair.

    mode="hybrid" converts parts that contain only text, headings, lists or code by
    rule and sends only parts with tables, equations or figures to the model;
    mode="model" sends every part to the model. Both are checked the same way.
    max_attempts=None lets each part's content decide its budget (2 for simple parts,
    3 for complex ones). With an automatic client (model="auto") each part starts on
    the faster or the larger model by its content and moves to the larger model
    after a failed attempt."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of: {', '.join(MODES)}")
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of: {', '.join(FORMATS)}")
    if max_attempts is not None and max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    say = progress or (lambda message: None)
    started = time.monotonic()
    if hasattr(client, "keep_loaded"):
        # Conversion only needs the LaTeX compiler, which is light, so keep even a large
        # model in memory between parts instead of reloading it for every request.
        client.keep_loaded = True
    router = router_of(client)
    chunks = make_chunks(model.body)
    units = content_units(model, chunks)
    model_parts = [c.index for c in chunks if mode == "model" or needs_model(c)]
    rule_parts = set(range(len(chunks))) - set(model_parts)
    latex = [fallback_latex(c, fmt) if c.index in rule_parts else "" for c in chunks]
    if rule_parts:
        say(f"{len(rule_parts)} of {len(chunks)} parts have only text, headings, lists, code or verified "
            "equations: converted by rule")

    budgets, plan, part_client, route = {}, [], {}, []
    for index in model_parts:
        hard, why = part_difficulty(chunks[index])
        budgets[index] = max_attempts if max_attempts is not None else (3 if hard else 2)
        plan.append(dict(part=index + 1, attempts=budgets[index],
                         reason=("set by you" if max_attempts is not None else f"{why}: {budgets[index]} attempts")))
        if router is not None:
            part_client[index] = router.large if hard else router.small
            route.append(dict(part=index + 1, kind="selected", model=part_client[index].model,
                              reason=("larger model: " if hard else "faster model: ") + why))
            say(f"part {index + 1}: {route[-1]['reason']} -> {route[-1]['model']}")
    used = {index: 0 for index in model_parts}
    attempts: list[AttemptRecord] = []
    best = None
    calls = 0
    previous_grade = None
    stop_reason = "attempt_limit"

    for number in range(1, max(budgets.values(), default=1) + 1):
        if previous_grade is None:
            targets = list(model_parts)
        else:
            failing = set(previous_grade.failing_chunks) & set(model_parts)
            targets = sorted(i for i in failing if used[i] < budgets[i])
            if not targets:
                # Either every failing part used its budget, or the remaining problems are
                # outside the model-written parts (e.g. template text): no call can fix them.
                stop_reason = "attempt_limit" if failing else "no_repairable_part"
                break
            for index in targets:
                if router is not None and part_client[index] is router.small:
                    part_client[index] = router.large          # escalate after a failed attempt
                    route.append(dict(part=index + 1, kind="escalated", model=router.large.model,
                                      reason="the faster model's attempt failed the checks"))
                    say(f"part {index + 1}: switching to {router.large.model} after a failed attempt")
        if router is not None:     # one model switch per round: faster-model parts first
            targets.sort(key=lambda i: part_client[i] is router.large)

        part_models = {}
        for index in targets:
            chunk = chunks[index]
            writer = client
            if router is not None:
                router._switch(part_client[index])
                writer = part_client[index]
            if previous_grade is None:
                prompt = generation_prompt(chunk, len(chunks), fmt)
                say(f"attempt {number}: writing part {index + 1}/{len(chunks)}")
            else:
                prompt = repair_prompt(chunk, len(chunks), fmt, latex[index], previous_grade.issues_for(index))
                say(f"attempt {number}: repairing part {index + 1}/{len(chunks)}")
            kwargs = {"max_output_tokens": MAX_OUTPUT_TOKENS}
            if seed is not None:
                from src.experiments import request_seed
                kwargs["seed"] = request_seed(seed, model.title, f"latex-chunk-{index}", number)
            raw = writer.generate(prompt, system=system_prompt(fmt), temperature=temperature, **kwargs)
            calls += 1
            used[index] += 1
            part_models[str(index + 1)] = getattr(writer, "model", None)
            latex[index] = source_figure_widths(captions_above_tables(upright_math_words(strip_markdown_fence(raw))),
                                                chunk)

        say(f"attempt {number}: compiling")
        evaluation = _evaluate(number, model, chunks, latex, fmt, compile_fn, units)
        result = evaluation.grade
        if evaluation.substituted:
            say(f"attempt {number}: part(s) {', '.join(str(i + 1) for i in sorted(evaluation.substituted))} "
                "broke compilation; the other parts were checked with a rule-based stand-in for them")
        attempts.append(_record(number, result, targets, calls, evaluation.seconds, models=part_models))
        say(f"attempt {number}: {result.verdict} (compiled={result.compiled}, coverage={result.coverage:.1%})")

        if best is None or result.rank() > best.grade.rank():
            best = evaluation
        if result.verdict == "PASS":
            stop_reason = "passed"
            break
        if result.verdict == "REVIEW":
            stop_reason = "review_required"
            break
        previous_grade = result

    tex, pdf, final_grade, best_number = best.tex, best.pdf, best.grade, best.number
    fallback = set(best.substituted) - rule_parts
    if final_grade.verdict == "FAIL":
        # Keep every part the model got right and render the parts that still fail by
        # rule. Repeat until no part has a blocking problem: a round can reveal more.
        document_latex = list(best.latex)       # already holds stand-ins for substituted parts
        current = best.document_grade
        while True:
            failing = set(current.failing_chunks) - fallback - rule_parts
            if not failing:
                break
            fallback |= failing
            for index in failing:
                document_latex[index] = fallback_latex(chunks[index], fmt)
            say(f"fallback: rendering part(s) {', '.join(str(i + 1) for i in sorted(fallback))} by rule")
            tex = assemble(model, document_latex, fmt)
            compiled = compile_fn(tex, model.images)
            _attribute_errors(compiled, tex, chunks, document_latex, fmt)
            current = grade(model, chunks, document_latex, fmt, compiled, units)
            pdf = compiled.pdf
        if fallback:
            final_grade = current
            if final_grade.verdict == "PASS":
                final_grade.verdict = "REVIEW"   # complete and checked, but not all parts are the model's work
            attempts.append(_record(len(attempts) + 1, final_grade, sorted(fallback), calls, 0.0, fallback=True))
            say(f"fallback: {final_grade.verdict} (compiled={final_grade.compiled}, coverage={final_grade.coverage:.1%})")
            best_number = len(attempts)
            stop_reason = "fallback_used"
    else:
        fallback = set()
    return ConversionResult(
        verdict=final_grade.verdict, tex=tex, pdf=pdf, grade=final_grade, attempts=attempts,
        best_attempt=best_number, stop_reason=stop_reason, model_calls=calls,
        seconds=round(time.monotonic() - started, 2), chunk_count=len(chunks),
        fallback_parts=[i + 1 for i in sorted(fallback)],
        rule_parts=[i + 1 for i in sorted(rule_parts)], mode=mode, model_route=route, budget_plan=plan,
    )


@dataclass
class _Evaluation:
    number: int
    latex: list[str]            # parts as compiled (rule-based stand-ins for substituted parts)
    tex: str
    pdf: bytes | None
    grade: Grade                # feedback: each model-written part's own problems
    document_grade: Grade       # the document exactly as compiled
    substituted: set[int]
    seconds: float


def _evaluate(number, model, chunks, latex, fmt, compile_fn, units) -> _Evaluation:
    """Compile and grade the model's parts. If some parts stop the document from
    compiling, substitute rule-based versions of just those parts and compile again,
    so every other part still gets its content checked in this round."""
    current = list(latex)
    substituted: set[int] = set()
    blocked = []                # problems of the substituted model parts, kept for repair
    seconds = 0.0
    while True:
        tex = assemble(model, current, fmt)
        compiled = compile_fn(tex, model.images)
        seconds += compiled.seconds or 0.0
        _attribute_errors(compiled, tex, chunks, current, fmt)
        document = grade(model, chunks, current, fmt, compiled, units)
        new = set(document.failing_chunks) - substituted
        if document.compiled or not new:
            break
        blocked += [issue for issue in document.issues if issue.chunk in new]
        substituted |= new
        for index in new:
            current[index] = fallback_latex(chunks[index], fmt)
    issues = [issue for issue in document.issues if issue.chunk not in substituted] + blocked
    verdict = "FAIL" if any(i.hard for i in issues) else "REVIEW" if issues else "PASS"
    # "compiled" describes the model's own LaTeX: a stand-in does not count.
    feedback = Grade(verdict, document.compiled and not substituted, document.coverage, document.extra_ratio, issues)
    return _Evaluation(number, current, tex, compiled.pdf, feedback, document, substituted, seconds)


def _record(number, result, targets, calls, seconds, *, fallback=False, models=None):
    return AttemptRecord(
        number, result.verdict, result.compiled, round(result.coverage, 4), round(result.extra_ratio, 4),
        result.categories, list(targets), calls, round(seconds, 2),
        [f"{'' if i.chunk is None else f'part {i.chunk + 1}: '}[{i.category.value}] {i.message}"
         for i in result.issues][:20],
        fallback=fallback, models=models or {},
    )


def _attribute_errors(compiled, tex, chunks, latex, fmt):
    """Tie compiler errors to the body chunk that caused them."""
    unplaced = []
    for error in compiled.errors:
        if error.line:
            error.chunk = chunk_for_line(tex, error.line)
        if error.chunk is None:
            unplaced.append(error)
    if not unplaced or not chunks:
        return
    # An error reported after the body (e.g. an unclosed environment) usually comes
    # from a chunk with a structural problem; otherwise every chunk is a suspect.
    suspects = [c.index for c in chunks if any(i.hard for i in check_structure(c, latex[c.index], fmt))]
    suspects = suspects or [c.index for c in chunks]
    for error in unplaced:
        error.chunk = suspects[0]
        for extra in suspects[1:]:
            compiled.errors.append(type(error)(error.message, error.line, error.context, extra))


def write_outputs(result: ConversionResult, model, out_dir, *, fmt, source, model_name) -> Path:
    """Write main.tex, images/, main.pdf (if compiled) and report.json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "main.tex").write_text(result.tex, encoding="utf-8")
    for image in model.images:
        target = out / image.name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(image.data)
    pdf_path = out / "main.pdf"
    if result.pdf:
        pdf_path.write_bytes(result.pdf)
    elif pdf_path.exists():
        pdf_path.unlink()
    report = {
        "source": str(source),
        "format": fmt,
        "model": model_name,
        "verdict": result.verdict,
        "stop_reason": result.stop_reason,
        "best_attempt": result.best_attempt,
        "compiled": result.grade.compiled,
        "content_coverage": round(result.grade.coverage, 4),
        "extra_word_ratio": round(result.grade.extra_ratio, 4),
        "issues": [
            {"category": i.category.value, "message": i.message, "part": None if i.chunk is None else i.chunk + 1,
             "blocking": i.hard}
            for i in result.grade.issues
        ],
        "attempts": [a.__dict__ for a in result.attempts],
        "parts": result.chunk_count,
        "fallback_parts": result.fallback_parts,
        "rule_parts": result.rule_parts,
        "model_route": result.model_route,
        "budget_plan": result.budget_plan,
        "mode": result.mode,
        "model_calls": result.model_calls,
        "seconds": result.seconds,
        "reader_warnings": model.warnings,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
