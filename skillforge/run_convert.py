"""Convert a Word (.docx) or PDF document to LaTeX (article or IEEE) with verified repair."""

import argparse
import sys
from pathlib import Path

from src.agents.llm_client import build_clients
from src.experiments import validate_seed
from src.latex import SUPPORTED_SUFFIXES, convert_document, read_document, write_outputs
from src.latex.render import FORMATS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Path to a .docx or born-digital .pdf file")
    parser.add_argument("--format", choices=FORMATS, default="article",
                        help="article (default) or ieee (IEEEtran conference template)")
    parser.add_argument("--mode", choices=("hybrid", "model"), default="hybrid",
                        help="hybrid (default): rules convert plain parts, the model only parts with "
                             "tables, equations or figures; model: the model converts every part")
    parser.add_argument("--out", help="Output folder (default: <input name>_latex next to the input)")
    parser.add_argument("--model", default="auto",
                        help="Ollama model, or auto (default): each part starts on qwen2.5-coder:7b or "
                             "qwen2.5-coder:14b by its content and moves to 14b after a failed attempt")
    parser.add_argument("--max-attempts", type=int, default=None,
                        help="Attempts per part (default: chosen per part, 2 for simple and 3 for complex parts)")
    parser.add_argument("--author", action="append", default=[],
                        help="Author name; repeat for several authors (overrides detection)")
    parser.add_argument("--seed", type=int, help="Base seed for reproducible model requests")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--context-window", type=int, default=8192,
                        help="Ollama context window in tokens (1024-32768)")
    args = parser.parse_args(argv)

    source = Path(args.input)
    if source.suffix.lower() not in SUPPORTED_SUFFIXES:
        parser.error("only .docx and .pdf files are supported")
    if not source.is_file():
        parser.error(f"file not found: {source}")
    if args.max_attempts is not None and args.max_attempts < 1:
        parser.error("--max-attempts must be at least 1")
    try:
        validate_seed(args.seed)
    except ValueError as exc:
        parser.error(str(exc))

    try:
        document = read_document(source, authors=args.author or None)
    except ValueError as exc:            # scanned or password-protected PDF
        parser.error(str(exc))
    client, _ = build_clients(model=args.model, context_window=args.context_window)
    if source.suffix.lower() == ".pdf":
        from src.latex.pdf_verify import verify_equations
        verify_equations(document, client, seed=args.seed, progress=lambda m: print(f"  {m}", flush=True))
    for warning in document.warnings:
        print(f"warning: {warning}")
    result = convert_document(
        document, client, args.format, max_attempts=args.max_attempts,
        temperature=args.temperature, seed=args.seed, progress=lambda m: print(f"  {m}", flush=True),
        mode=args.mode,
    )
    out = write_outputs(result, document, args.out or source.with_name(source.stem + "_latex"),
                        fmt=args.format, source=source, model_name=args.model)

    grade = result.grade
    print(f"\nVerdict: {result.verdict}  (best of {len(result.attempts)} attempt(s), stop: {result.stop_reason})")
    for step in result.model_route:
        print(f"Part {step['part']}: {step['kind']} {step['model']} ({step['reason']})")
    if result.rule_parts:
        print(f"Converted by rule: part(s) {', '.join(map(str, result.rule_parts))} of {result.chunk_count}")
    print(f"Compiled: {'yes' if grade.compiled else 'no'}   Content coverage: {grade.coverage:.1%}   "
          f"Model calls: {result.model_calls}   Time: {result.seconds:.0f}s")
    for issue in grade.issues[:10]:
        part = f"part {issue.chunk + 1}: " if issue.chunk is not None else ""
        print(f"  - [{issue.category.value}] {part}{issue.message}")
    print(f"\nOutput: {out}/main.tex" + (" and main.pdf" if result.pdf else "") + ", report.json")
    return 0 if result.verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
