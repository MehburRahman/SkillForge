"""Compile LaTeX with a local engine and extract errors with line numbers."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_TIMEOUT_SECONDS = 300
_FILE_LINE_ERROR = re.compile(r"^(?:\./)?main\.tex:(\d+):\s*(.+)$")


@dataclass
class CompileError:
    message: str
    line: int | None = None
    context: str = ""
    chunk: int | None = None   # body chunk that contains the line, set by the converter


@dataclass
class CompileResult:
    success: bool
    pdf: bytes | None = None
    errors: list[CompileError] = field(default_factory=list)
    log: str = ""
    seconds: float = 0.0
    engine: str = ""
    missing_chars: list[str] = field(default_factory=list)   # characters the font could not print


def find_engine():
    """Return (name, path) of the LaTeX engine to use, or (None, None)."""
    configured = os.environ.get("SKILLFORGE_LATEX_ENGINE")
    if configured:
        return Path(configured).name, configured
    for name in ("tectonic", "pdflatex"):
        path = shutil.which(name)
        if path:
            return name, path
    return None, None


def compile_latex(tex: str, images=(), timeout=DEFAULT_TIMEOUT_SECONDS, engine=None) -> CompileResult:
    """Compile ``tex`` (plus image files) in a fresh temporary folder."""
    name, path = engine or find_engine()
    if path is None:
        raise RuntimeError(
            "No LaTeX engine found. Install Tectonic (brew install tectonic) "
            "or set SKILLFORGE_LATEX_ENGINE to a pdflatex/tectonic executable."
        )
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="skillforge-latex-") as folder:
        work = Path(folder)
        (work / "main.tex").write_text(tex, encoding="utf-8")
        for image in images:
            target = work / image.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(image.data)

        if name == "tectonic":
            command = [path, "--keep-logs", "--chatter", "minimal", "main.tex"]
        else:
            command = [path, "-interaction=nonstopmode", "-halt-on-error", "-file-line-error", "main.tex"]
        try:
            completed = subprocess.run(
                command, cwd=work, capture_output=True, text=True, timeout=timeout,
            )
            output = (completed.stdout or "") + (completed.stderr or "")
            returncode = completed.returncode
        except subprocess.TimeoutExpired:
            return CompileResult(
                success=False,
                errors=[CompileError(f"LaTeX compilation exceeded {timeout} seconds")],
                seconds=time.monotonic() - started, engine=name,
            )

        log_path = work / "main.log"
        log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        pdf_path = work / "main.pdf"
        pdf = pdf_path.read_bytes() if pdf_path.exists() else None

    errors = parse_errors(log + "\n" + output, tex)
    missing = sorted(set(re.findall(r"Missing character: There is no (.+?) \(", log)))
    success = returncode == 0 and pdf is not None
    if not success and not errors:
        errors = [CompileError(_last_lines(output) or "LaTeX compilation failed without a readable error")]
    return CompileResult(success, pdf if success else None, errors, log, time.monotonic() - started, name, missing)


def parse_errors(log: str, tex: str) -> list[CompileError]:
    """Read '! message' + 'l.N' pairs and 'main.tex:N: message' lines from a TeX log."""
    source_lines = tex.splitlines()
    errors: list[CompileError] = []
    seen = set()
    lines = log.splitlines()
    for index, line in enumerate(lines):
        message, number = None, None
        match = _FILE_LINE_ERROR.match(line.strip())
        if match:
            number, message = int(match.group(1)), match.group(2).strip()
        elif line.startswith("! "):
            message = line[2:].strip()
            for follow in lines[index + 1:index + 12]:
                found = re.match(r"^l\.(\d+)", follow)
                if found:
                    number = int(found.group(1))
                    break
        if not message or message.startswith("Emergency stop") or "job aborted" in message:
            continue
        key = (message, number)
        if key in seen:
            continue
        seen.add(key)
        context = source_lines[number - 1].strip() if number and 0 < number <= len(source_lines) else ""
        errors.append(CompileError(message, number, context[:200]))
    return errors[:10]


def _last_lines(text, count=5):
    return "\n".join(line for line in text.strip().splitlines()[-count:])
