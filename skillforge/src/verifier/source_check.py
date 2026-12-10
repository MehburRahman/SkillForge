"""Check source without executing a candidate or inventing task input."""

from pathlib import Path
import sys
import tempfile

from src.benchmark.language import Language
from src.verifier.runners import get_runner
from src.verifier.runners.base import Status
from src.verifier.runners.process import execute


def check_source(code, *, language='python', on_progress=None):
    language = Language(language)
    if language == Language.CPP:
        # Syntax and type checking only: a function-mode candidate has no main.
        from src.verifier.runners import cpp
        with tempfile.TemporaryDirectory(prefix='skillforge-source-check-') as directory:
            root = Path(directory)
            source = root / 'candidate.cpp'
            source.write_text(code, encoding='utf-8')
            compiler, _ = cpp.toolchain()
            result = execute([compiler, f'-std={cpp.CPP_STANDARD}', '-fsyntax-only', '-w',
                              '-fdiagnostics-color=never', '-I', str(cpp._write_shim(root)), str(source)],
                             '', directory, cpp.COMPILE_TIMEOUT)
            result.stderr = result.stderr.replace(directory + '/', '')
            if result.status == Status.ERROR:
                result.status = Status.COMPILE_ERROR
            return result
    if language in (Language.SCALA, Language.JAVA):
        return get_runner(language).run_many(
            code, [''], timeout=5, execution_mode='stdio', entry_point=None,
            compile_only=True, on_progress=on_progress,
        )[0]
    with tempfile.TemporaryDirectory(prefix='skillforge-source-check-') as directory:
        source = Path(directory) / ('candidate.py' if language == Language.PYTHON else 'candidate.cjs')
        source.write_text(code, encoding='utf-8')
        command = ([sys.executable, '-m', 'py_compile', str(source)]
                   if language == Language.PYTHON else ['node', '--check', str(source)])
        result = execute(command, '', directory, 10)
        if result.status == Status.ERROR:
            result.status = Status.COMPILE_ERROR
        return result
