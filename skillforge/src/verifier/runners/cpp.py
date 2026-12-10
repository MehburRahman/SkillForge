"""C++17 compilation, native assertion harnesses, stdio programs and HTTP servers.

Candidates and tests run as local processes (no container), like the Python and
JavaScript runners. One compilation serves a whole batch; every test then runs in
its own process and working directory.
"""
from dataclasses import replace
from functools import lru_cache
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from src.benchmark.execution_mode import ExecutionMode
from src.verifier.runners.base import ExecutionResult, Status, _normalize_input
from src.verifier.runners.process import execute

CPP_STANDARD = 'c++17'
COMPILE_TIMEOUT = 120
# Exit codes reserved by the assertion harness.
ASSERTION_EXIT = 3
EXCEPTION_EXIT = 4

# GCC's catch-all header is not shipped by libc++ (macOS). Benchmarks such as
# MultiPL-E include it, so supply an equivalent made of standard headers only.
_STDCXX_HEADERS = (
    # C library
    'cassert', 'cctype', 'cerrno', 'cfloat', 'cinttypes', 'climits', 'clocale', 'cmath', 'csetjmp',
    'csignal', 'cstdarg', 'cstddef', 'cstdint', 'cstdio', 'cstdlib', 'cstring', 'ctime', 'cwchar',
    'cwctype',
    # C++17 library (the set GCC's <bits/stdc++.h> provides)
    'algorithm', 'any', 'array', 'atomic', 'bitset', 'charconv', 'chrono', 'codecvt', 'complex',
    'condition_variable', 'deque', 'exception', 'forward_list', 'fstream', 'functional', 'future',
    'initializer_list', 'iomanip', 'ios', 'iosfwd', 'iostream', 'istream', 'iterator', 'limits',
    'list', 'locale', 'map', 'memory', 'mutex', 'new', 'numeric', 'optional', 'ostream', 'queue',
    'random', 'ratio', 'regex', 'scoped_allocator', 'set', 'shared_mutex', 'sstream', 'stack',
    'stdexcept', 'streambuf', 'string', 'string_view', 'system_error', 'thread', 'tuple',
    'type_traits', 'typeindex', 'typeinfo', 'unordered_map', 'unordered_set', 'utility',
    'valarray', 'variant', 'vector',
)


@lru_cache(maxsize=1)
def toolchain():
    """Return (compiler path, version line). Prefer an explicit override."""
    compiler = os.environ.get('SKILLFORGE_CXX') or shutil.which('clang++') or shutil.which('g++')
    if not compiler:
        raise RuntimeError('A C++17 compiler is missing. Install clang++ or g++ (Xcode Command Line Tools on macOS).')
    try:
        probe = subprocess.run([compiler, '--version'], capture_output=True, text=True, timeout=15, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f'C++ compiler {compiler} could not run: {exc}') from exc
    return compiler, (probe.stdout or probe.stderr).strip().splitlines()[0]


def preflight(execution_mode='stdio'):
    compiler, version = toolchain()
    return {'cpp_compiler': compiler, 'cpp_version': version, 'cpp_standard': CPP_STANDARD,
            'compile_timeout': COMPILE_TIMEOUT, 'executor': 'local'}


def _write_shim(root):
    bits = root / 'skillforge_include' / 'bits'
    bits.mkdir(parents=True, exist_ok=True)
    (bits / 'stdc++.h').write_text(''.join(f'#include <{name}>\n' for name in _STDCXX_HEADERS))
    return bits.parent


def compile_program(sources, output, include_dir):
    compiler, _ = toolchain()
    command = [compiler, f'-std={CPP_STANDARD}', '-O2', '-w', '-I', str(include_dir),
               '-o', str(output), *map(str, sources)]
    if Path(compiler).name.startswith(('g++', 'c++')) or 'clang' in Path(compiler).name:
        command.insert(1, '-fdiagnostics-color=never')
    return execute(command, '', str(output.parent), COMPILE_TIMEOUT)


def _harness(code, assertions):
    cases = '\n'.join(f'      case {i}: {{\n{assertion}\n      }} break;' for i, assertion in enumerate(assertions))
    # Trusted assertions report through a dedicated exit code, so a failed check
    # is a FAIL verdict while crashes and exceptions remain ERROR evidence.
    return code + f'''

// ---- SkillForge assertion harness ----
#include <cstdio>
#include <cstdlib>
#include <exception>
#undef assert
#define assert(condition) do {{ if (!(condition)) {{ std::fprintf(stderr, "Assertion failed: %s\\n", #condition); std::exit({ASSERTION_EXIT}); }} }} while (0)
int main(int skillforge_argc, char** skillforge_argv) {{
  if (skillforge_argc < 2) return 2;
  try {{
    switch (std::atoi(skillforge_argv[1])) {{
{cases}
      default: return 2;
    }}
  }} catch (const std::exception& skillforge_error) {{
    std::fprintf(stderr, "Uncaught exception: %s\\n", skillforge_error.what());
    return {EXCEPTION_EXIT};
  }} catch (...) {{
    std::fprintf(stderr, "Uncaught non-standard exception\\n");
    return {EXCEPTION_EXIT};
  }}
  return 0;
}}
'''


def _harness_line_offset(code):
    return code.count('\n') + 1


class CppRunner:
    suffix = '.cpp'

    def run_many(self, code, inputs, *, timeout, execution_mode, entry_point, on_progress=None,
                 compile_only=False):
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('timeout must be a finite positive number')
        if not inputs:
            return []
        environment = preflight(execution_mode)
        function = execution_mode == ExecutionMode.FUNCTION
        if function and any(not isinstance(a, str) or not a.strip() for a in inputs):
            raise ValueError('function tests must be non-empty native assertion source')
        with tempfile.TemporaryDirectory(prefix='skillforge-cpp-') as directory:
            root = Path(directory)
            include_dir = _write_shim(root)
            source = root / 'candidate.cpp'
            source.write_text(_harness(code, inputs) if function else code, encoding='utf-8')
            binary = root / 'candidate'
            if on_progress:
                on_progress('compilation', {})
            compilation = compile_program([source], binary, include_dir)
            stderr = compilation.stderr.replace(str(root) + '/', '')
            compilation = replace(compilation, stderr=stderr)
            if compilation.status == Status.TIMEOUT:
                results = [ExecutionResult(Status.TIMEOUT, '', 'C++ compilation timed out.\n' + stderr[:12000],
                                           compilation.exit_code) for _ in inputs]
            elif compilation.status != Status.PASS:
                if 'error' not in stderr:
                    raise RuntimeError('C++ build could not complete: ' + stderr[-3000:])
                if function:
                    offset = _harness_line_offset(code)
                    stderr = re.sub(r'candidate\.cpp:(\d+)',
                                    lambda m: ('candidate.cpp:' + m.group(1)) if int(m.group(1)) < offset
                                    else f'harness:{int(m.group(1)) - offset}', stderr)
                results = [ExecutionResult(Status.COMPILE_ERROR, '', stderr[:12000], compilation.exit_code)
                           for _ in inputs]
            elif compile_only:
                results = [replace(compilation, stdout='') for _ in inputs]
            elif execution_mode == ExecutionMode.HTTP:
                if on_progress:
                    on_progress('server_testing', {'test_count': len(inputs)})
                from src.verifier.runners.http import run_local_http
                results = run_local_http([str(binary)], inputs, timeout)
            else:
                if on_progress:
                    on_progress('test_execution', {'test_count': len(inputs)})
                results = []
                for index, value in enumerate(inputs):
                    with tempfile.TemporaryDirectory(dir=root) as case_dir:
                        command = [str(binary)] + ([str(index)] if function else [])
                        result = execute(command, '' if function else _normalize_input(value), case_dir, timeout,
                                         env={'PATH': os.environ.get('PATH', ''), 'LANG': 'en_US.UTF-8'})
                        if function and result.status == Status.ERROR and result.exit_code == ASSERTION_EXIT:
                            result.status = Status.FAIL
                        results.append(result)
            results[0] = replace(results[0], compilation_seconds=compilation.duration_seconds,
                                 execution_environment=environment)
            return results
