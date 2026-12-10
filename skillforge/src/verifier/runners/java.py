"""Java 21 compilation, native assertion harnesses, stdio programs and HTTP servers.

Candidates and tests run as local JVM processes (no container). The candidate and
the trusted harness are compiled together once per batch; each test then runs in
a fresh JVM, matching the Scala runner's isolation between tests.
"""
from dataclasses import replace
from functools import lru_cache
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

from src.benchmark.execution_mode import ExecutionMode
from src.verifier.runners.base import ExecutionResult, Status, _normalize_input
from src.verifier.runners.process import execute

JAVA_FEATURE = '21'
COMPILE_TIMEOUT = 120
HEAP_MB = 256
PACKAGE = 'skillforge'
VENDOR = Path(__file__).resolve().parents[3] / 'tools' / '_vendor'
# Benchmarks translated from Python (MultiPL-E) represent tuples with javatuples.
JAVATUPLES = VENDOR / 'javatuples-1.2.jar'
JAVATUPLES_SHA256 = '2eda5b19d9820e1cc2f69fcd01639a715a673c11f8507e3d1ed593cf765d5e0a'
STANDARD_IMPORTS = ('java.util.*', 'java.util.function.*', 'java.util.stream.*', 'java.math.*',
                    'java.io.*', 'java.security.*', 'java.lang.reflect.*', 'org.javatuples.*')


@lru_cache(maxsize=1)
def toolchain():
    """Return (javac, java, version) for a JDK 21 installation."""
    homes = [os.environ.get('SKILLFORGE_JAVA_HOME', ''),
             '/opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home',
             '/usr/local/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home',
             '/usr/lib/jvm/java-21-openjdk-amd64', '/usr/lib/jvm/java-21-openjdk',
             os.environ.get('JAVA_HOME', '')]
    for home in homes:
        javac, java = Path(home) / 'bin' / 'javac', Path(home) / 'bin' / 'java'
        if home and javac.is_file() and java.is_file():
            try:
                probe = subprocess.run([str(java), '-version'], capture_output=True, text=True,
                                       timeout=15, check=True)
            except (OSError, subprocess.SubprocessError):
                continue
            version = (probe.stderr or probe.stdout).strip()
            if re.search(r'version "' + JAVA_FEATURE + r'[."]', version):
                return str(javac), str(java), version.splitlines()[0]
    raise RuntimeError('Install JDK 21 (for example: brew install openjdk@21) or set SKILLFORGE_JAVA_HOME.')


@lru_cache(maxsize=1)
def _check_vendor():
    import hashlib
    try:
        digest = hashlib.sha256(JAVATUPLES.read_bytes()).hexdigest()
    except OSError as exc:
        raise RuntimeError(f'Missing {JAVATUPLES}; download javatuples 1.2 from Maven Central.') from exc
    if digest != JAVATUPLES_SHA256:
        raise RuntimeError(f'{JAVATUPLES} does not match the pinned javatuples 1.2 checksum.')
    return str(JAVATUPLES)


def preflight(execution_mode='stdio'):
    javac, java, version = toolchain()
    _check_vendor()
    return {'java_compiler': javac, 'jvm': version, 'heap_mb': HEAP_MB,
            'compile_timeout': COMPILE_TIMEOUT, 'libraries': ['javatuples-1.2'], 'executor': 'local'}


_PUBLIC_CLASS = re.compile(r'^\s*public\s+(?:final\s+|abstract\s+)*(?:class|record|interface|enum)\s+([A-Za-z_]\w*)', re.M)
_PACKAGE_LINE = re.compile(r'^\s*package\s+[\w.]+\s*;', re.M)


def main_class_name(code):
    """The class that must hold main for stdio/HTTP programs."""
    match = _PUBLIC_CLASS.search(code)
    if match:
        return match.group(1)
    match = re.search(r'\bclass\s+([A-Za-z_]\w*)[^{]*\{[^}]*?public\s+static\s+void\s+main\s*\(', code, re.S)
    return match.group(1) if match else 'Main'


def _source_name(code, fallback):
    match = _PUBLIC_CLASS.search(code)
    return (match.group(1) if match else fallback) + '.java'


def _harness(assertions):
    # One method per test: a body ending in `throw` stays valid (no unreachable
    # `break`), and large literal suites cannot exceed the JVM's 64 KB method limit.
    checks = '\n'.join(f'    static void check{i}() throws Throwable {{\n{assertion}\n    }}'
                       for i, assertion in enumerate(assertions))
    cases = '\n'.join(f'                case {i}: check{i}(); break;' for i in range(len(assertions)))
    imports = '\n'.join(f'import {name};' for name in STANDARD_IMPORTS)
    return f'''package {PACKAGE};
{imports}
import static {PACKAGE}.Solution.*;

public class SkillForgeChecks {{
{checks}

    public static void main(String[] args) throws Exception {{
        java.nio.file.Path outcome = java.nio.file.Paths.get(args[1]);
        String verdict = "pass";
        try {{
            switch (Integer.parseInt(args[0])) {{
{cases}
                default: throw new IllegalArgumentException("Unknown test");
            }}
        }} catch (AssertionError failure) {{
            System.err.println(failure);
            verdict = "fail";
        }} catch (Throwable failure) {{
            failure.printStackTrace();
            verdict = "error";
        }}
        java.nio.file.Files.writeString(outcome, verdict);
    }}
}}
'''


class JavaRunner:
    suffix = '.java'

    def run_many(self, code, inputs, *, timeout, execution_mode, entry_point, on_progress=None,
                 compile_only=False):
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('timeout must be a finite positive number')
        if not inputs:
            return []
        environment = preflight(execution_mode)
        javac, java, _ = toolchain()
        library = _check_vendor()
        function = execution_mode == ExecutionMode.FUNCTION
        if function and any(not isinstance(a, str) or not a.strip() for a in inputs):
            raise ValueError('function tests must be non-empty native assertion source')
        with tempfile.TemporaryDirectory(prefix='skillforge-java-') as directory:
            root = Path(directory)
            sources_dir, classes = root / 'src', root / 'classes'
            sources_dir.mkdir()
            classes.mkdir()
            if function:
                # A package lets the harness import the candidate's static methods
                # by name, exactly as benchmark assertions call them.
                candidate_code = _PACKAGE_LINE.sub('', code)
                candidate_code = f'package {PACKAGE};\n' + candidate_code
                candidate = sources_dir / _source_name(candidate_code, 'Solution')
                harness = sources_dir / 'SkillForgeChecks.java'
                harness.write_text(_harness(inputs), encoding='utf-8')
                sources = [candidate, harness]
                main = f'{PACKAGE}.SkillForgeChecks'
            else:
                candidate_code = code
                candidate = sources_dir / _source_name(code, 'Main')
                sources = [candidate]
                main = main_class_name(code)
            candidate.write_text(candidate_code, encoding='utf-8')
            if on_progress:
                on_progress('compilation', {})
            compilation = execute([javac, '-encoding', 'UTF-8', '-nowarn', '-proc:none', '-cp', library,
                                   '-d', str(classes), *map(str, sources)],
                                  '', str(root), COMPILE_TIMEOUT)
            stderr = compilation.stderr.replace(str(sources_dir) + '/', '')
            compilation = replace(compilation, stderr=stderr)
            classpath = f'{classes}{os.pathsep}{library}'
            if compilation.status == Status.TIMEOUT:
                results = [ExecutionResult(Status.TIMEOUT, '', 'Java compilation timed out.\n' + stderr[:12000],
                                           compilation.exit_code) for _ in inputs]
            elif compilation.status != Status.PASS:
                if 'error' not in stderr:
                    raise RuntimeError('Java build could not complete: ' + stderr[-3000:])
                results = [ExecutionResult(Status.COMPILE_ERROR, '', stderr[:12000], compilation.exit_code)
                           for _ in inputs]
            elif compile_only:
                results = [replace(compilation, stdout='') for _ in inputs]
            elif execution_mode == ExecutionMode.HTTP:
                if on_progress:
                    on_progress('server_testing', {'test_count': len(inputs)})
                from src.verifier.runners.http import run_local_http
                results = run_local_http([java, f'-Xmx{HEAP_MB}m', '-XX:ActiveProcessorCount=2',
                                          '-cp', classpath, main], inputs, timeout, jvm=True)
            else:
                if on_progress:
                    on_progress('test_execution', {'test_count': len(inputs)})
                results = []
                for index, value in enumerate(inputs):
                    with tempfile.TemporaryDirectory(dir=root) as case_dir:
                        outcome = Path(case_dir) / 'outcome'
                        command = [java, '-ea', f'-Xmx{HEAP_MB}m', '-XX:ActiveProcessorCount=2',
                                   '-XX:TieredStopAtLevel=1', '-Xshare:auto', '-cp', classpath, main]
                        if function:
                            command += [str(index), str(outcome)]
                        result = execute(command, '' if function else _normalize_input(value), case_dir, timeout,
                                         env={'PATH': os.environ.get('PATH', ''), 'LANG': 'en_US.UTF-8'})
                        if function and result.status == Status.PASS:
                            try:
                                marker = outcome.read_text()
                                if marker not in ('pass', 'fail', 'error'):
                                    raise ValueError('invalid marker')
                                result.status = Status(marker)
                            except (OSError, ValueError):
                                result.status = Status.ERROR
                                result.stderr += '\nFunction test did not complete its assertion harness.'
                        results.append(result)
            results[0] = replace(results[0], compilation_seconds=compilation.duration_seconds,
                                 execution_environment=environment)
            return results
