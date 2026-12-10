"""C++/Java execution, HTTP in every language, and the MultiPL-E/MBPP+ conversion."""
import json
import shutil
import sys
from pathlib import Path

import pytest

import src.reinforcement_loop  # noqa: F401  (resolves the package import order)
from src.agents.code_prompts import execution_contract
from src.agents.compiler_quick_fixes import compiler_quick_fix
from src.agents.metaprompt_agent import _validate_prompt_contract
from src.benchmark.execution_mode import suggested_execution_mode, validate_execution
from src.feedback.evidence import bounded_diagnostic
from src.reinforcement_loop import _compile_error_count
from src.verifier.http_requirements import library_violations
from src.verifier.sandbox import run_code_many

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import convert_multipl_e as convert  # noqa: E402


def _has_cpp():
    return shutil.which('clang++') or shutil.which('g++')


def _has_java():
    try:
        from src.verifier.runners.java import toolchain
        toolchain()
        return True
    except RuntimeError:
        return False


needs_cpp = pytest.mark.skipif(not _has_cpp(), reason='C++ compiler not installed')
needs_java = pytest.mark.skipif(not _has_java(), reason='JDK 21 not installed')

SCENARIO = [{'requests': [
    {'method': 'GET', 'path': '/ping', 'body': '', 'expected_status': 200, 'expected_body': 'pong'},
    {'method': 'GET', 'path': '/other', 'body': '', 'expected_status': 404, 'expected_body': 'missing'}],
    'category': 'normal'}]


# ----------------------------------------------------------------- contracts
@pytest.mark.parametrize('language', ['python', 'javascript', 'scala', 'cpp', 'java'])
@pytest.mark.parametrize('mode', ['stdio', 'function', 'http'])
def test_every_language_supports_every_execution_mode(language, mode):
    entry = 'solve' if mode == 'function' else None
    assert validate_execution(language, mode, entry)[1] == mode
    contract = execution_contract(language, mode, entry)
    assert 'Return ONLY solution code' in contract
    if mode == 'http' and language == 'scala':
        assert 'SKILLFORGE_PORT_FILE' in contract
    elif mode == 'http':                  # a tested server writes the port file; the model writes handle()
        assert 'handle' in contract and 'do not create a server' in contract


@pytest.mark.parametrize('language, name', [('cpp', 'main'), ('cpp', 'class'), ('java', 'static'),
                                            ('java', 'main'), ('cpp', 'a-b'), ('java', '1x')])
def test_reserved_or_invalid_entry_points_are_rejected(language, name):
    with pytest.raises(ValueError, match='entry_point'):
        validate_execution(language, 'function', name)


def test_http_statements_suggest_http_for_any_language():
    assert suggested_execution_mode('Implement an HTTP service with GET /x', 'python') == 'http'
    assert suggested_execution_mode('Sum two numbers', 'cpp') == 'stdio'


def test_evolved_prompts_recognise_languages_by_whole_word():
    _validate_prompt_contract('Output only complete, runnable Java code.', 'java')
    _validate_prompt_contract('Output only complete, runnable JavaScript code.', 'javascript')
    _validate_prompt_contract('Output only complete, runnable C++ code.', 'cpp')
    with pytest.raises(ValueError, match='another language'):
        _validate_prompt_contract('Output only complete, runnable Java code, or JavaScript.', 'java')
    with pytest.raises(ValueError, match='retain'):
        _validate_prompt_contract('Output only complete, runnable JavaScript code.', 'java')


# -------------------------------------------------------------------- runners
@needs_cpp
def test_cpp_function_stdio_and_compile_errors():
    code = '#include <bits/stdc++.h>\nlong add(long a, long b) { return a + b; }\n'
    results = run_code_many(code, ['assert(add(2, 3) == 5);', 'assert(add(2, 3) == 6);',
                                   'throw std::runtime_error("boom");'],
                            language='cpp', execution_mode='function', entry_point='add')
    assert [r.status.value for r in results] == ['pass', 'fail', 'error']
    program = '#include <iostream>\nint main() { long a, b; std::cin >> a >> b; std::cout << a + b << "\\n"; }\n'
    assert [r.stdout.strip() for r in run_code_many(program, ['2 3', '10\n20'], language='cpp')] == ['5', '30']
    broken = run_code_many('int f( {', ['1'], language='cpp')[0]
    assert broken.status.value == 'compile_error' and 'error' in broken.stderr


@needs_java
def test_java_function_harness_tolerates_throwing_tests():
    code = 'class Solution { public static long add(long a, long b) { return a + b; } }\n'
    results = run_code_many(code, ['assert(add(2L, 3L) == 5L);', 'assert(add(2L, 3L) == 6L);',
                                   'throw new RuntimeException("boom");'],
                            language='java', execution_mode='function', entry_point='add')
    assert [r.status.value for r in results] == ['pass', 'fail', 'error']
    program = ('import java.util.*;\npublic class Main { public static void main(String[] a) {'
               ' Scanner s = new Scanner(System.in); System.out.println(s.nextLong() + s.nextLong()); } }\n')
    assert run_code_many(program, ['2 3'], language='java')[0].stdout.strip() == '5'


@needs_java
def test_java_suites_larger_than_one_method_limit_compile():
    code = 'import java.util.*;\nclass Solution { public static long size(ArrayList<Long> v) { return v.size(); } }\n'
    literal = 'new ArrayList<Long>(Arrays.asList(' + ', '.join(f'{i}L' for i in range(400)) + '))'
    tests = [f'assert(size({literal}) == 400L);'] * 60
    results = run_code_many(code, tests[:1] + [t + f' // {i}' for i, t in enumerate(tests[1:])],
                            language='java', execution_mode='function', entry_point='size', timeout=20)
    assert {r.status.value for r in results} == {'pass'}


PYTHON_SERVER = '''import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        ok = self.path == '/ping'
        body = b'pong' if ok else b'missing'
        self.send_response(200 if ok else 404)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *args):
        pass
server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
if os.environ.get('SKILLFORGE_PORT_FILE'):
    open(os.environ['SKILLFORGE_PORT_FILE'], 'w').write(str(server.server_address[1]))
server.serve_forever()
'''

NODE_SERVER = '''const http = require('node:http');
const fs = require('node:fs');
const server = http.createServer((req, res) => {
  const ok = req.url === '/ping';
  const body = ok ? 'pong' : 'missing';
  res.writeHead(ok ? 200 : 404, {'Content-Length': Buffer.byteLength(body)});
  res.end(body);
});
server.listen(0, '127.0.0.1', () => {
  if (process.env.SKILLFORGE_PORT_FILE) fs.writeFileSync(process.env.SKILLFORGE_PORT_FILE, String(server.address().port));
});
'''


@pytest.mark.parametrize('language, code', [('python', PYTHON_SERVER), ('javascript', NODE_SERVER)])
def test_interpreted_languages_serve_http_scenarios(language, code):
    result = run_code_many(code, SCENARIO, language=language, execution_mode='http', timeout=5)[0]
    assert result.status.value == 'pass', result.stderr
    assert result.http_startup['ready'] and len(result.http_observations) == 2


def test_http_failures_report_the_mismatched_request():
    wrong = PYTHON_SERVER.replace("b'pong'", "b'pang'")
    result = run_code_many(wrong, SCENARIO, language='python', execution_mode='http', timeout=5)[0]
    assert result.status.value == 'fail'
    assert result.http_failure['request_number'] == 1 and result.http_failure['actual']['body'] == 'pang'


@needs_java
def test_java_serves_http_scenarios():
    code = '''import com.sun.net.httpserver.*; import java.net.*; import java.nio.file.*; import java.nio.charset.StandardCharsets;
public class Main { public static void main(String[] a) throws Exception {
 HttpServer s = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
 s.createContext("/", ex -> { boolean ok = ex.getRequestURI().getPath().equals("/ping");
   byte[] b = (ok ? "pong" : "missing").getBytes(StandardCharsets.UTF_8);
   ex.sendResponseHeaders(ok ? 200 : 404, b.length); ex.getResponseBody().write(b); ex.close(); });
 s.start(); String f = System.getenv("SKILLFORGE_PORT_FILE");
 if (f != null) Files.writeString(Path.of(f), String.valueOf(s.getAddress().getPort())); } }
'''
    assert run_code_many(code, SCENARIO, language='java', execution_mode='http', timeout=5)[0].status.value == 'pass'


@needs_cpp
def test_cpp_serves_http_scenarios():
    code = r'''#include <bits/stdc++.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
int main() {
  int fd = socket(AF_INET, SOCK_STREAM, 0); int one = 1; setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in a{}; a.sin_family = AF_INET; a.sin_addr.s_addr = inet_addr("127.0.0.1"); a.sin_port = 0;
  bind(fd, (sockaddr*)&a, sizeof a); listen(fd, 16); socklen_t l = sizeof a; getsockname(fd, (sockaddr*)&a, &l);
  if (const char* p = getenv("SKILLFORGE_PORT_FILE")) std::ofstream(p) << ntohs(a.sin_port);
  while (true) {
    int c = accept(fd, nullptr, nullptr); if (c < 0) continue; std::string req; char buf[4096];
    while (req.find("\r\n\r\n") == std::string::npos) { ssize_t n = read(c, buf, sizeof buf); if (n <= 0) break; req.append(buf, n); }
    std::string path = req.substr(req.find(' ') + 1); path = path.substr(0, path.find(' '));
    bool ok = path == "/ping"; std::string body = ok ? "pong" : "missing";
    std::string r = std::string("HTTP/1.1 ") + (ok ? "200 OK" : "404 Not Found") + "\r\nContent-Length: "
        + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
    write(c, r.data(), r.size()); close(c);
  }
}
'''
    assert run_code_many(code, SCENARIO, language='cpp', execution_mode='http', timeout=5)[0].status.value == 'pass'


# ------------------------------------------------------------ repair support
def test_native_compiler_output_is_counted_and_trimmed_by_error_block():
    block = ("harness:3:12: error: no matching function for call to 'add'\n    3 | auto x = add(1);\n"
             "      |          ^~~\ncandidate.cpp:1:6: note: candidate function not viable\n")
    assert _compile_error_count(block * 3) == 3
    trimmed = bounded_diagnostic(block * 40 + 'x' * 5000)
    assert trimmed.startswith("harness:3:12: error") and len(trimmed) < 1500
    assert _compile_error_count('Main.java:4: error: cannot find symbol\nMain.java:9: error: x\n2 errors') == 2


@needs_cpp
def test_cpp_missing_header_quick_fix():
    from src.verifier.source_check import check_source
    code = 'long total(std::vector<long> v) { return std::accumulate(v.begin(), v.end(), 0L); }\n'
    failed = check_source(code, language='cpp')
    assert failed.status.value == 'compile_error'
    fixed, description = compiler_quick_fix(code, failed.stderr, language='cpp')
    assert check_source(fixed, language='cpp').status.value == 'pass' and 'bits/stdc++.h' in description


def test_cpp_posix_socket_calls_get_their_headers():
    from src.verifier.source_check import check_source
    code = ('#include <bits/stdc++.h>\nusing namespace std;\n'
            'int echo(int fd) { char b[8]; int n = read(fd, b, 8); send(fd, b, n, 0); return close(fd); }\n')
    failed = check_source(code, language='cpp')
    assert failed.status.value == 'compile_error'
    fixed, description = compiler_quick_fix(code, failed.stderr, language='cpp')
    assert check_source(fixed, language='cpp').status.value == 'pass'
    assert '<unistd.h>' in description and 'bits/stdc++.h' not in description
    assert compiler_quick_fix(fixed, failed.stderr, language='cpp') is None


@needs_java
def test_java_missing_import_quick_fix():
    from src.verifier.source_check import check_source
    code = 'class Solution { public static long f() { ArrayList<Long> a = new ArrayList<>(); return a.size(); } }\n'
    failed = check_source(code, language='java')
    fixed, description = compiler_quick_fix(code, failed.stderr, language='java')
    assert check_source(fixed, language='java').status.value == 'pass' and 'ArrayList' in description


def test_unrelated_compiler_errors_get_no_quick_fix():
    assert compiler_quick_fix('int f() { return x; }', "error: expected ';'", language='cpp') is None
    assert compiler_quick_fix('class A {}', 'error: incompatible types', language='java') is None


@pytest.mark.parametrize('language, code, problem', [
    ('python', 'import os\nimport requests\n', 'imports requests'),
    ('javascript', "const e = require('express');\nconst h = require('node:http');", 'requires express'),
    ('cpp', '#include <sys/socket.h>\n#include "httplib.h"\n', 'includes httplib.h'),
    ('java', 'import okhttp3.OkHttpClient;\nimport java.util.*;\n', 'imports okhttp3.OkHttpClient'),
])
def test_http_library_checks_use_each_languages_standard_library(language, code, problem):
    assert library_violations(code, False, language) == [problem]


# ---------------------------------------------------------------- conversion
def test_signatures_parse_into_types():
    sig = convert.signature('cpp', '#include<bits/stdc++.h>\nstd::vector<std::tuple<long, std::string>> f(std::vector<long> a, float b) {')
    assert sig.name == 'f' and sig.returns.kind == 'list' and sig.returns.args[0].kind == 'tuple'
    assert [t.kind for _, t in sig.params] == ['list', 'float']
    java = convert.signature('java', '    public static HashMap<String,Long> countIt(ArrayList<String> words) {')
    assert java.returns.kind == 'dict' and java.returns.boxed
    scala = convert.signature('scala', '    def pairs(xs : List[Tuple2[Long, Long]], k : Long) : Option[Long] = {')
    assert scala.params[0][1].args[0].kind == 'tuple' and scala.returns.kind == 'optional'


def test_typed_literals_follow_each_language():
    cpp = convert.signature('cpp', 'std::vector<long> f(std::map<std::string,long> m) {')
    assert convert.render('cpp', {'a': 1}, cpp.params[0][1]) == 'std::map<std::string,long>({{std::string("a"), 1}})'
    java = convert.signature('java', '    public static Pair<Long, String> f(ArrayList<Long> xs) {')
    assert convert.render('java', [1, 2], java.params[0][1]) == 'new ArrayList<Long>(Arrays.asList(1L, 2L))'
    assert convert.render('java', (1, 'x'), java.returns) == 'Pair.with(1L, "x")'
    scala = convert.signature('scala', '    def f(xs : List[Float]) : Boolean = {')
    assert convert.render('scala', [1.5, 2], scala.params[0][1]) == 'List[Float](1.5f, 2.0f)'
    assert convert.render('javascript', {'k': (1, None)}, None) == '{"k": [1, undefined]}'


@pytest.mark.parametrize('value, kind', [(1.5, 'long'), (2 ** 64, 'long'), (True, 'long'), ('x', 'long')])
def test_values_that_do_not_fit_the_signature_are_skipped(value, kind):
    with pytest.raises(convert.Skip):
        convert.render('cpp', value, convert.cpp_type(kind))


def test_string_escapes_are_valid_for_c_and_jvm():
    assert convert._escape_c('a"\\\né') == '"a\\"\\\\\\n\\303\\251"'
    assert convert._escape_jvm('a"\\\né😀') == '"a\\"\\\\\\n\\u00e9\\ud83d\\ude00"'


def test_multipl_e_tuple_misspellings_are_repaired_by_arity():
    text, fixes = convert.repair('java', 'ArrayList<Pair<Long, Long, Long>> f(Pair<Long, Long> p) { Pair.with(1l, 2l, 3l); }')
    assert text == 'ArrayList<Triplet<Long, Long, Long>> f(Pair<Long, Long> p) { Triplet.with(1l, 2l, 3l); }'
    assert fixes == 2
    scala, _ = convert.repair('scala', 'def f(x : List[Tuple2[Long, Long, String]]) : Tuple2[Long, Long] = {')
    assert scala == 'def f(x : List[(Long, Long, String)]) : Tuple2[Long, Long] = {'


def test_mbpp_plus_comparison_forms_are_preserved():
    args, expected, form, extra = convert.python_test(
        '_sf_args = ((1, 2),)\n_sf_expected = (2, 1)\n_sf_actual = f(*_sf_args)\nassert set(_sf_actual) == set(_sf_expected)')
    assert form == 'set'
    sig = convert.signature('cpp', 'std::vector<long> f(std::vector<long> xs) {')
    code = convert.assertion('cpp', sig, args, expected, form, extra)
    assert 'std::set<long>' in code and code.startswith('auto _sf_actual = f(std::vector<long>({1, 2}));')
    close = convert.python_test('_sf_args = (3,)\n_sf_expected = 1.5\n_sf_actual = g(*_sf_args)\n'
                                'if not (_sf_actual == _sf_expected):\n    assert _sf_np.allclose(_sf_actual, _sf_expected)')
    sig = convert.signature('java', '    public static float g(long n) {')
    assert 'Math.abs' in convert.assertion('java', sig, *close)
    with pytest.raises(convert.Skip):
        convert.python_test('_sf_args = (1,)\n_sf_expected = True\n_sf_actual = h(*_sf_args)\n'
                            'assert (_sf_actual if isinstance(_sf_actual, bool) else _sf_actual is not None) == _sf_expected')


def test_broken_multipl_e_examples_are_rebuilt_from_python_and_reserved_names_renamed():
    python = [{'task_id': 'Mbpp/9', 'title': 't', 'category': 'string', 'split': 'train',
               'visible_tests': [{'assertion': "_sf_args = ('\"a\", \"b\"',)\n_sf_expected = ['a', 'b']\n"
                                               "_sf_actual = f(*_sf_args)\nassert _sf_actual == _sf_expected"}],
               'hidden_tests': [{'assertion': "_sf_args = ('',)\n_sf_expected = []\n"
                                              "_sf_actual = f(*_sf_args)\nassert _sf_actual == _sf_expected"}]}]
    rows = [{'name': 'mbpp_9_f', 'prompt': '#include<assert.h>\n#include<bits/stdc++.h>\n// Split.\n'
                                         'std::vector<std::string> f(std::string char) {\n',
             'tests': '}\nint main() {\n    auto candidate = f;\n'
                      '    assert(candidate(("\"a\", \"b\"")) == (std::vector<std::string>({"a", "b"})));\n}\n'}]
    tasks, report = convert.convert('cpp', rows, python)
    assert not report['dropped_tasks']
    task = tasks[0]
    assert 'std::string ch)' in task['_stub']
    # MultiPL-E's own example has unescaped quotes; the Python example translates correctly.
    assert '\\"a\\"' in task['_visible_fallback'][0]


def test_published_language_benchmarks_load_with_shared_splits():
    from src.benchmark.loader import load_benchmark
    python = {t.task_id: t.split for t in load_benchmark(ROOT / 'benchmark' / 'mbpp_plus_240_python.json').tasks}
    for language in ('cpp', 'java', 'javascript', 'scala'):
        path = ROOT / 'benchmark' / f'mbpp_plus_{language}.json'
        dataset = load_benchmark(path)
        assert len(dataset.tasks) >= 150
        for task in dataset.tasks:
            assert task.language == language and task.split == python[task.task_id]
        report = json.loads(path.with_suffix('.conversion.json').read_text())
        assert report['task_count'] == len(dataset.tasks)


def test_http_catalogs_share_language_neutral_tasks():
    from src.benchmark.loader import load_benchmark
    scala = load_benchmark(ROOT / 'data' / 'scala_http.json').tasks
    for language in ('python', 'javascript', 'java', 'cpp'):
        tasks = load_benchmark(ROOT / 'data' / f'{language}_http.json').tasks
        assert [t.problem_statement for t in tasks] == [t.problem_statement for t in scala]
        assert {t.language for t in tasks} == {language} and {t.execution_mode for t in tasks} == {'http'}


def test_cpp_socket_bind_is_not_std_bind():
    from src.verifier.source_check import check_source
    code = ('#include <bits/stdc++.h>\n#include <sys/socket.h>\n#include <netinet/in.h>\nusing namespace std;\n'
            'int up(int fd) { sockaddr_in a{}; if (bind(fd, (sockaddr*)&a, sizeof(a)) < 0) return 1; return 0; }\n')
    failed = check_source(code, language='cpp')
    assert failed.status.value == 'compile_error'
    fixed, description = compiler_quick_fix(code, failed.stderr, language='cpp')
    assert '::bind(fd' in fixed and check_source(fixed, language='cpp').status.value == 'pass'
    assert '::bind' in description


def test_scala_missing_jdk_imports_are_added_together():
    from src.agents.compiler_quick_fixes import compiler_quick_fix
    code = ('//> using scala 3.3\nimport com.sun.net.httpserver.HttpServer\n'
            'object Main { def main(a: Array[String]): Unit = Files.writeString(Paths.get("p"), "1", StandardCharsets.UTF_8) }\n')
    error = '-- [E006] Not Found Error: Candidate.scala:3:50\n   |  Not found: Files\n'
    fixed, description = compiler_quick_fix(code, error, language='scala')
    assert fixed.startswith('//> using scala 3.3\nimport java.nio.file.Files\nimport java.nio.file.Paths\n')
    assert 'import java.nio.charset.StandardCharsets' in fixed and fixed.count('httpserver.HttpServer') == 1
    assert 'Files, Paths, StandardCharsets' in description
    assert compiler_quick_fix(fixed, error, language='scala') is None
