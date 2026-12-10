"""The tested server skeletons, run for real through the HTTP verifier."""
import pytest

from src.agents.http_skeletons import BEGIN, END, MARK, assemble, handler_part, with_http_skeleton
from src.agents.test_generator import build_test_suite
from src.experiments import preflight_execution
from src.verifier.outcome_verifier import verify

# One task, written once per language as a bare handler: a key-value store where
# PUT /items/<key> stores the body, GET returns it, an unknown key is 404 "missing",
# any other method is 405 "method", and GET /count?prefix=x counts keys with that prefix.
HANDLERS = {
    'python': '''
from urllib.parse import urlsplit, parse_qs
store = {}

def handle(method, path, headers, body):
    url = urlsplit(path)
    if url.path == "/count" and method == "GET":
        prefix = parse_qs(url.query).get("prefix", [""])[0]
        return 200, str(sum(key.startswith(prefix) for key in store))
    if not url.path.startswith("/items/"):
        return 404, "missing"
    key = url.path[len("/items/"):]
    if method == "PUT":
        store[key] = body
        return 201, "stored"
    if method == "GET":
        return (200, store[key], {"X-Key": key}) if key in store else (404, "missing")
    return 405, "method"
''',
    'javascript': '''
const store = new Map();
function handle(method, path, headers, body) {
  const url = new URL(path, 'http://x');
  if (url.pathname === '/count' && method === 'GET') {
    const prefix = url.searchParams.get('prefix') || '';
    return [200, String([...store.keys()].filter(k => k.startsWith(prefix)).length)];
  }
  if (!url.pathname.startsWith('/items/')) return [404, 'missing'];
  const key = url.pathname.slice('/items/'.length);
  if (method === 'PUT') { store.set(key, body); return [201, 'stored']; }
  if (method === 'GET') return store.has(key) ? [200, store.get(key), {'X-Key': key}] : [404, 'missing'];
  return [405, 'method'];
}
''',
    'java': '''
import java.util.concurrent.ConcurrentHashMap;

static final Map<String, String> store = new ConcurrentHashMap<>();

static Response handle(String method, String path, Map<String, String> headers, String body) {
    URI uri = URI.create(path);
    String route = uri.getPath();
    if (route.equals("/count") && method.equals("GET")) {
        String prefix = "";
        String query = uri.getRawQuery();
        if (query != null) for (String pair : query.split("&")) if (pair.startsWith("prefix=")) prefix = pair.substring(7);
        final String p = prefix;
        return response(200, Long.toString(store.keySet().stream().filter(k -> k.startsWith(p)).count()));
    }
    if (!route.startsWith("/items/")) return response(404, "missing");
    String key = route.substring("/items/".length());
    if (method.equals("PUT")) { store.put(key, body); return response(201, "stored"); }
    if (method.equals("GET")) {
        if (!store.containsKey(key)) return response(404, "missing");
        return new Response(200, store.get(key), Map.of("X-Key", key));
    }
    return response(405, "method");
}
''',
    'cpp': '''
static std::map<std::string, std::string> store;

Response handle(const std::string& method, const std::string& path,
                const std::map<std::string, std::string>& headers, const std::string& body) {
    std::string route = path.substr(0, path.find('?'));
    std::string query = path.find('?') == std::string::npos ? "" : path.substr(path.find('?') + 1);
    if (route == "/count" && method == "GET") {
        std::string prefix = query.rfind("prefix=", 0) == 0 ? query.substr(7) : "";
        int count = 0;
        for (const auto& item : store) count += item.first.rfind(prefix, 0) == 0;
        return Response{200, std::to_string(count), {}};
    }
    if (route.rfind("/items/", 0) != 0) return Response{404, "missing", {}};
    std::string key = route.substr(7);
    if (method == "PUT") { store[key] = body; return Response{201, "stored", {}}; }
    if (method == "GET") {
        auto found = store.find(key);
        if (found == store.end()) return Response{404, "missing", {}};
        return Response{200, found->second, {{"X-Key", key}}};
    }
    return Response{405, "method", {}};
}
''',
}


def request(method, path, status, body, payload=None):
    item = dict(method=method, path=path, expected_status=status, expected_body=body)
    if payload is not None:
        item['body'] = payload
    return item


SCENARIOS = [
    dict(category='normal', requests=[
        request('PUT', '/items/apple', 201, 'stored', 'red ünïcode'),
        request('GET', '/items/apple', 200, 'red ünïcode'),
        request('PUT', '/items/apricot', 201, 'stored', ''),
        request('GET', '/items/apricot', 200, ''),            # a valid empty value is not "missing"
        request('GET', '/count?prefix=ap', 200, '2')]),
    dict(category='edge', requests=[
        request('GET', '/items/nothing', 404, 'missing'),
        request('DELETE', '/items/apple', 405, 'method'),
        request('PATCH', '/items/apple', 405, 'method'),
        request('GET', '/elsewhere', 404, 'missing')]),
]


def available(language):
    try:
        preflight_execution(language, 'http')
        return True
    except RuntimeError:
        return False


@pytest.mark.parametrize('language', sorted(HANDLERS))
def test_a_bare_handler_becomes_a_working_server(language):
    if not available(language):
        pytest.skip(f'{language} toolchain not installed')
    program = with_http_skeleton(HANDLERS[language], language, 'http')
    assert MARK in program and BEGIN in program and END in program
    suite = build_test_suite(SCENARIOS, execution_mode='http')
    result = verify(program, suite, language=language, execution_mode='http')
    assert result.passed == result.total == 2, result.failures


@pytest.mark.parametrize('language', sorted(HANDLERS))
def test_a_repair_cannot_break_the_server_around_the_handler(language):
    program = with_http_skeleton(HANDLERS[language], language, 'http')
    begin = program.index(BEGIN)
    broken = program[:begin].replace('127.0.0.1', '0.0.0.0').replace('Content-Length', 'Content-Lenght') \
        + program[begin:] + '\n// tampered server code\n'
    restored = with_http_skeleton(broken, language, 'http')
    assert restored == program
    task_code = handler_part(restored, language)
    assert 'handle' in task_code and MARK not in task_code and 'sf_serve' not in task_code.lower()


def test_only_http_handlers_for_skeleton_languages_are_wrapped():
    own_server = 'import http.server\nserver = http.server.ThreadingHTTPServer(("127.0.0.1", 0), None)\n' \
                 'def handle(m, p, h, b):\n    return 200, ""\nserver.serve_forever()\n'
    assert with_http_skeleton(own_server, 'python', 'http') == own_server       # the model's own server
    assert with_http_skeleton(HANDLERS['python'], 'python', 'stdio') == HANDLERS['python']
    assert with_http_skeleton('object Main', 'scala', 'http') == 'object Main'


def test_java_members_are_unwrapped_and_imports_lifted():
    wrapped = ('import java.util.regex.Pattern;\npublic class Main {\n'
               '    record Response(int status, String body) {}\n'
               '    Response handle(String m, String p, Map<String, String> h, String b) {\n'
               '        return response(Pattern.matches("a", "a") ? 200 : 500, "ok");\n    }\n}\n')
    program = with_http_skeleton(wrapped, 'java', 'http')
    assert program.index('import java.util.regex.Pattern;') < program.index('public class Main')
    assert program.count('public class Main') == 1 and 'record Response' not in program
    assert 'static Response handle(' in program


def test_generation_wraps_the_handler_and_repairs_see_only_the_handler():
    from types import SimpleNamespace
    from src.agents.code_generator import generate_code
    from src.agents.refinement_agent import refine_code
    from src.agents.task_spec import TaskSpec
    from tests.test_experiment_configs import RecordingClient

    first = 'def handle(method, path, headers, body):\n    return 200, "v1"\n'
    second = 'def handle(method, path, headers, body):\n    return 200, "v2"\n'
    client = RecordingClient((first, second))
    spec = TaskSpec('Serve GET /v returning the version.', 'http', '')
    candidate = generate_code(client, spec, language='python', execution_mode='http')
    assert MARK in candidate.raw_code and handler_part(candidate.raw_code, 'python').strip() == first.strip()
    assert 'def handle(method, path, headers, body)' in client.requests[0]['system']
    failure = SimpleNamespace(passed=0, total=1, pass_rate=0, first_failure=None,
                              failures=[{'input': 'GET /v', 'expected_output': 'v2', 'actual_output': 'v1'}])
    repaired = refine_code(client, spec, candidate, failure, language='python', execution_mode='http')
    assert MARK not in client.requests[1]['prompt']            # the server is not the model's to edit
    assert first.strip() in client.requests[1]['prompt']
    assert repaired.raw_code == assemble('python', second)


def test_java_status_only_replies_and_a_redefined_helper_compile():
    # The 7B smoke run wrote response(204); a model may also redefine the helper itself.
    if not available('java'):
        pytest.skip('java toolchain not installed')
    handler = ('static Response response(int status, String body) { return new Response(status, body); }\n'
               'static Response handle(String method, String path, Map<String, String> headers, String body) {\n'
               '    if (method.equals("DELETE")) return response(204);\n'
               '    return response(200, "ok");\n}\n')
    program = with_http_skeleton(handler, 'java', 'http')
    assert program.count('Response response(int status, String body)') == 1
    suite = build_test_suite([dict(category='normal', requests=[
        request('DELETE', '/x', 204, ''), request('GET', '/x', 200, 'ok')])], execution_mode='http')
    result = verify(program, suite, language='java', execution_mode='http')
    assert result.passed == result.total == 1, result.failures
