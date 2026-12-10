"""Tested HTTP server skeletons: the model writes only the request handler.

A 7B model writing a raw HTTP server from scratch often breaks it at the protocol
level (no end_headers, no response, wrong byte order), so every test scores 0 for
reasons unrelated to the task. For Python, JavaScript, Java and C++ the model
instead writes ``handle(method, path, headers, body)``; ``with_http_skeleton``
places that code between fixed markers inside a server that already handles the
port file, request bodies, Content-Length, errors and connection closing.

Every candidate (generation and repair) passes through ``with_http_skeleton``:
code between the markers is kept and the server around it is always restored to
the tested version, so a repair cannot break the server. A program that brings
its own server (no markers, its own sockets) is left exactly as written.
"""
from __future__ import annotations

import re

BEGIN, END = "SKILLFORGE HANDLER BEGIN", "SKILLFORGE HANDLER END"
# Java imports must precede the class, so the model's imports get their own marked block.
IMPORTS_BEGIN, IMPORTS_END = "// SKILLFORGE IMPORTS BEGIN", "// SKILLFORGE IMPORTS END"
MARK = "SKILLFORGE HTTP SKELETON"
SKELETON_LANGUAGES = ("python", "javascript", "java", "cpp")

_COMMENT = {"python": "#", "javascript": "//", "java": "//", "cpp": "//"}

# Signs that a program runs its own server: then it is not a bare handler.
_OWN_SERVER = {
    "python": re.compile(r"HTTPServer|serve_forever|socketserver|socket\.socket|\bflask\b|\bFastAPI\b"),
    "javascript": re.compile(r"createServer|\.listen\s*\(|require\(['\"](?:node:)?(?:net|express)['\"]\)"),
    "java": re.compile(r"HttpServer\.create|ServerSocket|static\s+void\s+main\s*\("),
    "cpp": re.compile(r"\bint\s+main\s*\(|\baccept\s*\(|\blisten\s*\("),
}
_HANDLER = {
    "python": re.compile(r"^def\s+handle\s*\(", re.M),
    "javascript": re.compile(r"\bfunction\s+handle\s*\(|\b(?:const|let|var)\s+handle\s*=|\bhandle\s*=\s*(?:async\s*)?\("),
    "java": re.compile(r"\bResponse\s+handle\s*\("),
    "cpp": re.compile(r"\bResponse\s+handle\s*\("),
}

# ------------------------------------------------------------------ skeletons

_PYTHON_PREFIX = f'''# {MARK}: a tested server calls handle() below; only the marked part is task code.
import json as _sf_json
import os as _sf_os
import threading as _sf_threading
from http.server import BaseHTTPRequestHandler as _SfBase, ThreadingHTTPServer as _SfServer

'''
_PYTHON_SUFFIX = '''
_SF_LOCK = _sf_threading.Lock()


def _sf_result(result):
    status, body, headers = 200, "", {}
    if isinstance(result, tuple):
        status = result[0]
        body = result[1] if len(result) > 1 else ""
        headers = dict(result[2]) if len(result) > 2 and result[2] else {}
    elif isinstance(result, int):
        status = result
    elif result is not None:
        body = result
    if isinstance(body, (dict, list)):
        body = _sf_json.dumps(body)
        headers.setdefault("Content-Type", "application/json")
    data = body if isinstance(body, bytes) else ("" if body is None else str(body)).encode("utf-8")
    if not any(name.lower() == "content-type" for name in headers):
        headers["Content-Type"] = "text/plain; charset=utf-8"
    return int(status), data, headers


class _SfHandler(_SfBase):
    protocol_version = "HTTP/1.1"

    def _sf_serve(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length).decode("utf-8", "replace") if length > 0 else ""
        headers = {name.lower(): value for name, value in self.headers.items()}
        try:
            with _SF_LOCK:
                status, data, extra = _sf_result(handle(self.command, self.path, headers, body))
        except Exception:
            status, data, extra = 500, b"internal error", {"Content-Type": "text/plain; charset=utf-8"}
        if status in (204, 304) or 100 <= status < 200:
            data = b""
        self.send_response(status)
        for name, value in extra.items():
            if name.lower() not in ("content-length", "connection"):
                self.send_header(name, str(value))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD" and data:
            self.wfile.write(data)
        self.close_connection = True

    def __getattr__(self, name):            # every method reaches handle(), not only GET/POST/...
        if name.startswith("do_"):
            return self._sf_serve
        raise AttributeError(name)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    _sf_server = _SfServer(("127.0.0.1", int(globals().get("PORT", 0) or 0)), _SfHandler)
    _sf_port_file = _sf_os.environ.get("SKILLFORGE_PORT_FILE")
    if _sf_port_file:
        with open(_sf_port_file, "w", encoding="utf-8") as _sf_file:
            _sf_file.write(str(_sf_server.server_address[1]))
    _sf_server.serve_forever()
'''

_JS_PREFIX = f'''// {MARK}: a tested server calls handle() below; only the marked part is task code.
const _sfHttp = require('node:http');
const _sfFs = require('node:fs');

'''
_JS_SUFFIX = '''
function _sfResult(result) {
  let status = 200, body = '', headers = {};
  if (Array.isArray(result)) {
    status = result[0]; body = result.length > 1 ? result[1] : ''; headers = Object.assign({}, result[2] || {});
  } else if (typeof result === 'number') {
    status = result;
  } else if (result && typeof result === 'object' && 'status' in result) {
    status = result.status; body = result.body === undefined ? '' : result.body; headers = Object.assign({}, result.headers || {});
  } else if (result !== undefined && result !== null) {
    body = result;
  }
  if (body !== null && typeof body === 'object' && !Buffer.isBuffer(body)) {
    body = JSON.stringify(body);
    if (!Object.keys(headers).some(k => k.toLowerCase() === 'content-type')) headers['Content-Type'] = 'application/json';
  }
  const data = Buffer.isBuffer(body) ? body : Buffer.from(body === null || body === undefined ? '' : String(body), 'utf8');
  if (!Object.keys(headers).some(k => k.toLowerCase() === 'content-type')) headers['Content-Type'] = 'text/plain; charset=utf-8';
  return [Number(status), data, headers];
}

const _sfServer = _sfHttp.createServer((req, res) => {
  const chunks = [];
  req.on('data', chunk => chunks.push(chunk));
  req.on('end', async () => {
    const body = Buffer.concat(chunks).toString('utf8');
    const headers = {};
    for (const [name, value] of Object.entries(req.headers)) headers[name.toLowerCase()] = Array.isArray(value) ? value.join(', ') : value;
    let status, data, extra;
    try {
      [status, data, extra] = _sfResult(await handle(req.method, req.url, headers, body));
    } catch (error) {
      [status, data, extra] = [500, Buffer.from('internal error'), { 'Content-Type': 'text/plain; charset=utf-8' }];
    }
    if (status === 204 || status === 304 || (status >= 100 && status < 200)) data = Buffer.alloc(0);
    const out = {};
    for (const [name, value] of Object.entries(extra)) {
      if (!['content-length', 'connection'].includes(name.toLowerCase())) out[name] = String(value);
    }
    out['Content-Length'] = data.length;
    out['Connection'] = 'close';
    res.writeHead(status, out);
    res.end(req.method === 'HEAD' ? undefined : data);
  });
});

_sfServer.listen(typeof PORT === 'number' ? PORT : 0, '127.0.0.1', () => {
  if (process.env.SKILLFORGE_PORT_FILE) _sfFs.writeFileSync(process.env.SKILLFORGE_PORT_FILE, String(_sfServer.address().port));
});
'''

_JAVA_PREFIX = f'''// {MARK}: a tested server calls handle() below; only the marked part is task code.
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.*;
import java.util.function.*;
import java.util.stream.*;
'''
_JAVA_CLASS_OPEN = '''
public class Main {
    static final class Response {
        final int status;
        final String body;
        final Map<String, String> headers;
        Response(int status) { this(status, "", new LinkedHashMap<>()); }
        Response(int status, String body) { this(status, body, new LinkedHashMap<>()); }
        Response(int status, String body, Map<String, String> headers) {
            this.status = status;
            this.body = body == null ? "" : body;
            this.headers = headers == null ? new LinkedHashMap<>() : new LinkedHashMap<>(headers);
        }
    }

    static Response response(int status) { return new Response(status, ""); }
    static Response response(int status, String body) { return new Response(status, body); }

'''
_JAVA_SUFFIX = '''
    private static final Object SF_LOCK = new Object();

    private static int sfPort() {
        try {
            java.lang.reflect.Field field = Main.class.getDeclaredField("PORT");
            field.setAccessible(true);
            return ((Number) field.get(null)).intValue();
        } catch (ReflectiveOperationException | RuntimeException e) {
            return 0;
        }
    }

    private static void sfServe(HttpExchange exchange) throws IOException {
        try {
            String method = exchange.getRequestMethod();
            String path = exchange.getRequestURI().toString();
            Map<String, String> headers = new LinkedHashMap<>();
            for (Map.Entry<String, List<String>> entry : exchange.getRequestHeaders().entrySet()) {
                headers.put(entry.getKey().toLowerCase(Locale.ROOT), String.join(", ", entry.getValue()));
            }
            String body = new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
            Response result;
            try {
                synchronized (SF_LOCK) {
                    result = handle(method, path, headers, body);
                }
                if (result == null) result = new Response(500, "internal error");
            } catch (Exception e) {
                result = new Response(500, "internal error");
            }
            byte[] data = result.body.getBytes(StandardCharsets.UTF_8);
            boolean noBody = result.status == 204 || result.status == 304 || result.status < 200 || method.equals("HEAD");
            boolean typed = false;
            for (Map.Entry<String, String> header : result.headers.entrySet()) {
                String name = header.getKey().toLowerCase(Locale.ROOT);
                if (name.equals("content-length") || name.equals("connection")) continue;
                if (name.equals("content-type")) typed = true;
                exchange.getResponseHeaders().set(header.getKey(), header.getValue());
            }
            if (!typed) exchange.getResponseHeaders().set("Content-Type", "text/plain; charset=utf-8");
            exchange.getResponseHeaders().set("Connection", "close");
            if (noBody || data.length == 0) {
                exchange.sendResponseHeaders(result.status, -1);
            } else {
                exchange.sendResponseHeaders(result.status, data.length);
                try (OutputStream out = exchange.getResponseBody()) { out.write(data); }
            }
        } finally {
            exchange.close();
        }
    }

    public static void main(String[] args) throws Exception {
        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", sfPort()), 0);
        server.createContext("/", Main::sfServe);
        server.setExecutor(Executors.newFixedThreadPool(4));
        server.start();
        String portFile = System.getenv("SKILLFORGE_PORT_FILE");
        if (portFile != null) {
            Files.writeString(Path.of(portFile), Integer.toString(server.getAddress().getPort()));
        }
    }
}
'''

_CPP_PREFIX = f'''// {MARK}: a tested server calls handle() below; only the marked part is task code.
#include <algorithm>
#include <atomic>
#include <cctype>
#include <climits>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <queue>
#include <regex>
#include <set>
#include <sstream>
#include <stack>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

struct Response {{
    int status = 200;
    std::string body;
    std::map<std::string, std::string> headers;
}};

'''
_CPP_SUFFIX = '''
#ifndef PORT
#define PORT 0
#endif

static std::string sf_lower(std::string text) {
    for (auto &c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return text;
}

static const char *sf_reason(int status) {
    switch (status) {
        case 200: return "OK"; case 201: return "Created"; case 202: return "Accepted";
        case 204: return "No Content"; case 301: return "Moved Permanently"; case 302: return "Found";
        case 304: return "Not Modified"; case 400: return "Bad Request"; case 401: return "Unauthorized";
        case 403: return "Forbidden"; case 404: return "Not Found"; case 405: return "Method Not Allowed";
        case 409: return "Conflict"; case 410: return "Gone"; case 411: return "Length Required";
        case 413: return "Payload Too Large"; case 415: return "Unsupported Media Type";
        case 422: return "Unprocessable Entity"; case 429: return "Too Many Requests";
        case 500: return "Internal Server Error"; case 501: return "Not Implemented";
        case 503: return "Service Unavailable"; default: return "Status";
    }
}

static bool sf_send_all(int fd, const std::string &data) {
    size_t sent = 0;
    while (sent < data.size()) {
        ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

static void sf_serve(int fd) {
    std::string raw;
    char buffer[8192];
    size_t header_end;
    while ((header_end = raw.find("\\r\\n\\r\\n")) == std::string::npos) {
        ssize_t n = ::recv(fd, buffer, sizeof buffer, 0);
        if (n <= 0) return;
        raw.append(buffer, static_cast<size_t>(n));
        if (raw.size() > (1u << 24)) return;
    }
    std::istringstream head(raw.substr(0, header_end));
    std::string line, method, path, version;
    std::getline(head, line);
    if (!line.empty() && line.back() == '\\r') line.pop_back();
    std::istringstream request_line(line);
    request_line >> method >> path >> version;
    std::map<std::string, std::string> headers;
    while (std::getline(head, line)) {
        if (!line.empty() && line.back() == '\\r') line.pop_back();
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string value = line.substr(colon + 1);
        size_t start = value.find_first_not_of(" \\t");
        value = start == std::string::npos ? "" : value.substr(start);
        headers[sf_lower(line.substr(0, colon))] = value;
    }
    size_t length = 0;
    if (headers.count("content-length")) length = std::strtoul(headers["content-length"].c_str(), nullptr, 10);
    std::string body = raw.substr(header_end + 4);
    while (body.size() < length) {
        ssize_t n = ::recv(fd, buffer, sizeof buffer, 0);
        if (n <= 0) break;
        body.append(buffer, static_cast<size_t>(n));
    }
    if (body.size() > length) body.resize(length);
    Response result;
    try {
        result = handle(method, path, headers, body);
    } catch (...) {
        result = Response{500, "internal error", {}};
    }
    bool no_body = result.status == 204 || result.status == 304 || result.status < 200 || method == "HEAD";
    std::string out_body = no_body ? std::string() : result.body;
    std::ostringstream reply;
    reply << "HTTP/1.1 " << result.status << " " << sf_reason(result.status) << "\\r\\n";
    bool typed = false;
    for (const auto &header : result.headers) {
        std::string name = sf_lower(header.first);
        if (name == "content-length" || name == "connection") continue;
        if (name == "content-type") typed = true;
        reply << header.first << ": " << header.second << "\\r\\n";
    }
    if (!typed) reply << "Content-Type: text/plain; charset=utf-8\\r\\n";
    reply << "Content-Length: " << (method == "HEAD" ? result.body.size() : out_body.size()) << "\\r\\n";
    reply << "Connection: close\\r\\n\\r\\n" << out_body;
    sf_send_all(fd, reply.str());
}

int main() {
    std::signal(SIGPIPE, SIG_IGN);
    int server = ::socket(AF_INET, SOCK_STREAM, 0);
    if (server < 0) return 1;
    int yes = 1;
    ::setsockopt(server, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(static_cast<uint16_t>(PORT));
    if (::bind(server, reinterpret_cast<sockaddr *>(&address), sizeof address) < 0) return 1;
    if (::listen(server, 64) < 0) return 1;
    socklen_t size = sizeof address;
    ::getsockname(server, reinterpret_cast<sockaddr *>(&address), &size);
    if (const char *port_file = std::getenv("SKILLFORGE_PORT_FILE")) {
        std::ofstream(port_file) << ntohs(address.sin_port);
    }
    while (true) {
        int client = ::accept(server, nullptr, nullptr);
        if (client < 0) continue;
        sf_serve(client);
        ::close(client);
    }
}
'''

# --------------------------------------------------------------- prompt text

_HANDLER_COMMON = (
    "Write ONLY the task logic; do not create a server, open sockets, choose a port or write a port file. "
    "A tested server calls handle once per request, one request at a time, so shared state needs no locking. "
    "path is the request target including any query string (for example /items/7?full=1); split off and "
    "decode the query yourself. headers has lower-case names. body is the request body decoded as UTF-8 "
    "(empty when there is none). The server sets Content-Length, Content-Type (text/plain unless you set "
    "one) and closes the connection. Implement the task's exact routes, methods, status codes, headers "
    "and body text, including its stated responses for unknown routes, wrong methods and missing data; "
    "do not invent endpoints. Represent absent state separately from valid empty values. HTTP 204 and "
    "304 responses carry no body. Keep state between requests in top-level variables."
)

HANDLER_CONTRACTS = {
    "python": (
        "Execution mode: http. Write Python: a top-level function "
        "def handle(method, path, headers, body) that returns (status, body) or (status, body, headers_dict); "
        "body is a str (a dict or list is sent as JSON). Imports and helper functions are allowed. "
        "Set PORT = <number> at top level only if the task requires a fixed port. "
    ),
    "javascript": (
        "Execution mode: http. Write Node.js (CommonJS): function handle(method, path, headers, body) "
        "that returns [status, body] or [status, body, headersObject] (it may be async); body is a string "
        "(an object or array is sent as JSON). require() and helper functions are allowed. Write "
        "PORT = <number>; (no const/let) only if the task requires a fixed port. "
    ),
    "java": (
        "Execution mode: http. Write Java class members only (static fields and static methods; no class "
        "declaration and no main): static Response handle(String method, String path, Map<String, String> "
        "headers, String body). Build replies with response(status), response(status, body) or new Response(status, body, "
        "headersMap); Response is already defined. java.util.*, java.util.concurrent.*, java.util.stream.*, "
        "java.net.* and java.nio.charset.StandardCharsets are already imported. Declare "
        "static final int PORT = <number>; only if the task requires a fixed port. "
    ),
    "cpp": (
        "Execution mode: http. Write C++17 code at global scope (no main): "
        "Response handle(const std::string& method, const std::string& path, "
        "const std::map<std::string, std::string>& headers, const std::string& body). struct Response "
        "{ int status; std::string body; std::map<std::string, std::string> headers; } is already defined; "
        "return Response{status, body, {}}. The common standard headers are already included; write "
        "std:: names explicitly. Write #define PORT <number> only if the task requires a fixed port. "
    ),
}


def handler_contract(language):
    return HANDLER_CONTRACTS[language] + _HANDLER_COMMON


# ------------------------------------------------------------------- assembly

def _markers(language):
    comment = _COMMENT[language]
    return f"{comment} {BEGIN}", f"{comment} {END}"


def _region(code, language):
    """The handler code between the markers, or None when they are missing."""
    begin, end = _markers(language)
    start, stop = code.find(begin), code.rfind(end)
    if start < 0 or stop < start:
        return None
    return code[start + len(begin):stop].lstrip("\n").rstrip()


def _unwrap_java(code):
    """Members of a class Main the model wrote around its handler anyway."""
    match = re.search(r"(?:public\s+)?(?:final\s+)?class\s+Main\b[^{]*\{", code)
    if not match:
        return code
    depth, index = 0, match.end() - 1
    for index in range(match.end() - 1, len(code)):
        if code[index] == "{":
            depth += 1
        elif code[index] == "}":
            depth -= 1
            if depth == 0:
                break
    return code[:match.start()] + code[match.end():index] + code[index + 1:]


_JAVA_RESPONSE_HELPER = re.compile(r"(?:(?:public|private|static|final)\s+)*Response\s+response\s*\(\s*int\s+\w+"
                                   r"\s*(?:,\s*String\s+\w+\s*)?\)\s*\{")


def _drop_java_response(code):
    """A Response class or response(...) helper the model defined again would clash with the skeleton's."""
    while True:
        dropped = _drop_java_block(code, _JAVA_RESPONSE_HELPER)
        if dropped == code:
            break
        code = dropped
    return _drop_java_block(code, re.compile(r"(?:static\s+)?(?:final\s+)?(?:class|record)\s+Response\b[^{]*\{"))


def _drop_java_block(code, pattern):
    match = pattern.search(code)
    if not match:
        return code
    depth = 0
    for index in range(match.end() - 1, len(code)):
        if code[index] == "{":
            depth += 1
        elif code[index] == "}":
            depth -= 1
            if depth == 0:
                return code[:match.start()] + code[index + 1:]
    return code


def _drop_cpp_response(code):
    return re.sub(r"struct\s+Response\s*\{[^{}]*\}\s*;", "", code)


def assemble(language, handler_code):
    """The complete program: the tested server around the given handler code."""
    begin, end = _markers(language)
    region = f"{begin}\n{handler_code.strip(chr(10))}\n{end}\n"
    if language == "python":
        return _PYTHON_PREFIX + region + _PYTHON_SUFFIX
    if language == "javascript":
        return _JS_PREFIX + region + _JS_SUFFIX
    if language == "java":
        imports = re.findall(r"^\s*import\s+(?:static\s+)?[\w.]+(?:\.\*)?\s*;\s*$", handler_code, re.M)
        body = re.sub(r"^\s*import\s+(?:static\s+)?[\w.]+(?:\.\*)?\s*;\s*$\n?", "", handler_code, flags=re.M)
        body = _drop_java_response(_unwrap_java(body))
        # handle is called from static code: a missing static is a compile error, not task logic.
        body = re.sub(r"^(\s*)((?:public|private|protected)\s+)?(?!static\b)(Response\s+handle\s*\()",
                      lambda m: f"{m.group(1)}{m.group(2) or ''}static {m.group(3)}", body, flags=re.M)
        region = f"    {begin}\n{body.strip(chr(10))}\n    {end}\n"
        lifted = f"{IMPORTS_BEGIN}\n" + "".join(line.strip() + "\n" for line in imports) + f"{IMPORTS_END}\n"
        return _JAVA_PREFIX + lifted + _JAVA_CLASS_OPEN + region + _JAVA_SUFFIX
    if language == "cpp":
        body = _drop_cpp_response(handler_code).strip("\n")
        return _CPP_PREFIX + f"{begin}\n{body}\n{end}\n" + _CPP_SUFFIX
    raise ValueError(f"no HTTP skeleton for {language}")


def with_http_skeleton(code, language, execution_mode):
    """Normalize one candidate. Unchanged unless it is an HTTP handler for a skeleton language."""
    if execution_mode != "http" or language not in SKELETON_LANGUAGES or not isinstance(code, str):
        return code
    region = _region(code, language)
    if region is not None:                      # restore the tested server around the task code
        if language == "java" and IMPORTS_BEGIN in code and IMPORTS_END in code:
            start = code.index(IMPORTS_BEGIN) + len(IMPORTS_BEGIN)
            region = code[start:code.index(IMPORTS_END, start)].strip("\n") + "\n" + region
        return assemble(language, region)
    if _HANDLER[language].search(code) and not _OWN_SERVER[language].search(code):
        return assemble(language, code)
    return code                                 # the model's own complete server: keep it


def handler_part(code, language):
    """The task code of an assembled program (for repair prompts), or the code itself."""
    region = _region(code, language) if language in SKELETON_LANGUAGES else None
    return code if region is None else region
