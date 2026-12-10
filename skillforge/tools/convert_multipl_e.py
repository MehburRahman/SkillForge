"""Build C++, Java, JavaScript and Scala versions of the MBPP+ 240 benchmark.

Sources
-------
* Task selection, splits, categories and hidden tests: benchmark/mbpp_plus_240_python.json
  (MBPP+ / EvalPlus, already converted to native Python assertions).
* Per-language signatures, prompts and the original MBPP (visible) tests:
  MultiPL-E (nuprl/MultiPL-E, MIT licence), cached in benchmark/sources/.

Every language therefore uses the same task ids and splits as Python. Visible tests
are MultiPL-E's translations of the original MBPP asserts (the same tests Python
uses as visible tests). Hidden tests are the MBPP+ inputs and expected outputs,
rendered as typed literals for the target signature. A hidden test is skipped when
a value cannot be represented faithfully in that signature (for example a float
argument for a ``long`` parameter, ``std::any``, or integers outside 64 bits), and
a task without any hidden test is dropped. Each skip is counted in the report.

Comparison semantics follow the Python benchmark: exact equality, set equality,
explicit alternative answers, and float tolerance. MultiPL-E types Python floats
as 32-bit ``float`` in C++, Java and Scala, so those languages use rtol=1e-5,
atol=1e-6 (Python and JavaScript use the MBPP+ rtol=1e-7, atol=1e-6).

Usage: python tools/convert_multipl_e.py [--language cpp ...] [--no-validate]
Validation compiles every harness against a stub candidate (``throw``/``???``), so
any literal or type the translation gets wrong is removed before publication.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PYTHON_BENCHMARK = ROOT / 'benchmark' / 'mbpp_plus_240_python.json'
SOURCES = ROOT / 'benchmark' / 'sources'
LANGUAGES = {'cpp': 'cpp', 'java': 'java', 'javascript': 'js', 'scala': 'scala'}
DISPLAY = {'cpp': 'C++', 'java': 'Java', 'javascript': 'JavaScript', 'scala': 'Scala'}
CONVERSION_VERSION = 'multipl-e-mbpp-plus-v1'
SCALA_IMPORTS = 'import scala.math._\nimport scala.collection.mutable._\n'
INT64 = 2 ** 63 - 1
INT32 = 2 ** 31 - 1
FLOAT32_MAX = 3.4e38
JS_SAFE = 2 ** 53


class Skip(Exception):
    """A value or comparison cannot be represented faithfully."""


# --------------------------------------------------------------------- types
@dataclass
class Type:
    kind: str                     # int float bool str list tuple dict optional unsupported
    text: str = ''                # source spelling in the target language
    args: list = field(default_factory=list)
    width: int = 64               # int: 32/64 bits; float: 32/64 bits
    boxed: bool = False           # Java object type (equals) vs primitive (==)
    arity_name: str = ''          # Java javatuples class name


def _split_top(text, opens='<([', closes='>)]'):
    parts, depth, current = [], 0, ''
    for char in text:
        if char in opens:
            depth += 1
        elif char in closes:
            depth -= 1
        if char == ',' and depth == 0:
            parts.append(current.strip())
            current = ''
        else:
            current += char
    if current.strip():
        parts.append(current.strip())
    return parts


def _generic(text, open_char, close_char):
    head, _, rest = text.partition(open_char)
    if not rest.endswith(close_char):
        raise Skip(f'unparsed type {text}')
    return head.strip(), _split_top(rest[:-1])


def cpp_type(text):
    text = ' '.join(text.replace('const ', '').replace('&', '').split())
    simple = {'long': ('int', 64), 'long long': ('int', 64), 'int': ('int', 32),
              'float': ('float', 32), 'double': ('float', 64)}
    if text in simple:
        kind, width = simple[text]
        return Type(kind, text, width=width)
    if text == 'bool':
        return Type('bool', text)
    if text == 'std::string':
        return Type('str', text)
    if '<' in text:
        head, args = _generic(text, '<', '>')
        kinds = {'std::vector': 'list', 'std::tuple': 'tuple', 'std::pair': 'tuple',
                 'std::map': 'dict', 'std::optional': 'optional'}
        if head in kinds:
            return Type(kinds[head], text, [cpp_type(a) for a in args])
    return Type('unsupported', text)


JAVA_TUPLES = ['Unit', 'Pair', 'Triplet', 'Quartet', 'Quintet', 'Sextet', 'Septet', 'Octet', 'Ennead', 'Decade']


def java_type(text):
    text = text.strip()
    simple = {'long': ('int', 64, False), 'Long': ('int', 64, True), 'int': ('int', 32, False),
              'Integer': ('int', 32, True), 'float': ('float', 32, False), 'Float': ('float', 32, True),
              'double': ('float', 64, False), 'Double': ('float', 64, True)}
    if text in simple:
        kind, width, boxed = simple[text]
        return Type(kind, text, width=width, boxed=boxed)
    if text in ('boolean', 'Boolean'):
        return Type('bool', text, boxed=text == 'Boolean')
    if text == 'String':
        return Type('str', text, boxed=True)
    if '<' in text:
        head, args = _generic(text, '<', '>')
        parsed = [java_type(a) for a in args]
        if head in ('ArrayList', 'List'):
            return Type('list', text, parsed, boxed=True)
        if head in ('HashMap', 'Map'):
            return Type('dict', text, parsed, boxed=True)
        if head == 'Optional':
            return Type('optional', text, parsed, boxed=True)
        if head in JAVA_TUPLES and len(parsed) == JAVA_TUPLES.index(head) + 1:
            return Type('tuple', text, parsed, boxed=True, arity_name=head)
    return Type('unsupported', text, boxed=True)


def scala_type(text):
    text = text.strip()
    simple = {'Long': ('int', 64), 'Int': ('int', 32), 'Float': ('float', 32), 'Double': ('float', 64)}
    if text in simple:
        kind, width = simple[text]
        return Type(kind, text, width=width)
    if text == 'Boolean':
        return Type('bool', text)
    if text == 'String':
        return Type('str', text)
    if text.startswith('(') and text.endswith(')'):
        return Type('tuple', text, [scala_type(a) for a in _split_top(text[1:-1])])
    if '[' in text:
        head, args = _generic(text, '[', ']')
        parsed = [scala_type(a) for a in args]
        if re.fullmatch(r'Tuple\d+', head) and int(head[5:]) == len(parsed):
            return Type('tuple', '(' + ', '.join(a.text for a in parsed) + ')', parsed)
        kinds = {'List': 'list', 'Map': 'dict', 'Option': 'optional'}
        if head in kinds:
            return Type(kinds[head], text, parsed)
    return Type('unsupported', text)


def supported(t):
    return t is None or (t.kind != 'unsupported' and all(supported(a) for a in t.args))


# ---------------------------------------------------------------- signatures
@dataclass
class Signature:
    name: str
    params: list                  # [(name, Type | None)]
    returns: Type | None


def _call_split(line):
    """Return (before-name text, name, params text) for `RET name(PARAMS) {`."""
    depth = 0
    for index, char in enumerate(line):
        if char in '<[':
            depth += 1
        elif char in '>]':
            depth -= 1
        elif char == '(' and depth == 0:
            head = line[:index].rstrip()
            match = re.search(r'([A-Za-z_]\w*)$', head)
            if not match:
                break
            close, level = index, 0
            for position in range(index, len(line)):
                if line[position] == '(':
                    level += 1
                elif line[position] == ')':
                    level -= 1
                    if level == 0:
                        close = position
                        break
            return head[:match.start()].strip(), match.group(1), line[index + 1:close], line[close + 1:]
    raise Skip(f'unparsed signature {line!r}')


def signature(language, prompt):
    line = prompt.rstrip().splitlines()[-1].strip()
    if language == 'scala':
        match = re.match(r'def\s+(\w+)\s*\((.*)\)\s*:\s*(.+?)\s*=\s*\{$', line)
        if not match:
            raise Skip(f'unparsed signature {line!r}')
        params = []
        for part in _split_top(match.group(2)):
            name, _, kind = part.partition(':')
            params.append((name.strip(), scala_type(kind)))
        return Signature(match.group(1), params, scala_type(match.group(3)))
    before, name, params_text, _ = _call_split(line)
    if language == 'javascript':
        return Signature(name, [(p.strip(), None) for p in _split_top(params_text)], None)
    parse = cpp_type if language == 'cpp' else java_type
    if language == 'java':
        before = re.sub(r'\b(public|static|private|protected|final)\b', '', before).strip()
    params = []
    for part in _split_top(params_text):
        match = re.match(r'(.*?)\s*\b([A-Za-z_]\w*)$', part.strip())
        if not match:
            raise Skip(f'unparsed parameter {part!r}')
        params.append((match.group(2), parse(match.group(1))))
    return Signature(name, params, parse(before))


# ------------------------------------------------------------------ literals
def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _float_text(value, width):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Skip('not a number')
    value = float(value)
    if not math.isfinite(value) or (width == 32 and abs(value) > FLOAT32_MAX):
        raise Skip('float out of range')
    text = repr(value)
    if 'e' not in text and '.' not in text:
        text += '.0'
    return text


def _escape_c(text):
    out = []
    for char in text:
        if char == '\\':
            out.append('\\\\')
        elif char == '"':
            out.append('\\"')
        elif char == '\n':
            out.append('\\n')
        elif char == '\t':
            out.append('\\t')
        elif char == '\r':
            out.append('\\r')
        elif ' ' <= char <= '~':
            out.append(char)
        else:
            out.extend(f'\\{byte:03o}' for byte in char.encode('utf-8'))
    return '"' + ''.join(out) + '"'


def _escape_jvm(text):
    out = []
    for char in text:
        if char == '\\':
            out.append('\\\\')
        elif char == '"':
            out.append('\\"')
        elif char == '\n':
            out.append('\\n')
        elif char == '\t':
            out.append('\\t')
        elif char == '\r':
            out.append('\\r')
        elif ' ' <= char <= '~':
            out.append(char)
        else:
            for unit in range(0, len(char.encode('utf-16-be')), 2):
                code = int.from_bytes(char.encode('utf-16-be')[unit:unit + 2], 'big')
                out.append(f'\\u{code:04x}')
    return '"' + ''.join(out) + '"'


def _sequence(value):
    if not isinstance(value, (list, tuple)):
        raise Skip('expected a sequence')
    return value


def render(language, value, t):
    if language == 'javascript':
        return render_js(value)
    if t is None or t.kind == 'unsupported':
        raise Skip(f'unsupported type {t.text if t else None}')
    kind = t.kind
    if kind == 'int':
        limit = INT32 if t.width == 32 else INT64
        if not _is_int(value) or not -limit <= value <= limit:
            raise Skip('integer type mismatch')
        if language == 'cpp':
            return str(value)
        return f'{value}L' if t.width == 64 else str(value)
    if kind == 'float':
        text = _float_text(value, t.width)
        return text + 'f' if t.width == 32 else text
    if kind == 'bool':
        if not isinstance(value, bool):
            raise Skip('boolean type mismatch')
        return 'true' if value else 'false'
    if kind == 'str':
        if not isinstance(value, str):
            raise Skip('string type mismatch')
        if language == 'cpp':
            return f'std::string({_escape_c(value)})'
        return _escape_jvm(value)
    if kind == 'list':
        items = [render(language, item, t.args[0]) for item in _sequence(value)]
        if language == 'cpp':
            return f'{t.text}({{{", ".join(items)}}})' if items else f'{t.text}()'
        if language == 'java':
            return f'new {t.text}(Arrays.asList({", ".join(items)}))' if items else f'new {t.text}()'
        return f'List[{t.args[0].text}]({", ".join(items)})'
    if kind == 'tuple':
        items = _sequence(value)
        if len(items) != len(t.args):
            raise Skip('tuple arity mismatch')
        rendered = [render(language, item, arg) for item, arg in zip(items, t.args)]
        if language == 'cpp':
            return f'{t.text}({", ".join(rendered)})'
        if language == 'java':
            return f'{t.arity_name}.with({", ".join(rendered)})'
        return f'({", ".join(rendered)})' if len(rendered) > 1 else f'Tuple1({rendered[0]})'
    if kind == 'dict':
        if not isinstance(value, dict):
            raise Skip('dict type mismatch')
        pairs = [(render(language, k, t.args[0]), render(language, v, t.args[1])) for k, v in value.items()]
        if language == 'cpp':
            return (f'{t.text}({{{", ".join("{" + k + ", " + v + "}" for k, v in pairs)}}})'
                    if pairs else f'{t.text}()')
        if language == 'java':
            return (f'new {t.text}(Map.ofEntries({", ".join(f"Map.entry({k}, {v})" for k, v in pairs)}))'
                    if pairs else f'new {t.text}()')
        return f'{t.text}({", ".join(f"{k} -> {v}" for k, v in pairs)})'
    if kind == 'optional':
        if value is None:
            return {'cpp': f'{t.text}()', 'java': 'Optional.empty()', 'scala': 'None'}[language]
        inner = render(language, value, t.args[0])
        return {'cpp': f'{t.text}({inner})', 'java': f'Optional.of({inner})', 'scala': f'Some({inner})'}[language]
    raise Skip(f'unsupported kind {kind}')


def render_js(value):
    if value is None:
        return 'undefined'
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if _is_int(value):
        if abs(value) > JS_SAFE:
            raise Skip('integer beyond JavaScript safe range')
        return str(value)
    if isinstance(value, float):
        return _float_text(value, 64)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (list, tuple)):
        return '[' + ', '.join(render_js(item) for item in value) + ']'
    if isinstance(value, dict):
        parts = []
        for key, item in value.items():
            if not isinstance(key, (str, int)) or isinstance(key, bool):
                raise Skip('object key type')
            parts.append(f'{json.dumps(str(key))}: {render_js(item)}')
        return '{' + ', '.join(parts) + '}'
    raise Skip(f'unsupported JavaScript value {type(value).__name__}')


# ------------------------------------------------------------- comparisons
def _tolerance(language, t, expected):
    if language in ('javascript',) or (t is not None and t.width == 64):
        rtol = '1e-7'
    else:
        rtol = '1e-5'
    return rtol, '1e-6'


def _contains_float(value):
    if isinstance(value, float):
        return True
    if isinstance(value, (list, tuple)):
        return any(_contains_float(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_float(item) for item in value.values())
    return False


def comparison(language, form, t, expected, extra):
    """Return an expression over _sf_actual/_sf_expected (or a JS statement)."""
    a, e = '_sf_actual', '_sf_expected'
    js = language == 'javascript'
    float_result = (t is not None and t.kind == 'float') or (js and isinstance(expected, float))
    float_list = ((t is not None and t.kind == 'list' and t.args[0].kind == 'float')
                  or (js and isinstance(expected, (list, tuple)) and expected
                      and all(isinstance(x, float) for x in expected)))
    rtol, atol = _tolerance(language, t, expected)

    def close(x, y):
        if language == 'cpp':
            return f'(std::abs((double)({x}) - (double)({y})) <= {atol} + {rtol} * std::abs((double)({y})))'
        if language == 'java':
            return f'(Math.abs((double)({x}) - (double)({y})) <= {atol} + {rtol} * Math.abs((double)({y})))'
        if language == 'scala':
            return f'(math.abs(({x}).toDouble - ({y}).toDouble) <= {atol} + {rtol} * math.abs(({y}).toDouble))'
        return f'(Math.abs(({x}) - ({y})) <= {atol} + {rtol} * Math.abs({y}))'

    def equal():
        if js:
            return f'require("node:util").isDeepStrictEqual({a}, {e})'
        if language == 'java':
            return f'{a}.equals({e})' if t.boxed else f'({a} == {e})'
        return f'({a} == {e})'

    if form == 'exact' and (float_result or (_contains_float(expected) and not float_list)):
        if float_result:
            form = 'close'
        elif not js:
            raise Skip('exact comparison of nested floats')
    if form == 'close':
        if float_result:
            return close(a, e)
        if float_list:
            if language == 'cpp':
                return (f'({a}.size() == {e}.size() && [&]() {{ for (size_t i = 0; i < {e}.size(); ++i) '
                        f'if (!{close(f"{a}[i]", f"{e}[i]")}) return false; return true; }}())')
            if language == 'java':
                return (f'({a}.size() == {e}.size() && java.util.stream.IntStream.range(0, {e}.size())'
                        f'.allMatch(i -> {close(f"{a}.get(i)", f"{e}.get(i)")}))')
            if language == 'scala':
                return f'({a}.size == {e}.size && {a}.zip({e}).forall((x, y) => {close("x", "y")}))'
            return f'(Array.isArray({a}) && {a}.length === {e}.length && {a}.every((x, i) => {close("x", f"{e}[i]")}))'
        if _contains_float(expected):
            raise Skip('tolerance comparison of a nested float structure')
        return equal()
    if form == 'exact':
        return equal()
    if form == 'set':
        if js:
            return (f'(Array.isArray({a}) && require("node:util").isDeepStrictEqual('
                    f'new Set({a}.map(x => JSON.stringify(x))), new Set({e}.map(x => JSON.stringify(x)))))')
        if t.kind != 'list':
            raise Skip('set comparison of a non-list result')
        if language == 'cpp':
            elem = t.args[0].text
            return f'(std::set<{elem}>({a}.begin(), {a}.end()) == std::set<{elem}>({e}.begin(), {e}.end()))'
        if language == 'java':
            return f'new HashSet<>({a}).equals(new HashSet<>({e}))'
        return f'({a}.toSet == {e}.toSet)'
    if form == 'alternative':
        other = render(language, extra, t)
        if js:
            return f'({equal()} || require("node:util").isDeepStrictEqual({a}, {other}))'
        if language == 'java' and t.boxed:
            return f'({equal()} || {a}.equals({other}))'
        return f'({equal()} || {a} == {other})'
    if form == 'absolute':
        constant, tolerance = extra
        if t is not None and t.kind not in ('int', 'float') and not js:
            raise Skip('absolute tolerance on a non-numeric result')
        bound = f'{float(tolerance)!r}'
        if language == 'cpp':
            diff = f'std::abs((double)({a}) - (double)({constant!r}))'
        elif language == 'java':
            diff = f'Math.abs((double)({a}) - (double)({constant!r}))'
        elif language == 'scala':
            diff = f'math.abs(({a}).toDouble - {float(constant)!r})'
        else:
            diff = f'Math.abs({a} - ({constant!r}))'
        return f'({equal()} || {diff} <= {bound})'
    raise Skip(f'unsupported comparison {form}')


def assertion(language, sig, args, expected, form, extra):
    if len(args) != len(sig.params):
        raise Skip('argument count mismatch')
    rendered = ', '.join(render(language, value, t) for value, (_, t) in zip(args, sig.params))
    if language != 'javascript' and not supported(sig.returns):
        raise Skip('unsupported return type')
    expected_text = render(language, expected, sig.returns)
    check = comparison(language, form, sig.returns, expected, extra)
    call = f'{sig.name}({rendered})'
    if language == 'cpp':
        return f'auto _sf_actual = {call};\nauto _sf_expected = {expected_text};\nassert({check});'
    if language == 'java':
        return f'var _sf_actual = {call};\nvar _sf_expected = {expected_text};\nassert({check});'
    if language == 'scala':
        return f'{SCALA_IMPORTS}val _sf_actual = {call}\nval _sf_expected = {expected_text}\nassert({check})'
    return (f'const _sf_actual = {call};\nconst _sf_expected = {expected_text};\n'
            f'require("node:assert").ok({check}, "expected " + JSON.stringify(_sf_expected) + '
            f'", got " + JSON.stringify(_sf_actual));')


# --------------------------------------------------------- MBPP+ test forms
def python_test(source):
    """Parse one converted MBPP+ assertion into (args, expected, form, extra)."""
    lines = source.split('\n')
    try:
        args = ast.literal_eval(lines[0].split('=', 1)[1].strip()) if lines[0].startswith('_sf_args =') else None
        expected = (ast.literal_eval(lines[1].split('=', 1)[1].strip())
                    if lines[1].startswith('_sf_expected =') else None)
    except (ValueError, SyntaxError, IndexError):
        raise Skip('non-literal test value')
    if not isinstance(args, tuple):
        raise Skip('non-literal arguments')
    last = lines[-1].strip()
    if 'allclose' in source:
        return args, expected, 'close', None
    if last == 'assert set(_sf_actual) == set(_sf_expected)':
        return args, expected, 'set', None
    if last == 'assert _sf_actual == _sf_expected':
        return args, expected, 'exact', None
    match = re.fullmatch(r'assert _sf_actual == _sf_expected or _sf_actual == (.+)', last)
    if match:
        try:
            return args, expected, 'alternative', ast.literal_eval(match.group(1))
        except (ValueError, SyntaxError):
            raise Skip('non-literal alternative')
    match = re.fullmatch(r'assert _sf_actual == _sf_expected or abs\(_sf_actual - (.+)\) <= (.+)', last)
    if match:
        try:
            return args, expected, 'absolute', (ast.literal_eval(match.group(1)), ast.literal_eval(match.group(2)))
        except (ValueError, SyntaxError):
            raise Skip('non-literal tolerance')
    raise Skip('unsupported assertion form')


# -------------------------------------------------- MultiPL-E visible tests
def _statements(text, start):
    """Balanced-parenthesis statements beginning with `start`."""
    found, index = [], 0
    while True:
        index = text.find(start, index)
        if index < 0:
            return found
        level, position = 0, index + len(start) - 1
        while position < len(text):
            char = text[position]
            if char == '"':
                position += 1
                while position < len(text) and text[position] != '"':
                    position += 2 if text[position] == '\\' else 1
            elif char == '(':
                level += 1
            elif char == ')':
                level -= 1
                if level == 0:
                    break
            position += 1
        statement = text[index:position + 1]
        found.append(statement)
        index = position + 1


def visible_tests(language, tests, name):
    if language == 'javascript':
        statements = _statements(tests, 'assert.deepEqual(')
        return [s.replace('candidate(', f'{name}(', 1).replace('assert.deepEqual(', 'require("node:assert").deepEqual(', 1) + ';'
                for s in statements]
    statements = [s for s in _statements(tests, 'assert(')]
    if language == 'cpp':
        return [s.replace('candidate(', f'{name}(') + ';' for s in statements]
    if language == 'scala':
        return [SCALA_IMPORTS + s for s in statements]
    return [s + ';' for s in statements]


# ----------------------------------------------------- MultiPL-E repairs
def _balanced_end(text, start, open_char, close_char):
    level = 0
    for position in range(start, len(text)):
        if text[position] == open_char:
            level += 1
        elif text[position] == close_char:
            level -= 1
            if level == 0:
                return position
    raise Skip('unbalanced source')


def _rename_by_arity(text, prefix, open_char, close_char, rename):
    """Rewrite every `prefix...` occurrence through rename(arity, repaired_inner)."""
    out, index, changed = '', 0, 0
    while True:
        found = text.find(prefix, index)
        if found < 0:
            return out + text[index:], changed
        if found > 0 and (text[found - 1].isalnum() or text[found - 1] == '_'):
            out += text[index:found + len(prefix)]
            index = found + len(prefix)
            continue
        opening = found + len(prefix) - 1
        end = _balanced_end(text, opening, open_char, close_char)
        inner, nested = _rename_by_arity(text[opening + 1:end], prefix, open_char, close_char, rename)
        changed += nested
        arity = len(_split_top(inner, opens='<([{', closes='>)]}'))
        original = prefix + inner + close_char
        replacement = rename(arity, inner) or original
        changed += replacement != original
        out += text[index:found] + replacement
        index = end + 1


def repair(language, text):
    """Fix MultiPL-E tuple spellings whose names disagree with their arity.

    MultiPL-E writes every Python tuple as `Pair` (Java) or `Tuple2` (Scala), even
    with three or more elements, which does not compile. The arity is explicit, so
    the correct javatuples class / Scala tuple type is unambiguous.
    """
    def java_class(arity):
        return JAVA_TUPLES[arity - 1] if 2 <= arity <= len(JAVA_TUPLES) else None
    if language == 'java':
        text, first = _rename_by_arity(text, 'Pair<', '<', '>',
            lambda arity, inner: java_class(arity) and f'{java_class(arity)}<{inner}>')
        text, second = _rename_by_arity(text, 'Pair.with(', '(', ')',
            lambda arity, inner: java_class(arity) and f'{java_class(arity)}.with({inner})')
        return text, first + second
    if language == 'scala':
        return _rename_by_arity(text, 'Tuple2[', '[', ']',
                                lambda arity, inner: f'({inner})' if arity != 2 else None)
    return text, 0


# --------------------------------------------------------------- statements
def problem_statement(language, row, example):
    prompt = row['prompt']
    display = DISPLAY[language]
    if language == 'java':
        prompt = re.sub(r'\bclass Problem\b', 'class Solution', prompt)
    if language == 'scala':
        prompt = re.sub(r'\bobject Problem\b', 'object Solution', prompt)
    prompt = re.sub(r'\b(?:cpp|java|js|scala)thon\b', display, prompt)
    lines = prompt.rstrip().splitlines()
    description = [re.sub(r'^\s*//\s?', '', line) for line in lines if line.strip().startswith('//')]
    container = {'java': ' Keep the method inside class Solution (public static).',
                 'scala': ' Keep the method inside object Solution.'}.get(language, '')
    return ('\n'.join(description).strip()
            + (f'\nExample: {example}' if example else '')
            + f'\n\nImplement this {display} function, keeping the given signature, imports and includes.'
            + container + '\n' + prompt.rstrip() + '\n')


# --------------------------------------------------------------- conversion
def task_number(name):
    return 'Mbpp/' + name.split('_')[1]


def convert(language, rows, python_tasks):
    by_id = {task_number(row['name']): row for row in rows}
    tasks, report = [], {'language': language, 'dropped_tasks': {}, 'skipped_hidden_tests': {},
                         'hidden_tests': 0, 'visible_tests': 0}
    for source in python_tasks:
        task_id = source['task_id']
        row = by_id.get(task_id)
        if row is None:
            report['dropped_tasks'][task_id] = 'not in MultiPL-E for this language'
            continue
        try:
            prompt, prompt_fixes = repair(language, row['prompt'])
            tests, test_fixes = repair(language, row['tests'])
            if prompt_fixes or test_fixes:
                report.setdefault('repaired_tuple_spellings', {})[task_id] = prompt_fixes + test_fixes
            if language in ('cpp', 'java'):
                # MultiPL-E keeps Python parameter names such as `char`, a reserved word here.
                prompt = re.sub(r'(\w[\w:<>]*\s+)char(\s*[,)])', r'\1ch\2', prompt)
            row = {**row, 'prompt': prompt, 'tests': tests}
            sig = signature(language, row['prompt'])
        except Skip as exc:
            report['dropped_tasks'][task_id] = str(exc)
            continue
        visible = visible_tests(language, row['tests'], sig.name)
        # MultiPL-E's own visible tests sometimes do not compile (for example unescaped quotes
        # inside string literals); the same examples translated from the Python source replace them.
        fallback = []
        for case in source['visible_tests']:
            try:
                args, expected, form, extra = python_test(case['assertion'])
                fallback.append(assertion(language, sig, args, expected, form, extra))
            except Skip:
                fallback = []
                break
        hidden, reasons = [], {}
        for case in source['hidden_tests']:
            try:
                args, expected, form, extra = python_test(case['assertion'])
                hidden.append({'assertion': assertion(language, sig, args, expected, form, extra),
                               'category': case.get('category', 'normal')})
            except Skip as exc:
                reasons[str(exc)] = reasons.get(str(exc), 0) + 1
        seen, unique = set(v for v in visible), []
        for case in hidden:
            if case['assertion'] not in seen:
                seen.add(case['assertion'])
                unique.append(case)
        if reasons:
            report['skipped_hidden_tests'][task_id] = reasons
        if not visible or not unique:
            report['dropped_tasks'][task_id] = 'no visible tests' if not visible else 'no translatable hidden tests'
            continue
        example = visible[0].split('\n')[-1] if visible else ''
        tasks.append({
            'task_id': task_id, 'title': source['title'], 'category': source['category'],
            'difficulty': source.get('difficulty', 'medium'), 'split': source['split'],
            'language': language, 'execution_mode': 'function', 'entry_point': sig.name,
            'problem_statement': problem_statement(language, row, example),
            'visible_tests': [{'assertion': v, 'category': 'normal'} for v in visible],
            'hidden_tests': unique,
            'source': {'multipl_e': row['name'], 'mbpp_plus_hidden_tests': len(source['hidden_tests'])},
            '_stub': stub(language, row['prompt']),
            '_visible_fallback': fallback,
        })
    return tasks, report


def stub(language, prompt):
    if language == 'java':
        prompt = re.sub(r'\bclass Problem\b', 'class Solution', prompt)
        return prompt + '\n        throw new UnsupportedOperationException();\n    }\n}\n'
    if language == 'scala':
        prompt = re.sub(r'\bobject Problem\b', 'object Solution', prompt)
        return prompt + '\n        ???\n    }\n}\n'
    if language == 'cpp':
        return prompt + '\n    throw 0;\n}\n'
    return prompt + '\n  throw new Error("stub");\n}\n'


# --------------------------------------------------------------- validation
def _case_ranges(harness_text, count, marker):
    """Line range (1-based, inclusive) of each test case inside a generated harness."""
    lines = harness_text.split('\n')
    starts = [i + 1 for i, line in enumerate(lines) if re.match(marker, line)]
    if len(starts) != count:
        raise RuntimeError('harness case markers not found')
    ends = starts[1:] + [len(lines)]
    return list(zip(starts, ends))


def _failing_cases(errors, ranges, filename, offset=0):
    bad = set()
    for match in re.finditer(re.escape(filename) + r':(\d+)', errors):
        line = int(match.group(1)) - offset
        for index, (start, end) in enumerate(ranges):
            if start <= line < end:
                bad.add(index)
    return bad


def validate(language, task):
    """Remove tests whose code does not compile against the given signature."""
    import subprocess
    import tempfile
    tests = task['visible_tests'] + task['hidden_tests']
    for _ in range(6):
        sources = [t['assertion'] for t in tests]
        with tempfile.TemporaryDirectory(prefix='skillforge-convert-') as directory:
            root = Path(directory)
            if language == 'cpp':
                from src.verifier.runners import cpp
                include = cpp._write_shim(root)
                text = cpp._harness(task['_stub'], sources)
                (root / 'c.cpp').write_text(text)
                result = cpp.compile_program([root / 'c.cpp'], root / 'c', include)
                errors = result.stderr if result.status.value != 'pass' else ''
                ranges = _case_ranges(text, len(sources), r'\s+case \d+: \{$')
                bad = _failing_cases(errors, ranges, 'c.cpp')
            elif language == 'java':
                from src.verifier.runners import java
                javac, _, _ = java.toolchain()
                harness = java._harness(sources)
                (root / 'Solution.java').write_text('package skillforge;\n' + task['_stub'])
                (root / 'SkillForgeChecks.java').write_text(harness)
                result = subprocess.run([javac, '-encoding', 'UTF-8', '-nowarn', '-Xmaxerrs', '10000',
                                         '-cp', java._check_vendor(), '-d', str(root / 'out'),
                                         str(root / 'Solution.java'), str(root / 'SkillForgeChecks.java')],
                                        capture_output=True, text=True, timeout=300)
                errors = result.stdout + result.stderr if result.returncode else ''
                ranges = _case_ranges(harness, len(sources), r'\s+static void check\d+\(\) throws Throwable \{$')
                bad = _failing_cases(errors, ranges, 'SkillForgeChecks.java')
                if errors and 'Solution.java' in errors and not bad:
                    return None, 'stub does not compile: ' + errors[:400]
            elif language == 'scala':
                from src.verifier.runners import scala
                harness = scala._harness(sources, task['entry_point'])
                (root / 'Candidate.scala').write_text(task['_stub'])
                (root / 'SkillForgeChecks.scala').write_text(harness)
                result = scala.compile_sources([root / 'Candidate.scala', root / 'SkillForgeChecks.scala'],
                                               root / 'c.jar', main_class='SkillForgeChecks')
                errors = re.sub(r'\x1b\[[0-9;]*m', '', result.stderr) if result.status.value != 'pass' else ''
                ranges = _case_ranges(harness, len(sources), r'  def check\d+\(\): Unit = \{$')
                bad = _failing_cases(errors, ranges, 'SkillForgeChecks.scala')
            else:
                program = task['_stub'] + '\n' + '\n'.join(
                    f'function __case{i}() {{\n{s}\n}}' for i, s in enumerate(sources))
                (root / 'c.cjs').write_text(program)
                result = subprocess.run(['node', '--check', str(root / 'c.cjs')], capture_output=True,
                                        text=True, timeout=60)
                errors = result.stderr if result.returncode else ''
                offset = task['_stub'].count('\n') + 1
                ranges, line = [], offset + 1
                for s in sources:
                    ranges.append((line, line + s.count('\n') + 2))
                    line += s.count('\n') + 3
                bad = _failing_cases(errors, ranges, 'c.cjs')
        if not errors:
            visible_count = len(task['visible_tests'])
            return tests[:visible_count], tests[visible_count:]
        if not bad:
            return None, 'harness does not compile: ' + errors[-600:]
        visible_count = len(task['visible_tests'])
        if any(index < visible_count for index in bad):
            fallback = task.pop('_visible_fallback', None)
            if not fallback:
                # Keep the examples that do fit the typed signature (e.g. a value beyond long).
                keep = [t for i, t in enumerate(task['visible_tests']) if i not in bad]
                if not keep:
                    return None, 'a visible test does not compile against the signature'
                if bad & {0}:
                    task['problem_statement'] = task['problem_statement'].replace(
                        '\nExample: ' + task['visible_tests'][0]['assertion'].split('\n')[-1],
                        '\nExample: ' + keep[0]['assertion'].split('\n')[-1], 1)
                task['visible_tests'] = keep
                task['hidden_tests'] = [t for i, t in enumerate(task['hidden_tests'], visible_count)
                                        if i not in bad]
                tests = task['visible_tests'] + task['hidden_tests']
                continue
            old_example = task['visible_tests'][0]['assertion'].split('\n')[-1]
            new_example = fallback[0].split('\n')[-1]
            task['problem_statement'] = task['problem_statement'].replace(
                f'\nExample: {old_example}', f'\nExample: {new_example}', 1)
            task['visible_tests'] = [{'assertion': v, 'category': 'normal'} for v in fallback]
            task['hidden_tests'] = [t for t in task['hidden_tests'] if t['assertion'] not in fallback]
            tests = task['visible_tests'] + task['hidden_tests']
            continue
        tests = [t for i, t in enumerate(tests) if i not in bad]
        task['hidden_tests'] = tests[visible_count:]
        if not task['hidden_tests']:
            return None, 'no hidden test compiles'
    return None, 'validation did not converge'


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--language', action='append', choices=sorted(LANGUAGES))
    parser.add_argument('--no-validate', action='store_true')
    parser.add_argument('--task', action='append', help='Convert only these task ids (debugging).')
    options = parser.parse_args()
    python_tasks = json.loads(PYTHON_BENCHMARK.read_text())['tasks']
    if options.task:
        python_tasks = [t for t in python_tasks if t['task_id'] in options.task]
    for language in options.language or sorted(LANGUAGES):
        source_path = SOURCES / f'multipl_e_mbpp_{LANGUAGES[language]}.json'
        source = json.loads(source_path.read_text())
        tasks, report = convert(language, source['rows'], python_tasks)
        if not options.no_validate:
            kept = []
            for number, task in enumerate(tasks, 1):
                before = len(task['hidden_tests'])
                visible, hidden = validate(language, task)
                if visible is None:
                    report['dropped_tasks'][task['task_id']] = hidden
                    print(f'{language} {number}/{len(tasks)} {task["task_id"]}: dropped ({hidden[:120]})', flush=True)
                    continue
                if len(hidden) != before:
                    report['skipped_hidden_tests'].setdefault(task['task_id'], {})['does not compile'] = before - len(hidden)
                task['visible_tests'], task['hidden_tests'] = visible, hidden
                kept.append(task)
                print(f'{language} {number}/{len(tasks)} {task["task_id"]}: {len(visible)} visible, {len(hidden)} hidden', flush=True)
            tasks = kept
        for task in tasks:
            task.pop('_stub', None)
            task.pop('_visible_fallback', None)
        report['visible_tests'] = sum(len(t['visible_tests']) for t in tasks)
        report['hidden_tests'] = sum(len(t['hidden_tests']) for t in tasks)
        report['task_count'] = len(tasks)
        report['splits'] = {s: sum(t['split'] == s for t in tasks) for s in ('train', 'validation', 'hidden')}
        output = ROOT / 'benchmark' / f'mbpp_plus_{language}.json'
        if options.task:
            output = output.with_suffix('.debug.json')
        payload = {'schema_version': 1, 'tasks': tasks}
        output.write_text(json.dumps(payload, indent=1, ensure_ascii=False))
        report.update(conversion_version=CONVERSION_VERSION, multipl_e_revision=source['revision'],
                      multipl_e_config=source['config'], validated=not options.no_validate,
                      python_benchmark_sha256=hashlib.sha256(PYTHON_BENCHMARK.read_bytes()).hexdigest(),
                      benchmark_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
        output.with_suffix('.conversion.json').write_text(json.dumps(report, indent=1))
        print(f'{language}: {len(tasks)} tasks, {report["visible_tests"]} visible / {report["hidden_tests"]} hidden tests '
              f'-> {output.relative_to(ROOT)}', flush=True)


if __name__ == '__main__':
    main()
