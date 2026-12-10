"""Word equations (Office Math, OMML): linear text, exact LaTeX, and a signature for checking.

* ``omml_to_text`` gives readable linear math that keeps the structure, e.g.
  ``(a)/(b)``, ``x^(2)``, ``∑_(i=1)^(n) x_(i)``.
* ``omml_to_latex`` translates the same structure to LaTeX math. OMML is a precise
  format, so this translation is exact; it is the reference for checking, the hint
  given to the model and the rule-based fallback.
* ``math_signature`` reduces LaTeX math to its terms (symbols, numbers, operators),
  so two renderings of one equation compare equal and a changed term does not.
"""

from __future__ import annotations

import re
import unicodedata

M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"

# Unicode symbols in Word equations -> LaTeX commands (for the translation and the signature).
SYMBOLS = {
    "\u2211": r"\sum", "\u220f": r"\prod", "\u2210": r"\coprod", "\u222b": r"\int", "\u222c": r"\iint",
    "\u222d": r"\iiint", "\u222e": r"\oint", "\u22c3": r"\bigcup", "\u22c2": r"\bigcap",
    "\u2264": r"\le", "\u2265": r"\ge", "\u2260": r"\neq", "\u2248": r"\approx", "\u2261": r"\equiv",
    "\u00b1": r"\pm", "\u2213": r"\mp", "\u00d7": r"\times", "\u00b7": r"\cdot", "\u22c5": r"\cdot",
    "\u00f7": r"\div", "\u2212": "-", "\u221e": r"\infty", "\u2192": r"\to", "\u2190": r"\leftarrow",
    "\u21d2": r"\Rightarrow", "\u21d4": r"\Leftrightarrow", "\u2208": r"\in", "\u2209": r"\notin",
    "\u2282": r"\subset", "\u2286": r"\subseteq", "\u222a": r"\cup", "\u2229": r"\cap", "\u2205": r"\emptyset",
    "\u2200": r"\forall", "\u2203": r"\exists", "\u2202": r"\partial", "\u2207": r"\nabla",
    "\u2026": r"\ldots", "\u22ef": r"\cdots", "\u2032": "'", "\u221a": r"\surd", "\u2218": r"\circ",
    "\u221d": r"\propto", "\u226a": r"\ll", "\u226b": r"\gg", "\u2225": r"\parallel", "\u22a5": r"\perp",
    # Further relations and operators (amssymb): unmapped, they reach LaTeX as raw
    # Unicode, which the maths fonts cannot print.
    "\u2206": r"\Delta", "\u223c": r"\sim", "\u2243": r"\simeq", "\u2245": r"\cong", "\u225c": r"\triangleq",
    "\u2299": r"\odot", "\u2295": r"\oplus", "\u2297": r"\otimes", "\u2a85": r"\lessapprox", "\u2a86": r"\gtrapprox",
    "\u2272": r"\lesssim", "\u2273": r"\gtrsim", "\u227a": r"\prec", "\u227b": r"\succ", "\u2aaf": r"\preceq",
    "\u2ab0": r"\succeq", "\u21a6": r"\mapsto", "\u21d0": r"\Leftarrow", "\u2194": r"\leftrightarrow",
    "\u2191": r"\uparrow", "\u2193": r"\downarrow", "\u27f6": r"\longrightarrow", "\u22a4": r"\top",
    "\u00ac": r"\neg", "\u2227": r"\wedge", "\u2228": r"\vee", "\u2283": r"\supset", "\u2287": r"\supseteq",
    "\u2216": r"\setminus", "\u2113": r"\ell", "\u22c6": r"\star", "\u210f": r"\hbar", "\u2220": r"\angle",
    "\u211d": r"\mathbb{R}", "\u2115": r"\mathbb{N}", "\u2124": r"\mathbb{Z}", "\u211a": r"\mathbb{Q}",
    "\u2102": r"\mathbb{C}", "\u220e": r"\blacksquare",
}
NARY = {"\u2211": r"\sum", "\u220f": r"\prod", "\u2210": r"\coprod", "\u222b": r"\int", "\u222c": r"\iint",
        "\u222d": r"\iiint", "\u222e": r"\oint", "\u22c3": r"\bigcup", "\u22c2": r"\bigcap"}
ACCENTS = {"\u0302": "hat", "\u0303": "tilde", "\u0304": "bar", "\u0305": "bar", "\u0307": "dot",
           "\u0308": "ddot", "\u20d7": "vec", "\u0301": "acute", "\u0300": "grave", "\u030c": "check",
           "\u0306": "breve"}
DELIMITERS = {"(": "(", ")": ")", "[": "[", "]": "]", "{": r"\{", "}": r"\}", "|": "|", "\u2016": r"\|",
              "\u27e8": r"\langle", "\u27e9": r"\rangle", "\u2308": r"\lceil", "\u2309": r"\rceil",
              "\u230a": r"\lfloor", "\u230b": r"\rfloor", "": "."}
FUNCTIONS = {"sin", "cos", "tan", "cot", "sec", "csc", "log", "ln", "exp", "max", "min", "lim", "sup",
             "inf", "det", "arg", "deg", "dim", "gcd", "sinh", "cosh", "tanh", "arcsin", "arccos", "arctan",
             "liminf", "limsup"}


def _child(node, name):
    return node.find(M + name)


def _value(node, path):
    """Attribute m:val of a nested property, e.g. _value(node, ['naryPr', 'chr'])."""
    for name in path:
        node = node.find(M + name) if node is not None else None
    return None if node is None else node.get(M + "val")


def _is_property(tag):
    return tag.startswith(M) and tag.endswith("Pr")


# --------------------------------------------------------------- linear text

def omml_to_text(element) -> str:
    """Linear text for a Word equation that keeps its structure."""
    def part(node, name):
        child = _child(node, name)
        return "" if child is None else omml_to_text(child)

    tag = element.tag
    if tag == M + "t":
        return element.text or ""
    if tag == M + "f":
        return f"({part(element, 'num')})/({part(element, 'den')})"
    if tag == M + "sSup":
        return f"{part(element, 'e')}^({part(element, 'sup')})"
    if tag == M + "sSub":
        return f"{part(element, 'e')}_({part(element, 'sub')})"
    if tag == M + "sSubSup":
        return f"{part(element, 'e')}_({part(element, 'sub')})^({part(element, 'sup')})"
    if tag == M + "sPre":
        return f"_({part(element, 'sub')})^({part(element, 'sup')}){part(element, 'e')}"
    if tag == M + "rad":
        degree = part(element, "deg")
        return f"root({degree})({part(element, 'e')})" if degree else f"sqrt({part(element, 'e')})"
    if tag == M + "nary":
        symbol = _value(element, ["naryPr", "chr"]) or "\u222b"
        lower, upper = part(element, "sub"), part(element, "sup")
        limits = (f"_({lower})" if lower else "") + (f"^({upper})" if upper else "")
        return f"{symbol}{limits} {part(element, 'e')}"
    if tag == M + "d":
        begin = _value(element, ["dPr", "begChr"])
        end = _value(element, ["dPr", "endChr"])
        separator = _value(element, ["dPr", "sepChr"]) or ","
        inner = separator.join(omml_to_text(e) for e in element.findall(M + "e"))
        return f"{'(' if begin is None else begin}{inner}{')' if end is None else end}"
    if tag == M + "func":
        return f"{part(element, 'fName')}({part(element, 'e')})"
    if tag == M + "m":
        rows = [", ".join(omml_to_text(e) for e in row.findall(M + "e")) for row in element.findall(M + "mr")]
        return "matrix(" + "; ".join(rows) + ")"
    if tag == M + "acc":
        name = ACCENTS.get(_value(element, ["accPr", "chr"]) or "\u0302", "hat")
        return f"{name}({part(element, 'e')})"
    if tag == M + "bar":
        position = _value(element, ["barPr", "pos"]) or "bot"
        return f"{'overline' if position == 'top' else 'underline'}({part(element, 'e')})"
    if tag == M + "limLow":
        return f"{part(element, 'e')}_({part(element, 'lim')})"
    if tag == M + "limUpp":
        return f"{part(element, 'e')}^({part(element, 'lim')})"
    if tag == M + "eqArr":
        return "; ".join(omml_to_text(e) for e in element.findall(M + "e"))
    if _is_property(tag):
        return ""
    return "".join(omml_to_text(child) for child in element)


# ------------------------------------------------------------- exact LaTeX

def _latex_text(text, plain=False):
    """One run of equation text as LaTeX math: symbols to commands, words to text."""
    out = []
    for token in re.findall(r"[A-Za-z]+|\d+(?:\.\d+)?|\s+|.", text):
        if token.isspace():
            continue
        if token.isalpha() and token.isascii():
            if token in FUNCTIONS:
                out.append("\\" + token + " ")
            elif len(token) >= 4 or plain and len(token) > 1:
                out.append(f"\\text{{{token}}}")
            else:
                out.append(token)
        elif token in SYMBOLS:
            out.append(SYMBOLS[token] + (" " if SYMBOLS[token][-1].isalpha() else ""))
        elif token in "#$%&_{}":
            out.append("\\" + token)
        elif token == "\\":
            out.append(r"\backslash ")
        elif token in ("^", "~"):
            out.append({"^": r"\hat{}", "~": r"\sim "}[token])
        elif not token.isascii() and unicodedata.category(token).startswith("L"):
            out.append(_greek(token))
        else:
            out.append(token)
    return "".join(out)


def _greek(char):
    name = unicodedata.name(char, "")
    if name.startswith("GREEK"):
        letter = name.split()[-1].lower()
        letter = {"lamda": "lambda", "omicron": "o"}.get(letter, letter)
        if "CAPITAL" in name:
            letter = letter.capitalize()
            if letter in {"Alpha", "Beta", "Epsilon", "Zeta", "Eta", "Iota", "Kappa", "Mu", "Nu",
                          "Omicron", "Rho", "Tau", "Chi", "O"}:
                return char        # these capitals look like Latin letters
        return "\\" + letter + " "
    base = unicodedata.normalize("NFKD", char)
    marks = [ch for ch in base if unicodedata.combining(ch)]
    if marks and marks[0] in ACCENTS and base[0].isascii():
        return f"\\{ACCENTS[marks[0]]}{{{base[0]}}}"     # ȳ -> \bar{y}
    return char


def omml_to_latex(element) -> str:
    """Exact LaTeX math for a Word equation (without $ or an environment)."""
    def part(node, name):
        child = _child(node, name)
        return "" if child is None else omml_to_latex(child)

    tag = element.tag
    if tag == M + "r":
        text = "".join(t.text or "" for t in element.findall(M + "t"))
        plain = _value(element, ["rPr", "sty"]) == "p" or element.find(M + "rPr/" + M + "nor") is not None
        return _latex_text(text, plain)
    if tag == M + "t":
        return _latex_text(element.text or "")
    if tag == M + "f":
        if _value(element, ["fPr", "type"]) == "lin":
            return f"{part(element, 'num')}/{part(element, 'den')}"
        return f"\\frac{{{part(element, 'num')}}}{{{part(element, 'den')}}}"
    if tag == M + "sSup":
        return f"{{{part(element, 'e')}}}^{{{part(element, 'sup')}}}"
    if tag == M + "sSub":
        return f"{{{part(element, 'e')}}}_{{{part(element, 'sub')}}}"
    if tag == M + "sSubSup":
        return f"{{{part(element, 'e')}}}_{{{part(element, 'sub')}}}^{{{part(element, 'sup')}}}"
    if tag == M + "sPre":
        return f"{{}}_{{{part(element, 'sub')}}}^{{{part(element, 'sup')}}}{{{part(element, 'e')}}}"
    if tag == M + "rad":
        degree = part(element, "deg")
        return (f"\\sqrt[{degree}]{{{part(element, 'e')}}}" if degree else f"\\sqrt{{{part(element, 'e')}}}")
    if tag == M + "nary":
        symbol = NARY.get(_value(element, ["naryPr", "chr"]) or "\u222b", r"\int")
        lower, upper = part(element, "sub"), part(element, "sup")
        limits = (f"_{{{lower}}}" if lower else "") + (f"^{{{upper}}}" if upper else "")
        return f"{symbol}{limits} {part(element, 'e')}"
    if tag == M + "d":
        begin = _value(element, ["dPr", "begChr"])
        end = _value(element, ["dPr", "endChr"])
        separator = _value(element, ["dPr", "sepChr"]) or ","
        inner = separator.join(omml_to_latex(e) for e in element.findall(M + "e"))
        left = DELIMITERS.get("(" if begin is None else begin, "(")
        right = DELIMITERS.get(")" if end is None else end, ")")
        return f"\\left{left}{inner}\\right{right}"
    if tag == M + "func":
        name_node = _child(element, "fName")
        name = "".join(t.text or "" for t in name_node.iter(M + "t")).strip() if name_node is not None else ""
        head = f"\\{name}" if name in FUNCTIONS else (f"\\operatorname{{{name}}}" if name.isalpha()
                                                        else part(element, "fName"))
        return f"{head}{{{part(element, 'e')}}}"
    if tag == M + "m":
        rows = [" & ".join(omml_to_latex(e) for e in row.findall(M + "e")) for row in element.findall(M + "mr")]
        return "\\begin{matrix}" + r" \\ ".join(rows) + "\\end{matrix}"
    if tag == M + "acc":
        name = ACCENTS.get(_value(element, ["accPr", "chr"]) or "\u0302", "hat")
        return f"\\{name}{{{part(element, 'e')}}}"
    if tag == M + "bar":
        position = _value(element, ["barPr", "pos"]) or "bot"
        return f"\\{'overline' if position == 'top' else 'underline'}{{{part(element, 'e')}}}"
    if tag == M + "limLow":
        return f"{part(element, 'e')}_{{{part(element, 'lim')}}}"
    if tag == M + "limUpp":
        return f"{part(element, 'e')}^{{{part(element, 'lim')}}}"
    if tag == M + "eqArr":
        rows = [omml_to_latex(e) for e in element.findall(M + "e")]
        return "\\begin{aligned}" + r" \\ ".join(rows) + "\\end{aligned}"
    if tag == M + "groupChr":
        character = _value(element, ["groupChrPr", "chr"]) or "\u23df"
        command = {"\u23df": "underbrace", "\u23de": "overbrace"}.get(character)
        inner = part(element, "e")
        return f"\\{command}{{{inner}}}" if command else inner
    if _is_property(tag):
        return ""
    return "".join(omml_to_latex(child) for child in element)


# --------------------------------------------------------------- signature

_DROP_COMMANDS = {
    "frac", "dfrac", "tfrac", "cfrac", "left", "right", "big", "Big", "bigg", "Bigg", "bigl", "bigr", "Bigl",
    "Bigr", "displaystyle", "textstyle", "limits", "nolimits", "text", "mathrm", "mathit", "mathbf",
    "mathsf", "mathtt", "boldsymbol", "bm", "operatorname", "mbox", "hbox", "textbf", "textit",
    "hat", "widehat", "tilde", "widetilde", "bar", "overline", "underline", "vec", "dot", "ddot", "acute",
    "grave", "check", "breve", "overbrace", "underbrace", "begin", "end", "quad", "qquad", "cdot", "times",
    "textasciicircum", "textasciitilde", "textbackslash", "nonumber", "notag",
}
_SYNONYMS = {"leq": "le", "geq": "ge", "ne": "neq", "lnot": "neg", "dots": "ldots", "cdots": "ldots",
             "dotsc": "ldots", "dotsb": "ldots", "rightarrow": "to", "gets": "leftarrow", "root": "sqrt",
             "varepsilon": "epsilon", "varphi": "phi", "vartheta": "theta", "lvert": "", "rvert": "",
             "vert": "", "mid": "", "lbrace": "", "rbrace": ""}
_DROP_WORDS = {"matrix", "pmatrix", "bmatrix", "vmatrix", "aligned", "align", "equation", "gathered",
               "hat", "tilde", "bar", "overline", "underline", "vec", "dot", "ddot", "acute", "grave",
               "check", "breve", "cdot", "times"}


def math_signature(latex: str) -> str:
    """The terms of a LaTeX math expression, in order: symbols, numbers and relations.
    Layout (fractions, braces, spacing, \\left/\\right, environments, decorations,
    multiplication dots) is ignored, so equal maths compare equal."""
    s = re.sub(r"\\(?:label|tag|eqref|ref)\*?\{[^{}]*\}", " ", latex)
    s = re.sub(r"\\begin\{[^{}]*\}(\{[^{}]*\})?|\\end\{[^{}]*\}", " ", s)
    s = re.sub(r"\\[,;:! ]", " ", s)
    s = re.sub(r"\\([#$%&_{}])", r" \1 ", s)
    for char, command in SYMBOLS.items():
        s = s.replace(char, f" {command} ")
    s = "".join(_greek(ch) if (not ch.isascii() and unicodedata.category(ch).startswith("L")) else ch
                for ch in s)

    def command(match):
        name = match.group(1)
        name = _SYNONYMS.get(name, name)
        return " " if name in _DROP_COMMANDS or not name else f" {name} "

    s = re.sub(r"\\([A-Za-z]+)", command, s)
    tokens = re.findall(r"[A-Za-z]+|\d+|[+\-=<>!|/*'%$#@]", s)     # & only aligns columns
    words = []
    for token in tokens:
        if token.isalpha() and token in _DROP_WORDS:
            continue
        words.append(token)
    text = "".join(words)
    return text.replace("/", "").replace("*", "")
