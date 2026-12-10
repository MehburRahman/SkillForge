"""Select an execution backend without importing the generation pipeline."""

from src.benchmark.language import Language
from src.verifier.runners.javascript import JavaScriptRunner
from src.verifier.runners.python import PythonRunner

# Languages whose programs are compiled once per batch before tests run.
COMPILED_LANGUAGES = frozenset({Language.SCALA, Language.CPP, Language.JAVA})


def get_runner(language):
    language = Language(language)
    if language == Language.PYTHON:
        return PythonRunner()
    if language == Language.JAVASCRIPT:
        return JavaScriptRunner()
    if language == Language.SCALA:
        from src.verifier.runners.scala import ScalaRunner
        return ScalaRunner()
    if language == Language.CPP:
        from src.verifier.runners.cpp import CppRunner
        return CppRunner()
    if language == Language.JAVA:
        from src.verifier.runners.java import JavaRunner
        return JavaRunner()
    raise ValueError(f"{language} execution is not implemented")


def is_compiled(language):
    return Language(language) in COMPILED_LANGUAGES
