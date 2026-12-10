"""Document (.docx or .pdf) to LaTeX conversion using SkillForge's generate-compile-grade-repair loop."""

from pathlib import Path

from src.latex.converter import ConversionResult, convert_document, write_outputs
from src.latex.document import DocumentModel, read_docx

SUPPORTED_SUFFIXES = (".docx", ".pdf")


def read_document(path, authors=None) -> DocumentModel:
    """Read a Word (.docx) or born-digital PDF file into a DocumentModel."""
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        from src.latex.pdf_reader import read_pdf
        return read_pdf(path, authors=authors)
    if suffix == ".docx":
        return read_docx(path, authors=authors)
    raise ValueError(f"unsupported document type {suffix or '(none)'}: use .docx or .pdf")


__all__ = ["ConversionResult", "DocumentModel", "SUPPORTED_SUFFIXES", "convert_document", "read_docx",
           "read_document", "write_outputs"]
