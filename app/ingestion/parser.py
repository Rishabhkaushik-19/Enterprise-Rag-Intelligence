
import hashlib
from pathlib import Path

import pymupdf
from docx import Document

from app.schemas.document import ParsedDocument,DocumentPage


SUPPORTED_FORMATS = {".pdf", ".docx", ".txt"}


def generate_document_id(file_path: str) -> str:
    """Generate a stable ID based on file contents."""

    hasher = hashlib.sha256()

    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(8192), b""):
            hasher.update(block)

    return hasher.hexdigest()


def parse_document(file_path: str) -> ParsedDocument:
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(file_path)

    extension = path.suffix.lower()

    if extension not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported format: {extension}")

    document_id = generate_document_id(file_path)

    pages = []

    if extension == ".pdf":
        pages = parse_pdf(path)
        content = "\n\n".join(page.text for page in pages)

    elif extension == ".docx":
        content = parse_docx(path)

    else:
        content = path.read_text(encoding="utf-8")

    return ParsedDocument(
        document_id=document_id,
        filename=path.name,
        file_type=extension.lstrip("."),
        content=content,
        pages=pages,
        metadata={
            "source": path.name,
            "filename": path.name,
            "file_size": path.stat().st_size,
        },
    )


def parse_pdf(path: Path) -> list[DocumentPage]:
    """Extract text while preserving individual PDF pages."""

    pages = []

    with pymupdf.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text("text")

            pages.append(
                DocumentPage(
                    page_number=page_number,
                    text=text,
                )
            )

    return pages


def parse_docx(path: Path) -> str:
    """Extract paragraphs and tables from DOCX."""

    doc = Document(path)
    content = []

    for paragraph in doc.paragraphs:
        if paragraph.text.strip():
            content.append(paragraph.text)

    for table in doc.tables:
        for row in table.rows:
            content.append(
                " | ".join(cell.text for cell in row.cells)
            )

    return "\n".join(content)
