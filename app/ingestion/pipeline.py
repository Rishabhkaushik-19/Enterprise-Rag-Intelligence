
from app.ingestion.parser import parse_document
from app.ingestion.cleaner import clean_text
from app.ingestion.chunker import chunk_document


def ingest_document(file_path: str):
    # Step 1: Parse document
    document = parse_document(file_path)

    # Step 2: Clean extracted text
    document.content = clean_text(document.content)

    # Step 3: Generate chunks
    chunks = chunk_document(document)

    return {
        "document": document,
        "chunks": chunks,
        "total_chunks": len(chunks),
    }
