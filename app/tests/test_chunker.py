
from app.schemas.document import ParsedDocument, DocumentPage
from app.ingestion.chunker import chunk_document


def test_chunk_document():

    document = ParsedDocument(
        document_id="test-document",
        filename="sample.txt",
        file_type="txt",
        content="This is a sample technical document. " * 100,
    )

    chunks = chunk_document(
        document,
        chunk_size=200,
        chunk_overlap=30,
    )

    assert len(chunks) > 1

    assert all(
        chunk.document_id == "test-document"
        for chunk in chunks
    )

    assert all(chunk.text.strip() for chunk in chunks)

    assert len({
        chunk.chunk_id for chunk in chunks
    }) == len(chunks)


def test_empty_document():

    document = ParsedDocument(
        document_id="empty-document",
        filename="empty.txt",
        file_type="txt",
        content="   ",
    )

    chunks = chunk_document(document)

    assert chunks == []


def test_pdf_page_metadata():

    document = ParsedDocument(
        document_id="test-pdf",
        filename="SampleBusinessReport.pdf",
        file_type="pdf",
        content="",
        pages=[
            DocumentPage(
                page_number=1,
                text="This is page one. " * 100,
            ),
            DocumentPage(
                page_number=2,
                text="This is page two. " * 100,
            ),
        ],
    )

    chunks = chunk_document(
        document,
        chunk_size=200,
        chunk_overlap=30,
    )

    assert len(chunks) > 1

    assert all(
        "page_numbers" in chunk.metadata
        for chunk in chunks
    )

    all_pages = {
        page
        for chunk in chunks
        for page in chunk.metadata["page_numbers"]
    }

    assert all_pages == {1, 2}

    assert any(
        chunk.metadata["page_numbers"] == [1, 2]
        for chunk in chunks
    )

    for chunk in chunks:
        pages = chunk.metadata["page_numbers"]

        assert chunk.metadata["start_page"] == min(pages)
        assert chunk.metadata["end_page"] == max(pages)


def test_page_aware_overlap():

    document = ParsedDocument(
        document_id="overlap-test",
        filename="SampleBusinessReport.pdf",
        file_type="pdf",
        content="",
        pages=[
            DocumentPage(
                page_number=1,
                text="Previous page context. " * 30,
            ),
            DocumentPage(
                page_number=2,
                text="New page content. " * 30,
            ),
        ],
    )

    chunks = chunk_document(
        document,
        chunk_size=1000,
        chunk_overlap=100,
        page_overlap_chars=100,
    )

    page_two_chunks = [
        chunk for chunk in chunks
        if 2 in chunk.metadata.get("page_numbers", [])
    ]

    assert len(page_two_chunks) > 0

    first_page_two_chunk = page_two_chunks[0]

    assert first_page_two_chunk.metadata["page_numbers"] == [1, 2]

    assert "Previous page context." in first_page_two_chunk.text
    assert "New page content." in first_page_two_chunk.text

    for chunk in page_two_chunks[1:]:
        assert chunk.metadata["page_numbers"] == [2]
