
import uuid

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.schemas.document import ParsedDocument, DocumentChunk
from app.ingestion.cleaner import clean_text


def chunk_document(
    document: ParsedDocument,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    page_overlap_chars: int | None = None,
) -> list[DocumentChunk]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be >= 0 and smaller than chunk_size"
        )

    if page_overlap_chars is None:
        page_overlap_chars = min(250, chunk_size // 4)

    if page_overlap_chars < 0 or page_overlap_chars >= chunk_size:
        raise ValueError(
            "page_overlap_chars must be >= 0 and smaller than chunk_size"
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks = []

    def create_chunks(
        text: str,
        first_chunk_pages: list[int] | None = None,
        remaining_chunk_pages: list[int] | None = None,
        first_chunk_prefix: str = "",
    ) -> None:

        text_chunks = splitter.split_text(text)

        for index, chunk_text in enumerate(text_chunks):

            # Add previous-page context only to the first chunk
            if index == 0 and first_chunk_prefix:
                chunk_text = first_chunk_prefix + "\n" + chunk_text

            chunk_index = len(chunks)

            chunk_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{document.document_id}:{chunk_index}:{chunk_text}"
                )
            )

            metadata = {
                **document.metadata,
                "file_type": document.file_type,
                "chunk_size": len(chunk_text),
            }

            page_numbers = (
                first_chunk_pages
                if index == 0
                else remaining_chunk_pages
            )

            if page_numbers:
                metadata["page_numbers"] = page_numbers
                metadata["start_page"] = min(page_numbers)
                metadata["end_page"] = max(page_numbers)

            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=document.document_id,
                    chunk_index=chunk_index,
                    text=chunk_text,
                    metadata=metadata,
                )
            )

    # PDF: page-aware chunking with cross-page overlap
    if document.pages:

        previous_page_text = ""
        previous_page_number = None

        for page in document.pages:

            current_page_text = clean_text(page.text)

            if not current_page_text:
                previous_page_text = ""
                previous_page_number = None
                continue

            carryover = ""

            if previous_page_text and page_overlap_chars > 0:
                carryover = previous_page_text[-page_overlap_chars:]

            if carryover:

                create_chunks(
                    text=current_page_text,
                    first_chunk_pages=[
                        previous_page_number,
                        page.page_number,
                    ],
                    remaining_chunk_pages=[page.page_number],
                    first_chunk_prefix=carryover,
                )

            else:

                create_chunks(
                    text=current_page_text,
                    first_chunk_pages=[page.page_number],
                    remaining_chunk_pages=[page.page_number],
                )

            # Keep only the original current page
            previous_page_text = current_page_text
            previous_page_number = page.page_number

    # DOCX and TXT: regular document-level chunking
    else:

        text = clean_text(document.content)

        if not text:
            return []

        create_chunks(text=text)

    return chunks
