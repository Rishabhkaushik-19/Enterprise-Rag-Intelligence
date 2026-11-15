
from app.schemas.rag import Citation


class ContextBuilder:

    def __init__(self, max_context_chars: int = 12000):

        if max_context_chars <= 0:
            raise ValueError(
                "max_context_chars must be positive"
            )

        self.max_context_chars = max_context_chars

    def build(
        self,
        documents: list[dict],
    ) -> tuple[str, dict[str, Citation]]:

        context_parts = []
        source_map = {}
        used_chars = 0

        for document in documents:

            text = document.get("text", "").strip()

            if not text:
                continue

            metadata = document.get("metadata") or {}

            source_id = f"S{len(source_map) + 1}"

            filename = (
                metadata.get("filename")
                or metadata.get("source")
                or "Unknown document"
            )

            document_id = (
                document.get("document_id")
                or metadata.get("document_id")
                or "unknown"
            )

            chunk_id = str(
                document.get("id")
                or metadata.get("chunk_id")
                or ""
            )

            page_numbers = (
                document.get("page_numbers")
                or metadata.get("page_numbers")
                or []
            )

            page_numbers = [
                int(page)
                for page in page_numbers
                if isinstance(page, int) and not isinstance(page, bool)
            ]

            header = (
                f"[{source_id}]\n"
                f"Filename: {filename}\n"
                f"Document ID: {document_id}\n"
                f"Pages: {page_numbers}\n"
                f"Content:\n"
            )

            remaining = self.max_context_chars - used_chars

            if remaining <= len(header):
                break

            available_text_chars = remaining - len(header)

            if len(text) > available_text_chars:
                text = text[:available_text_chars]

            block = header + text

            context_parts.append(block)

            source_map[source_id] = Citation(
                source_id=source_id,
                filename=filename,
                document_id=str(document_id),
                page_numbers=page_numbers,
                chunk_id=chunk_id,
            )

            used_chars += len(block) + 2

            if used_chars >= self.max_context_chars:
                break

        return "\n\n".join(context_parts), source_map
