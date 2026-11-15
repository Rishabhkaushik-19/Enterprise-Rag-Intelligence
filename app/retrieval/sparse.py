
import re

from rank_bm25 import BM25Okapi
from qdrant_client import QdrantClient


class SparseRetriever:

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str = "document_chunks",
    ):
        self.client = client
        self.collection_name = collection_name

        self.documents = []
        self.bm25 = None

        self.refresh()

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """
        Basic lexical tokenizer.

        Lowercases text and extracts alphanumeric terms.
        """
        return re.findall(r"\b\w+\b", text.lower())

    def refresh(self):
        """
        Fetch all stored chunk payloads from Qdrant
        and rebuild the BM25 index.
        """

        documents = []
        offset = None

        while True:

            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            for point in points:

                payload = point.payload or {}
                text = payload.get("text", "")

                if not text or not text.strip():
                    continue

                documents.append(
                    {
                        "id": point.id,
                        "text": text,
                        "document_id": payload.get("document_id"),
                        "chunk_index": payload.get("chunk_index"),
                        "page_numbers": payload.get("page_numbers", []),
                        "metadata": payload,
                    }
                )

            if next_offset is None:
                break

            offset = next_offset

        self.documents = documents

        if not self.documents:
            self.bm25 = None
            return 0

        tokenized_documents = [
            self.tokenize(document["text"])
            for document in self.documents
        ]

        self.bm25 = BM25Okapi(tokenized_documents)

        return len(self.documents)

    def retrieve(
        self,
        query: str,
        limit: int = 10,
        document_id: str | None = None,
    ) -> list[dict]:

        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        if limit <= 0:
            raise ValueError("Limit must be positive")

        if self.bm25 is None:
            return []

        query_tokens = self.tokenize(query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )

        results = []

        for index in ranked_indices:

            document = self.documents[index]
            score = float(scores[index])

            # BM25 scores can be zero for documents with
            # no matching query terms.
            if score <= 0:
                continue

            if (
                document_id is not None
                and document["document_id"] != document_id
            ):
                continue

            results.append(
                {
                    **document,
                    "score": score,
                    "retrieval_method": "sparse",
                }
            )

            if len(results) >= limit:
                break

        return results
