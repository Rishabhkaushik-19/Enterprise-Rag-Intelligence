
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    PayloadSchemaType,
)

from app.schemas.embedding import EmbeddedChunk


class QdrantStore:

    def __init__(
        self,
        url: str = "http://localhost:6333",
        collection_name: str = "document_chunks",
        vector_size: int = 384,
        client=None,
    ):
        if vector_size <= 0:
            raise ValueError("vector_size must be positive")

        self.collection_name = collection_name
        self.vector_size = vector_size

        # Allow an injected client for isolated unit tests.
        self.client = client or QdrantClient(url=url)

    def ensure_collection(self):
        """
        Create the collection if it does not exist.
        Validate the vector dimension if it already exists.
        """

        if not self.client.collection_exists(self.collection_name):

            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE,
                ),
            )

            # Index fields that we will use for filtering.
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="document_id",
                field_schema=PayloadSchemaType.KEYWORD,
            )

            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="file_type",
                field_schema=PayloadSchemaType.KEYWORD,
            )

            return

        collection = self.client.get_collection(self.collection_name)
        vectors_config = collection.config.params.vectors

        if not hasattr(vectors_config, "size"):
            raise ValueError(
                "This implementation expects a single unnamed vector."
            )

        if vectors_config.size != self.vector_size:
            raise ValueError(
                f"Collection dimension mismatch: "
                f"expected {self.vector_size}, "
                f"found {vectors_config.size}"
            )

    def upsert_chunks(
        self,
        embedded_chunks: list[EmbeddedChunk],
        batch_size: int = 64,
    ) -> int:
        """
        Store embedded chunks in Qdrant.

        Existing point IDs are replaced, making repeated ingestion
        of the same chunks idempotent.
        """

        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        if not embedded_chunks:
            return 0

        self.ensure_collection()

        points = []

        for chunk in embedded_chunks:

            if len(chunk.embedding) != self.vector_size:
                raise ValueError(
                    f"Invalid embedding dimension for "
                    f"chunk {chunk.chunk_id}: "
                    f"expected {self.vector_size}, "
                    f"got {len(chunk.embedding)}"
                )

            if not chunk.text.strip():
                raise ValueError(
                    f"Chunk {chunk.chunk_id} contains empty text"
                )

            if chunk.embedding_dimension != self.vector_size:
                raise ValueError(
                    f"Embedding metadata mismatch for {chunk.chunk_id}"
                )

            payload = {
                **chunk.metadata,
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
                "embedding_model": chunk.embedding_model,
                "embedding_dimension": chunk.embedding_dimension,
            }

            points.append(
                PointStruct(
                    id=chunk.chunk_id,
                    vector=chunk.embedding,
                    payload=payload,
                )
            )

        for start in range(0, len(points), batch_size):

            batch = points[start:start + batch_size]

            self.client.upsert(
                collection_name=self.collection_name,
                points=batch,
                wait=True,
            )

        return len(points)

    def search(
        self,
        query_vector: list[float],
        limit: int = 5,
        document_id: str | None = None,
    ) -> list[dict]:
        """
        Retrieve the most semantically similar chunks.

        Optionally restrict search to a particular document.
        """

        if not query_vector:
            raise ValueError("Query vector cannot be empty")

        if len(query_vector) != self.vector_size:
            raise ValueError(
                f"Query vector must have {self.vector_size} dimensions"
            )

        if limit <= 0:
            raise ValueError("limit must be positive")

        self.ensure_collection()

        query_filter = None

        if document_id:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=document_id),
                    )
                ]
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )

        results = []

        for point in response.points:

            results.append(
                {
                    "id": point.id,
                    "score": point.score,
                    "text": point.payload.get("text"),
                    "document_id": point.payload.get("document_id"),
                    "chunk_index": point.payload.get("chunk_index"),
                    "page_numbers": point.payload.get("page_numbers", []),
                    "metadata": point.payload,
                }
            )

        return results

    def close(self):
        self.client.close()