
from app.embeddings.encoder import EmbeddingService
from app.vectorstore.qdrant_store import QdrantStore


class DenseRetriever:

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: QdrantStore,
    ):
        self.embedding_service = embedding_service
        self.vector_store = vector_store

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

        query_vector = self.embedding_service.embed_query(query)

        results = self.vector_store.search(
            query_vector=query_vector,
            limit=limit,
            document_id=document_id,
        )

        return [
            {
                **result,
                "retrieval_method": "dense",
            }
            for result in results
        ]
