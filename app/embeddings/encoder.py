
from sentence_transformers import SentenceTransformer

from app.schemas.document import DocumentChunk
from app.schemas.embedding import EmbeddedChunk


DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingService:

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        model=None,
    ):
        self.model_name = model_name

        # Load the model once and reuse it
        self.model = model or SentenceTransformer(model_name)

        self.embedding_dimension = (
            self.model.get_embedding_dimension()
        )

    def embed_chunks(
        self,
        chunks: list[DocumentChunk],
        batch_size: int = 32,
    ) -> list[EmbeddedChunk]:

        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        if not chunks:
            return []

        if any(not chunk.text.strip() for chunk in chunks):
            raise ValueError("Cannot embed empty chunks")

        texts = [chunk.text for chunk in chunks]

        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        if len(vectors) != len(chunks):
            raise ValueError(
                "Number of embeddings does not match number of chunks"
            )

        embedded_chunks = []

        for chunk, vector in zip(chunks, vectors):

            embedded_chunks.append(
                EmbeddedChunk(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    embedding=vector.tolist(),
                    embedding_model=self.model_name,
                    embedding_dimension=len(vector),
                    metadata=chunk.metadata,
                )
            )

        return embedded_chunks

    def embed_query(self, query: str) -> list[float]:

        if not query.strip():
            raise ValueError("Query cannot be empty")

        vector = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]

        return vector.tolist()
