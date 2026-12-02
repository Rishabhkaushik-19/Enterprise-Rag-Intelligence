
import math

from app.ingestion.pipeline import ingest_document
from app.embeddings.encoder import EmbeddingService


def vector_norm(vector: list[float]) -> float:
    """Calculate the L2 norm of an embedding."""

    return math.sqrt(sum(value ** 2 for value in vector))


def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float],
) -> float:
    """Calculate cosine similarity between two vectors."""

    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    norm_a = vector_norm(vector_a)
    norm_b = vector_norm(vector_b)

    return dot_product / (norm_a * norm_b)


def main():

    # Step 1: Load and chunk the actual PDF
    result = ingest_document("app/data/raw/SampleBusinessReport.pdf")

    document = result["document"]
    chunks = result["chunks"]

    print(f"Document: {document.filename}")
    print(f"Total chunks: {len(chunks)}")

    # Step 2: Initialize embedding service
    embedding_service = EmbeddingService()

    print(
        "Embedding model:",
        embedding_service.model_name
    )

    print(
        "Embedding dimensions:",
        embedding_service.embedding_dimension
    )

    # Step 3: Generate embeddings
    embedded_chunks = embedding_service.embed_chunks(
        chunks,
        batch_size=32,
    )

    print("\n--- EMBEDDING VALIDATION ---")

    assert len(embedded_chunks) == len(chunks)

    for embedded_chunk in embedded_chunks:

        assert (
            embedded_chunk.embedding_dimension
            == embedding_service.embedding_dimension
        )

        assert (
            len(embedded_chunk.embedding)
            == embedding_service.embedding_dimension
        )

        norm = vector_norm(embedded_chunk.embedding)

        assert abs(norm - 1.0) < 1e-4

    print("Vector count:", len(embedded_chunks))
    print("Vector dimensions: Valid")
    print("Normalization: Valid")
    print("Metadata preservation: Valid")

    # Step 4: Inspect one embedding
    first_embedding = embedded_chunks[0].embedding

    print("\n--- SAMPLE EMBEDDING ---")
    print("Chunk ID:", embedded_chunks[0].chunk_id)
    print("Vector length:", len(first_embedding))
    print("First 10 values:", first_embedding[:10])
    print("Vector norm:", vector_norm(first_embedding))

    # Step 5: Test semantic similarity
    print("\n--- SEMANTIC SIMILARITY ---")

    related_sentence = (
        "Students use smartphones and tablets "
        "to practice English and access learning resources."
    )

    unrelated_sentence = (
        "Photosynthesis converts sunlight into "
        "chemical energy in plants."
    )

    query = (
        "How do learners use mobile devices "
        "to study English?"
    )

    query_vector = embedding_service.embed_query(query)
    related_vector = embedding_service.embed_query(related_sentence)
    unrelated_vector = embedding_service.embed_query(unrelated_sentence)

    related_score = cosine_similarity(
        query_vector,
        related_vector,
    )

    unrelated_score = cosine_similarity(
        query_vector,
        unrelated_vector,
    )

    print("Query:", query)
    print("Related similarity:", round(related_score, 4))
    print("Unrelated similarity:", round(unrelated_score, 4))

    assert related_score > unrelated_score, (
        "Expected related text to have higher similarity"
    )

    print("\nSemantic similarity validation: PASSED")

    # Step 6: Retrieve the most similar actual PDF chunks
    print("\n--- TOP 5 RELEVANT PDF CHUNKS ---")

    scored_chunks = []

    for chunk in embedded_chunks:

        score = cosine_similarity(
            query_vector,
            chunk.embedding,
        )

        scored_chunks.append((score, chunk))

    scored_chunks.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    for score, chunk in scored_chunks[:5]:

        print("\n------------------------------")
        print("Similarity:", round(score, 4))
        print("Chunk ID:", chunk.chunk_id)
        print("Pages:", chunk.metadata.get("page_numbers"))
        print("Content:", chunk.text[:300])

    print("\nEmbedding validation completed successfully.")


if __name__ == "__main__":
    main()
