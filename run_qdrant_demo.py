
from app.ingestion.pipeline import ingest_document
from app.embeddings.encoder import EmbeddingService
from app.vectorstore.qdrant_store import QdrantStore


DOCUMENT_PATH = "app/data/raw/SampleBusinessReport.pdf"


def main():

    print("\n--- STEP 1: DOCUMENT INGESTION ---")

    ingestion_result = ingest_document(DOCUMENT_PATH)

    chunks = ingestion_result["chunks"]

    document = ingestion_result["document"]

    print(f"Document: {document.filename}")
    print(f"Document ID: {document.document_id}")
    print(f"Total chunks: {len(chunks)}")

    if not chunks:
        raise ValueError("No chunks were generated.")

    print("\n--- STEP 2: GENERATING EMBEDDINGS ---")

    embedding_service = EmbeddingService()

    embedded_chunks = embedding_service.embed_chunks(
        chunks,
        batch_size=32,
    )

    print(f"Embedded chunks: {len(embedded_chunks)}")
    print(
        f"Embedding dimensions: "
        f"{embedded_chunks[0].embedding_dimension}"
    )

    print("\n--- STEP 3: CONNECTING TO QDRANT ---")

    vector_store = QdrantStore(
        collection_name="document_chunks",
        vector_size=embedding_service.embedding_dimension,
    )

    try:

        vector_store.ensure_collection()

        print("Qdrant collection ready.")

        print("\n--- STEP 4: STORING VECTORS ---")

        stored_count = vector_store.upsert_chunks(
            embedded_chunks,
            batch_size=64,
        )

        print(f"Successfully stored: {stored_count} points")

        print("\n--- STEP 5: SEMANTIC SEARCH ---")

        query = "How do learners use mobile devices to study English?"

        query_vector = embedding_service.embed_query(query)

        results = vector_store.search(
            query_vector=query_vector,
            limit=5,
        )

        print(f"\nQuery: {query}")
        print(f"Retrieved results: {len(results)}")

        for rank, result in enumerate(results, start=1):

            print(f"\n{'=' * 60}")
            print(f"Rank: {rank}")
            print(f"Score: {result['score']:.4f}")
            print(f"Chunk ID: {result['id']}")
            print(f"Document ID: {result['document_id']}")
            print(f"Pages: {result['page_numbers']}")
            print(f"Text:\n{result['text'][:700]}")

        print("\nQDRANT DEMO COMPLETED SUCCESSFULLY.")

    finally:
        vector_store.close()


if __name__ == "__main__":
    main()
