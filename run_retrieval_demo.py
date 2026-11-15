
from app.embeddings.encoder import EmbeddingService
from app.vectorstore.qdrant_store import QdrantStore

from app.retrieval import (
    DenseRetriever,
    SparseRetriever,
    HybridRetriever,
    Reranker,
)


def print_results(title, results):

    print(f"\n{'=' * 70}")
    print(title)
    print("=" * 70)

    for rank, result in enumerate(results, start=1):

        print(f"\nRank: {rank}")
        print(f"ID: {result['id']}")
        print(f"Text: {result['text'][:350]}")

        if "score" in result:
            print(f"Score: {result['score']:.4f}")

        if "rrf_score" in result:
            print(f"RRF score: {result['rrf_score']:.6f}")
            print(
                f"Methods: {result['retrieval_methods']}"
            )

        if "rerank_score" in result:
            print(
                f"Rerank score: "
                f"{result['rerank_score']:.4f}"
            )

        print(f"Pages: {result.get('page_numbers', [])}")


def main():

    query = "How do learners use mobile devices to study English?"

    print("\nENTERPRISE RAG INTELLIGENCE")
    print("ADVANCED RETRIEVAL DEMONSTRATION")

    embedding_service = EmbeddingService()

    vector_store = QdrantStore(
        collection_name="document_chunks",
        vector_size=embedding_service.embedding_dimension,
    )

    try:

        vector_store.ensure_collection()

        # 1. Dense retrieval
        dense_retriever = DenseRetriever(
            embedding_service=embedding_service,
            vector_store=vector_store,
        )

        dense_results = dense_retriever.retrieve(
            query=query,
            limit=10,
        )

        print_results(
            "DENSE RETRIEVAL",
            dense_results,
        )

        # 2. Sparse retrieval
        sparse_retriever = SparseRetriever(
            client=vector_store.client,
            collection_name=vector_store.collection_name,
        )

        sparse_results = sparse_retriever.retrieve(
            query=query,
            limit=10,
        )

        print_results(
            "SPARSE RETRIEVAL - BM25",
            sparse_results,
        )

        # 3. Hybrid retrieval using RRF
        hybrid_retriever = HybridRetriever(
            dense_retriever=dense_retriever,
            sparse_retriever=sparse_retriever,
            rrf_k=60,
        )

        hybrid_results = hybrid_retriever.retrieve(
            query=query,
            limit=10,
            candidate_limit=20,
        )

        print_results(
            "HYBRID RETRIEVAL - RRF",
            hybrid_results,
        )

        # 4. Cross-encoder reranking
        reranker = Reranker()

        final_results = reranker.rerank(
            query=query,
            documents=hybrid_results,
            top_k=5,
        )

        print_results(
            "FINAL RESULTS - CROSS-ENCODER RERANKING",
            final_results,
        )

        print("\nRETRIEVAL PIPELINE COMPLETED SUCCESSFULLY.")

    finally:
        vector_store.close()


if __name__ == "__main__":
    main()
