
from app.embeddings.encoder import EmbeddingService
from app.vectorstore.qdrant_store import QdrantStore

from app.retrieval.dense import DenseRetriever
from app.retrieval.sparse import SparseRetriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.rerank import Reranker

from app.generation.llm import GroqLLM
from app.generation.generator import RAGGenerator


def main():

    question = (
        "Who won the FIFA World Cup in 2018?"
    )

    print("\nENTERPRISE RAG INTELLIGENCE")
    print("PHASE 4: RAG GENERATION")

    # 1. Initialize embedding service
    embedding_service = EmbeddingService()

    # 2. Connect to Qdrant
    vector_store = QdrantStore(
        collection_name="document_chunks",
        vector_size=embedding_service.embedding_dimension,
    )

    try:

        vector_store.ensure_collection()

        # 3. Initialize dense retrieval
        dense_retriever = DenseRetriever(
            embedding_service=embedding_service,
            vector_store=vector_store,
        )

        # 4. Initialize sparse retrieval
        sparse_retriever = SparseRetriever(
            client=vector_store.client,
            collection_name=vector_store.collection_name,
        )

        if not sparse_retriever.documents:
            raise RuntimeError(
                "No indexed document chunks found in Qdrant."
            )

        # 5. Initialize hybrid retrieval
        hybrid_retriever = HybridRetriever(
            dense_retriever=dense_retriever,
            sparse_retriever=sparse_retriever,
            rrf_k=60,
        )

        # 6. Initialize reranker
        reranker = Reranker()

        # 7. Initialize Groq
        llm = GroqLLM()

        # 8. Assemble RAG generator
        rag = RAGGenerator(
            retriever=hybrid_retriever,
            reranker=reranker,
            llm=llm,
            candidate_limit=20,
            final_limit=5,
        )

        # 9. Generate answer
        print(f"\nQuestion: {question}")
        print("\nGenerating answer...\n")

        response = rag.generate(question)

        print("=" * 65)
        print("RAG RESPONSE")
        print("=" * 65)

        print(f"\n{response.answer}")

        print("\nCITATIONS")
        print("-" * 65)

        for citation in response.citations:

            print(f"\nSource: [{citation.source_id}]")
            print(f"Filename: {citation.filename}")
            print(f"Document ID: {citation.document_id}")
            print(f"Pages: {citation.page_numbers}")
            print(f"Chunk ID: {citation.chunk_id}")

        print("\nMETADATA")
        print("-" * 65)

        print(f"Model: {response.model}")
        print(f"Retrieved chunks: {response.retrieved_chunks}")
        print(
            f"Insufficient context: "
            f"{response.insufficient_context}"
        )

        print("\nRAG GENERATION COMPLETED.")

    finally:
        vector_store.close()


if __name__ == "__main__":
    main()
