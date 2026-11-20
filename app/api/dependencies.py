
from dataclasses import dataclass

from fastapi import HTTPException, Request

from app.embeddings.encoder import EmbeddingService
from app.evaluation.generation_metrics import GenerationEvaluator
from app.generation.generator import RAGGenerator
from app.generation.llm import GroqLLM
from app.retrieval.dense import DenseRetriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.rerank import Reranker
from app.retrieval.sparse import SparseRetriever
from app.vectorstore.qdrant_store import QdrantStore


@dataclass
class AppServices:
    embedding_service: EmbeddingService
    vector_store: QdrantStore
    dense_retriever: DenseRetriever
    sparse_retriever: SparseRetriever
    hybrid_retriever: HybridRetriever
    reranker: Reranker
    llm: GroqLLM
    rag_generator: RAGGenerator
    generation_evaluator: GenerationEvaluator


def initialize_services() -> AppServices:
    """Initialize shared RAG resources once at application startup."""

    # 1. Embedding model
    embedding_service = EmbeddingService()

    # 2. Qdrant connection
    vector_store = QdrantStore(
        vector_size=embedding_service.embedding_dimension,
    )

    try:
        vector_store.ensure_collection()

        # 3. Retrieval components
        dense_retriever = DenseRetriever(
            embedding_service=embedding_service,
            vector_store=vector_store,
        )

        sparse_retriever = SparseRetriever(
            client=vector_store.client,
            collection_name=vector_store.collection_name,
        )

        hybrid_retriever = HybridRetriever(
            dense_retriever=dense_retriever,
            sparse_retriever=sparse_retriever,
            rrf_k=60,
        )

        # 4. Reranker
        reranker = Reranker()

        # 5. LLM
        llm = GroqLLM()

        # 6. RAG generator
        rag_generator = RAGGenerator(
            retriever=hybrid_retriever,
            reranker=reranker,
            llm=llm,
            candidate_limit=20,
            final_limit=5,
        )

        generation_evaluator = GenerationEvaluator(
            llm=llm,
        )

        return AppServices(
            embedding_service=embedding_service,
            vector_store=vector_store,
            dense_retriever=dense_retriever,
            sparse_retriever=sparse_retriever,
            hybrid_retriever=hybrid_retriever,
            reranker=reranker,
            llm=llm,
            rag_generator=rag_generator,
            generation_evaluator=generation_evaluator,
        )

    except Exception:
        vector_store.close()
        raise


def get_services(request: Request) -> AppServices:
    """Retrieve shared services from application state."""

    services = getattr(request.app.state, "services", None)

    if services is None:
        raise HTTPException(
            status_code=503,
            detail="Application services are not initialized.",
        )

    return services
