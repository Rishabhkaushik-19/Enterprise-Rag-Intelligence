
import argparse

from app.embeddings.encoder import EmbeddingService
from app.vectorstore.qdrant_store import QdrantStore

from app.retrieval.dense import DenseRetriever
from app.retrieval.sparse import SparseRetriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.rerank import Reranker

from app.generation.llm import GroqLLM
from app.generation.generator import RAGGenerator

from app.evaluation.dataset import load_dataset
from app.evaluation.generation_metrics import GenerationEvaluator
from app.evaluation.evaluator import (
    RAGEvaluator,
    save_evaluation_report,
)


def build_rag_generator():
    """
    Initialize the existing Phase 4 RAG pipeline.

    Returns:
        rag: Configured RAGGenerator
        vector_store: Qdrant connection
    """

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

        return rag, vector_store

    except Exception:
        vector_store.close()
        raise


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate Enterprise RAG Intelligence"
    )

    parser.add_argument(
        "--dataset",
        default=None,
        help="Path to evaluation dataset JSON",
    )

    parser.add_argument(
        "--output",
        default="evaluation_report.json",
        help="Output report path",
    )

    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="K value for retrieval metrics",
    )

    args = parser.parse_args()

    if args.k <= 0:
        parser.error("--k must be positive")

    print("\nENTERPRISE RAG INTELLIGENCE")
    print("PHASE 5: RAG EVALUATION")

    rag, vector_store = build_rag_generator()

    try:
        # 1. Load evaluation dataset
        dataset = (
            load_dataset(args.dataset)
            if args.dataset
            else load_dataset()
        )

        print(f"\nLoaded {len(dataset.samples)} evaluation questions.")

        # 2. Initialize generation judge
        generation_evaluator = GenerationEvaluator(
            llm=rag.llm
        )

        # 3. Initialize evaluator
        evaluator = RAGEvaluator(
            generator=rag,
            generation_evaluator=generation_evaluator,
            k=args.k,
        )

        # 4. Run evaluation
        print("\nRunning evaluation...\n")

        report = evaluator.evaluate(dataset)

        # 5. Save report
        save_evaluation_report(
            report,
            output_path=args.output,
        )

        # 6. Display summary
        summary = report["summary"]

        print("=" * 60)
        print("RAG EVALUATION RESULTS")
        print("=" * 60)

        print(f"\nTotal questions: {summary['total_questions']}")
        print(
            f"Answerable questions: "
            f"{summary['answerable_questions']}"
        )
        print(
            f"Unanswerable questions: "
            f"{summary['unanswerable_questions']}"
        )

        print("\nRETRIEVAL METRICS")
        print("-" * 60)

        for metric, score in summary["retrieval_metrics"].items():
            print(f"{metric}: {score:.4f}")

        print("\nGENERATION METRICS")
        print("-" * 60)

        for metric, score in summary["generation_metrics"].items():
            print(f"{metric}: {score:.4f}")

        print("\nSYSTEM PERFORMANCE")
        print("-" * 60)

        print(
            "Average retrieval latency:",
            summary["average_retrieval_latency_seconds"],
            "seconds",
        )

        print(
            "Average end-to-end latency:",
            summary["average_end_to_end_latency_seconds"],
            "seconds",
        )

        print(
            "Correct abstention rate:",
            summary["correct_abstention_rate"],
        )

        print("\n" + "=" * 60)
        print("EVALUATION COMPLETED")
        print(f"Report saved to: {args.output}")
        print("=" * 60)

    finally:
        vector_store.close()


if __name__ == "__main__":
    main()
