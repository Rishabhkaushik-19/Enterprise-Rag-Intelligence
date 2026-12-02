
import json
import os
import time
from pathlib import Path
from statistics import mean

from app.evaluation.dataset import EvaluationDataset
from app.evaluation.generation_metrics import GenerationEvaluator
from app.evaluation.retrieval_metrics import calculate_retrieval_metrics


class RAGEvaluator:
    """Run retrieval and generation evaluation for a RAG system."""

    def __init__(
        self,
        generator,
        generation_evaluator: GenerationEvaluator,
        k: int = 5,
    ):
        if k <= 0:
            raise ValueError("k must be positive")

        self.generator = generator
        self.generation_evaluator = generation_evaluator
        self.k = k

    @staticmethod
    def _get_chunk_ids(documents: list[dict]) -> list[str]:
        return [str(document["id"]) for document in documents]

    @staticmethod
    def _build_context(documents: list[dict]) -> str:
        return "\n\n".join(
            str(document.get("text", ""))
            for document in documents
            if document.get("text")
        )

    def evaluate_sample(self, sample) -> dict:
        """Evaluate one question from the dataset."""

        # STEP 1: Measure the existing retrieval pipeline.
        retrieval_start = time.perf_counter()

        candidates = self.generator.retriever.retrieve(
            query=sample.question,
            limit=self.generator.candidate_limit,
            candidate_limit=self.generator.candidate_limit,
            document_id=sample.document_id,
        )

        reranked_documents = self.generator.reranker.rerank(
            query=sample.question,
            documents=candidates,
            top_k=self.generator.final_limit,
        )

        retrieval_latency = time.perf_counter() - retrieval_start

        retrieved_ids = self._get_chunk_ids(reranked_documents)

        # STEP 2: Calculate retrieval metrics for answerable samples.
        retrieval_scores = None

        if sample.is_answerable:
            retrieval_scores = calculate_retrieval_metrics(
                retrieved_ids=retrieved_ids,
                relevant_ids=set(sample.relevant_chunk_ids),
                k=self.k,
            )

        # STEP 3: Build context for the generation judge.
        context = self._build_context(reranked_documents)

        # STEP 4: Generate the actual RAG answer.
        # This uses the existing Phase 4 generator.
        generation_start = time.perf_counter()

        response = self.generator.generate(
            question=sample.question,
            document_id=sample.document_id,
        )

        end_to_end_latency = time.perf_counter() - generation_start

        # STEP 5: Evaluate the answer.
        generation_scores = self.generation_evaluator.evaluate(
            question=sample.question,
            answer=response.answer,
            context=context,
            reference_answer=sample.reference_answer,
            is_answerable=sample.is_answerable,
        )

        # STEP 6: Return a structured result.
        return {
            "question": sample.question,
            "is_answerable": sample.is_answerable,
            "retrieved_chunk_ids": retrieved_ids,
            "retrieval_metrics": retrieval_scores,
            "generation_metrics": generation_scores,
            "insufficient_context": response.insufficient_context,
            "answer": response.answer,
            "citation_count": len(response.citations),
            "retrieval_latency_seconds": round(
                retrieval_latency, 4
            ),
            "end_to_end_latency_seconds": round(
                end_to_end_latency, 4
            ),
        }

    def evaluate(self, dataset: EvaluationDataset) -> dict:
        """Evaluate all samples and calculate aggregate metrics."""

        results = [
            self.evaluate_sample(sample)
            for sample in dataset.samples
        ]

        # Aggregate only samples for which a metric is defined.
        retrieval_rows = [
            result["retrieval_metrics"]
            for result in results
            if result["retrieval_metrics"] is not None
        ]

        generation_rows = [
            result["generation_metrics"]
            for result in results
        ]

        def average_metrics(rows: list[dict]) -> dict:
            if not rows:
                return {}

            metric_names = rows[0].keys()

            return {
                metric: round(
                    mean(row[metric] for row in rows),
                    4,
                )
                for metric in metric_names
                if isinstance(rows[0][metric], (int, float))
            }

        summary = {
            "total_questions": len(results),
            "answerable_questions": len(retrieval_rows),
            "unanswerable_questions": (
                len(results) - len(retrieval_rows)
            ),
            "retrieval_metrics": average_metrics(retrieval_rows),
            "generation_metrics": average_metrics(generation_rows),
            "average_retrieval_latency_seconds": round(
                mean(
                    result["retrieval_latency_seconds"]
                    for result in results
                ),
                4,
            ),
            "average_end_to_end_latency_seconds": round(
                mean(
                    result["end_to_end_latency_seconds"]
                    for result in results
                ),
                4,
            ),
            "correct_abstention_rate": self._abstention_rate(results),
        }

        return {
            "summary": summary,
            "results": results,
        }

    @staticmethod
    def _abstention_rate(results: list[dict]) -> float:
        unanswerable = [
            result
            for result in results
            if not result["is_answerable"]
        ]

        if not unanswerable:
            return 0.0

        correct_abstentions = sum(
            1
            for result in unanswerable
            if result["insufficient_context"]
        )

        return round(
            correct_abstentions / len(unanswerable),
            4,
        )


def save_evaluation_report(
    report: dict,
    output_path: str | Path = "evaluation_report.json",
) -> None:
    """Save the evaluation report as JSON."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)
