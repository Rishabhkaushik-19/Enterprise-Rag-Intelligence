
import json

import pytest

from app.evaluation.dataset import (
    EvaluationSample,
    load_dataset,
)
from app.evaluation.generation_metrics import GenerationEvaluator
from app.evaluation.retrieval_metrics import (
    calculate_retrieval_metrics,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    hit_rate_at_k,
    ndcg_at_k,
)


def test_precision_at_k():
    retrieved = ["A", "X", "B", "Y", "Z"]
    relevant = {"A", "B", "C"}

    assert precision_at_k(retrieved, relevant, 5) == 0.4


def test_recall_at_k():
    retrieved = ["A", "X", "B", "Y", "Z"]
    relevant = {"A", "B", "C"}

    assert recall_at_k(retrieved, relevant, 5) == pytest.approx(
        2 / 3
    )


def test_reciprocal_rank():
    retrieved = ["X", "Y", "A", "B"]
    relevant = {"A", "B"}

    assert reciprocal_rank(retrieved, relevant) == 1 / 3


def test_reciprocal_rank_no_relevant_result():
    retrieved = ["X", "Y", "Z"]
    relevant = {"A"}

    assert reciprocal_rank(retrieved, relevant) == 0.0


def test_hit_rate_at_k():
    retrieved = ["X", "A", "B"]
    relevant = {"A", "B"}

    assert hit_rate_at_k(retrieved, relevant, 2) == 1.0


def test_ndcg_at_k_perfect_ranking():
    retrieved = ["A", "B", "X"]
    relevant = {"A", "B"}

    assert ndcg_at_k(retrieved, relevant, 3) == pytest.approx(1.0)


def test_ndcg_at_k_worse_ranking():
    retrieved = ["X", "A", "B"]
    relevant = {"A", "B"}

    assert ndcg_at_k(retrieved, relevant, 3) < 1.0


def test_calculate_retrieval_metrics():
    result = calculate_retrieval_metrics(
        retrieved_ids=["A", "X", "B"],
        relevant_ids={"A", "B"},
        k=3,
    )

    assert result["precision@3"] == pytest.approx(2 / 3)
    assert result["recall@3"] == 1.0
    assert result["mrr"] == 1.0
    assert result["hit_rate@3"] == 1.0


def test_invalid_k():
    with pytest.raises(ValueError):
        precision_at_k(["A"], {"A"}, 0)


def test_duplicate_retrieved_ids():
    with pytest.raises(ValueError):
        calculate_retrieval_metrics(
            retrieved_ids=["A", "A"],
            relevant_ids={"A"},
            k=2,
        )


def test_answerable_sample_requires_relevant_chunks():
    with pytest.raises(ValueError):
        EvaluationSample(
            question="What is RAG?",
            reference_answer="A reference answer.",
            relevant_chunk_ids=[],
            is_answerable=True,
        )


def test_unanswerable_sample_has_no_relevant_chunks():
    with pytest.raises(ValueError):
        EvaluationSample(
            question="Who won the World Cup?",
            reference_answer="Not present in documents.",
            relevant_chunk_ids=["chunk-1"],
            is_answerable=False,
        )


def test_load_dataset(tmp_path):
    dataset_file = tmp_path / "dataset.json"

    data = {
        "samples": [
            {
                "question": "What is RAG?",
                "reference_answer": "Retrieval augmented generation.",
                "relevant_chunk_ids": ["chunk-1"],
                "document_id": None,
                "is_answerable": True,
            }
        ]
    }

    dataset_file.write_text(json.dumps(data), encoding="utf-8")

    dataset = load_dataset(dataset_file)

    assert len(dataset.samples) == 1
    assert dataset.samples[0].question == "What is RAG?"


def test_generation_judge_parses_valid_json():
    raw = """
    {
        "faithfulness": 0.9,
        "answer_relevancy": 0.8,
        "answer_correctness": 0.9,
        "context_precision": 0.7,
        "context_recall": 0.8,
        "reason": "The answer is supported by the context."
    }
    """

    result = GenerationEvaluator._parse_response(raw)

    assert result["faithfulness"] == 0.9
    assert result["answer_correctness"] == 0.9


def test_generation_judge_parses_markdown_json():
    raw = """```json
    {
        "faithfulness": 1,
        "answer_relevancy": 1,
        "answer_correctness": 1,
        "context_precision": 1,
        "context_recall": 1,
        "reason": "Fully supported."
    }
    ```"""

    result = GenerationEvaluator._parse_response(raw)

    assert result["faithfulness"] == 1.0


def test_generation_judge_rejects_invalid_score():
    raw = """
    {
        "faithfulness": 1.5,
        "answer_relevancy": 0.8,
        "answer_correctness": 0.9,
        "context_precision": 0.7,
        "context_recall": 0.8
    }
    """

    with pytest.raises(ValueError):
        GenerationEvaluator._parse_response(raw)


def test_generation_judge_rejects_invalid_json():
    with pytest.raises(ValueError):
        GenerationEvaluator._parse_response("not json")
