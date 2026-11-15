
import math


def _validate_k(k: int) -> None:
    if k <= 0:
        raise ValueError("k must be positive")


def precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int = 5,
) -> float:
    """
    Fraction of the top-k retrieved results that are relevant.

    The denominator is k, even if fewer than k results are returned.
    """

    _validate_k(k)

    if not relevant_ids:
        return 0.0

    top_k = retrieved_ids[:k]
    relevant_count = sum(
        1 for chunk_id in top_k if chunk_id in relevant_ids
    )

    return relevant_count / k


def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int = 5,
) -> float:
    """Fraction of all relevant chunks found in the top-k results."""

    _validate_k(k)

    if not relevant_ids:
        return 0.0

    top_k = retrieved_ids[:k]
    relevant_count = sum(
        1 for chunk_id in top_k if chunk_id in relevant_ids
    )

    return relevant_count / len(relevant_ids)


def reciprocal_rank(
    retrieved_ids: list[str],
    relevant_ids: set[str],
) -> float:
    """Reciprocal rank of the first relevant result."""

    if not relevant_ids:
        return 0.0

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def hit_rate_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int = 5,
) -> float:
    """1 if at least one relevant chunk appears in top-k, else 0."""

    _validate_k(k)

    if not relevant_ids:
        return 0.0

    return float(
        any(chunk_id in relevant_ids for chunk_id in retrieved_ids[:k])
    )


def ndcg_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int = 5,
) -> float:
    """
    Normalized Discounted Cumulative Gain using binary relevance.

    Relevant results near the beginning receive more credit.
    """

    _validate_k(k)

    if not relevant_ids:
        return 0.0

    dcg = 0.0

    for rank, chunk_id in enumerate(retrieved_ids[:k], start=1):
        relevance = 1 if chunk_id in relevant_ids else 0
        dcg += relevance / math.log2(rank + 1)

    ideal_relevant_count = min(len(relevant_ids), k)

    ideal_dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )

    if ideal_dcg == 0:
        return 0.0

    return dcg / ideal_dcg


def calculate_retrieval_metrics(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int = 5,
) -> dict[str, float]:
    """Calculate all retrieval metrics for one question."""

    if len(retrieved_ids) != len(set(retrieved_ids)):
        raise ValueError("Retrieved chunk IDs must be unique")

    return {
        f"precision@{k}": precision_at_k(
            retrieved_ids, relevant_ids, k
        ),
        f"recall@{k}": recall_at_k(
            retrieved_ids, relevant_ids, k
        ),
        "mrr": reciprocal_rank(
            retrieved_ids, relevant_ids
        ),
        f"hit_rate@{k}": hit_rate_at_k(
            retrieved_ids, relevant_ids, k
        ),
        f"ndcg@{k}": ndcg_at_k(
            retrieved_ids, relevant_ids, k
        ),
    }
