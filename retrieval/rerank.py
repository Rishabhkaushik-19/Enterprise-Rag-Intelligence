
from sentence_transformers import CrossEncoder


DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER,
        model=None,
    ):
        self.model_name = model_name

        # Model injection makes unit testing possible
        # without downloading the actual reranker.
        self.model = model or CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        documents: list[dict],
        top_k: int = 5,
    ) -> list[dict]:

        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not documents:
            return []

        pairs = [
            [query, document["text"]]
            for document in documents
        ]

        scores = self.model.predict(
            pairs,
            show_progress_bar=False,
        )

        if len(scores) != len(documents):
            raise ValueError(
                "Reranker returned an unexpected number of scores"
            )

        reranked = []

        for document, score in zip(documents, scores):

            result = {
                **document,
                "rerank_score": float(score),
                "reranker_model": self.model_name,
            }

            reranked.append(result)

        reranked.sort(
            key=lambda result: result["rerank_score"],
            reverse=True,
        )

        return reranked[:top_k]
