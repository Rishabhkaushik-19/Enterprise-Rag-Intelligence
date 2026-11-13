
class HybridRetriever:

    def __init__(
        self,
        dense_retriever,
        sparse_retriever,
        rrf_k: int = 60,
    ):
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")

        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        limit: int = 10,
        candidate_limit: int = 20,
        document_id: str | None = None,
    ) -> list[dict]:

        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        if limit <= 0 or candidate_limit <= 0:
            raise ValueError("Limits must be positive")

        dense_results = self.dense_retriever.retrieve(
            query=query,
            limit=candidate_limit,
            document_id=document_id,
        )

        sparse_results = self.sparse_retriever.retrieve(
            query=query,
            limit=candidate_limit,
            document_id=document_id,
        )

        fused_results = {}

        result_lists = [
            ("dense", dense_results),
            ("sparse", sparse_results),
        ]

        for method, results in result_lists:

            for rank, result in enumerate(results, start=1):

                chunk_id = str(result["id"])

                if chunk_id not in fused_results:

                    fused_results[chunk_id] = {
                        **result,
                        "rrf_score": 0.0,
                        "retrieval_methods": [],
                    }

                fused_results[chunk_id]["rrf_score"] += (
                    1.0 / (self.rrf_k + rank)
                )

                fused_results[chunk_id]["retrieval_methods"].append(
                    method
                )

        ranked_results = sorted(
            fused_results.values(),
            key=lambda result: result["rrf_score"],
            reverse=True,
        )

        return ranked_results[:limit]
