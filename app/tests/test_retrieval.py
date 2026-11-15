
import pytest

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from app.retrieval.sparse import SparseRetriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.rerank import Reranker


COLLECTION = "retrieval_test"


@pytest.fixture
def qdrant_client():

    client = QdrantClient(":memory:")

    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(
            size=3,
            distance=Distance.COSINE,
        ),
    )

    client.upsert(
        collection_name=COLLECTION,
        wait=True,
        points=[
            PointStruct(
                id="11111111-1111-4111-8111-111111111111",
                vector=[1.0, 0.0, 0.0],
                payload={
                    "text": "Mobile devices help students learn English.",
                    "document_id": "doc-1",
                    "chunk_index": 0,
                    "page_numbers": [1],
                },
            ),
            PointStruct(
                id="22222222-2222-4222-8222-222222222222",
                vector=[0.0, 1.0, 0.0],
                payload={
                    "text": "Neural networks use artificial intelligence.",
                    "document_id": "doc-2",
                    "chunk_index": 1,
                    "page_numbers": [2],
                },
            ),
            PointStruct(
                id="33333333-3333-4333-8333-333333333333",
                vector=[0.9, 0.1, 0.0],
                payload={
                    "text": "Students use mobile technology for language learning.",
                    "document_id": "doc-1",
                    "chunk_index": 2,
                    "page_numbers": [3],
                },
            ),
        ],
    )

    yield client

    client.close()


def test_sparse_retrieval(qdrant_client):

    retriever = SparseRetriever(
        client=qdrant_client,
        collection_name=COLLECTION,
    )

    results = retriever.retrieve(
        query="mobile devices students English",
        limit=2,
    )

    assert len(results) > 0
    assert results[0]["retrieval_method"] == "sparse"
    assert "mobile" in results[0]["text"].lower()


def test_sparse_document_filter(qdrant_client):

    retriever = SparseRetriever(
        client=qdrant_client,
        collection_name=COLLECTION,
    )

    results = retriever.retrieve(
        query="mobile students learning",
        limit=5,
        document_id="doc-1",
    )

    assert len(results) > 0
    assert all(
        result["document_id"] == "doc-1"
        for result in results
    )


def test_sparse_empty_query(qdrant_client):

    retriever = SparseRetriever(
        client=qdrant_client,
        collection_name=COLLECTION,
    )

    with pytest.raises(ValueError):
        retriever.retrieve("   ")


class FakeRetriever:

    def __init__(self, results):
        self.results = results

    def retrieve(self, query, limit=10, document_id=None):
        return self.results[:limit]


def test_hybrid_rrf():

    dense = FakeRetriever([
        {
            "id": "A",
            "text": "Chunk A",
            "score": 0.9,
        },
        {
            "id": "B",
            "text": "Chunk B",
            "score": 0.8,
        },
    ])

    sparse = FakeRetriever([
        {
            "id": "B",
            "text": "Chunk B",
            "score": 8.0,
        },
        {
            "id": "C",
            "text": "Chunk C",
            "score": 6.0,
        },
    ])

    hybrid = HybridRetriever(
        dense_retriever=dense,
        sparse_retriever=sparse,
        rrf_k=60,
    )

    results = hybrid.retrieve(
        query="test query",
        limit=3,
        candidate_limit=3,
    )

    assert len(results) == 3

    # B appears in both ranked lists and should
    # receive the highest fused score.
    assert results[0]["id"] == "B"

    assert set(
        results[0]["retrieval_methods"]
    ) == {"dense", "sparse"}


class FakeCrossEncoder:

    def predict(self, pairs, show_progress_bar=False):

        return [
            0.2 if "first" in pair[1] else 0.9
            for pair in pairs
        ]


def test_reranking():

    reranker = Reranker(
        model_name="fake-model",
        model=FakeCrossEncoder(),
    )

    documents = [
        {"id": "A", "text": "first document"},
        {"id": "B", "text": "second document"},
    ]

    results = reranker.rerank(
        query="test query",
        documents=documents,
        top_k=2,
    )

    assert len(results) == 2
    assert results[0]["id"] == "B"
    assert results[1]["id"] == "A"


def test_reranker_empty_documents():

    reranker = Reranker(
        model_name="fake-model",
        model=FakeCrossEncoder(),
    )

    results = reranker.rerank(
        query="test query",
        documents=[],
    )

    assert results == []


def test_reranker_invalid_query():

    reranker = Reranker(
        model_name="fake-model",
        model=FakeCrossEncoder(),
    )

    with pytest.raises(ValueError):
        reranker.rerank(
            query=" ",
            documents=[{"id": "A", "text": "some text"}],
        )
