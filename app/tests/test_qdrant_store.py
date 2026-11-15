
import pytest

from qdrant_client import QdrantClient

from app.schemas.embedding import EmbeddedChunk
from app.vectorstore.qdrant_store import QdrantStore


@pytest.fixture
def store():

    client = QdrantClient(":memory:")

    vector_store = QdrantStore(
        collection_name="test_chunks",
        vector_size=3,
        client=client,
    )

    yield vector_store

    vector_store.close()


def make_chunk(
    chunk_id,
    document_id,
    text,
    embedding,
    chunk_index,
):
    return EmbeddedChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        chunk_index=chunk_index,
        text=text,
        embedding=embedding,
        embedding_model="test-model",
        embedding_dimension=3,
        metadata={
            "filename": "test.pdf",
            "file_type": "pdf",
            "page_numbers": [1],
        },
    )


def test_collection_creation(store):

    store.ensure_collection()

    assert store.client.collection_exists("test_chunks")


def test_upsert_chunks(store):

    chunks = [
        make_chunk(
            "11111111-1111-4111-8111-111111111111",
            "doc-1",
            "Mobile devices help learners study English.",
            [1.0, 0.0, 0.0],
            0,
        ),
        make_chunk(
            "22222222-2222-4222-8222-222222222222",
            "doc-1",
            "Traditional classroom learning.",
            [0.0, 1.0, 0.0],
            1,
        ),
    ]

    stored = store.upsert_chunks(chunks)

    assert stored == 2

    count = store.client.count(
        collection_name="test_chunks",
        exact=True,
    ).count

    assert count == 2


def test_search_returns_relevant_chunk(store):

    chunks = [
        make_chunk(
            "11111111-1111-4111-8111-111111111111",
            "doc-1",
            "Mobile devices help learners study English.",
            [1.0, 0.0, 0.0],
            0,
        ),
        make_chunk(
            "22222222-2222-4222-8222-222222222222",
            "doc-1",
            "Traditional classroom learning.",
            [0.0, 1.0, 0.0],
            1,
        ),
    ]

    store.upsert_chunks(chunks)

    results = store.search(
        query_vector=[1.0, 0.0, 0.0],
        limit=1,
    )

    assert len(results) == 1

    assert (
        results[0]["text"]
        == "Mobile devices help learners study English."
    )


def test_search_with_document_filter(store):

    chunks = [
        make_chunk(
            "11111111-1111-4111-8111-111111111111",
            "doc-1",
            "English learning with mobile devices.",
            [1.0, 0.0, 0.0],
            0,
        ),
        make_chunk(
            "22222222-2222-4222-8222-222222222222",
            "doc-2",
            "English learning with mobile devices.",
            [1.0, 0.0, 0.0],
            0,
        ),
    ]

    store.upsert_chunks(chunks)

    results = store.search(
        query_vector=[1.0, 0.0, 0.0],
        limit=5,
        document_id="doc-1",
    )

    assert len(results) == 1
    assert results[0]["document_id"] == "doc-1"


def test_upsert_is_idempotent(store):

    chunk = make_chunk(
        "11111111-1111-4111-8111-111111111111",
        "doc-1",
        "Mobile learning.",
        [1.0, 0.0, 0.0],
        0,
    )

    store.upsert_chunks([chunk])
    store.upsert_chunks([chunk])

    count = store.client.count(
        collection_name="test_chunks",
        exact=True,
    ).count

    assert count == 1


def test_invalid_vector_dimension(store):

    chunk = make_chunk(
        "11111111-1111-4111-8111-111111111111",
        "doc-1",
        "Mobile learning.",
        [1.0, 0.0],
        0,
    )

    with pytest.raises(ValueError):
        store.upsert_chunks([chunk])


def test_invalid_query_dimension(store):

    with pytest.raises(ValueError):
        store.search([1.0, 0.0])
