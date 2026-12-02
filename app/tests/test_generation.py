
import pytest

from app.generation.context_builder import ContextBuilder
from app.generation.generator import RAGGenerator
from app.generation.prompt_builder import PromptBuilder


class FakeRetriever:

    def __init__(self, results):
        self.results = results

    def retrieve(
        self,
        query,
        limit=10,
        candidate_limit=20,
        document_id=None,
    ):
        return self.results


class FakeReranker:

    def rerank(self, query, documents, top_k=5):
        return documents[:top_k]


class FakeLLM:

    model_name = "fake-model"

    def __init__(self, response):
        self.response = response

    def generate(self, system_prompt, user_prompt):
        return self.response


@pytest.fixture
def sample_documents():

    return [
        {
            "id": "chunk-1",
            "text": (
                "Mobile-assisted language learning "
                "helps students practice English."
            ),
            "document_id": "doc-1",
            "page_numbers": [2],
            "metadata": {
                "filename": "SampleBusinessReport.pdf",
                "document_id": "doc-1",
                "page_numbers": [2],
            },
        },
        {
            "id": "chunk-2",
            "text": (
                "Mobile applications provide "
                "flexible learning opportunities."
            ),
            "document_id": "doc-1",
            "page_numbers": [3],
            "metadata": {
                "filename": "SampleBusinessReport.pdf",
                "document_id": "doc-1",
                "page_numbers": [3],
            },
        },
    ]


def test_context_builder(sample_documents):

    builder = ContextBuilder()

    context, source_map = builder.build(sample_documents)

    assert "[S1]" in context
    assert "[S2]" in context

    assert "Mobile-assisted language learning" in context

    assert source_map["S1"].filename == "SampleBusinessReport.pdf"
    assert source_map["S1"].page_numbers == [2]


def test_context_builder_empty_documents():

    builder = ContextBuilder()

    context, source_map = builder.build([])

    assert context == ""
    assert source_map == {}


def test_context_builder_respects_character_limit():

    builder = ContextBuilder(max_context_chars=100)

    documents = [
        {
            "id": "chunk-1",
            "text": "A" * 1000,
            "document_id": "doc-1",
            "metadata": {
                "filename": "SampleBusinessReport.pdf",
            },
        }
    ]

    context, source_map = builder.build(documents)

    assert len(context) <= 100
    assert len(source_map) == 1


def test_prompt_builder():

    builder = PromptBuilder()

    prompt = builder.build_user_prompt(
        question="What is mobile learning?",
        context="[S1]\nMobile learning uses mobile devices.",
    )

    assert "What is mobile learning?" in prompt
    assert "[S1]" in prompt


def test_prompt_builder_empty_context():

    builder = PromptBuilder()

    with pytest.raises(ValueError):
        builder.build_user_prompt(
            question="Question?",
            context="",
        )


def test_valid_citation_extraction():

    generator = RAGGenerator(
        retriever=FakeRetriever([]),
        reranker=FakeReranker(),
        llm=FakeLLM(""),
    )

    from app.schemas.rag import Citation

    source_map = {
        "S1": Citation(
            source_id="S1",
            filename="SampleBusinessReport.pdf",
            document_id="doc-1",
            page_numbers=[2],
            chunk_id="chunk-1",
        )
    }

    answer, citations = generator.extract_valid_citations(
        "Mobile learning improves access [S1].",
        source_map,
    )

    assert "[S1]" in answer
    assert len(citations) == 1
    assert citations[0].filename == "SampleBusinessReport.pdf"


def test_invalid_citation_removed():

    generator = RAGGenerator(
        retriever=FakeRetriever([]),
        reranker=FakeReranker(),
        llm=FakeLLM(""),
    )

    answer, citations = generator.extract_valid_citations(
        "This information is supported [S99].",
        {},
    )

    assert "[S99]" not in answer
    assert citations == []


def test_complete_rag_generation(sample_documents):

    llm = FakeLLM(
        "Mobile learning helps students practice English [S1]."
    )

    generator = RAGGenerator(
        retriever=FakeRetriever(sample_documents),
        reranker=FakeReranker(),
        llm=llm,
    )

    result = generator.generate(
        "How does mobile learning help students?"
    )

    assert result.insufficient_context is False
    assert len(result.citations) == 1
    assert result.citations[0].source_id == "S1"
    assert result.model == "fake-model"


def test_empty_retrieval():

    generator = RAGGenerator(
        retriever=FakeRetriever([]),
        reranker=FakeReranker(),
        llm=FakeLLM("Some answer"),
    )

    result = generator.generate("Unknown question")

    assert result.insufficient_context is True
    assert result.citations == []


def test_insufficient_context_response(sample_documents):

    generator = RAGGenerator(
        retriever=FakeRetriever(sample_documents),
        reranker=FakeReranker(),
        llm=FakeLLM("INSUFFICIENT_CONTEXT"),
    )

    result = generator.generate("Question without evidence")

    assert result.insufficient_context is True
    assert result.citations == []
