
import re

from app.generation.context_builder import ContextBuilder
from app.generation.prompt_builder import PromptBuilder
from app.schemas.rag import RAGResponse


class RAGGenerator:

    def __init__(
        self,
        retriever,
        reranker,
        llm,
        context_builder: ContextBuilder | None = None,
        prompt_builder: PromptBuilder | None = None,
        candidate_limit: int = 20,
        final_limit: int = 5,
    ):

        if candidate_limit <= 0 or final_limit <= 0:
            raise ValueError("Retrieval limits must be positive")

        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm

        self.context_builder = (
            context_builder or ContextBuilder()
        )

        self.prompt_builder = (
            prompt_builder or PromptBuilder()
        )

        self.candidate_limit = candidate_limit
        self.final_limit = final_limit

    @staticmethod
    def extract_valid_citations(
        answer: str,
        source_map: dict,
    ) -> tuple[str, list]:

        referenced_ids = re.findall(
            r"\[(S\d+)\]",
            answer,
        )

        valid_ids = list(dict.fromkeys(
            source_id
            for source_id in referenced_ids
            if source_id in source_map
        ))

        # Remove citation references that do not exist
        # in the actual retrieved source map.
        cleaned_answer = re.sub(
            r"\[(S\d+)\]",
            lambda match: (
                match.group(0)
                if match.group(1) in source_map
                else ""
            ),
            answer,
        )

        citations = [
            source_map[source_id]
            for source_id in valid_ids
        ]

        return cleaned_answer.strip(), citations

    def generate(
        self,
        question: str,
        document_id: str | None = None,
    ) -> RAGResponse:

        if not question or not question.strip():
            raise ValueError("Question cannot be empty")

        # STEP 1: Hybrid retrieval
        candidates = self.retriever.retrieve(
            query=question,
            limit=self.candidate_limit,
            candidate_limit=self.candidate_limit,
            document_id=document_id,
        )

        # STEP 2: Cross-encoder reranking
        reranked_documents = self.reranker.rerank(
            query=question,
            documents=candidates,
            top_k=self.final_limit,
        )

        # STEP 3: Context construction
        context, source_map = self.context_builder.build(
            reranked_documents
        )

        # STEP 4: Handle empty retrieval
        if not context.strip():

            return RAGResponse(
                question=question,
                answer=(
                    "I couldn't find relevant information "
                    "in the available documents."
                ),
                citations=[],
                insufficient_context=True,
                retrieved_chunks=0,
                model=self.llm.model_name,
            )

        # STEP 5: Build prompts
        user_prompt = self.prompt_builder.build_user_prompt(
            question=question,
            context=context,
        )

        # STEP 6: Generate answer
        raw_answer = self.llm.generate(
            system_prompt=self.prompt_builder.SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        # STEP 7: Check insufficient context response
        if raw_answer.strip() == "INSUFFICIENT_CONTEXT":

            return RAGResponse(
                question=question,
                answer=(
                    "The available documents do not contain "
                    "enough information to answer this question."
                ),
                citations=[],
                insufficient_context=True,
                retrieved_chunks=len(reranked_documents),
                model=self.llm.model_name,
            )

        # STEP 8: Validate and resolve citations
        answer, citations = self.extract_valid_citations(
            raw_answer,
            source_map,
        )

        return RAGResponse(
            question=question,
            answer=answer,
            citations=citations,
            insufficient_context=False,
            retrieved_chunks=len(reranked_documents),
            model=self.llm.model_name,
        )
