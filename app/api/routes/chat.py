
from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.api.dependencies import AppServices, get_services


router = APIRouter(
    prefix="/chat",
    tags=["Chat"],
)


class ChatRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000,
    )

    document_id: str | None = None


@router.post("/")
def ask_question(
    payload: ChatRequest,
    services: AppServices = Depends(get_services),
):
    """Generate an answer using the existing RAG pipeline."""

    response = services.rag_generator.generate(
        question=payload.question,
        document_id=payload.document_id,
    )

    return response.model_dump()
