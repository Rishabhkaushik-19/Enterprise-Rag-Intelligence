
from pydantic import BaseModel, Field


class Citation(BaseModel):
    source_id: str
    filename: str
    document_id: str
    page_numbers: list[int] = Field(default_factory=list)
    chunk_id: str


class RAGResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    insufficient_context: bool = False
    retrieved_chunks: int = 0
    model: str
