from pydantic import BaseModel, Field
from typing import Any


class DocumentPage(BaseModel):
    page_number: int
    text: str


class ParsedDocument(BaseModel):
    document_id: str
    filename: str
    file_type: str
    content: str
    pages: list[DocumentPage] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentChunk(BaseModel):
    chunk_id: str
    document_id: str
    chunk_index: int
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)