
from pydantic import BaseModel, Field


class EmbeddedChunk(BaseModel):
    chunk_id: str
    document_id: str
    chunk_index: int
    text: str

    embedding: list[float]

    embedding_model: str
    embedding_dimension: int

    metadata: dict = Field(default_factory=dict)
