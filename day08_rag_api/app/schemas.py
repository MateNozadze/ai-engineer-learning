
from pydantic import BaseModel, Field

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)

class Source(BaseModel):
    document_id: str
    filename: str
    page_number: float
    chunk_id: int
    score: float

class AskResponse(BaseModel):
    answer: str
    sources: list[Source]

class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    chunks: int

