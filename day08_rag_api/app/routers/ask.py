from fastapi import APIRouter, HTTPException

from ..config import settings
from ..deps import RagDep
from ..schemas import DocumentInfo
from ..service.ingestion import build_chunks
from ..schemas import AskRequest, AskResponse, Source


router = APIRouter(tags=["ask"])


@router.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, rag: RagDep):
    # Plain def: the work is synchronous, FastAPI runs it in a thread pool.
    try:
        answer, retrieved = rag.ask(req.question, req.top_k)
    except RuntimeError:
        raise HTTPException(status_code=503, detail="LLM is not configured")

    # Build Source objects explicitly so chunk text is never returned.
    sources = [
        Source(
            document_id=c["document_id"],
            filename=c["filename"],
            page_number=c["page_number"],
            chunk_id=c["chunk_id"],
            score=c["score"],
        )
        for c in retrieved
    ]
    return AskResponse(answer=answer, sources=sources)