import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from ..config import settings
from ..deps import StoreDep
from ..schemas import DocumentInfo
from ..service.ingestion import build_chunks

logger = logging.getLogger("api.documents")

# prefix is added to every path below, like @RequestMapping("/documents").
router = APIRouter(prefix="/documents", tags=["documents"])

ALLOWED_EXTENSIONS = {".pdf", ".txt"}


@router.post("", response_model=DocumentInfo, status_code=201)
async def upload_document(file: UploadFile, store: StoreDep):
    # Strip any folder part from the client-supplied name (path traversal).
    filename = Path(file.filename or "").name

    if Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Only PDF and TXT files are allowed")

    content = await file.read()
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large")

    try:
        # CPU-bound sync work runs in a worker thread so the event loop stays free.
        document_id, chunks = await run_in_threadpool(
            build_chunks, filename, content, settings.chunk_size, settings.chunk_overlap
        )
    except Exception:
        logger.exception("Failed to process %s", filename)
        raise HTTPException(status_code=422, detail="Could not read the document")

    if not chunks:
        raise HTTPException(
            status_code=422, detail="No text could be extracted (scanned PDF?)"
        )

    await run_in_threadpool(store.add, chunks)
    logger.info("Indexed document %s with %d chunks", document_id, len(chunks))
    return DocumentInfo(document_id=document_id, filename=filename, chunks=len(chunks))


@router.get("", response_model=list[DocumentInfo])
def list_documents(store: StoreDep):
    return store.documents()


@router.delete("/{document_id}", status_code=204)
def delete_document(document_id: str, store: StoreDep):
    if not store.delete_document(document_id):
        raise HTTPException(status_code=404, detail="Document not found")