
from fastapi  import APIRouter
from ..config import settings
from ..deps import StoreDep
from ..schemas import DocumentInfo
from ..service.ingestion import build_chunks

# APIRouter = a group of endpoints, like a separate @RestController.
router = APIRouter(tags=["health"])


@router.get("/health")
def health(store: StoreDep):
    return {"status": "ok", "chunks": store.index.ntotal}