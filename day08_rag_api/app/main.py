import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from .config import settings
from .routers import ask, documents, health
from .service.rag import RagService
from .service.vector_store import VectorStore

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the heavy model and the saved index once, at startup.
    store = VectorStore(settings.data_dir, settings.embedding_model)
    app.state.store = store
    app.state.rag = RagService(store, settings)
    yield


app = FastAPI(title="Document Intelligence API", lifespan=lifespan)

# Register each router, like component scanning picks up controllers.
app.include_router(health.router)
app.include_router(documents.router)
app.include_router(ask.router)