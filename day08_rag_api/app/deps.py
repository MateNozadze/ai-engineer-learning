from typing import Annotated

from fastapi import Depends, Request

from .service.rag import RagService
from .service.vector_store import VectorStore


def get_store(request: Request) -> VectorStore:
    # Created once at startup in main.py (lifespan) and kept on app.state.
    return request.app.state.store


def get_rag(request: Request) -> RagService:
    return request.app.state.rag


# Reusable type aliases: an endpoint just writes `store: StoreDep`.
StoreDep = Annotated[VectorStore, Depends(get_store)]
RagDep = Annotated[RagService, Depends(get_rag)]