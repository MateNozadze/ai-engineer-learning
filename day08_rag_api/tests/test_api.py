# tests/test_api.py
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.deps import get_rag, get_store
from app.main import app


class FakeStore:
    """Stands in for VectorStore: no model, no FAISS, no disk."""

    def __init__(self):
        self.index = SimpleNamespace(ntotal=0)
        self.added = []

    def add(self, chunks):
        self.added.extend(chunks)
        self.index.ntotal = len(self.added)

    def documents(self):
        return []

    def delete_document(self, document_id):
        return False  # pretend nothing exists, so DELETE returns 404


class FakeRag:
    def ask(self, question, top_k):
        return "stub answer", []


class BrokenRag:
    def ask(self, question, top_k):
        raise RuntimeError("LLM is not configured")


fake_store = FakeStore()

# Replace real dependencies with fakes (like @MockBean in Spring).
app.dependency_overrides[get_store] = lambda: fake_store
app.dependency_overrides[get_rag] = lambda: FakeRag()

# No `with` block -> lifespan does not run -> the real model is not loaded.
client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ask_rejects_short_question():
    # min_length=3 in AskRequest -> automatic 422 validation error.
    response = client.post("/ask", json={"question": "a"})
    assert response.status_code == 422


def test_ask_returns_answer():
    response = client.post("/ask", json={"question": "What is this document?"})
    print(response.json())
    assert response.status_code == 200
    assert response.json() == {"answer": "stub answer", "sources": []}


def test_ask_returns_503_when_llm_missing():
    app.dependency_overrides[get_rag] = lambda: BrokenRag()
    try:
        response = client.post("/ask", json={"question": "What is this document?"})
        assert response.status_code == 503
    finally:
        # Always restore the normal fake so other tests are not affected.
        app.dependency_overrides[get_rag] = lambda: FakeRag()


def test_upload_rejects_bad_extension():
    response = client.post("/documents", files={"file": ("virus.exe", b"data")})
    assert response.status_code == 400


def test_upload_txt_indexes_chunks():
    text = ("Reimbursement claims need itemized receipts. " * 20).encode()
    response = client.post("/documents", files={"file": ("policy.txt", text)})
    assert response.status_code == 201
    assert response.json()["filename"] == "policy.txt"
    assert len(fake_store.added) > 0  # real chunking ran, fake store received it


def test_delete_unknown_document_returns_404():
    response = client.delete("/documents/does-not-exist")
    assert response.status_code == 404