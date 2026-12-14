import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

class VectorStore:
    """Holds the FAISS index and the chunk metadata, and keeps them in sync.

    FAISS stores only vectors. It returns integer positions (0, 1, 2, ...),
    so we keep a parallel list `self.chunks`: position i in the index
    always corresponds to self.chunks[i].
    """

    def __init__(self, data_dir: Path, model_name: str):
        # Create the data folder on first run; exist_ok avoids an error if it already exists.
        self.dir = Path(data_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

        # Two files on disk: the vectors (FAISS) and the metadata/text (JSON).
        self.index_path = self.dir / "faiss.index"
        self.meta_path = self.dir / "chunks.json"

        # Load the embedding model once. It is slow to load, so the app
        # should create ONE VectorStore at startup (lifespan), not per request.
        self.model = SentenceTransformer(model_name)

            # Vector size produced by this model (384 for all-MiniLM-L6-v2).
            # The FAISS index must be created with exactly this dimension.
            self.dim = self.model.get_sentence_embedding_dimension()

        # Start empty; _load() fills these if saved files exist.
        self.chunks: list[dict] = []
        # IndexFlatIP = exact search using Inner Product (dot product).
        # With normalized vectors, inner product == cosine similarity.
        self.index = faiss.IndexFlatIP(self.dim)

        self._load()

    def _embed(self, texts: list[str]) -> np.ndarray:
        # Turn texts into vectors: shape (len(texts), dim).
        vectors = self.model.encode(texts)

        # FAISS requires float32. numpy often gives float64 by default.
        vectors = np.asarray(vectors, dtype="float32")

        # Normalize every vector to length 1 (L2 norm), in place.
        # Why: for unit vectors, dot product = cosine similarity, so
        # IndexFlatIP then ranks results by cosine similarity, and
        # scores fall in [-1, 1], which makes a threshold like 0.3 meaningful.
        faiss.normalize_L2(vectors)
        return vectors

    def add(self, chunks: list[dict]) -> None:
        # Embed only the text field; the rest is metadata we keep as-is.
        vectors = self._embed([c["text"] for c in chunks])

        # Append vectors to the index. They get positions
        # [old_total, old_total + len(chunks) - 1].
        self.index.add(vectors)

        # Append the chunks in the SAME order, so positions stay aligned.
        self.chunks.extend(chunks)

        # Persist immediately so nothing is lost if the server restarts.
        self._save()

    def search(self, query: str, top_k: int, min_score: float) -> list[dict]:
        # Nothing indexed yet: return early instead of searching an empty index.
        if self.index.ntotal == 0:
            return []

        # Embed the question the SAME way as the chunks (same model + normalization).
        query_vector = self._embed([query])

        # Never ask for more results than the index contains.
        k = min(top_k, self.index.ntotal)

        # scores/ids have shape (1, k): one row because we sent one query.
        # Higher score = more similar (inner product on normalized vectors).
        scores, ids = self.index.search(query_vector, k)

        results = []
        for score, idx in zip(scores[0], ids[0]):
            # FAISS returns -1 when it cannot fill a slot.
            if idx == -1:
                continue
            # Drop weak matches: better to say "not found" than to feed
            # irrelevant context to the LLM (reduces hallucination).
            if score < min_score:
                continue
            # Copy the chunk and attach the score; float() converts numpy -> Python.
            results.append({**self.chunks[idx], "score": float(score)})
        return results


    def delete_document(self, document_id: str) -> bool:
        # Keep every chunk that does NOT belong to this document.
        remaining = [c for c in self.chunks if c["document_id"] != document_id]
        if len(remaining) == len(self.chunks):
            return False  # nothing was removed -> document did not exist

        # IndexFlatIP cannot delete items, and positions would shift anyway,
        # so we rebuild the whole index from the remaining chunks.
        self.chunks = remaining
        self.index = faiss.IndexFlatIP(self.dim)
        if remaining:
            self.index.add(self._embed([c["text"] for c in remaining]))
        self._save()
        return True

    def documents(self) -> list[dict]:
        # Group chunks by document_id and count them.
        docs: dict[str, dict] = {}
        for c in self.chunks:
            doc = docs.setdefault(
                c["document_id"],
                {"document_id": c["document_id"], "filename": c["filename"], "chunks": 0},
            )
            doc["chunks"] += 1
        return list(docs.values())

    def _save(self) -> None:
        # Vectors go to the FAISS file, text + metadata go to JSON.
        faiss.write_index(self.index, str(self.index_path))
        # ensure_ascii=False keeps non-English text readable in the file.
        self.meta_path.write_text(
            json.dumps(self.chunks, ensure_ascii=False), encoding="utf-8"
        )

    def _load(self) -> None:
        # Load only if BOTH files exist; one without the other would be out of sync.
        if self.index_path.exists() and self.meta_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            self.chunks = json.loads(self.meta_path.read_text(encoding="utf-8"))
