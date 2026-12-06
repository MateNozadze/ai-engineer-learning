
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from prompts import PROMPT_TEMPLATE



class SimpleRAG:
    def __init__(self, chunks: list[dict], model_name="all-MiniLM-L6-v2"):
        self.chunks = chunks
        # Loads an embedding model that converts text into a d-dimensional vector (e.g., d = 384)
        self.model = SentenceTransformer(model_name)
        self.index = self._build_index()

    def _build_index(self):
        texts = [c["text"] for c in self.chunks]
        if not texts:
            return faiss.IndexFlatIP(self.model.get_sentence_embedding_dimension())
        
        # Mathematics: Each text x_i is mapped to a vector v_i = (v_i1, v_i2, ..., v_id)
        # consisting of 32-bit floating-point numbers (float32). 
        # The result is an N x d matrix (where N = number of chunks, d = vector dimension). 
        vectors = self.model.encode(texts).astype("float32")

        # Mathematics (L2 normalization): Each vector v is divided by its L2 norm (Euclidean length):
        # ||v||_2 = sqrt(v_1^2 + v_2^2 + ... + v_d^2)
        # v_norm = v / ||v||_2
        # After this, the length of every vector becomes equal to 1 (||v_norm||_2 = 1);
        # only the scale changes, while the direction remains the same. faiss.normalize_L2(vectors)
        faiss.normalize_L2(vectors)

        # Mathematics: IndexFlatIP uses the Inner Product (scalar product):
        # IP(a, b) = a_1*b_1 + a_2*b_2 + ... + a_d*b_d = ||a||_2 * ||b||_2 * cos(theta)
        # Since the vectors are already L2-normalized (length = 1),
        # ||a_norm||_2 * ||b_norm||_2 = 1 * 1 = 1,
        # therefore, the Inner Product is directly equal to the Cosine Similarity: IP(q_norm, d_norm) = cos(theta). 
        index = faiss.IndexFlatIP(vectors.shape[1])

        # Mathematics: Adds N d-dimensional unit vectors to the index matrix. 
        index.add(vectors)
        return index
    
    def retrieve(self, question: str, top_k: int = 3, threshold: float = 0.3):
        # Mathematics: The question text q is mapped to a 1 x d vector in the same embedding space.
        q = self.model.encode([question]).astype("float32")

        # Mathematics: The question vector is also divided by its L2 norm (||q||_2) to make ||q_norm||_2 = 1.
        # This way, the question and document vectors will be on the same unit sphere.
        faiss.normalize_L2(q)

        # Mathematics: For each chunk vector d_j in the index, the scalar product is computed:
        # score_j = q_norm · d_j_norm = cos(theta_j) (where theta_j is the angle between the vectors).
        # The results are sorted in descending order (higher cos(theta) = smaller angle = higher semantic similarity)
        # and the top top_k values (scores) with their indices (ids) are returned

        scores, ids = self.index.search(q, top_k)
        # Filter results based on the similarity threshold

        results = []
        for score, i in zip(scores[0], ids[0]):
            # Mathematics: We filter by similarity score (cos(theta) >= threshold),
            # so that weakly related chunks are not included.
            if i != -1 and score >= threshold:
                results.append({**self.chunks[i], "score": float(score)})
        return results

    
    def build_prompt(self, question: str, retrieved: list[dict]) -> str:
        context = "\n\n".join(
            f"[{c['filename']}, page {c['page_number']}, {c['chunk_id']}]\n{c['text']}"
            for c in retrieved
        )
        return PROMPT_TEMPLATE.format(context=context, question=question)


