from app.service.ingestion import build_chunks
from app.service.vector_store import VectorStore

store = VectorStore("data", "all-MiniLM-L6-v2")

with open("sample.pdf", "rb") as f:
    content = f.read()

doc_id, chunks = build_chunks("sample.pdf", content, 500, 100)
store.add(chunks)
print("indexed:", store.index.ntotal, "chunks:", len(store.chunks))

for r in store.search("How do I get expenses reimbursed?", top_k=3, min_score=0.3):
    print(round(r["score"], 3), r["page_number"], r["text"][:80].replace("\n", " "))

print(store.documents())