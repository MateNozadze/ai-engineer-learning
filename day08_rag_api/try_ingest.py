from app.service.ingestion import build_chunks

with open("sample.pdf", "rb") as f:
    content = f.read()

doc_id, chunks = build_chunks("sample.pdf", content, 500, 100)
print(doc_id, len(chunks))
print(chunks[0])