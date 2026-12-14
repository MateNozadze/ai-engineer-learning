from app.config import settings
from app.service.vector_store import VectorStore
from app.service.rag import RagService

store = VectorStore(settings.data_dir, settings.embedding_model)
rag = RagService(store, settings)

for q in ["How do I get expenses reimbursed?", "What is the best pizza recipe?"]:
    answer, sources = rag.ask(q, top_k=3)
    print("Q:", q)
    print("A:", answer)
    print("sources:", [(s["page_number"], round(s["score"], 2)) for s in sources])
    print()