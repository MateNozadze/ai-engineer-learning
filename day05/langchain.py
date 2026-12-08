import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    api_key=os.environ.get("GEMINI_API_KEY"),
)

chunks_path = Path(__file__).resolve().parent.parent / "day04" / "chunks.json"

with open(chunks_path, encoding="utf-8") as f:
    raw_chunks = json.load(f)

docs = [
    Document(
        page_content=c["text"],
        metadata={
            k: c[k] 
            for k in ("document_id", "filename", "page_number", "chunk_id")
            if k in c
        },
    )
    for c in raw_chunks
]


embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


def format_docs(docs):
    return "\n\n".join(
        f"[{d.metadata['filename']}, p.{d.metadata['page_number']}]\n{d.page_content}"
        for d in docs
    )

prompt = ChatPromptTemplate.from_template(
    "Answer using ONLY the context. If the answer is not there, say you could not find it.\n\n"
    "Context:\n{context}\n\nQuestion: {question}"
)


embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

if __name__ == "__main__":
    questions = [
        "How many remote work days per week are full-time team members allowed, and what are the core collaboration hours?",
        "How many paid vacation days do full-time employees get per year, and how far in advance must extended leave (more than 5 consecutive days) be submitted?",
        "What is the initial response target for SEV-1 and SEV-2 incidents, and how quickly must a damaged or lost laptop be reported?",
        "What are the annual home office and professional learning stipends after the 90-day probation period, and within how many days must expense claims be submitted?",
        "What is the company's annual performance bonus percentage and parental leave policy?",
    ]

    # 4 & 5. 5 კითხვა + წყაროების (filename, page, chunk_id) დაბრუნება
    for idx, q in enumerate(questions, start=1):
        source_docs = retriever.invoke(q)
        answer = rag_chain.invoke(q)
        sources = [
            {
                "filename": d.metadata.get("filename"),
                "page": d.metadata.get("page_number"),
                "chunk_id": d.metadata.get("chunk_id"),
            }
            for d in source_docs
        ]
        print(f"\n=== Q{idx}: {q} ===")
        print({"answer": answer, "sources": sources})

    # 8. FAISS ინდექსის შენახვა და ჩატვირთვა
    index_dir = Path(__file__).resolve().parent / "faiss_index"
    vectorstore.save_local(str(index_dir))
    loaded_vectorstore = FAISS.load_local(
        str(index_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )

    # 7. similarity vs mmr შედარება
    sample_q = questions[2]
    sim_docs = loaded_vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3},
    ).invoke(sample_q)

    mmr_docs = loaded_vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 3, "fetch_k": 10},
    ).invoke(sample_q)

    print("\n=== Similarity chunk_ids ===")
    print([d.metadata.get("chunk_id") for d in sim_docs])

    print("\n=== MMR chunk_ids ===")
    print([d.metadata.get("chunk_id") for d in mmr_docs])