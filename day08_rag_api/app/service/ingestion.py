
import io
import re
import uuid
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def clean_text(text: str) -> str:
    text =re.sub(r"-\n", "", text)  # Remove hyphenated line breaks
    text = re.sub(r"\n{3,}", " ", text)  # Replace newlines with
    text= re.sub(r"[\t]+", " ", text)  # Replace tabs with space
    return text.strip()

def extract_pages(filename: str, content: bytes) -> list[dict]:
    if filename.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(content))
        return [
            {
                "page_number": i,
                "text": page.extract_text() or "",
            }
            for i, page in enumerate(reader.pages, start=1)
        ]
    return [{"page_number": 1, "text": content.decode("utf-8", errors="ignore")}]


def build_chunks(filename: str, content: bytes, chunk_size: int, overlap: int) -> tuple[str, list[dict]]:
    document_id = str(uuid.uuid4())
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    chunks, counter = [], 0
    for page in extract_pages(filename, content):
        print("raw:", page["page_number"], len(page["text"]))
        text = clean_text(page["text"])
        print("clean:", type(text), len(text) if text else 0)
        if not text:
            continue
        for piece in splitter.split_text(text):
            chunks.append({
                "document_id": document_id,
                "filename": filename,
                "page_number": page["page_number"],
                "chunk_id": f"{document_id[:8]}_{counter}",
                "text": piece,
            })
            counter += 1
    return document_id, chunks