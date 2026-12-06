from pypdf import PdfReader
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
import uuid
from pathlib import Path
import json

"""
Practical Assignment
1. Select any PDF (an article, textbook, or research paper) that is 5–20 pages long.
2. Extract the text, maintaining the page structure.
3. Clean the text.
4. Split the text into chunks with the following parameters: Size = 500, Overlap = 100.
5. Assign a `document_id`, `filename`, `page_number`, and `chunk_id` to each chunk.
6. Print the total number of chunks and the first 3 chunks.
7. Repeat the process using the following parameters: 300/50, 800/150, and 1000/200.
8. Compare how the number of chunks and their lengths change.
9. Save the results to a file named `chunks.json`.
import json
with open("chunks.json", "w", encoding="utf-8") as f:
json.dump(chunks, f, ensure_ascii=False, indent=2)
Bonus: Write a function that calculates and prints the average, minimum, and maximum chunk lengths. Very short chunks often indicate that the cleaning or splitting process is not working correctly.
"""


#method to clean the text extracted from the PDF
def clean_text(text: str) -> str:
    text = re.sub(r"-\n", "", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()

#method to load the PDF and extract text from each page
def load_pdf(path: str) -> list[dict]:
    reader = PdfReader(path)
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append({
            "filename": Path(path).name,
            "page_number": page_number,
            "text": text,
        })
    return pages

#method to build chunks from the PDF text
def build_chunks(path: str, chunk_size=500, chunk_overlap=100) -> list[dict]:
    pages = load_pdf(path)
    document_id = str(uuid.uuid4())
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    result = []
    chunk_counter = 0

    for page in pages:
        text = clean_text(page["text"])
        if not text:
            continue

        for piece in splitter.split_text(text):
            
            if len(piece.strip()) < 20:
                continue

            result.append({
                "document_id": document_id,
                "filename": page["filename"],
                "page_number": page["page_number"],
                "chunk_id": f"chunk_{chunk_counter}",
                "text": piece,
            })
            chunk_counter += 1

    return result

#method to calculate average, min, and max lengths of chunks
def calc_chunks_average_min_max(chunks: list[dict]) -> dict:
    lengths = [len(chunk["text"]) for chunk in chunks]
    if not lengths:
        return {"average": 0, "min": 0, "max": 0}
    average_length = sum(lengths) / len(lengths)
    min_length = min(lengths)
    max_length = max(lengths)
    return {
        "average": average_length,
        "min": min_length,
        "max": max_length
    }



chunks = build_chunks("day03/sample.pdf")

print("Chunks:", len(chunks))

for chunk in chunks[:3]:
    print(f"Document ID: {chunk['document_id']}, Filename: {chunk['filename']}, Page Number: {chunk['page_number']}, Chunk ID: {chunk['chunk_id']}")
    print("Text:", chunk['text'])
    print("-" * 80)

chunks1 = build_chunks("day03/sample.pdf", chunk_size=300, chunk_overlap=50)
chunks2 = build_chunks("day03/sample.pdf", chunk_size=800, chunk_overlap=150)
chunks3 = build_chunks("day03/sample.pdf", chunk_size=1000, chunk_overlap=200)

print("Chunks with different sizes and overlaps:")
print("Chunks1 (size=300, overlap=50):", len(chunks1))
print("Chunks2 (size=800, overlap=150):", len(chunks2))
print("Chunks3 (size=1000, overlap=200):", len(chunks3))


with open("day04/chunks.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f, ensure_ascii=False, indent=2)


print("Chunks with text length less than 10 characters:")
print([c for c in chunks1 if len(c["text"]) < 10])

print("------------------=====================------------------")
print("Average, Min, Max for each chunk set:")
print("Chunks1 (size=300, overlap=50):", calc_chunks_average_min_max(chunks1))
print("Chunks2 (size=800, overlap=150):", calc_chunks_average_min_max(chunks2))
print("Chunks3 (size=1000, overlap=200):", calc_chunks_average_min_max(chunks3))
