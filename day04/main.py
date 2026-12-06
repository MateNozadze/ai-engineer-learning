import json
import os
import re
from pathlib import Path
from time import time
from xml.parsers.expat import errors
from dotenv import load_dotenv
from google import genai
from google.genai import types
from rag import SimpleRAG

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent

load_dotenv(ROOT_DIR / ".env", override=True)

raw_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
api_key = raw_key.strip() if raw_key else None

if not api_key:
    raise RuntimeError(
        f"GEMINI_API_KEY is not set in environment or {(ROOT_DIR / '.env')}."
    )
client = genai.Client(api_key=api_key)

def generate(prompt: str) -> str:
    for attempt in range(5):
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0),
            )
            return (response.text or "").strip()
        except errors.ClientError as e:
            if e.code != 429 or attempt == 4:
                raise
            time.sleep(40)


def ask(rag: SimpleRAG, question: str, top_k: int = 3, threshold: float = 0.3) -> dict:
    retrieved = rag.retrieve(question, top_k=top_k, threshold=threshold)

    if not retrieved:
        return {
            "answer": "I could not find this in the documents.",
            "sources": [],
        }

    prompt = rag.build_prompt(question, retrieved)
    answer = generate(prompt)

    sources = [
        {
            "document": c["filename"],
            "page": c["page_number"],
            "chunk_id": c["chunk_id"],
            "score": round(c["score"], 4),
        }
        for c in retrieved
    ]
    return {"answer": answer, "sources": sources}


def load_questions_from_md(md_path: Path) -> list[str]:
    """ამოიღებს კითხვებს questions.md-ის Markdown ცხრილის მე-2 სვეტიდან."""
    questions = []
    for line in md_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) >= 2 and re.fullmatch(r"\d+", parts[0]):
            questions.append(parts[1])
    return questions


def run_parameter_experiments(rag: SimpleRAG, sample_question: str) -> None:
    print("\n=== top_k EXPERIMENTS (threshold=0.3) ===")
    for k in [1, 3, 5]:
        res = ask(rag, sample_question, top_k=k, threshold=0.3)
        print(f"top_k={k} -> {json.dumps(res, ensure_ascii=False)}")

    print("\n=== threshold EXPERIMENTS (top_k=3) ===")
    for th in [0.2, 0.4, 0.6]:
        res = ask(rag, sample_question, top_k=3, threshold=th)
        print(f"threshold={th} -> {json.dumps(res, ensure_ascii=False)}")


if __name__ == "__main__":
    with open(BASE_DIR / "chunks.json", encoding="utf-8") as f:
        chunks = json.load(f)

    rag = SimpleRAG(chunks)
    questions = load_questions_from_md(BASE_DIR / "questions.md")

    for idx, q in enumerate(questions, start=1):
        result = ask(rag, q, top_k=3, threshold=0.3)
        print(f"\n=== Question {idx}: {q} ===")
        print(json.dumps(result, ensure_ascii=False, indent=2))

    run_parameter_experiments(rag, questions[2])