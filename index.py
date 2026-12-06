import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

PROMPT_TEMPLATE = """You are a document assistant.
Answer the question using ONLY the context below.
If the answer is not in the context, say: "I could not find this in the documents."

Context:
{context}

Question: {question}
Answer:"""


class SimpleRAG:
    def __init__(self, chunks: list[dict], model_name="all-MiniLM-L6-v2"):
        self.chunks = chunks
        # ტვირთავს ემბედინგ მოდელს, რომელიც ტექსტს გადაიყვანს d-განზომილებიან ვექტორად (მაგ. d = 384)
        self.model = SentenceTransformer(model_name)
        self.index = self._build_index()

    def _build_index(self):
        texts = [c["text"] for c in self.chunks]
        # მათემატიკა: თითოეული ტექსტი x_i გადადის ვექტორად v_i = (v_i1, v_i2, ..., v_id)
        # 32-ბიტიანი წილადი რიცხვებით (float32).
        # შედეგად ვიღებთ N x d მატრიცას (N = ჩანკების რაოდენობა, d = ვექტორის განზომილება).
        vectors = self.model.encode(texts).astype("float32")

        # მათემატიკა (L2 ნორმალიზება): თითოეულ ვექტორ v-ს ვყოფთ მის L2 ნორმაზე (ევკლიდურ სიგრძეზე):
        # ||v||_2 = sqrt(v_1^2 + v_2^2 + ... + v_d^2)
        # v_norm = v / ||v||_2
        # ამის შემდეგ ყველა ვექტორის სიგრძე ხდება 1-ის ტოლი (||v_norm||_2 = 1),
        # იცვლება მხოლოდ მასშტაბი, მიმართულება რჩება.
        faiss.normalize_L2(vectors)

        # მათემატიკა: IndexFlatIP იყენებს Inner Product-ს (სკალარულ ნამრავლს):
        # IP(a, b) = a_1*b_1 + a_2*b_2 + ... + a_d*b_d = ||a||_2 * ||b||_2 * cos(theta)
        # რადგან ვექტორები უკვე L2-ნორმალიზებულია (სიგრძე = 1),
        # ||a_norm||_2 * ||b_norm||_2 = 1 * 1 = 1,
        # ამიტომ Inner Product პირდაპირ უდრის Cosine Similarity-ს: IP(q_norm, d_norm) = cos(theta).
        index = faiss.IndexFlatIP(vectors.shape[1])

        # მათემატიკა: ამატებს N ცალ d-განზომილებიან ერთეულოვან ვექტორს ინდექსის მატრიცაში.
        index.add(vectors)
        return index

    def retrieve(self, question: str, top_k: int = 3, threshold: float = 0.3):
        # მათემატიკა: კითხვის ტექსტი q გადადის 1 x d ზომის ვექტორად იმავე ემბედინგ სივრცეში.
        q = self.model.encode([question]).astype("float32")

        # მათემატიკა: კითხვის ვექტორსაც ვყოფთ მის L2 ნორმაზე (||q||_2), რომ ||q_norm||_2 = 1 გახდეს.
        # ასე კითხვისა და დოკუმენტის ვექტორები ერთსა და იმავე ერთეულოვან სფეროზე აღმოჩნდება.
        faiss.normalize_L2(q)

        # მათემატიკა: ინდექსში არსებულ თითოეულ ჩანკის ვექტორ d_j-სთვის ითვლება სკალარული ნამრავლი:
        # score_j = q_norm · d_j_norm = cos(theta_j) (სადაც theta_j კუთხეა ვექტორებს შის).
        # შედეგები ლაგდება კლებადობით (უფრო დიდი cos(theta) = უფრო პატარა კუთხე = უფრო მაღალი სემანტიკური მსგავსება)
        # და ბრუნდება ტოპ top_k მნიშვნელობა (scores) თავისი ინდექსებით (ids).
        scores, ids = self.index.search(q, top_k)

        results = []
        for score, i in zip(scores[0], ids[0]):
            # მათემატიკა: ვფილტრავთ მსგავსების ქულით (cos(theta) >= threshold),
            # რომ სუსტად დაკავშირებული ჩანკები არ გავიდეს.
            if i != -1 and score >= threshold:
                results.append({**self.chunks[i], "score": float(score)})
        return results

    def build_prompt(self, question: str, retrieved: list[dict]) -> str:
        context = "\n\n".join(
            f"[{c['filename']}, page {c['page_number']}, {c['chunk_id']}]\n{c['text']}"
            for c in retrieved
        )
        return PROMPT_TEMPLATE.format(context=context, question=question)


with open("chunks.json", encoding="utf-8") as f:
    chunks = json.load(f)

rag = SimpleRAG(chunks)
question = "What is this document about?"
retrieved = rag.retrieve(question)
prompt = rag.build_prompt(question, retrieved)
print(prompt)