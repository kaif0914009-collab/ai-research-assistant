import os
from pathlib import Path
from typing import List, Dict, Any
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

try:
    from dotenv import load_dotenv
    project_root = Path(__file__).resolve().parent.parent
    load_dotenv(project_root / ".env")
    load_dotenv(Path(__file__).resolve().parent / ".env")
except Exception:
    pass

try:
    from google import genai
except Exception:
    genai = None


class RAGPipeline:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", llm_model: str = "gemini-2.5-flash"):
        self.model = SentenceTransformer(model_name)
        self.llm_model = llm_model
        self.chunks: List[Dict[str, Any]] = []
        self.embeddings: np.ndarray | None = None

        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.client = genai.Client(api_key=api_key) if (genai and api_key) else None

    def _chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 80) -> List[str]:
        cleaned = " ".join(text.split())
        if not cleaned:
            return []
        chunks = []
        start = 0
        while start < len(cleaned):
            end = start + chunk_size
            chunks.append(cleaned[start:end])
            start += max(1, chunk_size - overlap)
        return chunks

    def ingest_pdf(self, file_path: str | Path, source_name: str) -> int:
        reader = PdfReader(str(file_path))
        new_items: List[Dict[str, Any]] = []

        for page_num, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            for idx, chunk in enumerate(self._chunk_text(page_text)):
                new_items.append({
                    "text": chunk,
                    "source": source_name,
                    "page": page_num,
                    "chunk_id": idx,
                })

        if not new_items:
            return 0

        texts = [item["text"] for item in new_items]
        emb = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True).astype("float32")

        if self.embeddings is None:
            self.embeddings = emb
        else:
            self.embeddings = np.vstack([self.embeddings, emb])

        self.chunks.extend(new_items)
        return len(new_items)

    def retrieve(self, query: str, top_k: int = 4, min_score: float = 0.05) -> List[Dict[str, Any]]:
        if not self.chunks or self.embeddings is None or len(self.chunks) == 0:
            return []

        q_emb = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")[0]
        scores = self.embeddings @ q_emb
        k = min(top_k, len(self.chunks))
        top_indices = np.argsort(-scores)[:k]

        results: List[Dict[str, Any]] = []
        for idx in top_indices:
            score_val = float(scores[int(idx)])
            if score_val < min_score:
                continue
            item = dict(self.chunks[int(idx)])
            item["score"] = score_val
            results.append(item)
        return results

    def _synthesize_with_llm(self, question: str, matches: List[Dict[str, Any]]) -> str:
        context_block = "\n\n".join(
            f"[Page {m['page']} - {m['source']}]: {m['text']}"
            for m in matches
        )
        prompt = (
            "You are an AI Research Assistant. Answer the user's question clearly, accurately, "
            "and concisely using ONLY the provided document excerpts. Include inline page references "
            "like (Page X) where helpful. If the answer is not present in the excerpts, state that "
            "clearly instead of guessing.\n\n"
            f"Document Excerpts:\n{context_block}\n\n"
            f"Question: {question}\n"
            "Answer:"
        )

        if self.client is not None:
            try:
                response = self.client.models.generate_content(
                    model=self.llm_model,
                    contents=prompt,
                )
                if response and getattr(response, "text", None):
                    return response.text.strip()
            except Exception as e:
                fallback_note = f"(LLM call failed: {e}; showing retrieved excerpts instead.)\n\n"
                return fallback_note + "\n\n".join(
                    f"[Page {m['page']} - {m['source']}]: {m['text']}"
                    for m in matches[:2]
                )

        return (
            "(GEMINI_API_KEY not set—showing top retrieved excerpts.)\n\n"
            + "\n\n".join(f"[Page {m['page']} - {m['source']}]: {m['text']}" for m in matches[:2])
        )

    def answer_question(self, question: str, top_k: int = 4, min_score: float = 0.05) -> Dict[str, Any]:
        if not self.chunks or self.embeddings is None or len(self.chunks) == 0:
            return {
                "answer": "Please upload and index a PDF document first so I can answer questions from it.",
                "citations": [],
            }

        matches = self.retrieve(question, top_k=top_k, min_score=min_score)
        if not matches:
            return {
                "answer": "I could not find relevant passages in the uploaded document for that question.",
                "citations": [],
            }

        synthesized_answer = self._synthesize_with_llm(question, matches)

        citations = [
            {
                "source": m["source"],
                "page": m["page"],
                "score": round(m["score"], 3),
                "excerpt": m["text"][:220] + ("..." if len(m["text"]) > 220 else ""),
            }
            for m in matches
        ]

        return {
            "answer": synthesized_answer,
            "citations": citations,
        }