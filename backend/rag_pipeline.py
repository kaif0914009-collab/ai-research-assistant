import os
from typing import Any, List, Optional
import numpy as np
from google import genai


class RAGPipeline:
    def __init__(self, api_key: Optional[str] = None, embedding_model: str = "gemini-embedding-001"):
        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved_key:
            raise ValueError("GEMINI_API_KEY environment variable is not set.")
        self.client = genai.Client(api_key=resolved_key)
        self.embedding_model = embedding_model
        self.chunks: List[str] = []
        self.embeddings: Optional[np.ndarray] = None

    def _embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)

        response = self.client.models.embed_content(
            model=self.embedding_model,
            contents=texts,
        )
        vectors = [np.array(item.values, dtype=np.float32) for item in response.embeddings]
        matrix = np.vstack(vectors)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1e-10, norms)
        return matrix / norms

    def add_texts(self, texts: List[str]) -> None:
        cleaned = [t.strip() for t in texts if t and t.strip()]
        if not cleaned:
            return
        new_vecs = self._embed_texts(cleaned)
        self.chunks.extend(cleaned)
        if self.embeddings is None or len(self.embeddings) == 0:
            self.embeddings = new_vecs
        else:
            self.embeddings = np.vstack([self.embeddings, new_vecs])

    def index_text(self, text: str, chunk_size: int = 800, overlap: int = 120) -> int:
        text = (text or "").strip()
        if not text:
            return 0
        step = max(1, chunk_size - overlap)
        pieces = []
        for start in range(0, len(text), step):
            piece = text[start : start + chunk_size].strip()
            if piece:
                pieces.append(piece)
        self.add_texts(pieces)
        return len(pieces)

    def retrieve(self, query: str, top_k: int = 4) -> List[dict[str, Any]]:
        if not self.chunks or self.embeddings is None or len(self.embeddings) == 0:
            return []
        q_vec = self._embed_texts([query])[0]
        scores = self.embeddings @ q_vec
        k = min(max(1, top_k), len(self.chunks))
        top_indices = np.argsort(scores)[::-1][:k]
        return [
            {"text": self.chunks[int(idx)], "score": float(scores[int(idx)])}
            for idx in top_indices
        ]

    def answer(self, query: str, top_k: int = 4, model: str = "gemini-2.5-flash") -> str:
        results = self.retrieve(query, top_k=top_k)
        context_block = "\n\n---\n\n".join(item["text"] for item in results) if results else "No indexed context available."

        prompt = (
            "Answer the user's question clearly using the provided context when relevant. "
            "If the context does not contain the answer, say what is missing.\n\n"
            f"Context:\n{context_block}\n\n"
            f"Question:\n{query}"
        )
        response = self.client.models.generate_content(
            model=model,
            contents=prompt,
        )
        return response.text or ""