from __future__ import annotations

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class FaissVectorStore:
	def __init__(self, embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
		self.model = SentenceTransformer(embedding_model_name)
		self.index: faiss.IndexFlatIP | None = None
		self.documents: list[str] = []

	def add_texts(self, texts: list[str]) -> int:
		cleaned = [text for text in texts if text and text.strip()]
		if not cleaned:
			return 0

		embeddings = self.model.encode(
			cleaned,
			convert_to_numpy=True,
			normalize_embeddings=True,
		).astype("float32")

		if self.index is None:
			self.index = faiss.IndexFlatIP(embeddings.shape[1])

		self.index.add(embeddings)
		self.documents.extend(cleaned)
		return len(cleaned)

	def similarity_search(self, query: str, k: int = 4) -> list[dict[str, float | str]]:
		if self.index is None or not self.documents:
			return []

		query_embedding = self.model.encode(
			[query],
			convert_to_numpy=True,
			normalize_embeddings=True,
		).astype("float32")

		top_k = min(k, len(self.documents))
		scores, indices = self.index.search(query_embedding, top_k)

		results: list[dict[str, float | str]] = []
		for score, idx in zip(scores[0], indices[0]):
			if idx < 0:
				continue
			results.append({
				"text": self.documents[int(idx)],
				"score": float(score),
			})

		return results
