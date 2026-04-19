from __future__ import annotations

import os
from typing import Any

from huggingface_hub import InferenceClient

from rag.vectorstore import FaissVectorStore


class RagQA:
	def __init__(
		self,
		vectorstore: FaissVectorStore,
		model_name: str | None = None,
		hf_token: str | None = None,
	) -> None:
		self.vectorstore = vectorstore
		self.model_name = model_name or os.getenv("HF_MODEL", "Qwen/Qwen2.5-7B-Instruct")
		self.client = InferenceClient(token=hf_token or os.getenv("HF_TOKEN"))

	def _build_prompt(self, context_chunks: list[str], question: str) -> str:
		context = "\n\n".join(context_chunks)
		return (
			"You are a helpful document QA assistant. "
			"Answer only from the provided context. "
			"If the context is insufficient, say so clearly.\n\n"
			f"Context:\n{context}\n\n"
			f"Question: {question}\n"
			"Answer:"
		)

	def answer(self, question: str, k: int = 4) -> dict[str, Any]:
		results = self.vectorstore.similarity_search(question, k=k)
		if not results:
			return {
				"answer": "No indexed document context found. Upload and process a PDF first.",
				"sources": [],
			}

		context_chunks = [str(item["text"]) for item in results]
		prompt = self._build_prompt(context_chunks, question)

		try:
			output = self.client.text_generation(
				prompt=prompt,
				model=self.model_name,
				max_new_tokens=300,
				temperature=0.2,
				top_p=0.9,
				do_sample=True,
				return_full_text=False,
			)
			answer_text = output.strip()
		except Exception as exc:
			answer_text = (
				"The model call failed. Verify HF_TOKEN and HF_MODEL settings. "
				f"Details: {exc}"
			)

		return {
			"answer": answer_text,
			"sources": results,
		}
