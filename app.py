from __future__ import annotations

from typing import Any

import gradio as gr

from rag.chunker import chunk_text
from rag.loader import load_pdf
from rag.qa_chain import RagQA
from rag.vectorstore import FaissVectorStore


class DocumentQADemo:
	def __init__(self) -> None:
		self.vectorstore: FaissVectorStore | None = None
		self.qa: RagQA | None = None

	def process_pdf(self, pdf_file: Any) -> str:
		if pdf_file is None:
			return "Please upload a PDF first."

		file_path = getattr(pdf_file, "name", None) or str(pdf_file)
		text = load_pdf(file_path)

		if not text.strip():
			return "The PDF was loaded, but no extractable text was found."

		chunks = chunk_text(text)
		if not chunks:
			return "No chunks were produced from this document."

		self.vectorstore = FaissVectorStore()
		indexed_count = self.vectorstore.add_texts(chunks)
		self.qa = RagQA(self.vectorstore)

		return f"Document indexed successfully. Created {indexed_count} chunks."

	def ask(self, question: str, top_k: int) -> tuple[str, str]:
		if not question.strip():
			return "Please enter a question.", ""

		if self.qa is None:
			return "Upload and process a PDF first.", ""

		result = self.qa.answer(question, k=top_k)

		sources = result.get("sources", [])
		if not sources:
			sources_text = "No sources available."
		else:
			lines: list[str] = []
			for i, item in enumerate(sources, start=1):
				score = float(item.get("score", 0.0))
				chunk = str(item.get("text", "")).replace("\n", " ").strip()
				preview = chunk[:220] + ("..." if len(chunk) > 220 else "")
				lines.append(f"{i}. score={score:.3f} | {preview}")
			sources_text = "\n".join(lines)

		return str(result.get("answer", "")), sources_text


demo = DocumentQADemo()

with gr.Blocks(title="Document Q&A (RAG)") as app:
	gr.Markdown(
		"""
		# Document Q&A (RAG)
		Upload a PDF, index it with sentence-transformers + FAISS, and ask grounded questions.
		"""
	)

	with gr.Row():
		pdf_input = gr.File(label="PDF Document", file_types=[".pdf"], type="filepath")
		process_button = gr.Button("Process PDF", variant="primary")

	status_output = gr.Textbox(label="Indexing Status", interactive=False)

	question_input = gr.Textbox(
		label="Your Question",
		placeholder="Ask something about the uploaded document...",
		lines=3,
	)
	top_k_input = gr.Slider(minimum=1, maximum=8, value=4, step=1, label="Top-K Retrieved Chunks")
	ask_button = gr.Button("Ask", variant="primary")

	answer_output = gr.Textbox(label="Answer", lines=8, interactive=False)
	sources_output = gr.Textbox(label="Retrieved Context", lines=10, interactive=False)

	process_button.click(fn=demo.process_pdf, inputs=[pdf_input], outputs=[status_output])
	ask_button.click(
		fn=demo.ask,
		inputs=[question_input, top_k_input],
		outputs=[answer_output, sources_output],
	)


if __name__ == "__main__":
	app.launch()
