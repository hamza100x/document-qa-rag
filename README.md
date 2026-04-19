# Document Q&A RAG

A lightweight Retrieval-Augmented Generation (RAG) demo that lets you upload a PDF and ask grounded questions about its contents.

The app uses:
- PDF text extraction
- Text chunking
- Sentence-transformers embeddings
- FAISS vector search
- A simple QA chain exposed through a Gradio UI

## Features

- Upload a PDF and build an in-memory vector index
- Retrieve top-k relevant chunks for each question
- Return an answer plus retrieved context snippets

## Project Structure

- `app.py`: Gradio user interface and app flow
- `rag/loader.py`: PDF loading and text extraction
- `rag/chunker.py`: Document chunking utilities
- `rag/vectorstore.py`: FAISS-backed vector store wrapper
- `rag/qa_chain.py`: Retrieval + answer generation pipeline
- `requirements.txt`: Python dependencies

## Requirements

- Python 3.10+ (project currently uses a local virtual environment)
- Pip

## Installation

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
python app.py
```

Then open the local Gradio URL shown in the terminal (typically `http://127.0.0.1:7860`).

## Usage

1. Upload a PDF file.
2. Click **Process PDF**.
3. Ask a question in the text box.
4. Adjust **Top-K Retrieved Chunks** if needed.
5. Click **Ask** to get an answer and supporting retrieved context.

## Notes

- The vector store is created in memory per app session.
- Answer quality depends on the source PDF text quality and model behavior.

## License

For personal or educational use. Add a dedicated license file if you plan to distribute publicly.
