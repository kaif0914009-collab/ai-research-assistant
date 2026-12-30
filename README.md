# AI Research Assistant

A local RAG-based **AI Research Assistant** built with **FastAPI**, **SentenceTransformers**, **NumPy**, and **PyPDF** for querying research documents and PDFs with source citations, with optional Gemini LLM answer synthesis.

## Features
- Upload and parse PDF research documents (`pypdf`)
- Generate dense embeddings (`sentence-transformers`) and run similarity search (`numpy`)
- FastAPI backend with REST endpoints and a browser frontend
- Source-grounded citations (document name and page number)
- Environment-based configuration via `.env` (`GEMINI_API_KEY`)

## Project Structure
```text
ai-research-assistant/
├── backend/
│   ├── main.py          # FastAPI app and RAG/search endpoints
│   └── ...
├── frontend/
│   ├── index.html       # Web interface
│   └── ...
├── data/                # Local PDFs / indexed data (gitignored)
├── .env.example         # Sample environment variables
├── .gitignore
├── requirements.txt
└── README.md