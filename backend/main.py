from pathlib import Path
import shutil
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.rag_pipeline import RAGPipeline

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FRONTEND_FILE = BASE_DIR / "frontend" / "index.html"

DATA_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="AI Research Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag = RAGPipeline()
indexed_sources: list[str] = []


@app.get("/")
def serve_frontend():
    if FRONTEND_FILE.exists():
        return FileResponse(FRONTEND_FILE)
    return {"status": "ok", "message": "Backend running. Place frontend/index.html to view UI."}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a valid .pdf file.")

    dest_path = DATA_DIR / file.filename
    with dest_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    chunks_added = rag.ingest_pdf(dest_path, source_name=file.filename)
    if file.filename not in indexed_sources:
        indexed_sources.append(file.filename)

    return {
        "filename": file.filename,
        "chunks_indexed": chunks_added,
        "total_chunks": len(rag.chunks),
        "sources": indexed_sources,
    }


@app.post("/ask")
async def ask_question(question: str = Form(...)):
    q = question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    return rag.answer_question(q)


@app.post("/compare")
async def compare_documents(question: str = Form(...)):
    q = question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    if len(indexed_sources) < 2:
        raise HTTPException(
            status_code=400,
            detail="Upload and index at least two PDFs to compare documents.",
        )

    per_doc_matches = []
    for src in indexed_sources:
        doc_hits = [
            m for m in rag.retrieve(q, top_k=2, min_score=0.02)
            if m.get("source") == src
        ]
        per_doc_matches.extend(doc_hits)

    if not per_doc_matches:
        return {
            "answer": "No relevant passages found across the uploaded documents for this topic.",
            "citations": [],
        }

    compare_prompt = (
        "Compare how the following uploaded documents address the question. "
        "Highlight key points from each document, where they align or differ, and cite (Page X) and source names.\n\n"
    )
    context_text = "\n\n".join(
        f"[{m['source']} - Page {m['page']}]: {m['text']}"
        for m in per_doc_matches
    )

    answer_text = rag._synthesize_with_llm(
        f"{compare_prompt}Question: {q}",
        per_doc_matches,
    ) if hasattr(rag, "_synthesize_with_llm") else context_text

    citations = [
        {
            "source": m["source"],
            "page": m["page"],
            "score": round(m["score"], 3),
            "excerpt": m["text"][:220] + ("..." if len(m["text"]) > 220 else ""),
        }
        for m in per_doc_matches
    ]

    return {
        "answer": answer_text,
        "citations": citations,
    }