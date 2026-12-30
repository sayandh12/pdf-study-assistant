from contextlib import asynccontextmanager
from pathlib import Path
import threading

import pymupdf
from fastapi import FastAPI, File, HTTPException, UploadFile

from main import PDF_FOLDER, prepare_database
from src.assistant import MODEL_NAME, answer_question
from src.embedding import load_embedding_model
from src.flashcard_generator import generate_flashcards
from src.hybrid_search import build_bm25_index, hybrid_search
from src.quiz_generator import generate_quiz
from src.schemas import (
    AskRequest,
    AskResponse,
    FlashcardResponse,
    QuizResponse,
    TopicRequest,
    UploadResponse,
)


# Shared in-memory state loaded once at startup
state = {
    "embedding_model": None,
    "index": None,
    "chunks": [],
    "bm25": None,
}
index_lock = threading.Lock()


def reload_index():
    """Rebuild or reload FAISS and BM25 indexes from pdfs/."""
    index, chunks = prepare_database(state["embedding_model"])
    bm25 = build_bm25_index(chunks)
    state["index"] = index
    state["chunks"] = chunks
    state["bm25"] = bm25
    return len(chunks)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["embedding_model"] = load_embedding_model()
    with index_lock:
        reload_index()
    yield


app = FastAPI(
    title="PDF Study Assistant API",
    description=(
        "100% local RAG study assistant powered by FAISS, BM25 (rank-bm25), "
        "Sentence Transformers, Pydantic, and Ollama."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    """Upload a PDF file to pdfs/ and rebuild the FAISS + BM25 index."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    safe_name = Path(file.filename).name
    if not safe_name.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files (.pdf) are allowed.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # Verify the uploaded bytes are a valid readable PDF before saving.
    try:
        doc = pymupdf.open(stream=content, filetype="pdf")
        has_text = any(page.get_text("text").strip() for page in doc)
        doc.close()
    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid PDF file: {error}",
        ) from error

    if not has_text:
        raise HTTPException(
            status_code=400,
            detail="No readable text found in the uploaded PDF.",
        )

    PDF_FOLDER.mkdir(parents=True, exist_ok=True)
    destination = PDF_FOLDER / safe_name

    # Save the old file bytes so we can roll back if re-indexing fails.
    had_existing = destination.exists()
    previous_bytes = destination.read_bytes() if had_existing else None

    try:
        with index_lock:
            destination.write_bytes(content)
            total_chunks = reload_index()
    except (ValueError, OSError, RuntimeError) as error:
        if had_existing and previous_bytes is not None:
            destination.write_bytes(previous_bytes)
        elif destination.exists():
            destination.unlink()
        raise HTTPException(
            status_code=500,
            detail=f"Failed to update index: {error}",
        ) from error

    return UploadResponse(
        message="PDF uploaded and index updated successfully.",
        filename=safe_name,
        total_chunks=total_chunks,
    )


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """Answer a question strictly from the indexed PDF notes."""
    try:
        with index_lock:
            index = state["index"]
            chunks = state["chunks"]
            bm25 = state["bm25"]
            model = state["embedding_model"]

        answer, sources = answer_question(
            question=request.question,
            index=index,
            chunks=chunks,
            bm25=bm25,
            model=model,
        )
    except RuntimeError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error

    return AskResponse(answer=answer, sources=sources)


@app.post("/quiz", response_model=QuizResponse)
def quiz(request: TopicRequest):
    """Generate 5 validated MCQs about a topic from the indexed PDFs."""
    with index_lock:
        index = state["index"]
        chunks = state["chunks"]
        bm25 = state["bm25"]
        model = state["embedding_model"]

    relevant_chunks = hybrid_search(
        index=index,
        chunks=chunks,
        bm25=bm25,
        model=model,
        question=request.topic,
        top_k=5,
        candidate_k=10,
    )

    if not relevant_chunks:
        raise HTTPException(
            status_code=404,
            detail="No relevant PDF content found for this topic.",
        )

    try:
        return generate_quiz(relevant_chunks, MODEL_NAME, request.topic)
    except RuntimeError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/flashcards", response_model=FlashcardResponse)
def flashcards(request: TopicRequest):
    """Generate 5 validated Q&A flashcards about a topic from the indexed PDFs."""
    with index_lock:
        index = state["index"]
        chunks = state["chunks"]
        bm25 = state["bm25"]
        model = state["embedding_model"]

    relevant_chunks = hybrid_search(
        index=index,
        chunks=chunks,
        bm25=bm25,
        model=model,
        question=request.topic,
        top_k=5,
        candidate_k=10,
    )

    if not relevant_chunks:
        raise HTTPException(
            status_code=404,
            detail="No relevant PDF content found for this topic.",
        )

    try:
        return generate_flashcards(relevant_chunks, MODEL_NAME, request.topic)
    except RuntimeError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
