# Local PDF Study Assistant

A 100% local and free PDF Study Assistant built with Python, FAISS, BM25 (`rank-bm25`), Sentence Transformers, Pydantic, FastAPI, and Ollama (`qwen2.5:3b`) — no cloud or paid APIs required.

## Features

- **Hybrid Retrieval (FAISS + BM25 with RRF)**: Combines semantic vector search with exact keyword search (`rank-bm25`) and filters stop words so exact terms like `GROUP BY` are found while out-of-notes questions like `Java` or `JavaScript` return `"Not found in the notes."`.
- **Automatic Index Updates**: Detects added, modified, or removed PDFs in `pdfs/` using SHA-256 hashes (`vector_store/pdf_manifest.json`) and rebuilds the FAISS index automatically.
- **Grounded Citations**: Returns only the PDF filename and page number actually used in the answer.
- **Quiz Generator (JSON + Pydantic)**: Generates 5 multiple-choice questions (`question`, 4 unique `options`, `correct_answer`, `explanation`, `source_pdf`, `page`) with retries and strict Pydantic validation.
- **Flashcard Generator (JSON + Pydantic)**: Generates 5 Q&A study flashcards (`question`, `answer`, `source_pdf`, `page`) with retries and Pydantic validation.
- **FastAPI Backend**: Exposes 4 endpoints testable live in Swagger UI (`/docs`).
- **Evaluation Script**: `eval.py` tests 10 questions (7 in-notes, 3 out-of-notes) with token-level F1 scoring and pass/fail output.

## Technologies Used

- Python
- FastAPI & Uvicorn
- Pydantic v2
- PyMuPDF
- Sentence Transformers (`all-MiniLM-L6-v2`)
- FAISS (`faiss-cpu`)
- BM25 (`rank-bm25`)
- NumPy
- Ollama (`qwen2.5:3b`)

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/sayandh12/pdf-study-assistant.git
cd pdf-study-assistant
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and start Ollama

Download Ollama from https://ollama.com/ and pull the local model:

```bash
ollama pull qwen2.5:3b
```

## Running the Project

### FastAPI Backend (Swagger UI)

```bash
uvicorn api:app --reload
```

Open **http://127.0.0.1:8000/docs** in your browser to test all 4 endpoints:

| Method | Endpoint | Input | Output |
|---|---|---|---|
| `POST` | `/upload` | PDF file (`multipart/form-data`) | `{ "message", "filename", "total_chunks" }` |
| `POST` | `/ask` | `{ "question": "..." }` | `{ "answer", "sources": [{ "filename", "page" }] }` |
| `POST` | `/quiz` | `{ "topic": "..." }` | `{ "questions": [ ...5 MCQs... ] }` |
| `POST` | `/flashcards` | `{ "topic": "..." }` | `{ "flashcards": [ ...5 flashcards... ] }` |

### Evaluation Script

```bash
python eval.py
```

Runs 10 test questions (7 from the notes including `F1 score`, `GROUP BY`, `dictionary`; 3 outside including `Java`, `JavaScript`, `blockchain`) and prints F1 scores, source checks, and an overall PASS/FAIL report.

### CLI Mode

```bash
python main.py
```

## How It Works

1. **Ingestion & Chunking**: Extracts text page by page with PyMuPDF and splits it into overlapping chunks (`900` chars, `150` overlap) tagged with filename and page number.
2. **Hybrid Search (`src/hybrid_search.py`)**: Embeds chunks with `all-MiniLM-L6-v2` into FAISS and indexes tokens with `BM25Okapi`. Stop words are removed from query tokens so out-of-notes queries with zero keyword matches are rejected immediately. Matching candidates are merged using Reciprocal Rank Fusion (RRF).
3. **Pydantic Validation (`src/schemas.py`, `src/quiz_generator.py`, `src/flashcard_generator.py`)**: Ollama generates draft JSON constrained by a Pydantic JSON schema. Python validates uniqueness, concept diversity, and `source_id` references, maps `correct_option_index` to exact option text, assigns real PDF filename and page metadata using weighted word overlap, retries on invalid output, and validates the final response with `QuizResponse` / `FlashcardResponse`.
