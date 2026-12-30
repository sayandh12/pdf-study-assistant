
import hashlib
import json
from pathlib import Path

from src.pdf_loader import load_pdfs
from src.text_chunker import create_chunks
from src.embedding import load_embedding_model

from src.vector_store import (
    build_vector_store,
    save_vector_store,
    load_vector_store
)

from src.assistant import answer_question
from src.hybrid_search import build_bm25_index


# Project folders

BASE_DIR = Path(__file__).resolve().parent

PDF_FOLDER = BASE_DIR / "pdfs"

VECTOR_FOLDER = BASE_DIR / "vector_store"

MANIFEST_FILE = VECTOR_FOLDER / "pdf_manifest.json"


def get_pdf_hashes():
    pdf_hashes = {}

    for pdf in sorted(PDF_FOLDER.glob("*.pdf")):
        content = pdf.read_bytes()
        pdf_hashes[pdf.name] = hashlib.sha256(content).hexdigest()

    return pdf_hashes


def prepare_database(model):

    VECTOR_FOLDER.mkdir(exist_ok=True)

    current_hashes = get_pdf_hashes()

    index_file = VECTOR_FOLDER / "study.index"
    chunks_file = VECTOR_FOLDER / "chunks.json"

    # Check whether PDFs have changed
    if index_file.exists() and chunks_file.exists() and MANIFEST_FILE.exists():

        with open(MANIFEST_FILE, "r") as file:
            old_hashes = json.load(file)

        if current_hashes == old_hashes:
            print("PDFs unchanged. Loading existing index...")
            return load_vector_store(VECTOR_FOLDER)

    if not current_hashes:
        raise ValueError("No PDF files found.")

    print("PDF changes detected. Building new index...")

    pages = load_pdfs(PDF_FOLDER)
    chunks = create_chunks(pages)

    if not chunks:
        raise ValueError("No readable PDF text found.")

    index = build_vector_store(chunks, model)

    save_vector_store(index, chunks, VECTOR_FOLDER)

    with open(MANIFEST_FILE, "w") as file:
        json.dump(current_hashes, file, indent=4)

    print("New index created successfully!")

    return index, chunks


def main():

    print("PDF STUDY ASSISTANT")

    model = load_embedding_model()

    try:
        index, chunks = prepare_database(model)
    except (ValueError, OSError, RuntimeError) as error:
        print("Error:", error)
        return

    # Build BM25 keyword index
    print("Building BM25 keyword index...")
    bm25 = build_bm25_index(chunks)

    print("BM25 index created successfully!")

    print("\nYour PDF Study Assistant is ready!")

    print("\nType 'exit' to quit.")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:

            print("Goodbye!")

            break

        if not question:

            continue

        try:

            answer, sources = answer_question(
                question, index, chunks, bm25, model
            )

            print("\nAssistant:", answer)

            if sources:

                print("\nSources:")

                for source in sources:

                    print(
                        f"- {source['filename']} | Page {source['page']}"
                    )

        except RuntimeError as error:

            print("\nError:", error)


if __name__ == "__main__":

    main()
