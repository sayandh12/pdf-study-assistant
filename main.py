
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


# Project folders

BASE_DIR = Path(__file__).resolve().parent

PDF_FOLDER = BASE_DIR / "pdfs"

VECTOR_FOLDER = BASE_DIR / "vector_store"


def prepare_database(model):

    index_file = VECTOR_FOLDER / "study.index"
    chunks_file = VECTOR_FOLDER / "chunks.json"

    # Check whether vector database already exists

    if index_file.exists() and chunks_file.exists():

        print("Loading existing vector database...")

        return load_vector_store(VECTOR_FOLDER)

    # Step 1: Read PDFs

    print("\nReading PDF files...")

    pages = load_pdfs(PDF_FOLDER)

    print("Total pages:", len(pages))

    # Step 2: Create chunks

    print("\nCreating text chunks...")

    chunks = create_chunks(pages)

    print("Total chunks:", len(chunks))

    # Step 3: Generate FAISS index

    print("\nGenerating embeddings and building FAISS index...")

    index = build_vector_store(chunks, model)

    # Step 4: Save database

    save_vector_store(index, chunks, VECTOR_FOLDER)

    print("\nVector database saved successfully!")

    return index, chunks


def main():

    print("=" * 50)

    print("       LOCAL PDF STUDY ASSISTANT")

    print("=" * 50)

    # Load embedding model

    print("\nLoading embedding model...")

    model = load_embedding_model()

    # Prepare vector database

    index, chunks = prepare_database(model)

    print("\nYour PDF Study Assistant is ready!")

    print("\nType 'exit' to quit.")

    # User interaction loop

    while True:

        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:

            print("Goodbye!")

            break

        if not question:

            continue

        try:

            answer, sources = answer_question(
                question,
                index,
                chunks,
                model
            )

            print("\nAssistant:")

            print(answer)

            if sources:

                print("\nSources:")

                for source in sources:

                    print(
                        f"- {source['filename']} "
                        f"| Page {source['page']}"
                    )

        except RuntimeError as error:

            print("\nError:", error)


if __name__ == "__main__":

    main()
