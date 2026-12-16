
import faiss
import json
import numpy as np
from pathlib import Path
from .embedding import generate_embeddings

def build_vector_store(chunks, model):
    texts = [chunk["text"] for chunk in chunks]
    embeddings = generate_embeddings(model, texts)
    dimension = embeddings.shape[1]

    # Create FAISS index
    index = faiss.IndexFlatIP(dimension)

    # Add vectors
    index.add(
        np.ascontiguousarray(
            embeddings.astype("float32")
        )
    )
    return index

def save_vector_store(index, chunks, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    # Save FAISS index
    faiss.write_index(
        index,
        str(folder / "study.index")
    )

    # Save original text and metadata
    with open(folder / "chunks.json", "w", encoding="utf-8") as file:
        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

def load_vector_store(folder):
    folder = Path(folder)
    index = faiss.read_index(
        str(folder / "study.index")
    )
    with open(folder / "chunks.json", "r", encoding="utf-8") as file:
        chunks = json.load(file)
    if index.ntotal != len(chunks):
        raise ValueError("Index and metadata do not match.")
    return index, chunks

def search_similar_chunks(index, chunks, model, question, top_k=4):
    question_embedding = generate_embeddings(
        model,
        [question]
    )
    scores, indices = index.search(
        np.ascontiguousarray(
            question_embedding.astype("float32")
        ),
        min(top_k, index.ntotal)
    )
    results = []
    for score, position in zip(scores[0], indices[0]):
        if position == -1:
            continue
        chunk = chunks[int(position)].copy()
        chunk["score"] = float(score)
        results.append(chunk)
    return results
