import re
import numpy as np
from rank_bm25 import BM25Okapi

from src.embedding import generate_embeddings


STOP_WORDS = {
    "a", "about", "an", "and", "are", "as", "at", "be", "by", "can",
    "describe", "did", "do", "does", "explain", "define", "for", "from",
    "give", "how", "in", "is", "it", "me", "of", "on", "or", "please",
    "tell", "that", "the", "this", "to", "what", "when", "where", "which",
    "who", "why", "with", "work", "you",
}

# Generic study words that appear across unrelated PDFs 
GENERIC_TERMS = {
    "basic", "basics", "concept", "concepts", "core", "fundamental",
    "fundamentals", "intro", "introduction", "main", "note", "notes",
    "overview", "study", "topic", "topics", "type", "types",
}


def tokenize(text):
    # Convert text into lowercase searchable words
    return re.findall(r"[a-z0-9]+", text.lower())


def get_query_tokens(question):
    # Keep only meaningful search terms so stop words like "what"/"is"
    # cannot trigger false BM25 matches on out-of-notes questions.
    return [
        token for token in tokenize(question)
        if token not in STOP_WORDS
    ]


def has_keyword_coverage(query_tokens, chunks):
    """
    Reject out-of-notes queries where only a generic word (like "concepts" or
    "programming") matches while the real subject (like "javascript") is absent.
    """
    corpus_tokens = set()
    for chunk in chunks:
        corpus_tokens.update(tokenize(chunk["text"]))

    specific_tokens = [
        token for token in query_tokens
        if token not in GENERIC_TERMS
    ]

    check_tokens = specific_tokens if specific_tokens else query_tokens
    unique_tokens = set(check_tokens)

    if not unique_tokens:
        return False

    matched = sum(1 for token in unique_tokens if token in corpus_tokens)
    coverage = matched / len(unique_tokens)

    # Short queries (1-3 key terms): every key term must exist in the PDFs.
    if len(unique_tokens) <= 3:
        return coverage == 1.0

    # Longer queries (4+ key terms): require strong majority coverage.
    return coverage >= 0.75


def build_bm25_index(chunks):
    #Build a keyword search index from PDF chunks.

    corpus = [
        tokenize(chunk["text"])
        for chunk in chunks
    ]

    return BM25Okapi(corpus)


def hybrid_search(
    index,
    chunks,
    bm25,
    model,
    question,
    top_k=5,
    candidate_k=10
):
    #Combine FAISS and BM25 results using RRF.#

    if not chunks or index.ntotal == 0:
        return []

    query_tokens = get_query_tokens(question)

    if not query_tokens:
        return []

    # 1. FAISS semantic search
    question_embedding = generate_embeddings(
        model, [question]
    )

    vector_scores, vector_indices = index.search(
        np.ascontiguousarray(
            question_embedding.astype("float32")
        ),
        min(candidate_k, index.ntotal)
    )

    # 2. BM25 keyword search
    keyword_scores = bm25.get_scores(query_tokens)

    keyword_indices = np.argsort(
        keyword_scores
    )[::-1][:candidate_k]

    # 3. Reject questions with missing key terms or no keyword evidence
    if not has_keyword_coverage(query_tokens, chunks):
        return []

    if not any(score > 0 for score in keyword_scores):
        return []

    # 4. Combine rankings using Reciprocal Rank Fusion
    # Only include chunks with actual keyword support so unrelated PDFs
    # cannot leak in through FAISS similarity alone.
    rrf_scores = {}
    rrf_constant = 60

    for rank, position in enumerate(
        vector_indices[0], start=1
    ):
        if position == -1 or keyword_scores[int(position)] <= 0:
            continue

        position = int(position)

        rrf_scores[position] = (
            rrf_scores.get(position, 0)
            + 1 / (rrf_constant + rank)
        )

    for rank, position in enumerate(
        keyword_indices, start=1
    ):
        if keyword_scores[position] <= 0:
            continue

        position = int(position)

        rrf_scores[position] = (
            rrf_scores.get(position, 0)
            + 1 / (rrf_constant + rank)
        )

    # 5. Sort by combined score
    ranked_positions = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )

    results = []

    for position in ranked_positions[:top_k]:
        chunk = chunks[position].copy()

        chunk["rrf_score"] = rrf_scores[position]
        results.append(chunk)

    # DEBUG: Display retrieved chunks
    print("\n--- HYBRID SEARCH DEBUG ---")

    for i, chunk in enumerate(results, start=1):
        print(f"\nResult {i}")
        print("File:", chunk["filename"])
        print("Page:", chunk["page"])
        print("RRF Score:", chunk["rrf_score"])
        print("Text:", chunk["text"][:500])

    print("--- END DEBUG ---\n")

    return results