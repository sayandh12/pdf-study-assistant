
import requests
import re
from src.vector_store import search_similar_chunks


OLLAMA_URL = "http://localhost:11434/api/chat"

MODEL_NAME = "qwen2.5:3b"

SIMILARITY_THRESHOLD = 0.25
MAX_CONTEXT_CHUNKS = 5

STOP_WORDS = {
    "what", "is", "a", "an", "the", "of", "in",
    "explain", "define", "tell", "me", "about",
    "how", "does", "work", "describe"
}


def get_query_terms(question):
    words = re.findall(r"[a-z0-9]+", question.lower())
    return [word for word in words if word not in STOP_WORDS]


def check_evidence(question, chunk):

    query_terms = get_query_terms(question)

    if not query_terms:
        return False

    chunk_words = set(
        re.findall(r"[a-z0-9]+", chunk["text"].lower())
    )

    # Check whether the complete query phrase exists
    query_phrase = " ".join(query_terms)

    chunk_text = " ".join(
        re.findall(r"[a-z0-9]+", chunk["text"].lower())
    )

    if query_phrase in chunk_text:
        return True

    # Check how many important query words are present
    matched_words = set(query_terms) & chunk_words

    coverage = len(matched_words) / len(set(query_terms))

    # Exact single-word matches are accepted
    if len(set(query_terms)) == 1 and coverage == 1:
        return True

    # Partial keyword matches need semantic support too
    return (
        coverage >= 0.5
        and chunk["score"] >= SIMILARITY_THRESHOLD
    )


def answer_question(question, index, chunks, model):

    # Search all chunks so relevant evidence isn't missed
    results = search_similar_chunks(
        index, chunks, model, question, top_k=len(chunks)
    )

    # Keep only chunks containing relevant evidence
    relevant_chunks = [
        chunk for chunk in results
        if check_evidence(question, chunk)
    ]

    if not relevant_chunks:
        return "Not found in the notes.", []

    # Use the best matching chunks first
    relevant_chunks.sort(
        key=lambda chunk: chunk["score"],
        reverse=True
    )

    relevant_chunks = relevant_chunks[:MAX_CONTEXT_CHUNKS]

    # Prepare context with source identifiers
    context = ""

    for number, chunk in enumerate(relevant_chunks, start=1):
        context += f"""
        Source [S{number}]
        File: {chunk['filename']}
        Page: {chunk['page']}
        Text: {chunk['text']}
        """

    prompt = f"""
    You are a PDF study assistant.
    Answer using ONLY the information in the provided PDF content.

    Rules:
    1. Do not use outside knowledge.
    2. Do not invent information.
    3. If the information is insufficient, reply:
       Not found in the notes.
    4. Keep the answer simple and clear.
    5. Use source identifiers like [S1] when appropriate.

    Mention the filename and page number supporting your answer.

    PDF CONTENT:
    {context}

    QUESTION:
    {question}
    """

    try:

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "stream": False,
                "options": {"temperature": 0.1}
            },
            timeout=180
        )

        response.raise_for_status()

        answer = response.json()["message"]["content"].strip()

    except requests.RequestException as error:
        raise RuntimeError(f"Ollama error: {error}") from error

    if "not found in the notes" in answer.lower():

        return "Not found in the notes.", []

    # Display only sources belonging to relevant chunks
    sources = []
    seen = set()

    for chunk in relevant_chunks:

        key = (chunk["filename"], chunk["page"])

        if key not in seen:
            seen.add(key)

            sources.append({
                "filename": chunk["filename"],
                "page": chunk["page"]
            })

    return answer, sources
