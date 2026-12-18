
import requests

from src.vector_store import search_similar_chunks


OLLAMA_URL = "http://localhost:11434/api/chat"

MODEL_NAME = "qwen2.5:3b"

SIMILARITY_THRESHOLD = 0.25


def answer_question(question, index, chunks, model):

    # Search for similar PDF chunks
    results = search_similar_chunks(
        index, chunks, model, question, top_k=4
    )

    # Remove chunks below the similarity threshold
    relevant_chunks = [
        chunk for chunk in results
        if chunk["score"] >= SIMILARITY_THRESHOLD
    ]

    if not relevant_chunks:
        return "Not found in the notes.", []

    # Prepare context for Ollama
    context = ""

    for chunk in relevant_chunks:
        context += f"""
        File: {chunk['filename']}
        Page: {chunk['page']}
        Text: {chunk['text']}
        """

    prompt = f"""
    Answer using only the following PDF notes.

    Do not use outside knowledge.
    Do not invent information.
    If the answer is unavailable, reply:
    Not found in the notes.

    Mention the filename and page number supporting your answer.

    Notes:
    {context}

    Question:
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
                "stream": False
            },
            timeout=180
        )

        response.raise_for_status()

        answer = response.json()["message"]["content"].strip()

    except requests.RequestException as error:
        raise RuntimeError(f"Ollama error: {error}") from error

    if "not found in the notes" in answer.lower():

        return "Not found in the notes.", []

    # Collect unique sources from relevant chunks
    sources = []

    for chunk in relevant_chunks:

        source = {
            "filename": chunk["filename"],
            "page": chunk["page"]
        }

        if source not in sources:
            sources.append(source)

    return answer, sources
