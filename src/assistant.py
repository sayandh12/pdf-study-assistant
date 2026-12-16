
import requests

from src.vector_store import search_similar_chunks


OLLAMA_URL = "http://localhost:11434/api/chat"

MODEL_NAME = "qwen2.5:3b"

SIMILARITY_THRESHOLD = 0.35


def answer_question(question, index, chunks, model):

    # Retrieve relevant chunks

    results = search_similar_chunks(
        index,
        chunks,
        model,
        question,
        top_k=4
    )

    # Check relevance

    if not results:
        return "Not found in the notes.", []

    if results[0]["score"] < SIMILARITY_THRESHOLD:
        return "Not found in the notes.", []

    # Prepare context

    context = ""

    for i, result in enumerate(results, start=1):

        context += f"""
        Source {i}:
        Filename: {result['filename']}
        Page: {result['page']}

        Content:
        {result['text']}

        """

    # Prepare prompt

    prompt = f"""
    You are a PDF study assistant.

    Answer the question using ONLY the
    information provided in the context.

    Rules:
    1. Do not use outside knowledge.
    2. Do not invent information.
    3. If the answer is unavailable or insufficient,
       reply exactly: Not found in the notes.
    4. Give a clear and simple answer.

    Context:
    {context}

    Question:
    {question}
    """

    # Send request to Ollama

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
                "options": {
                    "temperature": 0.1
                }
            },
            timeout=180
        )

        response.raise_for_status()

        answer = response.json()["message"]["content"].strip()

    except requests.RequestException as error:

        raise RuntimeError(
            f"Could not connect to Ollama: {error}"
        ) from error

    # Handle model not-found response

    if "not found in the notes" in answer.lower():

        return "Not found in the notes.", []

    # Collect source pages

    sources = []

    seen = set()

    for result in results:

        key = (
            result["filename"],
            result["page"]
        )

        if key not in seen:

            seen.add(key)

            sources.append({
                "filename": result["filename"],
                "page": result["page"],
                "score": result["score"]
            })

    return answer, sources
