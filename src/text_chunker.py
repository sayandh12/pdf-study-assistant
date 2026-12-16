
import re


def create_chunks(pages, chunk_size=900, overlap=150):

    all_chunks = []

    for page in pages:

        text = re.sub(r"\s+", " ", page["text"]).strip()

        start = 0

        while start < len(text):

            end = min(start + chunk_size, len(text))

            # Try to stop at a word boundary
            if end < len(text):

                boundary = text.rfind(" ", start, end)

                if boundary > start + chunk_size // 2:
                    end = boundary

            chunk_text = text[start:end].strip()

            if chunk_text:

                all_chunks.append({
                    "text": chunk_text,
                    "filename": page["filename"],
                    "page": page["page"]
                })

            if end >= len(text):
                break

            start = max(start + 1, end - overlap)

    return all_chunks
