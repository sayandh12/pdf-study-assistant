import json
import re
import requests

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
    ValidationError,
)

from src.schemas import FlashcardResponse
from src.quiz_generator import OLLAMA_URL, resolve_source


# Intermediate schema: fields that Ollama must generate.
# Source filename and page are deliberately assigned by Python.
class FlashcardDraft(BaseModel):
    question: str = Field(min_length=5)
    answer: str = Field(min_length=2)
    source_id: str = Field(min_length=2)

    @field_validator("question", "answer")
    @classmethod
    def strip_text(cls, value):
        cleaned = value.strip()

        if not cleaned:
            raise ValueError("Field cannot be empty")

        return cleaned

    @field_validator("source_id")
    @classmethod
    def normalize_source_id(cls, value):
        match = re.search(r"S\d+", value.strip().upper())

        if not match:
            raise ValueError(f"Invalid source_id format: {value}")

        return match.group(0)


class FlashcardDraftResponse(BaseModel):
    flashcards: list[FlashcardDraft] = Field(
        min_length=5,
        max_length=5
    )

    @model_validator(mode="after")
    def validate_unique_questions(self):
        normalized_questions = [
            " ".join(re.findall(r"[a-z0-9]+", card.question.lower()))
            for card in self.flashcards
        ]

        if len(set(normalized_questions)) != 5:
            raise ValueError("Duplicate flashcard questions detected")

        return self


def generate_flashcards(relevant_chunks, model, topic):

    if not relevant_chunks:
        raise ValueError("No relevant PDF content found.")

    source_map = {}
    context_parts = []

    # Prepare retrieved PDF content with clean source IDs.
    for i, chunk in enumerate(relevant_chunks, start=1):

        source_id = f"S{i}"

        source_map[source_id] = {
            "filename": chunk["filename"],
            "page": chunk["page"],
            "text": chunk["text"]
        }

        context_parts.append(
            f"""
[{source_id}]
{chunk["text"]}
"""
        )

    context = "\n".join(context_parts)
    allowed_ids = ", ".join(source_map.keys())

    prompt = f"""
You are a reliable study flashcard generator.

Generate exactly FIVE question-and-answer flashcards
about the requested topic using ONLY the provided PDF content.

REQUESTED TOPIC:
{topic}

ALLOWED SOURCE IDs:
{allowed_ids}

RULES:

1. Return one JSON object with a top-level "flashcards" array of exactly 5 objects.
2. Every flashcard must include these exact fields ONLY:
   - question (string: short, clear study question)
   - answer (string: concise, accurate answer based only on the notes)
   - source_id (string: one of {allowed_ids})
3. Do NOT generate source_pdf or page. Python will assign them.
4. Stay focused on the REQUESTED TOPIC ({topic}).
5. Cover 5 different facts or concepts. Do not repeat questions.
6. Use ONLY information explicitly stated in the PDF content. Do NOT invent facts or use outside knowledge.
7. Keep each answer short and easy to memorize (1–2 sentences).
8. Do NOT copy the placeholder example below. Return valid JSON only.

EXAMPLE OUTPUT FORMAT (placeholders only — replace with real content from the PDF):
{{
  "flashcards": [
    {{
      "question": "Short study question about {topic}?",
      "answer": "Concise answer taken only from the matching source chunk.",
      "source_id": "S1"
    }}
  ]
}}

PDF CONTENT:

{context}
"""

    last_error = None
    temperatures = [0.1, 0.3, 0.5]

    for attempt in range(3):

        current_prompt = prompt

        if last_error is not None:
            current_prompt += f"""

Your previous response failed validation.

VALIDATION ERROR:
{last_error}

Generate 5 completely corrected flashcards.

Check carefully:
- Top-level "flashcards" array with exactly 5 objects.
- 5 unique, non-empty questions and answers.
- Use source_id from: {allowed_ids} (do NOT generate source_pdf or page).
- Return valid JSON only.
"""

        try:

            response = requests.post(
                OLLAMA_URL,
                json={
                    "model": model,
                    "messages": [
                        {
                            "role": "user",
                            "content": current_prompt
                        }
                    ],
                    "format": FlashcardDraftResponse.model_json_schema(),
                    "stream": False,
                    "options": {
                        "temperature": temperatures[attempt]
                    }
                },
                timeout=240
            )

            response.raise_for_status()

            raw_response = response.json()["message"]["content"]

            print("\n--- RAW OLLAMA RESPONSE ---")
            print(raw_response)
            print("--- END RAW RESPONSE ---\n")

            data = json.loads(raw_response)

            if not isinstance(data, dict):
                raise ValueError("Response must be a JSON object.")

            if "flashcards" not in data:
                raise ValueError("Missing flashcards list.")

            # Validate model-generated fields.
            draft = FlashcardDraftResponse.model_validate(data)

            final_flashcards = []

            # Verify source IDs and assign citations in Python.
            for card in draft.flashcards:

                source = resolve_source(
                    card.source_id,
                    card.question,
                    card.answer,
                    source_map
                )

                final_card = card.model_dump(exclude={"source_id"})
                final_card["source_pdf"] = source["filename"]
                final_card["page"] = source["page"]

                final_flashcards.append(final_card)

            # Validate final flashcards, including citations.
            flashcards = FlashcardResponse.model_validate({
                "flashcards": final_flashcards
            })

            print("Flashcards generated and validated successfully!")

            return flashcards

        except (
            json.JSONDecodeError,
            ValidationError,
            ValueError,
            KeyError,
            TypeError
        ) as error:

            last_error = str(error)

            print(
                f"\nFlashcard generation attempt {attempt + 1} failed:"
            )
            print(last_error)

        except requests.RequestException as error:

            raise RuntimeError(
                f"Ollama request failed: {error}"
            ) from error

    raise ValueError(
        f"Flashcard generation failed after 3 attempts: {last_error}"
    )
