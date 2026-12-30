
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

from src.schemas import QuizResponse


OLLAMA_URL = "http://localhost:11434/api/chat"


STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do",
    "does", "for", "from", "how", "in", "is", "it", "of", "on", "or",
    "that", "the", "this", "to", "use", "used", "what", "when", "where",
    "which", "while", "who", "why", "with",
}


# Intermediate schema: fields that Ollama must generate.
# Source filename, page, and exact correct_answer string are assigned by Python.
class QuizDraftQuestion(BaseModel):
    question: str = Field(min_length=5)
    concept: str = Field(min_length=2)
    options: list[str] = Field(min_length=4, max_length=4)
    correct_option_index: int = Field(ge=0, le=3)
    explanation: str = Field(min_length=5)
    source_id: str = Field(min_length=2)

    @field_validator("options")
    @classmethod
    def validate_options(cls, value):
        cleaned = [option.strip() for option in value]

        if any(not option for option in cleaned):
            raise ValueError("Options cannot be empty")

        normalized = [option.casefold() for option in cleaned]

        if len(set(normalized)) != 4:
            raise ValueError("All four options must be unique")

        return cleaned

    @field_validator("source_id")
    @classmethod
    def normalize_source_id(cls, value):
        match = re.search(r"S\d+", value.strip().upper())

        if not match:
            raise ValueError(f"Invalid source_id format: {value}")

        return match.group(0)


class QuizDraftResponse(BaseModel):
    questions: list[QuizDraftQuestion] = Field(
        min_length=5,
        max_length=5
    )

    @model_validator(mode="after")
    def validate_quiz(self):
        concepts = {
            q.concept.strip().casefold()
            for q in self.questions
        }

        if len(concepts) < 4:
            raise ValueError(
                "Quiz must cover at least four different concepts"
            )

        normalized_questions = [
            " ".join(re.findall(
                r"[a-z0-9]+",
                q.question.lower()
            ))
            for q in self.questions
        ]

        if len(set(normalized_questions)) != 5:
            raise ValueError("Duplicate questions detected")

        return self


def extract_terms(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {word for word in words if word not in STOP_WORDS}


def resolve_source(source_id, question_text, explanation_text, source_map):
    """
    Validate the model-selected source_id and return the best-matching PDF chunk metadata.
    Uses rare-word-weighted overlap so generic terms don't override the true source page.
    """
    if source_id not in source_map:
        allowed = ", ".join(source_map.keys())
        raise ValueError(
            f"Invalid source_id '{source_id}'. Allowed values: {allowed}"
        )

    qa_terms = extract_terms(f"{question_text} {explanation_text}")

    if not qa_terms:
        return source_map[source_id]

    chunk_terms_map = {
        sid: extract_terms(source["text"])
        for sid, source in source_map.items()
    }

    # Count how many retrieved chunks contain each term (down-weight common words).
    doc_freq = {}
    for terms in chunk_terms_map.values():
        for term in terms:
            doc_freq[term] = doc_freq.get(term, 0) + 1

    scores = {}
    for sid, terms in chunk_terms_map.items():
        matched = qa_terms & terms
        scores[sid] = sum(1 / doc_freq[term] for term in matched)

    best_score = max(scores.values())

    if best_score == 0:
        raise ValueError(
            f"Question is not supported by the retrieved PDF chunks: {question_text}"
        )

    # Keep the model's choice if it ties for the best score.
    if scores[source_id] == best_score:
        return source_map[source_id]

    best_sid = max(scores, key=scores.get)
    return source_map[best_sid]


def generate_quiz(relevant_chunks, model, topic):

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
You are a reliable educational quiz generator.

Generate exactly FIVE multiple-choice questions
about the requested topic using ONLY the provided PDF content.

REQUESTED TOPIC:
{topic}

ALLOWED SOURCE IDs:
{allowed_ids}

RULES:

1. Return one JSON object with a top-level "questions" array of exactly 5 objects.
2. Every question must include these exact fields ONLY:
   - question (string)
   - concept (string: short, specific concept label)
   - options (array of exactly 4 distinct strings)
   - correct_option_index (integer: 0, 1, 2, or 3)
   - explanation (string: short explanation based only on the notes)
   - source_id (string: one of {allowed_ids})
3. Do NOT generate correct_answer, source_pdf, page, or evidence_quote.
4. Stay strictly on the REQUESTED TOPIC ({topic}). Do NOT ask about unrelated sections or topics even if they appear in the same chunk.
5. Cover at least 4 genuinely different concepts within {topic}. Do not repeat questions.
6. Use different question styles where possible (definition, understanding, application, code interpretation, comparison).
7. Every question, correct option, and explanation must be directly supported by the PDF content. Do NOT invent facts or use outside knowledge.
8. Only ONE option may be correct. The other 3 options must be clearly incorrect (not alternative true descriptions of the same code or concept).
9. correct_option_index must point to the single correct option (0 = first, 1 = second, 2 = third, 3 = fourth).
10. Do NOT copy the placeholder example below. Return valid JSON only.

EXAMPLE OUTPUT FORMAT (placeholders only — replace with real content from the PDF):
{{
  "questions": [
    {{
      "question": "Question text directly about {topic}?",
      "concept": "Specific Concept",
      "options": ["Option A", "Option B", "Option C", "Option D"],
      "correct_option_index": 0,
      "explanation": "Short explanation based only on the matching source chunk.",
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

Generate a completely corrected quiz.

Check carefully:
- Top-level "questions" array with exactly 5 objects.
- At least 4 different concepts and no duplicate questions.
- 4 unique non-empty options per question.
- Provide correct_option_index as an integer from 0 to 3 (do NOT generate correct_answer).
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

                    # Use the intermediate schema, not QuizResponse.
                    "format": QuizDraftResponse.model_json_schema(),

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

            quiz_data = json.loads(raw_response)

            if not isinstance(quiz_data, dict):
                raise ValueError("Response must be a JSON object.")

            if "questions" not in quiz_data:
                raise ValueError("Missing questions list.")

            # Validate model-generated fields.
            draft = QuizDraftResponse.model_validate(quiz_data)

            final_questions = []

            # Verify source IDs and assign exact answer + citations in Python.
            for question in draft.questions:

                source = resolve_source(
                    question.source_id,
                    question.question,
                    question.explanation,
                    source_map
                )

                final_question = question.model_dump(
                    exclude={
                        "source_id",
                        "correct_option_index"
                    }
                )

                # Convert the selected option index into exact option text.
                final_question["correct_answer"] = question.options[
                    question.correct_option_index
                ]
                final_question["source_pdf"] = source["filename"]
                final_question["page"] = source["page"]

                final_questions.append(final_question)

            # Validate the final quiz, including citations.
            quiz = QuizResponse.model_validate({
                "questions": final_questions
            })

            print("Quiz generated and validated successfully!")

            return quiz

        except (
            json.JSONDecodeError,
            ValidationError,
            ValueError,
            KeyError,
            TypeError
        ) as error:

            last_error = str(error)

            print(
                f"\nQuiz generation attempt {attempt + 1} failed:"
            )
            print(last_error)

        except requests.RequestException as error:

            raise RuntimeError(
                f"Ollama request failed: {error}"
            ) from error

    raise ValueError(
        f"Quiz generation failed after 3 attempts: {last_error}"
    )
