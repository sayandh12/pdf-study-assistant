
from pydantic import BaseModel, Field, field_validator, model_validator


class QuizQuestion(BaseModel):
    question: str = Field(min_length=5)
    concept: str = Field(min_length=2)
    options: list[str] = Field(min_length=4, max_length=4)
    correct_answer: str
    explanation: str = Field(min_length=5)
    source_pdf: str
    page: int = Field(gt=0)

    @field_validator("options")
    @classmethod
    def validate_options(cls, value):
        normalized = [option.strip().casefold() for option in value]

        if len(set(normalized)) != 4:
            raise ValueError("All four options must be unique")

        return value

    @field_validator("correct_answer")
    @classmethod
    def validate_correct_answer(cls, value, info):
        options = info.data.get("options", [])

        if value not in options:
            raise ValueError(
                "Correct answer must be one of the four options"
            )

        return value


class QuizResponse(BaseModel):
    questions: list[QuizQuestion] = Field(min_length=5, max_length=5)

    @model_validator(mode="after")
    def validate_concept_diversity(self):
        concepts = {
            question.concept.strip().casefold()
            for question in self.questions
        }

        if len(concepts) < 4:
            raise ValueError(
                "Quiz must cover at least four different concepts"
            )

        return self


class Flashcard(BaseModel):
    question: str = Field(min_length=5)
    answer: str = Field(min_length=2)
    source_pdf: str
    page: int = Field(gt=0)


class FlashcardResponse(BaseModel):
    flashcards: list[Flashcard] = Field(min_length=5, max_length=5)


# --------------------------------------------------
# API Request / Response Schemas
# --------------------------------------------------

class SourceItem(BaseModel):
    filename: str
    page: int = Field(gt=0)


class AskRequest(BaseModel):
    question: str = Field(min_length=1)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty")
        return cleaned


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceItem]


class TopicRequest(BaseModel):
    topic: str = Field(min_length=1)

    @field_validator("topic")
    @classmethod
    def validate_topic(cls, value):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Topic cannot be empty")
        return cleaned


class UploadResponse(BaseModel):
    message: str
    filename: str
    total_chunks: int
