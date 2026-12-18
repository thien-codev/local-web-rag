from datetime import datetime, timezone

from pydantic import BaseModel, Field

from app.knowledge.schemas.knowledge import (
    ContextSource,
    KnowledgeContext,
)


class AnswerRequest(BaseModel):
    """Input required to generate a grounded answer."""

    query: str = Field(min_length=1, max_length=1000)
    context: KnowledgeContext


class GeneratedAnswer(BaseModel):
    """Structured response from an answer generator."""

    query: str
    answer: str

    citations: list[ContextSource] = Field(default_factory=list)

    provider: str
    model: str

    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    generated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
