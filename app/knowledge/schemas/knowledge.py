from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl


class KnowledgeRequest(BaseModel):
    """Provider-independent knowledge retrieval request."""

    query: str = Field(min_length=1, max_length=1000)
    max_results: int = Field(default=5, ge=1, le=20)


class KnowledgeEvidence(BaseModel):
    """Normalized evidence retrieved from a knowledge source."""

    id: str
    title: str | None = None
    content: str

    source_url: HttpUrl | None = None
    source_type: Literal["web", "file"] = "web"

    provider: str

    document_id: str | None = None
    chunk_id: str | None = None

    published_at: str | None = None

    retrieved_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    score: float | None = None
    score_type: Literal[
        "distance",
        "provider_score",
    ] | None = None


class KnowledgeResult(BaseModel):
    """Normalized response from a knowledge provider."""

    query: str
    provider: str
    evidence: list[KnowledgeEvidence] = Field(default_factory=list)

    retrieved_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class ContextSource(BaseModel):
    """Citation metadata for evidence included in an LLM context."""

    citation_id: str
    evidence_id: str
    title: str | None = None
    source_url: HttpUrl | None = None
    provider: str
    score: float | None = None
    score_type: Literal[
        "distance",
        "provider_score",
    ] | None = None


class KnowledgeContext(BaseModel):
    """Prepared evidence context for answer generation."""

    query: str
    context_text: str

    sources: list[ContextSource] = Field(default_factory=list)

    estimated_tokens: int = 0
    included_evidence_count: int = 0
    omitted_evidence_count: int = 0
