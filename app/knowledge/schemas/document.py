from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl


class Document(BaseModel):
    """Normalized document extracted from an external source."""

    id: str
    title: str
    content: str

    source_url: HttpUrl | None = None
    source_type: Literal["web", "file"] = "web"
    provider: str | None = None

    published_at: str | None = None
    retrieved_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    content_hash: str


class DocumentChunk(BaseModel):
    """A small piece of a document prepared for embedding."""

    id: str
    document_id: str

    content: str
    chunk_index: int

    metadata: dict = Field(default_factory=dict)

class VectorSearchResult(BaseModel):
    """A retrieved document chunk and its vector distance."""

    chunk: DocumentChunk
    distance: float
