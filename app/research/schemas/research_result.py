
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl


class SearchRequest(BaseModel):
    """Provider-independent search parameters."""

    query: str = Field(min_length=1, max_length=1000)
    max_results: int = Field(default=5, ge=1, le=20)

    search_depth: Literal["basic", "advanced"] = "basic"
    topic: Literal["general", "news"] = "general"

    include_domains: list[str] = Field(default_factory=list)
    exclude_domains: list[str] = Field(default_factory=list)

    time_range: Literal[
        "day", "week", "month", "year"
    ] | None = None


class ResearchSource(BaseModel):
    """A normalized source discovered by a provider."""

    model_config = ConfigDict(extra="ignore")

    title: str
    url: HttpUrl
    content: str | None = None
    published_at: str | None = None

    retrieved_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    provider: str
    source_type: str = "web_search"
    score: float | None = None


class ResearchResult(BaseModel):
    """Common search response consumed by the application."""

    query: str
    provider: str
    sources: list[ResearchSource] = Field(default_factory=list)
    answer: str | None = None

    retrieved_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
