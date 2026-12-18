
from app.research.interfaces.exceptions import SearchProviderError
import asyncio
import logging
import os
from typing import Any

from tavily import TavilyClient

from app.research.interfaces.search_provider import SearchProvider
from app.research.schemas.research_result import (
    ResearchResult,
    ResearchSource,
    SearchRequest,
)

logger = logging.getLogger(__name__)


class SearchProviderError(Exception):
    """Raised when a search provider cannot complete a request."""


class TavilyProvider(SearchProvider):

    def __init__(
        self,
        api_key: str | None = None,
        client: Any | None = None,
    ):
        resolved_api_key = api_key or os.getenv("TAVILY_API_KEY")

        if client is None and not resolved_api_key:
            raise ValueError("TAVILY_API_KEY is not configured")

        self._client = client or TavilyClient(
            api_key=resolved_api_key
        )

    async def search(
        self,
        request: SearchRequest,
    ) -> ResearchResult:

        params = {
            "query": request.query,
            "max_results": request.max_results,
            "search_depth": request.search_depth,
            "topic": request.topic,
        }

        if request.include_domains:
            params["include_domains"] = request.include_domains

        if request.exclude_domains:
            params["exclude_domains"] = request.exclude_domains

        if request.time_range:
            params["time_range"] = request.time_range

        try:
            response = await asyncio.to_thread(
                self._client.search,
                **params,
            )

        except Exception as exc:
            logger.exception("Tavily search failed")
            raise SearchProviderError(
                "Unable to complete Tavily search"
            ) from exc

        sources = []

        for item in response.get("results", []):
            try:
                sources.append(
                    ResearchSource(
                        title=item.get("title") or item["url"],
                        url=item["url"],
                        content=item.get("content"),
                        published_at=item.get("published_date"),
                        provider="tavily",
                        score=item.get("score"),
                    )
                )
            except (KeyError, ValueError):
                logger.warning(
                    "Skipping invalid Tavily search result"
                )

        return ResearchResult(
            query=request.query,
            provider="tavily",
            sources=sources,
            answer=response.get("answer"),
        )
