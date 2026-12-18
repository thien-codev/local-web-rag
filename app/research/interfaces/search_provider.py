from typing import Protocol

from app.research.schemas.research_result import (
    ResearchResult,
    SearchRequest,
)


class SearchProvider(Protocol):
    """
    Contract for all online search providers.

    Implementations must return normalized ResearchResult objects.
    """

    async def search(
        self,
        request: SearchRequest,
    ) -> ResearchResult:
        ...