from typing import Protocol

from app.knowledge.schemas.knowledge import (
    KnowledgeRequest,
    KnowledgeResult,
)


class KnowledgeProvider(Protocol):
    """
    Common contract for local and online knowledge providers.

    Implementations are responsible for translating their
    underlying retrieval systems into normalized knowledge results.
    """

    async def retrieve(
        self,
        request: KnowledgeRequest,
    ) -> KnowledgeResult:
        ...
