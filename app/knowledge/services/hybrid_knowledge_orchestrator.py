import asyncio
import logging

from app.knowledge.interfaces.knowledge_provider import KnowledgeProvider
from app.knowledge.schemas.knowledge import (
    KnowledgeEvidence,
    KnowledgeRequest,
    KnowledgeResult,
)

logger = logging.getLogger(__name__)


class HybridRetrievalError(Exception):
    """Raised when all knowledge providers fail."""


class HybridKnowledgeOrchestrator:
    """
    Coordinate local and online knowledge retrieval.

    Provider failures are isolated: one successful provider is
    sufficient to return a result.
    """

    def __init__(
        self,
        local_provider: KnowledgeProvider,
        online_provider: KnowledgeProvider,
    ) -> None:
        self._local_provider = local_provider
        self._online_provider = online_provider

    async def retrieve(
        self,
        request: KnowledgeRequest,
    ) -> KnowledgeResult:
        results = await asyncio.gather(
            self._local_provider.retrieve(request),
            self._online_provider.retrieve(request),
            return_exceptions=True,
        )

        successful_results: list[KnowledgeResult] = []

        for provider_name, result in zip(
            ("local", "online"),
            results,
        ):
            if isinstance(result, Exception):
                logger.warning(
                    "%s knowledge retrieval failed: %s",
                    provider_name,
                    result,
                )
                continue

            successful_results.append(result)

        if not successful_results:
            raise HybridRetrievalError(
                "All knowledge providers failed"
            )

        merged_evidence = self._merge_evidence(
            successful_results
        )

        return KnowledgeResult(
            query=request.query,
            provider="hybrid",
            evidence=merged_evidence,
        )

    @staticmethod
    def _merge_evidence(
        results: list[KnowledgeResult],
    ) -> list[KnowledgeEvidence]:
        """
        Merge evidence while removing duplicate content.

        Different chunks from the same URL are preserved because
        they may contain different information.

        Local evidence is processed first, so it wins when two
        providers return exactly the same normalized content.
        """
        merged: list[KnowledgeEvidence] = []
        seen: set[str] = set()

        for result in results:
            for evidence in result.evidence:
                normalized_content = " ".join(
                    evidence.content.lower().split()
                )

                if normalized_content:
                    deduplication_key = (
                        f"content:{normalized_content}"
                    )
                elif evidence.source_url:
                    deduplication_key = (
                        f"url:{str(evidence.source_url).rstrip('/').lower()}"
                    )
                else:
                    deduplication_key = f"id:{evidence.id}"

                if deduplication_key in seen:
                    continue

                seen.add(deduplication_key)
                merged.append(evidence)

        return merged
