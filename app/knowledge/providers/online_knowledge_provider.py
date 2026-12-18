import asyncio
import hashlib
import logging
from typing import Literal

from app.knowledge.interfaces.document_loader import DocumentLoader
from app.knowledge.interfaces.knowledge_provider import KnowledgeProvider
from app.knowledge.schemas.knowledge import (
    KnowledgeEvidence,
    KnowledgeRequest,
    KnowledgeResult,
)
from app.research.interfaces.search_provider import SearchProvider
from app.research.schemas.research_result import SearchRequest

logger = logging.getLogger(__name__)


class OnlineKnowledgeProvider(KnowledgeProvider):
    """Retrieve normalized evidence from online search providers."""

    def __init__(
        self,
        search_provider: SearchProvider,
        document_loader: DocumentLoader | None = None,
        extraction_mode: Literal[
            "search_only",
            "search_and_extract",
        ] = "search_only",
        max_extractions: int = 3,
    ) -> None:
        if max_extractions < 0:
            raise ValueError("max_extractions cannot be negative")

        if extraction_mode == "search_and_extract" and document_loader is None:
            raise ValueError(
                "document_loader is required for search_and_extract mode"
            )

        self._search_provider = search_provider
        self._document_loader = document_loader
        self._extraction_mode = extraction_mode
        self._max_extractions = max_extractions

    async def retrieve(
        self,
        request: KnowledgeRequest,
    ) -> KnowledgeResult:
        search_result = await self._search_provider.search(
            SearchRequest(
                query=request.query,
                max_results=request.max_results,
            )
        )

        evidence = []

        if self._extraction_mode == "search_and_extract":
            evidence = await self._extract_sources(
                search_result.sources
            )

        extracted_urls = {
            str(item.source_url)
            for item in evidence
            if item.source_url is not None
        }

        for source in search_result.sources:
            if str(source.url) in extracted_urls:
                continue

            evidence.append(
                KnowledgeEvidence(
                    id=self._create_evidence_id(
                        str(source.url)
                    ),
                    title=source.title,
                    content=source.content or "",
                    source_url=source.url,
                    source_type="web",
                    provider=source.provider,
                    published_at=source.published_at,
                    retrieved_at=source.retrieved_at,
                    score=source.score,
                    score_type="provider_score",
                )
            )

        return KnowledgeResult(
            query=request.query,
            provider=search_result.provider,
            evidence=evidence,
        )

    async def _extract_sources(
        self,
        sources: list,
    ) -> list[KnowledgeEvidence]:
        selected_sources = sources[:self._max_extractions]

        results = await asyncio.gather(
            *[
                self._extract_source(source)
                for source in selected_sources
            ],
            return_exceptions=True,
        )

        evidence = []

        for result in results:
            if isinstance(result, BaseException):
                logger.warning(
                    "Failed to extract search result: %s",
                    result,
                )
                continue

            if result is not None:
                evidence.append(result)

        return evidence

    async def _extract_source(
        self,
        source,
    ) -> KnowledgeEvidence | None:
        try:
            document = await self._document_loader.load(
                str(source.url)
            )

            return KnowledgeEvidence(
                id=self._create_evidence_id(
                    str(source.url)
                ),
                title=document.title,
                content=document.content,
                source_url=document.source_url,
                source_type="web",
                provider=source.provider,
                published_at=(
                    document.published_at or source.published_at
                ),
                retrieved_at=document.retrieved_at,
                score=source.score,
                score_type="provider_score",
            )

        except Exception:
            logger.exception(
                "Unable to extract source: %s",
                source.url,
            )
            return None

    @staticmethod
    def _create_evidence_id(source_url: str) -> str:
        return hashlib.sha256(
            source_url.encode("utf-8")
        ).hexdigest()
