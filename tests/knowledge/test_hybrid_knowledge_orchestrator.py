import asyncio
import time
from unittest.mock import AsyncMock

import pytest

from app.knowledge.schemas.knowledge import (
    KnowledgeEvidence,
    KnowledgeRequest,
    KnowledgeResult,
)
from app.knowledge.services.hybrid_knowledge_orchestrator import (
    HybridKnowledgeOrchestrator,
    HybridRetrievalError,
)


@pytest.fixture
def local_provider():
    provider = AsyncMock()

    provider.retrieve.return_value = KnowledgeResult(
        query="Python lists",
        provider="local_chroma",
        evidence=[
            KnowledgeEvidence(
                id="local-001",
                title="Python Lists",
                content="Lists are mutable sequences.",
                source_url="https://docs.python.org/3/tutorial/datastructures.html",
                provider="local_chroma",
                score=0.15,
                score_type="distance",
            ),
            KnowledgeEvidence(
                id="local-002",
                title="Python Tuples",
                content="Tuples are immutable sequences.",
                provider="local_chroma",
            ),
        ],
    )

    return provider


@pytest.fixture
def online_provider():
    provider = AsyncMock()

    provider.retrieve.return_value = KnowledgeResult(
        query="Python lists",
        provider="tavily",
        evidence=[
            KnowledgeEvidence(
                id="online-001",
                title="Python Data Structures",
                content="Python lists are mutable.",
                source_url="https://docs.python.org/3/tutorial/datastructures.html",
                provider="tavily",
                score=0.92,
                score_type="provider_score",
            ),
            KnowledgeEvidence(
                id="online-002",
                title="Python Tutorial",
                content="Python tutorial content.",
                source_url="https://example.com/python",
                provider="tavily",
            ),
        ],
    )

    return provider


@pytest.fixture
def orchestrator(local_provider, online_provider):
    return HybridKnowledgeOrchestrator(
        local_provider=local_provider,
        online_provider=online_provider,
    )


@pytest.mark.asyncio
async def test_retrieve_merges_local_and_online_evidence(orchestrator):
    result = await orchestrator.retrieve(
        KnowledgeRequest(query="Python lists")
    )

    assert result.provider == "hybrid"
    assert len(result.evidence) == 4

    providers = {item.provider for item in result.evidence}

    assert providers == {"local_chroma", "tavily"}


@pytest.mark.asyncio
async def test_preserves_different_chunks_from_same_url(orchestrator):
    result = await orchestrator.retrieve(
        KnowledgeRequest(query="Python lists")
    )

    same_url_evidence = [
        item
        for item in result.evidence
        if item.source_url
        and str(item.source_url)
        == "https://docs.python.org/3/tutorial/datastructures.html"
    ]

    assert len(same_url_evidence) == 2
    assert len({item.content for item in same_url_evidence}) == 2


@pytest.mark.asyncio
async def test_removes_exact_duplicate_content(
    local_provider,
    online_provider,
):
    online_provider.retrieve.return_value.evidence.append(
        KnowledgeEvidence(
            id="online-duplicate",
            title="Duplicate Python Lists",
            content="  LISTS are mutable   sequences. ",
            provider="tavily",
        )
    )

    orchestrator = HybridKnowledgeOrchestrator(
        local_provider,
        online_provider,
    )

    result = await orchestrator.retrieve(
        KnowledgeRequest(query="Python lists")
    )

    normalized_contents = [
        " ".join(item.content.lower().split())
        for item in result.evidence
    ]

    assert len(normalized_contents) == len(set(normalized_contents))


@pytest.mark.asyncio
async def test_prefers_local_evidence_for_exact_duplicates(
    local_provider,
    online_provider,
):
    online_provider.retrieve.return_value.evidence.append(
        KnowledgeEvidence(
            id="online-duplicate",
            title="Python Lists",
            content="Lists are mutable sequences.",
            provider="tavily",
            score=0.99,
            score_type="provider_score",
        )
    )

    orchestrator = HybridKnowledgeOrchestrator(
        local_provider,
        online_provider,
    )

    result = await orchestrator.retrieve(
        KnowledgeRequest(query="Python lists")
    )

    matching = [
        item
        for item in result.evidence
        if " ".join(item.content.lower().split())
        == "lists are mutable sequences."
    ]

    assert len(matching) == 1
    assert matching[0].provider == "local_chroma"


@pytest.mark.asyncio
async def test_preserves_original_scores(orchestrator):
    result = await orchestrator.retrieve(
        KnowledgeRequest(query="Python lists")
    )

    local = next(
        item for item in result.evidence
        if item.id == "local-001"
    )

    online = next(
        item for item in result.evidence
        if item.id == "online-001"
    )

    assert local.score == 0.15
    assert local.score_type == "distance"

    assert online.score == 0.92
    assert online.score_type == "provider_score"


@pytest.mark.asyncio
async def test_returns_local_evidence_when_online_fails(
    local_provider,
    online_provider,
):
    online_provider.retrieve.side_effect = RuntimeError(
        "Internet unavailable"
    )

    orchestrator = HybridKnowledgeOrchestrator(
        local_provider,
        online_provider,
    )

    result = await orchestrator.retrieve(
        KnowledgeRequest(query="Python lists")
    )

    assert result.provider == "hybrid"
    assert len(result.evidence) == 2
    assert all(
        item.provider == "local_chroma"
        for item in result.evidence
    )


@pytest.mark.asyncio
async def test_returns_online_evidence_when_local_fails(
    local_provider,
    online_provider,
):
    local_provider.retrieve.side_effect = RuntimeError(
        "ChromaDB unavailable"
    )

    orchestrator = HybridKnowledgeOrchestrator(
        local_provider,
        online_provider,
    )

    result = await orchestrator.retrieve(
        KnowledgeRequest(query="Python lists")
    )

    assert result.provider == "hybrid"
    assert len(result.evidence) == 2
    assert all(
        item.provider == "tavily"
        for item in result.evidence
    )


@pytest.mark.asyncio
async def test_raises_when_all_providers_fail(
    local_provider,
    online_provider,
):
    local_provider.retrieve.side_effect = RuntimeError(
        "ChromaDB unavailable"
    )
    online_provider.retrieve.side_effect = RuntimeError(
        "Tavily unavailable"
    )

    orchestrator = HybridKnowledgeOrchestrator(
        local_provider,
        online_provider,
    )

    with pytest.raises(HybridRetrievalError):
        await orchestrator.retrieve(
            KnowledgeRequest(query="Python lists")
        )


@pytest.mark.asyncio
async def test_providers_run_concurrently():
    async def delayed_retrieve(request):
        await asyncio.sleep(0.1)

        return KnowledgeResult(
            query=request.query,
            provider="mock",
            evidence=[],
        )

    local = AsyncMock()
    local.retrieve.side_effect = delayed_retrieve

    online = AsyncMock()
    online.retrieve.side_effect = delayed_retrieve

    orchestrator = HybridKnowledgeOrchestrator(
        local,
        online,
    )

    started = time.perf_counter()

    await orchestrator.retrieve(
        KnowledgeRequest(query="Python lists")
    )

    elapsed = time.perf_counter() - started

    assert elapsed < 0.18
