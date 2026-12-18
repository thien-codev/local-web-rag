from unittest.mock import AsyncMock

import pytest

from app.knowledge.providers.online_knowledge_provider import (
    OnlineKnowledgeProvider,
)
from app.knowledge.schemas.document import Document
from app.knowledge.schemas.knowledge import KnowledgeRequest
from app.research.schemas.research_result import (
    ResearchResult,
    ResearchSource,
)


@pytest.fixture
def search_provider():
    provider = AsyncMock()

    provider.search.return_value = ResearchResult(
        query="Python lists",
        provider="tavily",
        sources=[
            ResearchSource(
                title="Python Lists",
                url="https://docs.python.org/3/tutorial/introduction.html",
                content="A short search snippet.",
                provider="tavily",
                score=0.92,
            ),
            ResearchSource(
                title="Python Data Structures",
                url="https://docs.python.org/3/tutorial/datastructures.html",
                content="Another search snippet.",
                provider="tavily",
                score=0.88,
            ),
        ],
    )

    return provider


@pytest.fixture
def document_loader():
    loader = AsyncMock()

    loader.load.side_effect = [
        Document(
            id="document-001",
            title="Python Lists Full Content",
            content="Full extracted Python documentation.",
            source_url="https://docs.python.org/3/tutorial/introduction.html",
            content_hash="hash-001",
        )
    ]

    return loader


@pytest.mark.asyncio
async def test_search_only_returns_search_evidence(
    search_provider,
):
    provider = OnlineKnowledgeProvider(
        search_provider=search_provider,
    )

    result = await provider.retrieve(
        KnowledgeRequest(
            query="Python lists",
            max_results=2,
        )
    )

    assert result.provider == "tavily"
    assert len(result.evidence) == 2

    assert result.evidence[0].content == "A short search snippet."
    assert result.evidence[0].provider == "tavily"
    assert result.evidence[0].score == 0.92
    assert result.evidence[0].score_type == "provider_score"

    search_provider.search.assert_awaited_once()


@pytest.mark.asyncio
async def test_search_and_extract_uses_full_content(
    search_provider,
    document_loader,
):
    provider = OnlineKnowledgeProvider(
        search_provider=search_provider,
        document_loader=document_loader,
        extraction_mode="search_and_extract",
        max_extractions=1,
    )

    result = await provider.retrieve(
        KnowledgeRequest(
            query="Python lists",
            max_results=2,
        )
    )

    assert len(result.evidence) == 2

    extracted = result.evidence[0]

    assert extracted.title == "Python Lists Full Content"
    assert extracted.content == "Full extracted Python documentation."
    assert extracted.provider == "tavily"
    assert extracted.score == 0.92

    # The second result wasn't extracted, so its snippet is retained.
    assert result.evidence[1].content == "Another search snippet."

    document_loader.load.assert_awaited_once()


@pytest.mark.asyncio
async def test_extraction_failure_falls_back_to_search_snippet(
    search_provider,
    document_loader,
):
    document_loader.load.side_effect = RuntimeError(
        "Page unavailable"
    )

    provider = OnlineKnowledgeProvider(
        search_provider=search_provider,
        document_loader=document_loader,
        extraction_mode="search_and_extract",
        max_extractions=1,
    )

    result = await provider.retrieve(
        KnowledgeRequest(query="Python lists")
    )

    assert len(result.evidence) == 2
    assert result.evidence[0].content == "A short search snippet."
    assert result.evidence[1].content == "Another search snippet."


def test_extract_mode_requires_document_loader(
    search_provider,
):
    with pytest.raises(
        ValueError,
        match="document_loader is required",
    ):
        OnlineKnowledgeProvider(
            search_provider=search_provider,
            extraction_mode="search_and_extract",
        )


def test_max_extractions_must_not_be_negative(
    search_provider,
):
    with pytest.raises(
        ValueError,
        match="max_extractions cannot be negative",
    ):
        OnlineKnowledgeProvider(
            search_provider=search_provider,
            max_extractions=-1,
        )
