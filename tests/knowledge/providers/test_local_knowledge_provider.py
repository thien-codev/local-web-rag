import pytest
from unittest.mock import AsyncMock, Mock

from app.knowledge.providers.local_knowledge_provider import (
    LocalKnowledgeProvider,
)
from app.knowledge.schemas.document import (
    DocumentChunk,
    VectorSearchResult,
)
from app.knowledge.schemas.knowledge import KnowledgeRequest


@pytest.fixture
def embedding_provider():
    provider = Mock()
    provider.embed_query = AsyncMock(
        return_value=[0.1, 0.2, 0.3]
    )
    return provider


@pytest.fixture
def vector_store():
    store = Mock()
    store.search.return_value = [
        VectorSearchResult(
            chunk=DocumentChunk(
                id="chunk-001",
                document_id="document-001",
                content="Python lists are mutable sequences.",
                chunk_index=0,
                metadata={
                    "title": "Python Lists",
                    "source_url": "https://docs.python.org/3/tutorial/introduction.html",
                    "source_type": "web",
                    "published_at": None,
                },
            ),
            distance=0.18,
        )
    ]
    return store


@pytest.fixture
def provider(embedding_provider, vector_store):
    return LocalKnowledgeProvider(
        embedding_provider=embedding_provider,
        vector_store=vector_store,
    )


@pytest.mark.asyncio
async def test_retrieve_returns_normalized_evidence(
    provider,
    embedding_provider,
    vector_store,
):
    request = KnowledgeRequest(
        query="How do Python lists work?",
        max_results=5,
    )

    result = await provider.retrieve(request)

    embedding_provider.embed_query.assert_awaited_once_with(
        "How do Python lists work?"
    )

    vector_store.search.assert_called_once_with(
        query_embedding=[0.1, 0.2, 0.3],
        limit=5,
    )

    assert result.provider == "local_chroma"
    assert result.query == "How do Python lists work?"
    assert len(result.evidence) == 1

    evidence = result.evidence[0]

    assert evidence.id == "chunk-001"
    assert evidence.chunk_id == "chunk-001"
    assert evidence.document_id == "document-001"
    assert evidence.title == "Python Lists"
    assert evidence.content == "Python lists are mutable sequences."
    assert str(evidence.source_url).startswith("https://docs.python.org/")
    assert evidence.provider == "local_chroma"
    assert evidence.score == 0.18
    assert evidence.score_type == "distance"


@pytest.mark.asyncio
async def test_retrieve_returns_empty_evidence_when_nothing_matches(
    provider,
    vector_store,
):
    vector_store.search.return_value = []

    result = await provider.retrieve(
        KnowledgeRequest(query="Unknown topic")
    )

    assert result.evidence == []
    assert result.provider == "local_chroma"


@pytest.mark.asyncio
async def test_retrieve_preserves_file_source_type(
    provider,
    vector_store,
):
    vector_store.search.return_value = [
        VectorSearchResult(
            chunk=DocumentChunk(
                id="chunk-file-001",
                document_id="document-file-001",
                content="Internal project documentation.",
                chunk_index=0,
                metadata={"source_type": "file"},
            ),
            distance=0.12,
        )
    ]

    result = await provider.retrieve(
        KnowledgeRequest(query="Project documentation")
    )

    assert result.evidence[0].source_type == "file"


@pytest.mark.asyncio
async def test_retrieve_propagates_embedding_errors(
    embedding_provider,
    vector_store,
):
    embedding_provider.embed_query.side_effect = RuntimeError(
        "Ollama unavailable"
    )

    provider = LocalKnowledgeProvider(
        embedding_provider=embedding_provider,
        vector_store=vector_store,
    )

    with pytest.raises(RuntimeError, match="Ollama unavailable"):
        await provider.retrieve(
            KnowledgeRequest(query="Test query")
        )

    vector_store.search.assert_not_called()
