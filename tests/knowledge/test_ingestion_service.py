import pytest
from unittest.mock import AsyncMock, Mock

from app.knowledge.schemas.document import Document, DocumentChunk
from app.knowledge.services.ingestion_service import (
    IngestionError,
    IngestionService,
)


@pytest.fixture
def document():
    return Document(
        id="document-1",
        title="Test Article",
        content="This is a test article.",
        source_url="https://example.com/article",
        source_type="web",
        provider="web_page_loader",
        content_hash="content-hash-1",
    )


@pytest.fixture
def chunks():
    return [
        DocumentChunk(
            id="chunk-1",
            document_id="document-1",
            content="First chunk",
            chunk_index=0,
        ),
        DocumentChunk(
            id="chunk-2",
            document_id="document-1",
            content="Second chunk",
            chunk_index=1,
        ),
    ]


@pytest.fixture
def dependencies(document, chunks):
    loader = Mock()
    loader.load = AsyncMock(return_value=document)

    chunker = Mock()
    chunker.chunk.return_value = chunks

    embedding_provider = Mock()
    embedding_provider.embed_documents = AsyncMock(
        return_value=[[0.1, 0.2], [0.3, 0.4]]
    )

    vector_store = Mock()

    service = IngestionService(
        loader=loader,
        chunker=chunker,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
    )

    return {
        "service": service,
        "loader": loader,
        "chunker": chunker,
        "embedding_provider": embedding_provider,
        "vector_store": vector_store,
    }


@pytest.mark.asyncio
async def test_ingest_success(dependencies, document, chunks):
    service = dependencies["service"]

    result = await service.ingest("https://example.com/article")

    dependencies["loader"].load.assert_awaited_once_with(
        "https://example.com/article"
    )

    dependencies["chunker"].chunk.assert_called_once_with(document)

    dependencies["embedding_provider"].embed_documents.assert_awaited_once_with(
        ["First chunk", "Second chunk"]
    )

    dependencies["vector_store"].replace_document_chunks.assert_called_once_with(
        document_id="document-1",
        chunks=chunks,
        embeddings=[[0.1, 0.2], [0.3, 0.4]],
    )

    assert result.document_id == "document-1"
    assert result.title == "Test Article"
    assert result.chunks_count == 2
    assert result.content_hash == "content-hash-1"


@pytest.mark.asyncio
async def test_ingest_empty_document(dependencies, document):
    dependencies["chunker"].chunk.return_value = []

    result = await dependencies["service"].ingest(
        "https://example.com/article"
    )

    dependencies["embedding_provider"].embed_documents.assert_not_called()

    dependencies["vector_store"].replace_document_chunks.assert_called_once_with(
        document_id=document.id,
        chunks=[],
        embeddings=[],
    )

    assert result.chunks_count == 0


@pytest.mark.asyncio
async def test_ingest_raises_when_embedding_count_mismatches(dependencies):
    dependencies["embedding_provider"].embed_documents = AsyncMock(
        return_value=[[0.1, 0.2]]
    )

    with pytest.raises(IngestionError):
        await dependencies["service"].ingest(
            "https://example.com/article"
        )

    dependencies["vector_store"].replace_document_chunks.assert_not_called()


@pytest.mark.asyncio
async def test_ingest_does_not_update_vector_store_when_embedding_fails(
    dependencies,
):
    dependencies["embedding_provider"].embed_documents = AsyncMock(
        side_effect=RuntimeError("Ollama is unavailable")
    )

    with pytest.raises(RuntimeError, match="Ollama is unavailable"):
        await dependencies["service"].ingest(
            "https://example.com/article"
        )

    dependencies["vector_store"].replace_document_chunks.assert_not_called()