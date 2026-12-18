import pytest

from app.knowledge.chunkers.recursive_text_chunker import (
    RecursiveTextChunker,
)
from app.knowledge.schemas.document import Document


@pytest.fixture
def document():
    content = " ".join(
        f"This is sentence number {i} with some additional words."
        for i in range(1, 31)
    )

    return Document(
        id="document-001",
        title="Test Document",
        content=content,
        source_url="https://example.com/article",
        source_type="web",
        provider="tavily",
        published_at="2026-11-01",
        content_hash="test-content-hash",
    )


def test_chunk_returns_multiple_chunks(document):
    chunker = RecursiveTextChunker(
        chunk_size=50,
        chunk_overlap=10,
        min_chunk_size=5,
    )

    chunks = chunker.chunk(document)

    assert len(chunks) > 1


def test_chunk_does_not_exceed_maximum_size(document):
    chunk_size = 50

    chunker = RecursiveTextChunker(
        chunk_size=chunk_size,
        chunk_overlap=10,
        min_chunk_size=5,
    )

    chunks = chunker.chunk(document)

    assert all(
        len(chunk.content.split()) <= chunk_size
        for chunk in chunks
    )


def test_chunk_preserves_document_metadata(document):
    chunker = RecursiveTextChunker(
        chunk_size=50,
        chunk_overlap=10,
        min_chunk_size=5,
    )

    chunks = chunker.chunk(document)

    assert len(chunks) > 0

    metadata = chunks[0].metadata

    assert metadata["title"] == document.title
    assert metadata["source_url"] == str(document.source_url)
    assert metadata["source_type"] == document.source_type
    assert metadata["provider"] == document.provider
    assert metadata["published_at"] == document.published_at
    assert metadata["content_hash"] == document.content_hash


def test_chunk_ids_are_deterministic(document):
    chunker = RecursiveTextChunker(
        chunk_size=50,
        chunk_overlap=10,
        min_chunk_size=5,
    )

    first_result = chunker.chunk(document)
    second_result = chunker.chunk(document)

    assert [chunk.id for chunk in first_result] == [
        chunk.id for chunk in second_result
    ]


def test_chunk_returns_empty_list_for_empty_content(document):
    document.content = "   \n  "

    chunker = RecursiveTextChunker()

    assert chunker.chunk(document) == []


def test_chunks_preserve_overlap(document):
    chunker = RecursiveTextChunker(
        chunk_size=50,
        chunk_overlap=10,
        min_chunk_size=5,
    )

    chunks = chunker.chunk(document)

    assert len(chunks) > 1

    first_words = chunks[0].content.split()
    second_words = chunks[1].content.split()

    overlap = first_words[-10:]

    assert second_words[:10] == overlap


def test_chunk_indices_are_sequential(document):
    chunker = RecursiveTextChunker(
        chunk_size=50,
        chunk_overlap=10,
        min_chunk_size=5,
    )

    chunks = chunker.chunk(document)

    assert [chunk.chunk_index for chunk in chunks] == list(
        range(len(chunks))
    )


def test_chunker_rejects_invalid_chunk_size():
    with pytest.raises(ValueError):
        RecursiveTextChunker(chunk_size=0)


def test_chunker_rejects_overlap_larger_than_or_equal_to_chunk_size():
    with pytest.raises(ValueError):
        RecursiveTextChunker(
            chunk_size=100,
            chunk_overlap=100,
        )


def test_chunker_rejects_negative_overlap():
    with pytest.raises(ValueError):
        RecursiveTextChunker(
            chunk_size=100,
            chunk_overlap=-1,
        )

def test_chunk_preserves_short_final_chunk(document):
    document.content = " ".join(f"word{i}" for i in range(12))

    chunker = RecursiveTextChunker(
        chunk_size=10,
        chunk_overlap=0,
        min_chunk_size=5,
    )

    chunks = chunker.chunk(document)

    assert len(chunks) == 2
    assert len(chunks[0].content.split()) == 10
    assert len(chunks[1].content.split()) == 2
    assert [chunk.chunk_index for chunk in chunks] == [0, 1]
