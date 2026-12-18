import pytest
from app.knowledge.schemas.document import DocumentChunk
from app.knowledge.vector_stores.chroma_vector_store import ChromaVectorStore


def make_chunk(
    chunk_id: str = "chunk-001",
    content: str = "ChromaDB stores vector embeddings.",
    metadata: dict | None = None,
) -> DocumentChunk:
    return DocumentChunk(
        id=chunk_id,
        document_id="doc-001",
        content=content,
        chunk_index=0,
        metadata=metadata or {"title": "ChromaDB Introduction"},
    )


def make_store(tmp_path) -> ChromaVectorStore:
    return ChromaVectorStore(
        persistence_path=str(tmp_path / "chroma"),
        collection_name="test_knowledge",
    )


def test_upsert_chunks_inserts_chunks(tmp_path):
    store = make_store(tmp_path)
    chunk = make_chunk()

    store.upsert_chunks([chunk], [[0.1, 0.2, 0.3]])

    assert store.count() == 1


def test_search_returns_matching_chunk(tmp_path):
    store = make_store(tmp_path)
    chunk = make_chunk()

    store.upsert_chunks([chunk], [[0.1, 0.2, 0.3]])

    results = store.search(
        query_embedding=[0.1, 0.2, 0.3],
        limit=5,
    )

    assert len(results) == 1
    assert results[0].chunk.id == chunk.id
    assert results[0].chunk.content == chunk.content
    assert results[0].distance == pytest.approx(0.0, abs=1e-6)


def test_search_returns_empty_when_collection_is_empty(tmp_path):
    store = make_store(tmp_path)

    results = store.search(
        query_embedding=[0.1, 0.2, 0.3],
    )

    assert results == []


def test_upsert_updates_existing_chunk(tmp_path):
    store = make_store(tmp_path)

    original = make_chunk(content="Original content.")
    updated = make_chunk(content="Updated content.")

    store.upsert_chunks([original], [[0.1, 0.2, 0.3]])
    store.upsert_chunks([updated], [[0.3, 0.2, 0.1]])

    assert store.count() == 1

    results = store.search(
        query_embedding=[0.3, 0.2, 0.1],
    )

    assert results[0].chunk.content == "Updated content."


def test_delete_chunks_removes_chunks(tmp_path):
    store = make_store(tmp_path)
    chunk = make_chunk()

    store.upsert_chunks([chunk], [[0.1, 0.2, 0.3]])
    store.delete_chunks([chunk.id])

    assert store.count() == 0


def test_upsert_preserves_nested_metadata(tmp_path):
    store = make_store(tmp_path)

    chunk = make_chunk(
        metadata={
            "title": "ChromaDB",
            "source_info": {
                "author": "Example",
                "tags": ["AI", "RAG"],
            },
        }
    )

    store.upsert_chunks([chunk], [[0.1, 0.2, 0.3]])

    results = store.search([0.1, 0.2, 0.3])

    assert results[0].chunk.metadata == chunk.metadata


def test_upsert_rejects_mismatched_chunk_and_embedding_counts(tmp_path):
    store = make_store(tmp_path)
    chunk = make_chunk()

    try:
        store.upsert_chunks(
            [chunk],
            [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
        )
    except ValueError as error:
        assert "number of chunks" in str(error)
    else:
        raise AssertionError("Expected ValueError")


def test_upsert_rejects_duplicate_chunk_ids(tmp_path):
    store = make_store(tmp_path)

    chunks = [
        make_chunk(chunk_id="duplicate"),
        make_chunk(chunk_id="duplicate"),
    ]

    try:
        store.upsert_chunks(
            chunks,
            [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
        )
    except ValueError as error:
        assert "unique" in str(error)
    else:
        raise AssertionError("Expected ValueError")


def test_upsert_rejects_inconsistent_embedding_dimensions(tmp_path):
    store = make_store(tmp_path)

    chunks = [
        make_chunk(chunk_id="chunk-001"),
        make_chunk(chunk_id="chunk-002"),
    ]

    try:
        store.upsert_chunks(
            chunks,
            [[0.1, 0.2, 0.3], [0.4, 0.5]],
        )
    except ValueError as error:
        assert "dimensions" in str(error)
    else:
        raise AssertionError("Expected ValueError")


def test_upsert_rejects_non_finite_embedding_values(tmp_path):
    store = make_store(tmp_path)

    try:
        store.upsert_chunks(
            [make_chunk()],
            [[0.1, float("nan"), 0.3]],
        )
    except ValueError as error:
        assert "finite" in str(error)
    else:
        raise AssertionError("Expected ValueError")


def test_search_rejects_invalid_limit(tmp_path):
    store = make_store(tmp_path)

    try:
        store.search([0.1, 0.2, 0.3], limit=0)
    except ValueError as error:
        assert "greater than zero" in str(error)
    else:
        raise AssertionError("Expected ValueError")


def test_empty_upsert_does_not_change_count(tmp_path):
    store = make_store(tmp_path)

    store.upsert_chunks([], [])

    assert store.count() == 0


def test_upsert_rejects_embeddings_without_chunks(tmp_path):
    store = make_store(tmp_path)

    try:
        store.upsert_chunks([], [[0.1, 0.2, 0.3]])
    except ValueError as error:
        assert "empty" in str(error)
    else:
        raise AssertionError("Expected ValueError")


def test_data_persists_after_reopening_store(tmp_path):
    persistence_path = str(tmp_path / "chroma")

    first_store = ChromaVectorStore(
        persistence_path=persistence_path,
        collection_name="persistent_knowledge",
    )

    chunk = make_chunk()

    first_store.upsert_chunks([chunk], [[0.1, 0.2, 0.3]])

    assert first_store.count() == 1

    del first_store

    second_store = ChromaVectorStore(
        persistence_path=persistence_path,
        collection_name="persistent_knowledge",
    )

    results = second_store.search([0.1, 0.2, 0.3])

    assert second_store.count() == 1
    assert len(results) == 1
    assert results[0].chunk.content == chunk.content


def test_search_filters_by_metadata(tmp_path):
    store = make_store(tmp_path)

    python_chunk = make_chunk(
        chunk_id="python-001",
        content="Python is a programming language.",
        metadata={"source_type": "web", "language": "python"},
    )
    swift_chunk = make_chunk(
        chunk_id="swift-001",
        content="Swift is a programming language.",
        metadata={"source_type": "web", "language": "swift"},
    )

    store.upsert_chunks(
        [python_chunk, swift_chunk],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )

    results = store.search(
        query_embedding=[1.0, 0.0, 0.0],
        filters={"language": "swift"},
    )

    assert len(results) == 1
    assert results[0].chunk.id == "swift-001"


def test_search_returns_empty_when_metadata_does_not_match(tmp_path):
    store = make_store(tmp_path)
    chunk = make_chunk(
        metadata={"source_type": "web", "language": "python"},
    )

    store.upsert_chunks([chunk], [[1.0, 0.0, 0.0]])

    results = store.search(
        query_embedding=[1.0, 0.0, 0.0],
        filters={"language": "swift"},
    )

    assert results == []


def test_search_combines_metadata_and_distance_filters(tmp_path):
    store = make_store(tmp_path)

    chunks = [
        make_chunk(
            chunk_id="close",
            metadata={"language": "python"},
        ),
        make_chunk(
            chunk_id="far",
            metadata={"language": "python"},
        ),
        make_chunk(
            chunk_id="other",
            metadata={"language": "swift"},
        ),
    ]

    store.upsert_chunks(
        chunks,
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
    )

    results = store.search(
        query_embedding=[1.0, 0.0, 0.0],
        filters={"language": "python"},
        max_distance=0.1,
    )

    assert len(results) == 1
    assert results[0].chunk.id == "close"


def test_search_rejects_empty_metadata_filters(tmp_path):
    store = make_store(tmp_path)

    with pytest.raises(ValueError, match="non-empty dictionary"):
        store.search(
            query_embedding=[0.1, 0.2, 0.3],
            filters={},
        )


def test_search_rejects_negative_max_distance(tmp_path):
    store = make_store(tmp_path)

    with pytest.raises(ValueError, match="max_distance"):
        store.search(
            query_embedding=[0.1, 0.2, 0.3],
            max_distance=-0.1,
        )
