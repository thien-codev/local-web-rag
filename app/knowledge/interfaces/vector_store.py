from typing import Any, Protocol

from app.knowledge.schemas.document import (
    DocumentChunk,
    VectorSearchResult,
)


class VectorStore(Protocol):
    """Contract for storing and retrieving document vectors."""

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Insert or update chunks and their embeddings."""
        ...

    def search(
        self,
        query_embedding: list[float],
        limit: int = 5,
        max_distance: float | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        """Retrieve similar chunks, optionally filtered by metadata."""
        ...

    def replace_document_chunks(
        self,
        document_id: str,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Replace all indexed chunks belonging to a document."""
        ...

    def delete_chunks(
        self,
        chunk_ids: list[str],
    ) -> None:
        """Delete chunks by their IDs."""
        ...

    def count(self) -> int:
        """Return the number of stored chunks."""
        ...
