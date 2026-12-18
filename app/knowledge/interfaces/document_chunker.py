from typing import Protocol

from app.knowledge.schemas.document import (
    Document,
    DocumentChunk,
)


class DocumentChunker(Protocol):
    """Contract for splitting documents into chunks."""

    def chunk(
        self,
        document: Document,
    ) -> list[DocumentChunk]:
        ...