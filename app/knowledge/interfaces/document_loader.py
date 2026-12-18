from typing import Protocol

from app.knowledge.schemas.document import Document


class DocumentLoader(Protocol):
    """Contract for loading and extracting documents."""

    async def load(self, source: str) -> Document:
        ...