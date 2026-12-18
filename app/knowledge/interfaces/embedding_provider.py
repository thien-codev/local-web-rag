from typing import Protocol


class EmbeddingProvider(Protocol):
    """Contract for converting text into vector embeddings."""

    async def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """
        Generate embeddings for multiple document passages.

        Each input text should produce exactly one vector.
        """
        ...

    async def embed_query(
        self,
        text: str,
    ) -> list[float]:
        """
        Generate an embedding for a search query.
        """
        ...