from app.knowledge.interfaces.embedding_provider import EmbeddingProvider
from app.knowledge.interfaces.knowledge_provider import KnowledgeProvider
from app.knowledge.interfaces.vector_store import VectorStore
from app.knowledge.schemas.knowledge import (
    KnowledgeEvidence,
    KnowledgeRequest,
    KnowledgeResult,
)


class LocalKnowledgeProvider(KnowledgeProvider):
    """Retrieve normalized evidence from the local vector store."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
    ) -> None:
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store

    async def retrieve(
        self,
        request: KnowledgeRequest,
    ) -> KnowledgeResult:
        query_embedding = await self._embedding_provider.embed_query(
            request.query
        )

        search_results = self._vector_store.search(
            query_embedding=query_embedding,
            limit=request.max_results,
        )

        evidence = []

        for result in search_results:
            chunk = result.chunk
            metadata = chunk.metadata

            source_type = metadata.get("source_type", "web")
            if source_type not in ("web", "file"):
                source_type = "web"

            evidence.append(
                KnowledgeEvidence(
                    id=chunk.id,
                    title=metadata.get("title"),
                    content=chunk.content,
                    source_url=metadata.get("source_url"),
                    source_type=source_type,
                    provider="local_chroma",
                    document_id=chunk.document_id,
                    chunk_id=chunk.id,
                    published_at=metadata.get("published_at"),
                    score=result.distance,
                    score_type="distance",
                )
            )

        return KnowledgeResult(
            query=request.query,
            provider="local_chroma",
            evidence=evidence,
        )
