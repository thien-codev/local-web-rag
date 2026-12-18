from pydantic import BaseModel

from app.knowledge.interfaces.document_chunker import DocumentChunker
from app.knowledge.interfaces.document_loader import DocumentLoader
from app.knowledge.interfaces.embedding_provider import EmbeddingProvider
from app.knowledge.interfaces.vector_store import VectorStore


class IngestionError(Exception):
    """Raised when the ingestion workflow cannot complete correctly."""


class IngestionResult(BaseModel):
    document_id: str
    title: str
    chunks_count: int
    content_hash: str


class IngestionService:
    def __init__(
        self,
        loader: DocumentLoader,
        chunker: DocumentChunker,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
    ):
        self.loader = loader
        self.chunker = chunker
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store

    async def ingest(self, source: str) -> IngestionResult:
        # 1. Load webpage into a Document.
        document = await self.loader.load(source)

        # 2. Split the document into chunks.
        chunks = self.chunker.chunk(document)

        # 3. Generate embeddings for all chunks.
        if chunks:
            texts = [chunk.content for chunk in chunks]
            embeddings = await self.embedding_provider.embed_documents(texts)

            if len(embeddings) != len(chunks):
                raise IngestionError(
                    "Embedding count does not match chunk count."
                )
        else:
            embeddings = []

        # 4. Replace existing chunks for this document.
        self.vector_store.replace_document_chunks(
            document_id=document.id,
            chunks=chunks,
            embeddings=embeddings,
        )

        # 5. Return an ingestion summary.
        return IngestionResult(
            document_id=document.id,
            title=document.title,
            chunks_count=len(chunks),
            content_hash=document.content_hash,
        )