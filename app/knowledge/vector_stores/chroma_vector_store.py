import json
import math
from pathlib import Path
from typing import Any

import chromadb

from app.knowledge.schemas.document import (
    DocumentChunk,
    VectorSearchResult,
)


class ChromaVectorStore:
    """ChromaDB adapter for persistent vector storage."""

    def __init__(
        self,
        persistence_path: str | Path = "data/chroma",
        collection_name: str = "knowledge",
    ) -> None:
        self._client = chromadb.PersistentClient(
            path=str(persistence_path)
        )

        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        if not chunks:
            if embeddings:
                raise ValueError(
                    "Embeddings must be empty when chunks are empty."
                )
            return

        if len(chunks) != len(embeddings):
            raise ValueError(
                "The number of chunks must match the number of embeddings."
            )

        self._validate_embeddings(embeddings)

        ids = [chunk.id for chunk in chunks]

        if len(ids) != len(set(ids)):
            raise ValueError("Chunk IDs must be unique within a batch.")

        metadatas = [
            self._serialize_metadata(chunk)
            for chunk in chunks
        ]

        self._collection.upsert(
            ids=ids,
            documents=[chunk.content for chunk in chunks],
            metadatas=metadatas,
            embeddings=embeddings,
        )

    def search(
        self,
        query_embedding: list[float],
        limit: int = 5,
        max_distance: float | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        if limit < 1:
            raise ValueError("Search limit must be greater than zero.")

        if max_distance is not None:
            if (
                isinstance(max_distance, bool)
                or not isinstance(max_distance, (int, float))
                or not math.isfinite(max_distance)
                or max_distance < 0
            ):
                raise ValueError("max_distance must be a finite non-negative number.")

        if filters is not None:
            if not isinstance(filters, dict) or not filters:
                raise ValueError("filters must be a non-empty dictionary.")

            if any(not isinstance(key, str) or not key.strip() for key in filters):
                raise ValueError("Filter keys must be non-empty strings.")

        self._validate_embeddings([query_embedding])

        if self.count() == 0:
            return []

        query_options = {
            "query_embeddings": [query_embedding],
            "n_results": limit,
            "include": ["documents", "metadatas", "distances"],
        }

        if filters is not None:
            query_options["where"] = filters

        response = self._collection.query(**query_options)

        results: list[VectorSearchResult] = []

        ids = response["ids"][0]
        documents = response["documents"][0]
        metadatas = response["metadatas"][0]
        distances = response["distances"][0]

        for chunk_id, content, metadata, distance in zip(
            ids,
            documents,
            metadatas,
            distances,
        ):
            metadata = metadata or {}

            document_id = metadata.pop("document_id")
            chunk_index = metadata.pop("chunk_index")

            chunk_metadata = {
                key: self._deserialize_metadata_value(value)
                for key, value in metadata.items()
            }

            chunk = DocumentChunk(
                id=chunk_id,
                document_id=document_id,
                content=content,
                chunk_index=chunk_index,
                metadata=chunk_metadata,
            )

            results.append(
                VectorSearchResult(
                    chunk=chunk,
                    distance=float(distance),
                )
            )

        if max_distance is not None:
            results = [
                result
                for result in results
                if result.distance <= max_distance
            ]

        return results

    def replace_document_chunks(
        self,
        document_id: str,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Replace all indexed chunks belonging to a document."""

        if not document_id.strip():
            raise ValueError("Document ID cannot be empty")

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks must match number of embeddings"
            )

        if any(chunk.document_id != document_id for chunk in chunks):
            raise ValueError(
                "All chunks must belong to the specified document"
            )

        # Insert or update new chunks first.
        if chunks:
            self.upsert_chunks(chunks, embeddings)

        # Retrieve existing chunks for this document.
        existing = self._collection.get(
            where={"document_id": document_id},
            include=["metadatas"],
        )

        existing_ids = existing["ids"]
        new_ids = {chunk.id for chunk in chunks}

        # Remove stale chunks.
        stale_ids = [
            chunk_id
            for chunk_id in existing_ids
            if chunk_id not in new_ids
        ]

        if stale_ids:
            self._collection.delete(ids=stale_ids)

    def delete_chunks(self, chunk_ids: list[str]) -> None:
        if not chunk_ids:
            return

        self._collection.delete(ids=chunk_ids)



    def count(self) -> int:
        return self._collection.count()

    @staticmethod
    def _validate_embeddings(
        embeddings: list[list[float]],
    ) -> None:
        if not embeddings:
            raise ValueError("At least one embedding is required.")

        expected_dimension = len(embeddings[0])

        if expected_dimension == 0:
            raise ValueError("Embedding vectors cannot be empty.")

        for embedding in embeddings:
            if len(embedding) != expected_dimension:
                raise ValueError(
                    "All embeddings must have the same dimensions."
                )

            for value in embedding:
                if not isinstance(value, (int, float)):
                    raise ValueError(
                        "Embedding values must be numeric."
                    )

                if not math.isfinite(value):
                    raise ValueError(
                        "Embedding values must be finite."
                    )

    @classmethod
    def _serialize_metadata(
        cls,
        chunk: DocumentChunk,
    ) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "document_id": chunk.document_id,
            "chunk_index": chunk.chunk_index,
        }

        for key, value in chunk.metadata.items():
            if value is None:
                continue

            if hasattr(value, "isoformat"):
                value = value.isoformat()
            elif not isinstance(value, (str, int, float, bool)):
                value = "__json__:" + json.dumps(
                    value,
                    default=str,
                )

            metadata[key] = value

        return metadata

    @staticmethod
    def _deserialize_metadata_value(value: Any) -> Any:
        if isinstance(value, str) and value.startswith("__json__:"):
            return json.loads(value[len("__json__:"):])

        return value
