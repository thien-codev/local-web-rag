import hashlib
import re

from app.knowledge.interfaces.document_chunker import DocumentChunker
from app.knowledge.schemas.document import Document, DocumentChunk


class RecursiveTextChunker(DocumentChunker):
    """
    Split documents into overlapping chunks.

    Splitting priority:
    1. Paragraph boundaries
    2. Sentence boundaries
    3. Word boundaries
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 75,
        min_chunk_size: int = 20,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0")

        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")

        if chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap must be smaller than chunk_size"
            )

        if min_chunk_size < 1:
            raise ValueError("min_chunk_size must be at least 1")

        if min_chunk_size > chunk_size:
            raise ValueError(
                "min_chunk_size cannot exceed chunk_size"
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

    def chunk(self, document: Document) -> list[DocumentChunk]:
        text = document.content.strip()
        if not text:
            return []

        units = self._split_into_units(text)
        chunks = self._merge_units(units)

        # Preserve the final chunk even when it is shorter than min_chunk_size.
        filtered_chunks = [
            content
            for index, content in enumerate(chunks)
            if (
                len(content.split()) >= self.min_chunk_size
                or index == len(chunks) - 1
            )
        ]

        result = []
        for index, content in enumerate(filtered_chunks):
            chunk_id = hashlib.sha256(
                f"{document.id}:{index}:{content}".encode("utf-8")
            ).hexdigest()

            result.append(
                DocumentChunk(
                    id=chunk_id,
                    document_id=document.id,
                    content=content,
                    chunk_index=index,
                    metadata={
                        "title": document.title,
                        "source_url": (
                            str(document.source_url)
                            if document.source_url
                            else None
                        ),
                        "source_type": document.source_type,
                        "provider": document.provider,
                        "published_at": document.published_at,
                        "retrieved_at": document.retrieved_at.isoformat(),
                        "content_hash": document.content_hash,
                    },
                )
            )

        return result

    def _split_into_units(self, text: str) -> list[str]:
        """Split text while preserving paragraph and sentence boundaries."""
        paragraphs = re.split(r"\n\s*\n", text)
        units = []

        # Reserve space for overlap when creating individual units.
        unit_limit = self.chunk_size - self.chunk_overlap

        for paragraph in paragraphs:
            paragraph = paragraph.strip()

            if not paragraph:
                continue

            if self._word_count(paragraph) <= unit_limit:
                units.append(paragraph)
                continue

            sentences = re.split(
                r"(?<=[.!?])\s+",
                paragraph,
            )

            for sentence in sentences:
                sentence = sentence.strip()

                if not sentence:
                    continue

                if self._word_count(sentence) <= unit_limit:
                    units.append(sentence)
                else:
                    words = sentence.split()

                    for start in range(0, len(words), unit_limit):
                        units.append(
                            " ".join(words[start:start + unit_limit])
                        )

        return units

    def _merge_units(self, units: list[str]) -> list[str]:
        """Merge units into chunks with overlapping context."""
        chunks = []
        current_words = []

        for unit in units:
            unit_words = unit.split()

            if not unit_words:
                continue

            if (
                current_words
                and len(current_words) + len(unit_words)
                > self.chunk_size
            ):
                chunks.append(" ".join(current_words))

                # Carry over the last N words into the next chunk.
                current_words = (
                    current_words[-self.chunk_overlap:]
                    if self.chunk_overlap > 0
                    else []
                )

            current_words.extend(unit_words)

        if current_words:
            chunks.append(" ".join(current_words))

        return chunks

    @staticmethod
    def _word_count(text: str) -> int:
        return len(text.split())
