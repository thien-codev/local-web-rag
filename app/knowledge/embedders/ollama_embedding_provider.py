
import math

import httpx

from app.knowledge.exceptions import EmbeddingProviderError
from app.knowledge.interfaces.embedding_provider import EmbeddingProvider


class OllamaEmbeddingProvider(EmbeddingProvider):
    """
    Generate text embeddings using Ollama's /api/embed endpoint.

    Defaults are configured for nomic-embed-text.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "nomic-embed-text:latest",
        timeout: float = 60.0,
        document_prefix: str = "search_document: ",
        query_prefix: str = "search_query: ",
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.document_prefix = document_prefix
        self.query_prefix = query_prefix
        self.transport = transport

    async def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError("Document texts cannot contain empty values")

        prefixed_texts = [
            f"{self.document_prefix}{text}"
            for text in texts
        ]

        embeddings = await self._request_embeddings(prefixed_texts)

        if len(embeddings) != len(texts):
            raise EmbeddingProviderError(
                "Ollama returned an unexpected number of document embeddings"
            )

        self._validate_dimensions(embeddings)

        return embeddings

    async def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Query text cannot be empty")

        prefixed_text = f"{self.query_prefix}{text}"

        embeddings = await self._request_embeddings([prefixed_text])

        if len(embeddings) != 1:
            raise EmbeddingProviderError(
                "Ollama should return exactly one query embedding"
            )

        return embeddings[0]

    async def _request_embeddings(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        payload = {
            "model": self.model,
            "input": texts,
        }

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout,
                transport=self.transport,
            ) as client:
                response = await client.post(
                    f"{self.base_url}/api/embed",
                    json=payload,
                )

                response.raise_for_status()

                data = response.json()

        except httpx.HTTPStatusError as error:
            raise EmbeddingProviderError(
                f"Ollama returned HTTP {error.response.status_code}"
            ) from error

        except httpx.RequestError as error:
            raise EmbeddingProviderError(
                f"Could not connect to Ollama: {error}"
            ) from error

        except ValueError as error:
            raise EmbeddingProviderError(
                "Ollama returned invalid JSON"
            ) from error

        embeddings = data.get("embeddings")

        if not isinstance(embeddings, list):
            raise EmbeddingProviderError(
                "Ollama response does not contain a valid embeddings list"
            )

        validated_embeddings = []

        for vector in embeddings:
            if not isinstance(vector, list) or not vector:
                raise EmbeddingProviderError(
                    "Ollama returned an invalid embedding vector"
                )

            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in vector
            ):
                raise EmbeddingProviderError(
                    "Embedding vectors must contain finite numbers"
                )

            validated_embeddings.append(
                [float(value) for value in vector]
            )

        return validated_embeddings

    @staticmethod
    def _validate_dimensions(
        embeddings: list[list[float]],
    ) -> None:
        if not embeddings:
            return

        expected_dimension = len(embeddings[0])

        if any(
            len(vector) != expected_dimension
            for vector in embeddings
        ):
            raise EmbeddingProviderError(
                "Embedding vectors have inconsistent dimensions"
            )
