
import json

import httpx
import pytest

from app.knowledge.embedders.ollama_embedding_provider import (
    OllamaEmbeddingProvider,
)
from app.knowledge.exceptions import EmbeddingProviderError


@pytest.fixture
def embedding_response():
    return {
        "model": "nomic-embed-text:latest",
        "embeddings": [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ],
    }


def make_provider(handler):
    transport = httpx.MockTransport(handler)

    return OllamaEmbeddingProvider(
        transport=transport,
    )


@pytest.mark.asyncio
async def test_embed_documents_returns_vectors(embedding_response):
    def handler(request):
        payload = json.loads(request.content)

        assert request.url.path == "/api/embed"
        assert payload["model"] == "nomic-embed-text:latest"
        assert payload["input"] == [
            "search_document: Swift concurrency",
            "search_document: Swift actors",
        ]

        return httpx.Response(200, json=embedding_response)

    provider = make_provider(handler)

    result = await provider.embed_documents([
        "Swift concurrency",
        "Swift actors",
    ])

    assert result == [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]


@pytest.mark.asyncio
async def test_embed_query_uses_query_prefix():
    def handler(request):
        payload = json.loads(request.content)

        assert payload["input"] == [
            "search_query: How does Swift concurrency work?"
        ]

        return httpx.Response(
            200,
            json={
                "embeddings": [[0.1, 0.2, 0.3]]
            },
        )

    provider = make_provider(handler)

    result = await provider.embed_query(
        "How does Swift concurrency work?"
    )

    assert result == [0.1, 0.2, 0.3]


@pytest.mark.asyncio
async def test_embed_documents_returns_empty_list_without_request():
    def handler(request):
        pytest.fail("HTTP request should not be sent")

    provider = make_provider(handler)

    result = await provider.embed_documents([])

    assert result == []


@pytest.mark.asyncio
async def test_embed_documents_rejects_empty_text():
    provider = make_provider(
        lambda request: httpx.Response(200, json={})
    )

    with pytest.raises(ValueError):
        await provider.embed_documents(["   "])


@pytest.mark.asyncio
async def test_embed_query_rejects_empty_text():
    provider = make_provider(
        lambda request: httpx.Response(200, json={})
    )

    with pytest.raises(ValueError):
        await provider.embed_query("")


@pytest.mark.asyncio
async def test_http_error_is_translated():
    def handler(request):
        return httpx.Response(500, text="Internal Server Error")

    provider = make_provider(handler)

    with pytest.raises(EmbeddingProviderError):
        await provider.embed_query("test query")


@pytest.mark.asyncio
async def test_invalid_response_is_rejected():
    def handler(request):
        return httpx.Response(
            200,
            json={"unexpected": "response"},
        )

    provider = make_provider(handler)

    with pytest.raises(EmbeddingProviderError):
        await provider.embed_query("test query")


@pytest.mark.asyncio
async def test_unexpected_embedding_count_is_rejected():
    def handler(request):
        return httpx.Response(
            200,
            json={
                "embeddings": [[0.1, 0.2, 0.3]]
            },
        )

    provider = make_provider(handler)

    with pytest.raises(EmbeddingProviderError):
        await provider.embed_documents([
            "first document",
            "second document",
        ])


@pytest.mark.asyncio
async def test_inconsistent_dimensions_are_rejected():
    def handler(request):
        return httpx.Response(
            200,
            json={
                "embeddings": [
                    [0.1, 0.2, 0.3],
                    [0.4, 0.5],
                ]
            },
        )

    provider = make_provider(handler)

    with pytest.raises(EmbeddingProviderError):
        await provider.embed_documents([
            "first document",
            "second document",
        ])


@pytest.mark.asyncio
async def test_non_numeric_embedding_values_are_rejected():
    def handler(request):
        return httpx.Response(
            200,
            json={
                "embeddings": [
                    [0.1, "invalid", 0.3]
                ]
            },
        )

    provider = make_provider(handler)

    with pytest.raises(EmbeddingProviderError):
        await provider.embed_query("test query")
