from unittest.mock import MagicMock

import pytest

from app.knowledge.loaders.web_page_loader import (
    DocumentLoaderError,
    WebPageLoader,
)


@pytest.mark.asyncio
async def test_load_returns_normalized_document(monkeypatch):
    metadata = MagicMock()
    metadata.title = "Swift Concurrency"
    metadata.date = "2026-11-01"

    monkeypatch.setattr(
        "app.knowledge.loaders.web_page_loader.trafilatura.fetch_url",
        lambda url: "<html>content</html>",
    )

    monkeypatch.setattr(
        "app.knowledge.loaders.web_page_loader.trafilatura.extract",
        lambda *args, **kwargs: "Swift supports async and await.",
    )

    monkeypatch.setattr(
        "app.knowledge.loaders.web_page_loader.trafilatura.extract_metadata",
        lambda html: metadata,
    )

    loader = WebPageLoader()

    document = await loader.load("https://swift.org")

    assert document.title == "Swift Concurrency"
    assert document.content == "Swift supports async and await."
    assert str(document.source_url) == "https://swift.org/"
    assert document.source_type == "web"
    assert document.published_at == "2026-11-01"
    assert document.id
    assert document.content_hash


@pytest.mark.asyncio
async def test_load_raises_error_for_invalid_url():
    loader = WebPageLoader()

    with pytest.raises(DocumentLoaderError, match="Invalid URL"):
        await loader.load("not-a-url")


@pytest.mark.asyncio
async def test_load_raises_error_when_download_fails(monkeypatch):
    monkeypatch.setattr(
        "app.knowledge.loaders.web_page_loader.trafilatura.fetch_url",
        lambda url: None,
    )

    loader = WebPageLoader()

    with pytest.raises(DocumentLoaderError, match="Unable to download"):
        await loader.load("https://swift.org")


@pytest.mark.asyncio
async def test_load_raises_error_when_content_is_empty(monkeypatch):
    monkeypatch.setattr(
        "app.knowledge.loaders.web_page_loader.trafilatura.fetch_url",
        lambda url: "<html></html>",
    )

    monkeypatch.setattr(
        "app.knowledge.loaders.web_page_loader.trafilatura.extract",
        lambda *args, **kwargs: None,
    )

    loader = WebPageLoader()

    with pytest.raises(DocumentLoaderError, match="No extractable content"):
        await loader.load("https://swift.org")