import asyncio
import hashlib
import logging

import trafilatura
from pydantic import HttpUrl, TypeAdapter

from app.knowledge.schemas.document import Document

logger = logging.getLogger(__name__)

URL_ADAPTER = TypeAdapter(HttpUrl)


class DocumentLoaderError(Exception):
    """Raised when a document cannot be loaded or extracted."""


class WebPageLoader:

    async def load(self, source: str) -> Document:
        try:
            url = URL_ADAPTER.validate_python(source)
        except ValueError as exc:
            raise DocumentLoaderError(
                f"Invalid URL: {source}"
            ) from exc

        try:
            downloaded = await asyncio.to_thread(
                trafilatura.fetch_url,
                str(url),
            )

            if not downloaded:
                raise DocumentLoaderError(
                    f"Unable to download page: {url}"
                )

            content = await asyncio.to_thread(
                trafilatura.extract,
                downloaded,
                output_format="txt",
                include_comments=False,
                include_tables=True,
            )

            if not content or not content.strip():
                raise DocumentLoaderError(
                    f"No extractable content found: {url}"
                )

            metadata = await asyncio.to_thread(
                trafilatura.extract_metadata,
                downloaded,
            )

            title = (
                metadata.title
                if metadata and metadata.title
                else str(url)
            )

            published_at = (
                metadata.date
                if metadata and metadata.date
                else None
            )

            normalized_content = content.strip()

            document_id = hashlib.sha256(
                str(url).encode("utf-8")
            ).hexdigest()

            content_hash = hashlib.sha256(
                normalized_content.encode("utf-8")
            ).hexdigest()

            return Document(
                id=document_id,
                title=title,
                content=normalized_content,
                source_url=url,
                source_type="web",
                provider="web_page_loader",
                published_at=published_at,
                content_hash=content_hash,
            )

        except DocumentLoaderError:
            raise

        except Exception as exc:
            logger.exception("Failed to load web page: %s", url)

            raise DocumentLoaderError(
                f"Failed to process web page: {url}"
            ) from exc