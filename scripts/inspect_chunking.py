import asyncio

from app.knowledge.loaders.web_page_loader import WebPageLoader
from app.knowledge.chunkers.recursive_text_chunker import RecursiveTextChunker


async def main():
    url = "https://docs.python.org/3/tutorial/introduction.html"

    loader = WebPageLoader()
    chunker = RecursiveTextChunker()

    document = await loader.load(url)
    chunks = chunker.chunk(document)

    print(f"Document: {document.title}")
    print(f"Total words: {len(document.content.split())}")
    print(f"Total chunks: {len(chunks)}")

    for chunk in chunks:
        words = len(chunk.content.split())

        print("\n" + "=" * 70)
        print(f"Chunk index: {chunk.chunk_index}")
        print(f"Word count: {words}")
        print(f"Start: {chunk.content[:200]}")
        print(f"End: {chunk.content[-200:]}")


if __name__ == "__main__":
    asyncio.run(main())
