import asyncio
import json
from pathlib import Path

from app.knowledge.chunkers.recursive_text_chunker import RecursiveTextChunker
from app.knowledge.embedders.ollama_embedding_provider import (
    OllamaEmbeddingProvider,
)
from app.knowledge.loaders.web_page_loader import WebPageLoader
from app.knowledge.vector_stores.chroma_vector_store import ChromaVectorStore


URL = "https://docs.python.org/3/tutorial/introduction.html"

CHROMA_PATH = Path(".data/chroma")
OUTPUT_DIR = Path("data/evaluation/chunk_experiments")

EXPERIMENTS = [
    {
        "name": "small",
        "chunk_size": 250,
        "chunk_overlap": 40,
        "collection": "web_knowledge_250",
    },
    {
        "name": "baseline",
        "chunk_size": 500,
        "chunk_overlap": 75,
        "collection": "web_knowledge_500",
    },
    {
        "name": "large",
        "chunk_size": 800,
        "chunk_overlap": 120,
        "collection": "web_knowledge_800",
    },
]


async def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("CHUNK SIZE EXPERIMENT")
    print("=" * 80)

    # Load the source document once for a fair comparison.
    loader = WebPageLoader()
    document = await loader.load(URL)

    print(f"Source: {URL}")
    print(f"Title: {document.title}")
    print(f"Content words: {len(document.content.split())}")

    embedding_provider = OllamaEmbeddingProvider(
        model="nomic-embed-text:latest"
    )

    for experiment in EXPERIMENTS:
        name = experiment["name"]
        collection_name = experiment["collection"]

        print("\n" + "=" * 80)
        print(f"EXPERIMENT: {name.upper()}")
        print("=" * 80)

        chunker = RecursiveTextChunker(
            chunk_size=experiment["chunk_size"],
            chunk_overlap=experiment["chunk_overlap"],
        )

        chunks = chunker.chunk(document)

        if not chunks:
            raise RuntimeError(f"No chunks generated for {name}.")

        texts = [chunk.content for chunk in chunks]
        embeddings = await embedding_provider.embed_documents(texts)

        if len(embeddings) != len(chunks):
            raise RuntimeError(
                f"Embedding count mismatch for {name}: "
                f"{len(embeddings)} embeddings for {len(chunks)} chunks."
            )

        vector_store = ChromaVectorStore(
            persistence_path=CHROMA_PATH,
            collection_name=collection_name,
        )

        vector_store.replace_document_chunks(
            document.id,
            chunks,
            embeddings,
        )

        manifest = {
            "experiment": name,
            "chunk_size": experiment["chunk_size"],
            "chunk_overlap": experiment["chunk_overlap"],
            "collection": collection_name,
            "document_id": document.id,
            "document_title": document.title,
            "source_url": str(document.source_url),
            "content_hash": document.content_hash,
            "chunk_count": len(chunks),
            "chunks": [
                {
                    "id": chunk.id,
                    "chunk_index": chunk.chunk_index,
                    "word_count": len(chunk.content.split()),
                    "content": chunk.content,
                }
                for chunk in chunks
            ],
        }

        output_path = OUTPUT_DIR / f"{name}.json"
        output_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        print(f"Chunk size: {experiment['chunk_size']}")
        print(f"Overlap: {experiment['chunk_overlap']}")
        print(f"Collection: {collection_name}")
        print(f"Chunks generated: {len(chunks)}")
        print(f"Chunks in ChromaDB: {vector_store.count()}")
        print(f"Manifest: {output_path}")

        for chunk in chunks:
            print(
                f"\nChunk {chunk.chunk_index} "
                f"({len(chunk.content.split())} words)"
            )
            print(f"ID: {chunk.id}")
            print(f"Content: {chunk.content[:250]}...")

    print("\n" + "=" * 80)
    print("ALL EXPERIMENTS INGESTED SUCCESSFULLY")
    print("=" * 80)


if __name__ == "__main__":
    asyncio.run(main())
