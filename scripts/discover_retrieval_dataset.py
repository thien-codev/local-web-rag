from pathlib import Path

from app.knowledge.embedders.ollama_embedding_provider import (
    OllamaEmbeddingProvider,
)
from app.knowledge.vector_stores.chroma_vector_store import ChromaVectorStore


EVALUATION_QUERIES = [
    "What is Python and what are its main features?",
    "How do you create and manipulate lists in Python?",
    "How do you concatenate and index strings in Python?",
]


async def main() -> None:
    embedding_provider = OllamaEmbeddingProvider(
        model="nomic-embed-text:latest",
    )

    vector_store = ChromaVectorStore(
        persistence_path=Path(".data/chroma"),
        collection_name="web_knowledge",
    )

    total_chunks = vector_store.count()

    if total_chunks == 0:
        print("No chunks found. Run the ingestion script first.")
        return

    print(f"Total indexed chunks: {total_chunks}")

    for index, query in enumerate(EVALUATION_QUERIES, start=1):
        print("\n" + "=" * 90)
        print(f"QUERY {index}: {query}")
        print("=" * 90)

        query_embedding = await embedding_provider.embed_query(query)

        results = vector_store.search(
            query_embedding=query_embedding,
            limit=total_chunks,
        )

        for rank, result in enumerate(results, start=1):
            print(f"\nRank: {rank}")
            print(f"Chunk ID: {result.chunk.id}")
            print(f"Distance: {result.distance:.4f}")
            print(f"Content:\n{result.chunk.content}")
            print("-" * 90)


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
