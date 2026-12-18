import asyncio
from pathlib import Path

from app.knowledge.chunkers.recursive_text_chunker import RecursiveTextChunker
from app.knowledge.embedders.ollama_embedding_provider import (
    OllamaEmbeddingProvider,
)
from app.knowledge.loaders.web_page_loader import WebPageLoader
from app.knowledge.services.ingestion_service import IngestionService
from app.knowledge.vector_stores.chroma_vector_store import ChromaVectorStore


async def main():
    # 1. Initialize real implementations.
    loader = WebPageLoader()
    chunker = RecursiveTextChunker()

    embedding_provider = OllamaEmbeddingProvider(
        model="nomic-embed-text:latest"
    )

    vector_store = ChromaVectorStore(
        persistence_path=Path(".data/chroma"),
        collection_name="web_knowledge",
    )

    # 2. Compose the ingestion service.
    ingestion_service = IngestionService(
        loader=loader,
        chunker=chunker,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
    )

    # 3. Ingest a real webpage.
    url = "https://docs.python.org/3/tutorial/introduction.html"

    print(f"\nIngesting: {url}")

    result = await ingestion_service.ingest(url)

    print("\n===== INGESTION RESULT =====")
    print(f"Document ID: {result.document_id}")
    print(f"Title: {result.title}")
    print(f"Chunks: {result.chunks_count}")
    print(f"Content hash: {result.content_hash}")
    print(f"Total chunks in database: {vector_store.count()}")

    # 4. Generate an embedding for a semantic search query.
       # 4. Evaluate retrieval using multiple queries.
    test_queries = [
        {
            "query": "What is Python and what are its main features?",
            "expected_topic": "Python introduction",
        },
        {
            "query": "How do you create and manipulate lists in Python?",
            "expected_topic": "Python lists",
        },
        {
            "query": "How do you concatenate and index strings in Python?",
            "expected_topic": "Python strings",
        },
    ]

    for test_case in test_queries:
        query = test_case["query"]

        print("\n" + "=" * 70)
        print(f"QUERY: {query}")
        print(f"EXPECTED TOPIC: {test_case['expected_topic']}")

        # Generate query embedding.
        query_embedding = await embedding_provider.embed_query(query)

        # Retrieve top 3 chunks.
        search_results = vector_store.search(
            query_embedding=query_embedding,
            limit=3,
        )

        print(f"\nResults found: {len(search_results)}")

        for index, result in enumerate(search_results, start=1):
            print(f"\n--- Result {index} ---")
            print(f"Chunk ID: {result.chunk.id}")
            print(f"Distance: {result.distance:.6f}")
            print(f"Content:\n{result.chunk.content[:700]}")

    # 5. Search ChromaDB.
    search_results = vector_store.search(
        query_embedding=query_embedding,
        limit=3,
    )

    print("\n===== SEMANTIC SEARCH RESULTS =====")
    print(f"Query: {query}")
    print(f"Results found: {len(search_results)}")

    for index, result in enumerate(search_results, start=1):
        print(f"\n--- Result {index} ---")
        print(f"Document ID: {result.chunk.document_id}")
        print(f"Chunk ID: {result.chunk.id}")
        print(f"Distance: {result.distance:.6f}")
        print(f"Content:\n{result.chunk.content}")


if __name__ == "__main__":
    asyncio.run(main())