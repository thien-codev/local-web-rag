import asyncio

from app.knowledge.embedders.ollama_embedding_provider import (
    OllamaEmbeddingProvider,
)


async def main():
    provider = OllamaEmbeddingProvider()

    documents = [
        "SwiftUI is Apple's declarative UI framework.",
        "RAG combines document retrieval with language generation.",
    ]

    document_vectors = await provider.embed_documents(documents)

    query_vector = await provider.embed_query(
        "What is retrieval augmented generation?"
    )

    print("Document count:", len(document_vectors))
    print("Document vector dimensions:", len(document_vectors[0]))
    print("Query vector dimensions:", len(query_vector))
    print("First vector sample:", document_vectors[0][:5])


if __name__ == "__main__":
    asyncio.run(main())
