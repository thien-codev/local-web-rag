import argparse
import asyncio
import time
from pathlib import Path

from dotenv import load_dotenv

from app.knowledge.embedders.ollama_embedding_provider import (
    OllamaEmbeddingProvider,
)
from app.knowledge.generators.ollama_answer_generator import (
    OllamaAnswerGenerator,
)
from app.knowledge.providers.local_knowledge_provider import (
    LocalKnowledgeProvider,
)
from app.knowledge.providers.online_knowledge_provider import (
    OnlineKnowledgeProvider,
)
from app.knowledge.services.context_builder import ContextBuilder
from app.knowledge.services.hybrid_answer_service import (
    HybridAnswerService,
)
from app.knowledge.services.hybrid_knowledge_orchestrator import (
    HybridKnowledgeOrchestrator,
)
from app.knowledge.vector_stores.chroma_vector_store import (
    ChromaVectorStore,
)
from app.research.providers.search.tavily_provider import TavilyProvider
from app.knowledge.schemas.knowledge import KnowledgeRequest


class TimedKnowledgeProvider:
    """Measure retrieval duration without changing provider behavior."""

    def __init__(self, name, provider):
        self.name = name
        self.provider = provider
        self.duration = 0.0
        self.evidence_count = 0

    async def retrieve(self, request):
        started_at = time.perf_counter()

        try:
            result = await self.provider.retrieve(request)
            self.evidence_count = len(result.evidence)
            return result
        finally:
            self.duration = time.perf_counter() - started_at


async def main(query: str):
    load_dotenv()

    print("\n========== INITIALIZING COMPONENTS ==========")

    # 1. Embeddings and local vector database.
    embedding_provider = OllamaEmbeddingProvider(
        model="nomic-embed-text:latest",
    )

    vector_store = ChromaVectorStore(
        persistence_path=Path(".data/chroma"),
        collection_name="web_knowledge",
    )

    local_provider = LocalKnowledgeProvider(
        embedding_provider=embedding_provider,
        vector_store=vector_store,
    )

    # 2. Online search provider.
    tavily_provider = TavilyProvider()

    online_provider = OnlineKnowledgeProvider(
        search_provider=tavily_provider,
        extraction_mode="search_only",
    )

    # 3. Measure both retrieval providers.
    timed_local = TimedKnowledgeProvider(
        "local",
        local_provider,
    )

    timed_online = TimedKnowledgeProvider(
        "online",
        online_provider,
    )

    orchestrator = HybridKnowledgeOrchestrator(
        local_provider=timed_local,
        online_provider=timed_online,
    )

    # 4. Context builder and local LLM.
    context_builder = ContextBuilder(
        max_context_tokens=4000,
        max_evidence=10,
    )

    answer_generator = OllamaAnswerGenerator(
        model="qwen3.5:9b",
        timeout=180,
        temperature=0.2,
        think=False,
    )

    # 5. Compose the complete service.
    service = HybridAnswerService(
        orchestrator=orchestrator,
        context_builder=context_builder,
        answer_generator=answer_generator,
    )

    request = KnowledgeRequest(
        query=query,
        max_results=5,
    )

    print(f"Query: {query}")
    print(f"Chroma collection: web_knowledge")
    print(f"Chroma chunks: {vector_store.count()}")

    # 6. Execute the complete hybrid pipeline.
    print("\n========== RUNNING HYBRID ANSWER ==========")

    started_at = time.perf_counter()

    result = await service.answer(request)

    total_duration = time.perf_counter() - started_at

    # 7. Display retrieval diagnostics.
    print("\n========== RETRIEVAL RESULTS ==========")

    print(
        f"Local evidence: {timed_local.evidence_count} "
        f"({timed_local.duration:.2f}s)"
    )

    print(
        f"Online evidence: {timed_online.evidence_count} "
        f"({timed_online.duration:.2f}s)"
    )

    print("\n========== GENERATED ANSWER ==========")
    print(result.answer)

    print("\n========== CITATIONS ==========")

    if not result.citations:
        print("No citations were generated.")
    else:
        for citation in result.citations:
            print(f"\n[{citation.citation_id}] {citation.title}")
            print(f"Provider: {citation.provider}")
            print(f"URL: {citation.source_url}")

    print("\n========== MODEL METADATA ==========")
    print(f"Provider: {result.provider}")
    print(f"Model: {result.model}")
    print(f"Prompt tokens: {result.prompt_tokens}")
    print(f"Completion tokens: {result.completion_tokens}")

    print("\n========== PERFORMANCE ==========")
    print(f"Total duration: {total_duration:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Test the complete hybrid AI answer pipeline."
    )

    parser.add_argument(
        "query",
        nargs="?",
        default="How do Python lists work, and how can I add an item?",
        help="Question to research.",
    )

    args = parser.parse_args()

    asyncio.run(main(args.query))
