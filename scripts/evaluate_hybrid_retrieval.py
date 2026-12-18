import argparse
import asyncio
import time
from pathlib import Path

from dotenv import load_dotenv

from app.knowledge.embedders.ollama_embedding_provider import (
    OllamaEmbeddingProvider,
)
from app.knowledge.providers.local_knowledge_provider import (
    LocalKnowledgeProvider,
)
from app.knowledge.providers.online_knowledge_provider import (
    OnlineKnowledgeProvider,
)
from app.knowledge.services.context_builder import ContextBuilder
from app.knowledge.services.hybrid_knowledge_orchestrator import (
    HybridKnowledgeOrchestrator,
)
from app.knowledge.schemas.knowledge import KnowledgeRequest
from app.knowledge.vector_stores.chroma_vector_store import (
    ChromaVectorStore,
)
from app.research.providers.search.tavily_provider import TavilyProvider


class TimedKnowledgeProvider:
    """Measure and retain the result from a knowledge provider."""

    def __init__(self, name, provider):
        self.name = name
        self.provider = provider
        self.duration = 0.0
        self.result = None
        self.error = None

    async def retrieve(self, request):
        started_at = time.perf_counter()

        try:
            self.result = await self.provider.retrieve(request)
            return self.result
        except Exception as error:
            self.error = error
            raise
        finally:
            self.duration = time.perf_counter() - started_at

    @property
    def evidence_count(self):
        if self.result is None:
            return 0
        return len(self.result.evidence)


def print_provider_status(provider):
    print(f"\n{provider.name.upper()}")

    if provider.error:
        print(f"Status: FAILED - {provider.error}")
        return

    print("Status: SUCCESS")
    print(f"Evidence retrieved: {provider.evidence_count}")
    print(f"Duration: {provider.duration:.2f}s")


async def main(query: str, max_results: int, max_context_tokens: int):
    load_dotenv()

    print("\n========== INITIALIZING COMPONENTS ==========")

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

    online_provider = OnlineKnowledgeProvider(
        search_provider=TavilyProvider(),
        extraction_mode="search_only",
    )

    timed_local = TimedKnowledgeProvider("local", local_provider)
    timed_online = TimedKnowledgeProvider("online", online_provider)

    orchestrator = HybridKnowledgeOrchestrator(
        local_provider=timed_local,
        online_provider=timed_online,
    )

    context_builder = ContextBuilder(
        max_context_tokens=max_context_tokens,
        max_evidence=10,
    )

    request = KnowledgeRequest(
        query=query,
        max_results=max_results,
    )

    print(f"Query: {query}")
    print(f"Chroma collection: web_knowledge")
    print(f"Chroma chunks: {vector_store.count()}")
    print(f"Max results per provider: {max_results}")

    print("\n========== RUNNING HYBRID RETRIEVAL ==========")

    started_at = time.perf_counter()
    hybrid_result = await orchestrator.retrieve(request)
    total_duration = time.perf_counter() - started_at

    local_evidence = (
        timed_local.result.evidence
        if timed_local.result
        else []
    )

    online_evidence = (
        timed_online.result.evidence
        if timed_online.result
        else []
    )

    raw_count = len(local_evidence) + len(online_evidence)
    unique_count = len(hybrid_result.evidence)
    duplicate_count = raw_count - unique_count

    duplicate_rate = (
        duplicate_count / raw_count
        if raw_count
        else 0.0
    )

    print("\n========== PROVIDER RESULTS ==========")
    print_provider_status(timed_local)
    print_provider_status(timed_online)

    print("\n========== MERGING RESULTS ==========")
    print(f"Raw evidence: {raw_count}")
    print(f"Unique evidence: {unique_count}")
    print(f"Duplicate evidence removed: {duplicate_count}")
    print(f"Duplicate rate: {duplicate_rate:.2%}")

    final_local_count = sum(
        item.provider == "local_chroma"
        for item in hybrid_result.evidence
    )

    final_online_count = sum(
        item.provider != "local_chroma"
        for item in hybrid_result.evidence
    )

    print("\n========== FINAL SOURCE CONTRIBUTION ==========")
    print(f"Local evidence retained: {final_local_count}")
    print(f"Online evidence retained: {final_online_count}")

    context = context_builder.build(hybrid_result)

    print("\n========== CONTEXT BUILDER ==========")
    print(f"Evidence included: {context.included_evidence_count}")
    print(f"Evidence omitted: {context.omitted_evidence_count}")
    print(f"Estimated context tokens: {context.estimated_tokens}")
    print(f"Context token budget: {max_context_tokens}")

    print("\n========== RETRIEVAL PERFORMANCE ==========")
    print(f"Local duration: {timed_local.duration:.2f}s")
    print(f"Online duration: {timed_online.duration:.2f}s")
    print(f"Hybrid retrieval wall time: {total_duration:.2f}s")

    print("\n========== EVALUATION SUMMARY ==========")
    print(
        f"Evidence utilization: "
        f"{context.included_evidence_count / unique_count:.2%}"
        if unique_count
        else "Evidence utilization: N/A"
    )

    print("\nNote: This script evaluates retrieval diagnostics,")
    print("not factual relevance or answer quality.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate hybrid local + online retrieval."
    )

    parser.add_argument(
        "query",
        help="Question to evaluate.",
    )

    parser.add_argument(
        "--max-results",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=4000,
    )

    args = parser.parse_args()

    asyncio.run(
        main(
            query=args.query,
            max_results=args.max_results,
            max_context_tokens=args.max_context_tokens,
        )
    )
