import argparse
import asyncio
import json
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
from app.knowledge.services.hybrid_knowledge_orchestrator import (
    HybridKnowledgeOrchestrator,
)
from app.knowledge.schemas.knowledge import KnowledgeRequest
from app.knowledge.vector_stores.chroma_vector_store import (
    ChromaVectorStore,
)
from app.research.providers.search.tavily_provider import TavilyProvider


QUERIES_PATH = Path(
    "data/evaluation/hybrid/benchmark_queries.json"
)

OUTPUT_PATH = Path(
    "data/evaluation/hybrid/benchmark_candidates.json"
)


async def collect_query(
    query_data,
    local_provider,
    online_provider,
    max_results,
):
    query = query_data["query"]

    request = KnowledgeRequest(
        query=query,
        max_results=max_results,
    )

    results = await asyncio.gather(
        local_provider.retrieve(request),
        online_provider.retrieve(request),
        return_exceptions=True,
    )

    local_result, online_result = results

    local_evidence = (
        local_result.evidence
        if not isinstance(local_result, Exception)
        else []
    )

    online_evidence = (
        online_result.evidence
        if not isinstance(online_result, Exception)
        else []
    )

    hybrid_evidence = (
        HybridKnowledgeOrchestrator._merge_evidence(
            [
                result
                for result in results
                if not isinstance(result, Exception)
            ]
        )
    )

    def serialize(evidence):
        return [
            item.model_dump(mode="json")
            for item in evidence
        ]

    return {
        "query_id": query_data["query_id"],
        "query": query,
        "local": {
            "error": str(local_result)
            if isinstance(local_result, Exception)
            else None,
            "evidence": serialize(local_evidence),
        },
        "online": {
            "error": str(online_result)
            if isinstance(online_result, Exception)
            else None,
            "evidence": serialize(online_evidence),
        },
        "hybrid": {
            "evidence": serialize(hybrid_evidence),
        },
    }


async def main(max_results):
    load_dotenv()

    queries = json.loads(QUERIES_PATH.read_text())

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

    print(f"Benchmark queries: {len(queries)}")
    print(f"Chroma chunks: {vector_store.count()}")
    print(f"Results per provider: {max_results}")

    output = []

    for index, query_data in enumerate(queries, start=1):
        print(
            f"\n[{index}/{len(queries)}] "
            f"{query_data['query']}"
        )

        result = await collect_query(
            query_data,
            local_provider,
            online_provider,
            max_results,
        )

        print(
            f"Local: {len(result['local']['evidence'])}, "
            f"Online: {len(result['online']['evidence'])}, "
            f"Hybrid: {len(result['hybrid']['evidence'])}"
        )

        if result["local"]["error"]:
            print(f"Local error: {result['local']['error']}")

        if result["online"]["error"]:
            print(f"Online error: {result['online']['error']}")

        output.append(result)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(output, indent=2, ensure_ascii=False)
    )

    print("\n========== COLLECTION COMPLETE ==========")
    print(f"Saved: {OUTPUT_PATH}")
    print(f"Queries collected: {len(output)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-results",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    asyncio.run(main(args.max_results))
