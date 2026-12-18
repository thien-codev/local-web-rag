import argparse
import asyncio
import json
from pathlib import Path
from statistics import mean

from app.knowledge.embedders.ollama_embedding_provider import (
    OllamaEmbeddingProvider,
)
from app.knowledge.evaluation.retrieval_metrics import (
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.knowledge.vector_stores.chroma_vector_store import ChromaVectorStore


DEFAULT_DATASET_PATH = Path("data/evaluation/retrieval_dataset.json")
CHROMA_PATH = Path(".data/chroma")
DEFAULT_COLLECTION_NAME = "web_knowledge"
DEFAULT_TOP_K = 5


def load_dataset(dataset_path: Path) -> dict:
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {dataset_path}"
        )

    with dataset_path.open(encoding="utf-8") as file:
        dataset = json.load(file)

    queries = dataset.get("queries")

    if not isinstance(queries, list) or not queries:
        raise ValueError(
            "Dataset must contain a non-empty queries list."
        )

    for item in queries:
        if not item.get("query"):
            raise ValueError(f"Query text is missing: {item}")

        if not item.get("relevant_chunk_ids"):
            raise ValueError(
                f"Ground-truth labels are empty for query: {item.get('id')}"
            )

    return dataset


async def evaluate() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate semantic retrieval quality."
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the retrieval evaluation dataset.",
    )

    parser.add_argument(
        "--collection",
        type=str,
        default=None,
        help="ChromaDB collection name. Overrides dataset metadata.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Number of chunks to retrieve for each query.",
    )

    parser.add_argument(
        "--max-distance",
        type=float,
        default=None,
        help="Optional maximum cosine distance for retrieved chunks.",
    )

    args = parser.parse_args()

    if args.top_k < 1:
        raise ValueError("--top-k must be greater than zero.")

    dataset = load_dataset(args.dataset)

    collection_name = (
        args.collection
        or dataset.get("collection_name")
        or DEFAULT_COLLECTION_NAME
    )

    embedding_provider = OllamaEmbeddingProvider(
        model="nomic-embed-text:latest",
    )

    vector_store = ChromaVectorStore(
        persistence_path=CHROMA_PATH,
        collection_name=collection_name,
    )

    total_chunks = vector_store.count()

    if total_chunks == 0:
        raise RuntimeError(
            f"ChromaDB collection is empty: {collection_name}"
        )

    print("=" * 80)
    print("RETRIEVAL EVALUATION")
    print("=" * 80)
    print(f"Dataset: {dataset['dataset_name']}")
    print(f"Dataset path: {args.dataset}")
    print(f"Collection: {collection_name}")
    print(f"Queries: {len(dataset['queries'])}")
    print(f"Total indexed chunks: {total_chunks}")
    print(f"Top K: {args.top_k}")
    print(f"Max distance: {args.max_distance}")

    query_results: list[list[str]] = []
    relevant_by_query: list[set[str]] = []
    precision_scores: list[float] = []
    recall_scores: list[float] = []

    for item in dataset["queries"]:
        query_id = item["id"]
        query = item["query"]
        relevant_ids = set(item["relevant_chunk_ids"])

        query_embedding = await embedding_provider.embed_query(query)

        results = vector_store.search(
            query_embedding=query_embedding,
            limit=args.top_k,
            max_distance=args.max_distance,
        )

        retrieved_ids = [
            result.chunk.id
            for result in results
        ]

        precision = precision_at_k(
            retrieved_ids,
            relevant_ids,
            args.top_k,
        )

        recall = recall_at_k(
            retrieved_ids,
            relevant_ids,
            args.top_k,
        )

        rr = reciprocal_rank(
            retrieved_ids,
            relevant_ids,
        )

        query_results.append(retrieved_ids)
        relevant_by_query.append(relevant_ids)
        precision_scores.append(precision)
        recall_scores.append(recall)

        print("\n" + "-" * 80)
        print(f"{query_id}: {query}")
        print(f"Relevant chunks: {len(relevant_ids)}")
        print(f"Retrieved chunks: {len(retrieved_ids)}")

        for rank, result in enumerate(results, start=1):
            chunk_id = result.chunk.id
            is_relevant = chunk_id in relevant_ids
            status = "RELEVANT" if is_relevant else "NOT RELEVANT"

            print(
                f"  Rank {rank} | "
                f"Distance: {result.distance:.4f} | "
                f"{status}"
            )
            print(f"    Chunk ID: {chunk_id}")

        print(f"Precision@{args.top_k}: {precision:.4f}")
        print(f"Recall@{args.top_k}:    {recall:.4f}")
        print(f"Reciprocal Rank:       {rr:.4f}")

    mrr = mean_reciprocal_rank(
        query_results,
        relevant_by_query,
    )

    print("\n" + "=" * 80)
    print("OVERALL EVALUATION RESULTS")
    print("=" * 80)
    print(f"Precision@{args.top_k}: {mean(precision_scores):.4f}")
    print(f"Recall@{args.top_k}:    {mean(recall_scores):.4f}")
    print(f"MRR:                   {mrr:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    asyncio.run(evaluate())
