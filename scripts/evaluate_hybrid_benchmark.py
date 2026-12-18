import hashlib
import json
from pathlib import Path

CANDIDATES_PATH = Path(
    "data/evaluation/hybrid/benchmark_candidates.json"
)

JUDGMENTS_PATH = Path(
    "data/evaluation/hybrid/benchmark_judgments.json"
)

TOP_K = 5

STRATEGIES = ("local", "online", "hybrid")


def candidate_id(evidence):
    content = " ".join(
        evidence["content"].lower().split()
    )

    if not content:
        return None

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()[:12]


def calculate_metrics(ranked_ids, relevant_ids, k):
    top_k = ranked_ids[:k]

    relevant_retrieved = sum(
        item_id in relevant_ids
        for item_id in top_k
    )

    precision = relevant_retrieved / k

    recall = (
        relevant_retrieved / len(relevant_ids)
        if relevant_ids
        else 0.0
    )

    reciprocal_rank = 0.0

    for rank, item_id in enumerate(ranked_ids, start=1):
        if item_id in relevant_ids:
            reciprocal_rank = 1 / rank
            break

    hit_rate = float(relevant_retrieved > 0)

    return {
        "precision": precision,
        "recall": recall,
        "mrr": reciprocal_rank,
        "hit_rate": hit_rate,
    }


def main():
    candidates = json.loads(CANDIDATES_PATH.read_text())
    judgments = json.loads(JUDGMENTS_PATH.read_text())

    if len(candidates) != len(judgments):
        raise ValueError(
            "Candidate and judgment query counts do not match."
        )

    totals = {
        strategy: {
            "precision": 0.0,
            "recall": 0.0,
            "mrr": 0.0,
            "hit_rate": 0.0,
        }
        for strategy in STRATEGIES
    }

    query_count = len(candidates)

    for candidate_query, judgment_query in zip(
        candidates, judgments
    ):
        query_id = candidate_query["query_id"]

        if query_id != judgment_query["query_id"]:
            raise ValueError(
                f"Query mismatch: {query_id} vs "
                f"{judgment_query['query_id']}"
            )

        labels = {
            item["candidate_id"]: item["relevant"]
            for item in judgment_query["candidates"]
        }

        if any(value is None for value in labels.values()):
            raise ValueError(
                f"{query_id} still contains unlabeled candidates."
            )

        relevant_ids = {
            item_id
            for item_id, relevant in labels.items()
            if relevant is True
        }

        print(f"\n{'=' * 65}")
        print(f"{query_id}: {candidate_query['query']}")
        print(f"Relevant candidates in pool: {len(relevant_ids)}")

        for strategy in STRATEGIES:
            evidence = candidate_query[strategy]["evidence"]

            ranked_ids = []
            seen = set()

            for item in evidence:
                item_id = candidate_id(item)

                if item_id is None or item_id in seen:
                    continue

                if item_id not in labels:
                    raise ValueError(
                        f"Missing judgment for {query_id}: {item_id}"
                    )

                seen.add(item_id)
                ranked_ids.append(item_id)

            metrics = calculate_metrics(
                ranked_ids,
                relevant_ids,
                TOP_K,
            )

            for metric, value in metrics.items():
                totals[strategy][metric] += value

            print(
                f"{strategy.upper():<8} "
                f"P@{TOP_K}={metrics['precision']:.3f}  "
                f"R@{TOP_K}={metrics['recall']:.3f}  "
                f"RR={metrics['mrr']:.3f}  "
                f"Hit@{TOP_K}={metrics['hit_rate']:.3f}"
            )

    print(f"\n{'=' * 65}")
    print("OVERALL BENCHMARK RESULTS")
    print(f"Queries: {query_count}")
    print(f"Top K: {TOP_K}")
    print(
        "Recall denominator: all relevant candidates "
        "in each query's judged pool."
    )

    for strategy in STRATEGIES:
        metrics = totals[strategy]

        print(f"\n{strategy.upper()}")

        for metric, total in metrics.items():
            average = total / query_count
            print(f"{metric.upper():<12}: {average:.4f}")


if __name__ == "__main__":
    main()
