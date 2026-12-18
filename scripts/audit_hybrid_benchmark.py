import hashlib
import json

CANDIDATES_PATH = "data/evaluation/hybrid/benchmark_candidates.json"
JUDGMENTS_PATH = "data/evaluation/hybrid/benchmark_judgments.json"


def get_id(evidence):
    content = " ".join(evidence["content"].lower().split())
    if not content:
        return None
    return hashlib.sha256(content.encode()).hexdigest()[:12]


with open(CANDIDATES_PATH) as f:
    candidates = json.load(f)

with open(JUDGMENTS_PATH) as f:
    judgments = json.load(f)

for result, judgment in zip(candidates, judgments):
    labels = {
        item["candidate_id"]: item["relevant"]
        for item in judgment["candidates"]
    }

    relevant_count = sum(v is True for v in labels.values())
    irrelevant_count = sum(v is False for v in labels.values())

    print("\n" + "=" * 75)
    print(f"{result['query_id']}: {result['query']}")
    print(
        f"Judgments: {relevant_count} relevant, "
        f"{irrelevant_count} irrelevant"
    )

    for strategy in ("local", "online", "hybrid"):
        evidence = result[strategy]["evidence"]
        print(f"\n{strategy.upper()} ranking:")

        for rank, item in enumerate(evidence, start=1):
            item_id = get_id(item)
            label = labels.get(item_id, "MISSING")

            print(
                f"{rank}. relevant={str(label):<5} "
                f"provider={item['provider']:<15} "
                f"title={item['title']}"
            )

