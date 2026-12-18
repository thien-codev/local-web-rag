import json
from pathlib import Path

path = Path(
    "data/evaluation/hybrid/benchmark_judgments.json"
)

data = json.loads(path.read_text())

for item in data:
    print("\n" + "=" * 90)
    print(f"{item['query_id']}: {item['query']}")

    for candidate in item["candidates"]:
        print("\n" + "-" * 80)
        print(f"ID: {candidate['candidate_id']}")
        print(f"Title: {candidate['title']}")
        print(f"Providers: {candidate['providers']}")
        print(f"Current label: {candidate['relevant']}")
        print(f"URL: {candidate['source_url']}")
        print(f"\nContent:\n{candidate['content'][:700]}")

        answer = input("\nRelevant? [y/n/Enter=keep]: ").strip().lower()

        if answer == "y":
            candidate["relevant"] = True
        elif answer == "n":
            candidate["relevant"] = False

    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False)
    )

print("\nReview completed.")
