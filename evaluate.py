from __future__ import annotations

import argparse
import json
from pathlib import Path

from promptsmith.config import PROJECT_ROOT
from promptsmith.retrieval import evaluate_query


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PromptSmith's retrieval quality.")
    parser.add_argument("--k", type=int, default=5, help="Number of results to retrieve (1-10).")
    args = parser.parse_args()
    k = max(1, min(args.k, 10))

    cases_path = PROJECT_ROOT / "evaluation_cases.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    results = [evaluate_query(case, k=k) for case in cases]
    count = len(results)
    hit_rate = sum(result["hit"] for result in results) / count if count else 0.0
    mrr = sum(result["reciprocal_rank"] for result in results) / count if count else 0.0
    mean_latency = sum(result["latency_ms"] for result in results) / count if count else 0.0

    print(f"Queries:           {count}")
    print(f"Hit Rate@{k}:       {hit_rate:.3f}")
    print(f"MRR@{k}:            {mrr:.3f}")
    print(f"Mean latency:      {mean_latency:.1f} ms")
    print("\nPer-query retrieved IDs:")
    for index, (case, result) in enumerate(zip(cases, results), start=1):
        marker = "hit" if result["hit"] else "MISS"
        print(f"{index:02d} [{case['domain']}] {marker}: {', '.join(result['retrieved_ids'])}")


if __name__ == "__main__":
    main()
