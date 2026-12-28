"""
Print every scored question that did not get the right section at rank 1,
with the drugs detected and the results returned.

    python src/show_eval_misses.py eval_runs/retrieval_baseline.json
"""

import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "eval_runs/retrieval_baseline.json"
with open(path, encoding="utf-8") as f:
    data = json.load(f)

for q in data["per_question"]:
    if not q["scored"] or q["rank"] == 1:
        continue
    print(f"\n[rank {q['rank']}] {q['question']}")
    print(f"   detected: {q['detected_drugs']}")
    for i, r in enumerate(q["results"], 1):
        print(f"   {i}. {r}")