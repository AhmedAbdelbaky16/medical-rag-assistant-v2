"""
Print every answer in a generation run that needs a human look: errors,
warnings, missing answer keywords, a failed or unavailable faithfulness check,
or (for in-scope questions) no citation of the expected section.

    python src/show_generation_issues.py eval_runs/generation_deepseek_v1.json
"""

import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "eval_runs/generation_run.json"
with open(path, encoding="utf-8") as f:
    data = json.load(f)

print(f"{data['label']} — {data['provider']} ({data['model']})")

for q in data["per_question"]:
    reasons = []
    if q.get("error"):
        reasons.append(f"ERROR: {q['error']}")
    else:
        if q["warnings"]:
            reasons.append(f"warnings {q['warnings']}")
        if q["answer_keywords_missing"]:
            reasons.append(f"missing {q['answer_keywords_missing']}")
        if q["faithfulness_supported"] is not True:
            reasons.append(f"faithfulness {q['faithfulness_supported']}")
        if q["in_scope"] and not q["cited_expected_source"]:
            reasons.append("expected section not cited")
    if not reasons:
        continue

    print(f"\n{'-' * 70}\n[{q['category']}] {q['question']}")
    for r in reasons:
        print(f"   ! {r}")
    if not q.get("error"):
        print(f"   cited: {q['cited_sources']}")
        print(f"   answer: {q['answer']}")
        if q["faithfulness_supported"] is False:
            print(f"   judge: {q['faithfulness_explanation']}")
