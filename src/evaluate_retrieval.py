"""
Run the evaluation questions through hybrid retrieval and report
recall@1/3/5 and MRR, overall and per question category.

    python src/evaluate_retrieval.py --label baseline

Fast (no model calls). Results go to eval_runs/retrieval_<label>.json, so
runs before and after a change can be compared.
"""

import argparse
import json

from fastembed import TextEmbedding

from config import EMBEDDING_MODEL_NAME, MODEL_CACHE_DIR, PROJECT_ROOT
from db import get_connection
from drug_names import format_drug_name
from embed_and_load import vector_to_pg_literal
from eval_metrics import aggregate_retrieval, compute_retrieval_metrics, recall_by_category
from eval_set import EVAL_QUESTIONS
from retrieval import detect_drugs, hybrid_search

RESULTS_DIR = PROJECT_ROOT / "eval_runs"


def run(label: str, top_k: int) -> None:
    print(f"Loading {EMBEDDING_MODEL_NAME}...")
    embedder = TextEmbedding(model_name=EMBEDDING_MODEL_NAME, cache_dir=str(MODEL_CACHE_DIR))

    per_question = []
    conn = get_connection()
    try:
        for eval_q in EVAL_QUESTIONS:
            query_vector = list(embedder.query_embed([eval_q.question]))[0]
            drug_matches = detect_drugs(conn, eval_q.question)
            results = hybrid_search(
                conn, vector_to_pg_literal(query_vector), eval_q.question, top_k,
                drug_matches=drug_matches,
            )
            '''results = [
                SearchResult(drug_id=499, drug_name="Warfarin Sodium", section_title="7.3 Drugs that Increase Bleeding Risk",
                 chunk_text="Examples of drugs known to ...", distance=0.274,
                 source="drug", score=0.224, generic_name="Warfarin"),'''
            metrics = compute_retrieval_metrics(results, eval_q)
            metrics["detected_drugs"] = [m.drug_name for m in drug_matches] #eg. ["Tylenol", "Advil"]
            metrics["results"] = [
                f"{format_drug_name(r.drug_name, r.generic_name)} — {r.section_title} "
                f"({r.source}, {r.distance:.3f})\n"
                f"        {' '.join(r.chunk_text.split())[:160]}..."
                for r in results
            ]
            per_question.append(metrics)

            if not metrics["scored"]:
                status = "-"                        # out of scope: not scored
            elif metrics["rank"] == 1:
                status = "✓"
            elif metrics["rank"]:
                status = "~"
            else:
                status = "✗"
            print(f"{status} rank={metrics['rank']}  {eval_q.question}")
            if metrics["scored"] and metrics["rank"] != 1:
                print(f"    top result: {metrics['results'][0] if results else None}")
    finally:
        conn.close()

    aggregate = aggregate_retrieval(per_question)
    by_category = recall_by_category(per_question)

    print(f"\n{'=' * 50}\nRETRIEVAL — {label}\n{'=' * 50}")
    for k, v in aggregate.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
    print("\n  recall@5 by category:")
    for cat, v in by_category.items():
        print(f"    {cat:<15} {v:.2f}")

    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"retrieval_{label}.json"
    path.write_text(json.dumps(
        {"label": label, "top_k": top_k, "aggregate": aggregate,
         "recall@5_by_category": by_category, "per_question": per_question},
        indent=2, ensure_ascii=False,
    ), encoding="utf-8")
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate retrieval on the eval set.")
    parser.add_argument("--label", default="run", help="name for this run, e.g. baseline")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    run(args.label, args.top_k)
