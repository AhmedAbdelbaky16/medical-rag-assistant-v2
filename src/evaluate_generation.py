"""
Run the evaluation questions through the full pipeline (retrieval, answer,
faithfulness check) and report answer-level metrics.

    python src/evaluate_generation.py --label baseline --limit 3

Slow: every question is two model calls. Try --limit 3 first. The provider
and model come from .env (LLM_PROVIDER), as in ask.py. Results are saved
after every question to eval_runs/generation_<label>.json, so a long run
that stops part-way keeps what it finished.
"""

import argparse
import json
import time

import requests
from fastembed import TextEmbedding

from config import EMBEDDING_MODEL_NAME, LLM_PROVIDER, MODEL_CACHE_DIR, PROJECT_ROOT
from db import get_connection
from embed_and_load import vector_to_pg_literal
from eval_metrics import aggregate_generation, keyword_coverage, result_matches
from eval_set import EVAL_QUESTIONS
from generate import check_faithfulness, collect_warnings, generate_answer, model_name
from retrieval import detect_drugs, hybrid_search

RESULTS_DIR = PROJECT_ROOT / "eval_runs"


def save(path, label, per_question) -> dict:
    aggregate = aggregate_generation(per_question)
    path.write_text(json.dumps(
        {"label": label, "provider": LLM_PROVIDER, "model": model_name(),
         "aggregate": aggregate, "per_question": per_question},
        indent=2, ensure_ascii=False,
    ), encoding="utf-8")
    return aggregate


def run(label: str, limit: int | None, top_k: int) -> None:
    questions = EVAL_QUESTIONS[:limit] if limit else EVAL_QUESTIONS
    print(f"Generation: {LLM_PROVIDER} ({model_name()}) — {len(questions)} questions")
    print(f"Loading {EMBEDDING_MODEL_NAME}...")
    embedder = TextEmbedding(model_name=EMBEDDING_MODEL_NAME, cache_dir=str(MODEL_CACHE_DIR))

    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"generation_{label}.json"
    per_question = []

    for i, eval_q in enumerate(questions, 1):
        print(f"\n[{i}/{len(questions)}] {eval_q.question}")
        record = {"question": eval_q.question, "category": eval_q.category,
                  "in_scope": eval_q.in_scope}
        start = time.perf_counter()

        query_vector = list(embedder.query_embed([eval_q.question]))[0]
        conn = get_connection()
        try:
            drug_matches = detect_drugs(conn, eval_q.question)
            results = hybrid_search(
                conn, vector_to_pg_literal(query_vector), eval_q.question, top_k,
                drug_matches=drug_matches,
            )
        finally:
            conn.close()                       # not held open during model calls

        try:
            response = generate_answer(eval_q.question, results)
            faithfulness = (
                check_faithfulness(response["answer"], response["context"])
                if response["sources"] and not response["parse_error"]
                else {"supported": None, "explanation": "not checked"}
            )
        except (requests.RequestException, RuntimeError, ValueError) as e:
            record.update(error=str(e), seconds=time.perf_counter() - start)
            per_question.append(record)
            save(path, label, per_question)
            print(f"  ERROR: {e}")
            continue

        sources = response["sources"]
        cited_expected = any(
            result_matches(sources[n - 1], eval_q.expected_drug, eval_q.expected_section_keywords)
            for n in response["cited_sources"]
        ) if eval_q.expected_drug else False
        found, missing = keyword_coverage(response["answer"], eval_q.answer_keywords)

        record.update(
            answer=response["answer"],
            sufficient_context=response["sufficient_context"],
            warnings=collect_warnings(response),
            cited_sources=response["cited_sources"],
            cited_expected_source=cited_expected,
            answer_keywords_found=found,
            answer_keywords_missing=missing,
            faithfulness_supported=faithfulness["supported"],
            faithfulness_explanation=faithfulness["explanation"],
            seconds=round(time.perf_counter() - start, 1),
        )
        per_question.append(record)
        save(path, label, per_question)

        mark = {True: "✓", False: "✗", None: "?"}[faithfulness["supported"]]
        print(f"  faithfulness {mark} | cited {response['cited_sources']} "
              f"| warnings {record['warnings']} | missing {missing} | {record['seconds']}s")

    aggregate = save(path, label, per_question)
    print(f"\n{'=' * 50}\nGENERATION — {label} — {LLM_PROVIDER} ({model_name()})\n{'=' * 50}")
    for k, v in aggregate.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate answers on the eval set.")
    parser.add_argument("--label", default="run", help="name for this run, e.g. baseline")
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    run(args.label, args.limit, args.top_k)
