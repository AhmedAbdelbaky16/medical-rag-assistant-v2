import logging
import sys

import requests
from fastembed import TextEmbedding

from config import EMBEDDING_MODEL_NAME, MODEL_CACHE_DIR, LLM_PROVIDER
from db import get_connection
from embed_and_load import vector_to_pg_literal
from generate import check_faithfulness, emergency_notice, find_reassuring_language, generate_answer, model_name
from retrieval import detect_drugs, hybrid_search

from drug_names import format_drug_name

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def ask(question: str, top_k: int = 5, run_faithfulness_check: bool = True) -> None:
    notice = emergency_notice(question)
    if notice:
        print(f"\n🚨 {notice}\n")
    print(f"Loading {EMBEDDING_MODEL_NAME}...")
    embedder = TextEmbedding(model_name=EMBEDDING_MODEL_NAME, cache_dir=str(MODEL_CACHE_DIR))
    query_vector = list(embedder.query_embed([question]))[0]
    query_literal = vector_to_pg_literal(query_vector)

    conn = get_connection()
    try:
        drug_matches = detect_drugs(conn, question)
        names = ", ".join(m.drug_name for m in drug_matches) or "none (all drugs)"
        print(f"Detected drug(s): {names}")

        results = hybrid_search(conn, query_literal, question, top_k, drug_matches=drug_matches)
    finally:
        conn.close()                      # the LLM calls below don't need the database

    if not results:
        print("\nNo relevant chunks found.")
        return

    print(f"Generating answer with {LLM_PROVIDER} ({model_name()})...")
    try:
        response = generate_answer(question, results)
    except requests.ConnectionError:
        print(f"\n⚠️  Could not reach {LLM_PROVIDER}. "
              f"Is it running / is the network available?")
        return
    except (requests.RequestException, RuntimeError, ValueError) as e:
        print(f"\n⚠️  Could not generate an answer: {e}")
        return

    print(f"\n{'=' * 60}\nQuestion: {question}\n{'=' * 60}\n")

    if response["parse_error"]:
        print("⚠️  The model's response couldn't be parsed.\n")

    print(f"Answer: {response['answer']}\n")
    

    if response["sufficient_context"] is False:
        print("⚠️  Model flagged: the sources may not fully answer this question.\n")

    if (
        response["answer"]
        and not response["parse_error"]
        and not response["cited_sources"]
        and response["sufficient_context"] is not False
    ):
        print("⚠️  Citation check: the answer cites no sources — "
              "its claims cannot be traced.\n")

    reassuring = find_reassuring_language(response["answer"])
    if reassuring:
        print(f"⚠️  Safety check: the answer contains reassuring language "
              f"({', '.join(reassuring)}). Verify against the risks in the sources.\n")

    print("Sources:")
    for i, r in enumerate(response["sources"], 1):
        mark = "✓" if i in response["cited_sources"] else " "
        name = format_drug_name(r.drug_name, r.generic_name)
        print(f"  [{mark}] Source {i}: ({r.source}) {name} — {r.section_title}"
              f"  (distance {r.distance:.4f})")

    if run_faithfulness_check and not response["parse_error"] and response["sources"]:
        print("\nRunning faithfulness check...")
        check = check_faithfulness(response["answer"], response["context"])
        if check["supported"] is True:
            print(f"✓ Faithfulness check passed: {check['explanation']}")
        elif check["supported"] is False:
            print(f"⚠️  Faithfulness check FAILED: {check['explanation']}")
        else:
            print(f"(Faithfulness check inconclusive: {check['explanation']})")


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "what is the max daily dose of ibuprofen?"
    ask(question)