import sys

from fastembed import TextEmbedding

from config import EMBEDDING_MODEL_NAME, MODEL_CACHE_DIR
from db import get_connection
from embed_and_load import vector_to_pg_literal
from retrieval import SearchResult, detect_drugs, hybrid_search, vector_search


    

def print_results(title: str, results: list[SearchResult]) -> None:
    print(f"\n--- {title} ---")
    if not results:
        print("  (no results)")
        return
    for i, r in enumerate(results, 1):
        boosted = "  [boosted]" if r.score < r.distance else ""
        print(f"  {i}. ({r.source}) [{r.drug_name} — {r.section_title}]  "
              f"(distance: {r.distance:.4f}){boosted}")
        print(f"     {r.chunk_text[:120]}...")




def compare(question: str, top_k: int = 5) -> None:
    print(f"Loading {EMBEDDING_MODEL_NAME}...")
    model = TextEmbedding(model_name=EMBEDDING_MODEL_NAME, cache_dir=str(MODEL_CACHE_DIR))
    query_vector = list(model.query_embed([question]))[0]
    query_literal = vector_to_pg_literal(query_vector)
    conn = get_connection()
    try:
        print(f"\nQuestion: {question}")

        drug_matches = detect_drugs(conn, question)
        if drug_matches:
            for m in drug_matches:
                print(f"Detected drug: {m.drug_name} (drug_id={m.drug_id}, matched '{m.matched_term}')")
        else:
            print("Detected drug: none (searching all drugs)")

        print_results(
            "Pure vector search (Phase 5)",
            vector_search(conn, query_literal, top_k, exclude_packaging=False),
        )

        print_results(
            "Hybrid search (Phase 6)",
            hybrid_search(conn, query_literal, question, top_k, drug_matches=drug_matches),
        )
    finally:
        conn.close()



if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "what to do in case of acetaminophen overdose?"
    compare(question)