import sys

from fastembed import TextEmbedding

from config import EMBEDDING_MODEL_NAME, MODEL_CACHE_DIR
from db import get_connection
from embed_and_load import vector_to_pg_literal
from retrieval import SearchResult, detect_drugs, hybrid_search

def pure_vector_search(conn, query_vector_literal: str, top_k: int = 5) -> list[SearchResult]:
    
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT d.drug_name, s.section_title, c.chunk_text,
                   c.embedding <=> %s::vector AS distance
            FROM chunks c
            JOIN sections s ON s.section_id = c.section_id
            JOIN drugs d    ON d.drug_id    = c.drug_id
            ORDER BY distance
            LIMIT %s;
            """,
            (query_vector_literal, top_k),
        )
        return [SearchResult(*row) for row in cur.fetchall()]

    

def print_results(title: str, results: list[SearchResult]) -> None:
    print(f"\n--- {title} ---")
    if not results:
        print("  (no results)")
        return
    for i, r in enumerate(results, 1):
        print(f"  {i}. [{r.drug_name} — {r.section_title}]  (distance: {r.distance:.4f})")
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

        print_results("Pure vector search (Phase 5)", pure_vector_search(conn, query_literal, top_k))

        print_results(
            "Hybrid search (Phase 6)",
            hybrid_search(conn, query_literal, question, top_k, drug_matches=drug_matches),
        )
    finally:
        conn.close()



if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "what to do in case of acetaminophen overdose?"
    compare(question)