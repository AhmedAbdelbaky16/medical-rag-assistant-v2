import sys

from fastembed import TextEmbedding

from config import EMBEDDING_MODEL_NAME, MODEL_CACHE_DIR
from db import get_connection
from embed_and_load import vector_to_pg_literal


def search(question: str, top_k: int = 5):
    print(f"Loading {EMBEDDING_MODEL_NAME}...")
    model = TextEmbedding(model_name=EMBEDDING_MODEL_NAME, cache_dir=str(MODEL_CACHE_DIR))

    query_vector = list(model.query_embed([question]))[0]
    query_literal = vector_to_pg_literal(query_vector)

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT d.drug_name, s.section_title, c.chunk_text,
                       c.embedding <=> %s::vector AS distance
                FROM chunks c
                JOIN sections s ON c.section_id = s.section_id
                JOIN drugs d    ON c.drug_id    = d.drug_id
                ORDER BY distance
                LIMIT %s;
                """,
                (query_literal, top_k),
            )
            rows = cur.fetchall() #("Acetylcysteine", "PRECAUTIONS", "Occasionally severe and persistent vomiting...", 0.19913)

        print(f"\nQuestion: {question}\n")
        print(f"Top {top_k} matches:\n")
        for i, (drug_name, section_title, chunk_text, distance) in enumerate(rows, 1):
            preview = chunk_text[:200]
            print(f"{i}. [{drug_name} — {section_title}]  (distance: {distance:.4f})")
            print(f"   {preview}...\n")
    finally:
        conn.close()


if __name__ == "__main__": #["what", "are", "the", "reactions", "may"]
    question = " ".join(sys.argv[1:]) or "what are the reactions may occur in case of overdosage fish_oil?"
    search(question)

    #what to do in case of overdose acetaminophen?