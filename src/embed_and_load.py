import argparse
import logging

from fastembed import TextEmbedding

from config import EMBEDDING_MODEL_NAME, EMBEDDING_DIM, EMBEDDING_BATCH_SIZE, MODEL_CACHE_DIR
from db import get_connection

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)


def build_embedding_text(drug_name: str, generic_name: str | None,
                         section_title: str, chunk_text: str) -> str:
    """
    Text that is embedded for a chunk: a header naming the drug and section,
    then the chunk itself. The header gives short chunks the context a reader
    sees on the label (e.g. a "Uses" list that never says "uses" or the drug
    name). Only the embedding uses this text; chunk_text in the database and
    in prompts is unchanged.
    """
    if generic_name and generic_name.strip().lower() != drug_name.strip().lower():
        names = f"{generic_name.strip()} ({drug_name.strip()})"
    else:
        names = drug_name.strip()
    return f"{names} — {section_title.strip()}\n{chunk_text}"


def fetch_chunks_needing_embeddings(conn) -> list[tuple]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.chunk_id, d.drug_name, d.generic_name, s.section_title, c.chunk_text
            FROM chunks c
            JOIN sections s ON s.section_id = c.section_id
            JOIN drugs d ON d.drug_id = c.drug_id
            WHERE c.embedding IS NULL
            ORDER BY c.chunk_id;
            """
        )
        return cur.fetchall()


def clear_embeddings(conn) -> None:
    """Drop the index and reset every embedding, so all chunks are re-embedded."""
    with conn.cursor() as cur:
        cur.execute("DROP INDEX IF EXISTS idx_chunks_embedding;")
        cur.execute("UPDATE chunks SET embedding = NULL;")
    conn.commit()
    log.info("Dropped the similarity index and cleared all embeddings.")


def update_embedding(conn, chunk_id: int, vector) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE chunks SET embedding = %s::vector WHERE chunk_id = %s;",
            (vector_to_pg_literal(vector), chunk_id),
        )


def vector_to_pg_literal(vector) -> str:
    return "[" + ",".join(str(float(x)) for x in vector) + "]"   # "[0.021,-0.113,...]"


def create_similarity_index(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_chunks_embedding
            ON chunks USING hnsw (embedding vector_cosine_ops);
            """
        )
    conn.commit()
    log.info("Similarity index ready.")


def embed_all_chunks(rebuild: bool = False) -> None:
    log.info(f"Loading embedding model {EMBEDDING_MODEL_NAME} (downloads on first run)...")
    model = TextEmbedding(model_name=EMBEDDING_MODEL_NAME, cache_dir=str(MODEL_CACHE_DIR))
    log.info("Model loaded.")

    conn = get_connection()
    try:
        if rebuild:
            clear_embeddings(conn)

        rows = fetch_chunks_needing_embeddings(conn)
        log.info(f"Found {len(rows)} chunks needing embeddings.")
        if not rows:
            log.info("Nothing to do.")
            create_similarity_index(conn)          # make sure the index exists
            return

        chunk_ids = [r[0] for r in rows]
        texts = [build_embedding_text(r[1], r[2], r[3], r[4]) for r in rows]
        log.info(f"Example embedding text:\n{texts[0][:200]}")

        embedded = 0
        for batch_start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
            batch_ids = chunk_ids[batch_start:batch_start + EMBEDDING_BATCH_SIZE]
            batch_texts = texts[batch_start:batch_start + EMBEDDING_BATCH_SIZE]

            vectors = list(model.passage_embed(batch_texts))

            if len(vectors[0]) != EMBEDDING_DIM:
                raise ValueError(f"Model returned {len(vectors[0])} dims, schema expects {EMBEDDING_DIM}.")

            for chunk_id, vector in zip(batch_ids, vectors):
                update_embedding(conn, chunk_id, vector)

            conn.commit()
            embedded += len(batch_ids)

            if embedded % 1000 < EMBEDDING_BATCH_SIZE or embedded == len(texts):
                log.info(f"Embedded {embedded}/{len(texts)} chunks...")

        create_similarity_index(conn)
        log.info(f"Done. Embedded {embedded} chunks.")

    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Embed chunks into pgvector.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Clear all embeddings and re-embed every chunk (e.g. after changing "
             "build_embedding_text). Without it, only chunks with no embedding are embedded.",
    )
    args = parser.parse_args()
    embed_all_chunks(rebuild=args.rebuild)