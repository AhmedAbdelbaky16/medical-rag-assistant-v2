import logging
from db import get_connection
from fastembed import TextEmbedding
from config import EMBEDDING_MODEL_NAME, EMBEDDING_DIM, EMBEDDING_BATCH_SIZE, MODEL_CACHE_DIR

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)


def fetch_chunks_needing_embeddings(conn) -> list[tuple]:
    with conn.cursor() as cur:
        cur.execute("SELECT chunk_id, chunk_text FROM chunks "
                    "WHERE embedding IS NULL ORDER BY chunk_id;")
        return cur.fetchall()
                    

def update_embedding(conn, chunk_id: int, vector) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE chunks SET embedding = %s::vector WHERE chunk_id = %s;",
            (vector_to_pg_literal(vector), chunk_id),
        )


def vector_to_pg_literal(vector) -> str:
    return "[" + ",".join(str(float(x)) for x in vector) + "]" #"[0.021,-0.113,0.087,0.045]"


def create_similarity_index(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_chunks_embedding
            ON chunks USING hnsw (embedding vector_cosine_ops); 
            """
        ) #or ivfflat
    conn.commit()
    log.info("Similarity index ready.")


def embed_all_chunks():
    log.info(f"Loading embedding model {EMBEDDING_MODEL_NAME} (downloads on first run)...")
    model = TextEmbedding(model_name=EMBEDDING_MODEL_NAME, cache_dir=str(MODEL_CACHE_DIR))
    log.info("Model loaded.")
    conn = get_connection()
    try: 
        rows = fetch_chunks_needing_embeddings(conn)
        log.info(f"Found {len(rows)} chunks needing embeddings.")
        if not rows:
            log.info("Nothing to do.")
            return

        chunk_ids = [r[0] for r in rows]
        texts = [r[1] for r in rows] 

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
    embed_all_chunks()