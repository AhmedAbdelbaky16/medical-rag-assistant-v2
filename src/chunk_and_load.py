import logging
from tokenizers import Tokenizer
from db import get_connection
from typing import Callable
from chunking import chunk_section_text
from config import (
    EMBEDDING_MODEL_NAME,
    CHUNK_TARGET_TOKENS,
    CHUNK_MAX_TOKENS,
    CHUNK_OVERLAP_TOKENS,
)


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)


def load_tokenizer() -> Tokenizer:
    log.info(f"Loading tokenizer for {EMBEDDING_MODEL_NAME} (downloads on first run)...")
    tokenizer = Tokenizer.from_pretrained(EMBEDDING_MODEL_NAME)
    tokenizer.no_truncation()
    log.info("Tokenizer loaded.")
    return tokenizer


def make_token_counter(tokenizer: Tokenizer) -> Callable[[str], int]:
    def count_tokens(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False).ids)
    return count_tokens

def fetch_all_sections(conn) -> list[tuple]:
    with conn.cursor() as cur:
        cur.execute("SELECT section_id, drug_id, section_text FROM sections ORDER BY section_id;")
        return cur.fetchall()




def delete_existing_chunks(conn, section_id: int):
    with conn.cursor() as cur:
        cur.execute("DELETE FROM chunks WHERE section_id = %s;", (section_id,))



def insert_chunk(conn, section_id: int, drug_id: int, chunk_index: int, text: str, token_count: int):
    
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO chunks (section_id, drug_id, chunk_index, chunk_text, token_count)
            VALUES (%s, %s, %s, %s, %s);
            """,
            (section_id, drug_id, chunk_index, text, token_count),
        )





def chunk_all_sections():
    tokenizer = load_tokenizer()
    count_tokens = make_token_counter(tokenizer)
    conn = get_connection()
    
    try:
        sections = fetch_all_sections(conn)
        log.info(f"Found {len(sections)} sections to chunk.")
        total_chunks = 0
        sections_split = 0

        for section_id, drug_id, section_text in sections:
            chunks = chunk_section_text(
                text=section_text,
                count_tokens=count_tokens,
                target_tokens=CHUNK_TARGET_TOKENS,
                max_tokens=CHUNK_MAX_TOKENS,
                overlap_tokens=CHUNK_OVERLAP_TOKENS,)

            delete_existing_chunks(conn, section_id)
            for chunk in chunks:
                insert_chunk(conn, section_id, drug_id, chunk.chunk_index, chunk.text, chunk.token_count)

            total_chunks += len(chunks)
            if len(chunks) > 1:
                sections_split += 1

            conn.commit()

        log.info(
            f"Done. {len(sections)} sections -> {total_chunks} chunks "
            f"({sections_split} sections were split into multiple chunks)."
        )

    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
        

if __name__ == "__main__":
    chunk_all_sections()