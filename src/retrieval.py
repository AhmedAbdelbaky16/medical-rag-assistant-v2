import re
from dataclasses import dataclass
from pathlib import Path

MIN_TERM_LENGTH = 4

@dataclass
class DrugMatch:
    drug_id: int
    drug_name: str
    matched_term: str

@dataclass
class SearchResult:
    drug_name: str
    section_title: str
    chunk_text: str
    distance: float

_name_index: list[tuple[str, int, str]] | None = None

def load_drug_name_index(conn) -> list[tuple[str, int, str]]:
    global _name_index
    if _name_index is not None:
        return _name_index

    with conn.cursor() as cur:
        cur.execute("SELECT drug_id, drug_name, generic_name, source_file FROM drugs;")
        rows = cur.fetchall() #(12, "EPIVIR", "Lamivudine", "lamivudine.xml"),

    index = []
    for drug_id, drug_name, generic_name, source_file in rows:
        terms = set()
        if generic_name:
            terms.add(generic_name.lower().strip())
        if source_file:
            terms.add(Path(source_file).stem.replace("_", " ").lower().strip())
        if drug_name and len(drug_name.split()) == 1:
            terms.add(drug_name.lower().strip())

        for term in terms:
            term = term.lower().strip()
            if len(term) >= MIN_TERM_LENGTH and term != "unknown":
                index.append((term, drug_id, drug_name))

    # Longest first, so "insulin glargine" is matched before "insulin".
    index.sort(key=lambda t: len(t[0]), reverse=True)
    _name_index = index
    return index

def detect_drugs(conn, question: str) -> list[DrugMatch]:
        
    question_lower = question.lower()
    taken: list[tuple[int, int, str]] = []      # (start, end, term) already matched
    matches: dict[int, DrugMatch] = {}

    for term, drug_id, drug_name in load_drug_name_index(conn):
        for m in re.finditer(rf"\b{re.escape(term)}\b", question_lower):
            start, end = m.span()
            overlaps_longer = any(
                s < end and start < e and t != term for s, e, t in taken
            )
            if overlaps_longer:
                continue
            taken.append((start, end, term))
            matches.setdefault(drug_id, DrugMatch(drug_id, drug_name, term))

    return list(matches.values()) 

def _dedupe(rows, top_k: int) -> list[SearchResult]:
    """Keep the first (closest) copy of each chunk text, up to top_k."""
    results, seen = [], set()
    for drug_name, section_title, chunk_text, distance in rows:
        key = " ".join(chunk_text.lower().split())
        if key in seen:
            continue
        seen.add(key)
        results.append(SearchResult(drug_name, section_title, chunk_text, distance))
        if len(results) == top_k:
            break
    return results

def hybrid_search(
    conn,
    query_vector_literal: str,
    question: str,
    top_k: int = 5,
    drug_matches: list[DrugMatch] | None = None,
) -> list[SearchResult]:

    if drug_matches is None:
        drug_matches = detect_drugs(conn, question)
    drug_ids = [m.drug_id for m in drug_matches]

    fetch_n = top_k * 4      

    with conn.cursor() as cur:
        if drug_ids:

            cur.execute(
                """
                WITH candidates AS MATERIALIZED (
                    SELECT section_id, drug_id, chunk_text, embedding
                    FROM chunks
                    WHERE drug_id = ANY(%s)
                )
                SELECT d.drug_name, s.section_title, c.chunk_text,
                       c.embedding <=> %s::vector AS distance
                FROM candidates c
                JOIN sections s ON s.section_id = c.section_id
                JOIN drugs d    ON d.drug_id    = c.drug_id
                ORDER BY distance
                LIMIT %s;
                """,
                (drug_ids, query_vector_literal, fetch_n),
            )
        else:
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
                (query_vector_literal, fetch_n),
            )
        rows = cur.fetchall()

    return _dedupe(rows, top_k)