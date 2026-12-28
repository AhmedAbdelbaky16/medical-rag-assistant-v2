import re
from dataclasses import dataclass
from pathlib import Path

MIN_TERM_LENGTH = 4         
FETCH_MULTIPLIER = 4        
RELATED_POOL_SIZE = 50      
RELATED_SLOTS = 2           
CROSS_MENTION_BONUS = 0.05  
QUALITY_MARGIN = 0.06  
EXCLUDED_SECTION_PATTERNS = ["%principal display panel%", "%package label%"]

# Chunks whose whole text is a placeholder with no information ("N/A",
# "Rx only", "."). With contextual embeddings their embedding is almost
# only the drug/section header, so they ranked above real content.
PLACEHOLDER_CHUNK_PATTERN = (
    r"^\s*(n/?a|na = not available\.?|refer below subsections\.?"
    r"|drug facts|rx only|package label|[^a-z0-9]*)\s*$"
)

@dataclass
class DrugMatch:
    drug_id: int
    drug_name: str
    matched_term: str


@dataclass
class SearchResult:
    drug_id: int
    drug_name: str
    section_title: str
    chunk_text: str
    distance: float               
    source: str = "general"       
    score: float | None = None 
    generic_name: str | None = None   

    def __post_init__(self):
        if self.score is None:
            self.score = self.distance

# ---------------------------------------------------------------- drug detection

_name_index: list[tuple[str, int, str]] | None = None


def load_drug_name_index(conn) -> list[tuple[str, int, str]]:
    """(term, drug_id, drug_name) for every name a drug can be asked by. Cached."""
    global _name_index
    if _name_index is not None:
        return _name_index

    with conn.cursor() as cur:
        cur.execute("SELECT drug_id, drug_name, generic_name, source_file FROM drugs;")
        rows = cur.fetchall()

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
            if len(term) >= MIN_TERM_LENGTH and term != "unknown":
                index.append((term, drug_id, drug_name))

    index.sort(key=lambda t: len(t[0]), reverse=True)   # longest first
    _name_index = index
    return index


def detect_drugs(conn, question: str) -> list[DrugMatch]:
    """Every drug named in the question; shorter names inside longer matches are ignored."""
    question_lower = question.lower()
    taken: list[tuple[int, int, str]] = []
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


# ---------------------------------------------------------------- search helpers

def vector_search(
    conn,
    query_vector_literal: str,
    limit: int,
    drug_ids: list[int] | None = None,
    exclude_packaging: bool = True,
) -> list[SearchResult]:
    """
    Nearest chunks by cosine distance. With drug_ids, filters to those drugs
    FIRST (MATERIALIZED), then ranks exactly within them; without, searches all.
    Packaging sections (box text: NDC codes, pack sizes) are skipped by default,
    and placeholder chunks with no information always are.
    """
    patterns = EXCLUDED_SECTION_PATTERNS if exclude_packaging else []

    with conn.cursor() as cur:
        if drug_ids:
            cur.execute(
                """
                WITH candidates AS MATERIALIZED (
                    SELECT section_id, drug_id, chunk_text, embedding
                    FROM chunks
                    WHERE drug_id = ANY(%s)
                )
                SELECT d.drug_id, d.drug_name, d.generic_name, s.section_title,
                       c.chunk_text, c.embedding <=> %s::vector AS distance
                FROM candidates c
                JOIN sections s ON s.section_id = c.section_id
                JOIN drugs d    ON d.drug_id    = c.drug_id
                WHERE NOT (s.section_title ILIKE ANY(%s::text[]))
                  AND c.chunk_text !~* %s
                ORDER BY distance
                LIMIT %s;
                """,
                (drug_ids, query_vector_literal, patterns, PLACEHOLDER_CHUNK_PATTERN, limit),
            )
        else:
            cur.execute(
                """
                SELECT d.drug_id, d.drug_name, d.generic_name, s.section_title,
                       c.chunk_text, c.embedding <=> %s::vector AS distance
                FROM chunks c
                JOIN sections s ON s.section_id = c.section_id
                JOIN drugs d    ON d.drug_id    = c.drug_id
                WHERE NOT (s.section_title ILIKE ANY(%s::text[]))
                  AND c.chunk_text !~* %s
                ORDER BY distance
                LIMIT %s;
                """,
                (query_vector_literal, patterns, PLACEHOLDER_CHUNK_PATTERN, limit),
            )
        return [
            SearchResult(
                drug_id=drug_id,
                drug_name=drug_name,
                generic_name=generic_name,
                section_title=section_title,
                chunk_text=chunk_text,
                distance=distance,
            )
            for drug_id, drug_name, generic_name, section_title, chunk_text, distance
            in cur.fetchall()
        ]

def _mentions(text: str, terms: set[str]) -> bool:
    """True if the text contains any of the terms as a whole word."""
    text_lower = text.lower()
    return any(re.search(rf"\b{re.escape(t)}\b", text_lower) for t in terms)


def _dedupe(results: list[SearchResult], top_k: int) -> list[SearchResult]:
    """Keep the first copy of each chunk text, up to top_k."""
    kept, seen = [], set()
    for r in results:
        key = " ".join(r.chunk_text.lower().split())
        if key in seen:
            continue
        seen.add(key)
        kept.append(r)
        if len(kept) == top_k:
            break
    return kept


# ---------------------------------------------------------------- hybrid search

def hybrid_search(
    conn,
    query_vector_literal: str,
    question: str,
    top_k: int = 5,
    drug_matches: list[DrugMatch] | None = None,
) -> list[SearchResult]:
    if drug_matches is None:
        drug_matches = detect_drugs(conn, question)

    # No drug named: plain vector search, without duplicates.
    if not drug_matches:
        results = vector_search(conn, query_vector_literal, top_k * FETCH_MULTIPLIER)
        return _dedupe(results, top_k)

    named_ids = {m.drug_id for m in drug_matches}
    named_terms = {m.matched_term for m in drug_matches} #{"ibuprofen", "warfarin"}

    # 1. One pool per named drug, with a boost for chunks naming another named drug.
    pools = []
    for match in drug_matches:
        pool = vector_search(
            conn, query_vector_literal, top_k * FETCH_MULTIPLIER, drug_ids=[match.drug_id]
        )
        other_terms = named_terms - {match.matched_term}
        for r in pool:
            r.source = "drug"
            if other_terms and _mentions(r.chunk_text, other_terms):
                r.score = r.distance - CROSS_MENTION_BONUS
        pool.sort(key=lambda r: r.score)
        pools.append(_dedupe(pool, top_k))

    # 2. Related chunks: other drugs whose text mentions a named drug.
    related = [
        r for r in vector_search(conn, query_vector_literal, RELATED_POOL_SIZE)
        if r.drug_id not in named_ids and _mentions(r.chunk_text, named_terms)
    ]
    for r in related:
        r.source = "related"
    related = _dedupe(related, RELATED_SLOTS)

    # 3. Each named drug is guaranteed its best chunk. Remaining slots go to the
    #    closest leftover chunks overall, but only if they are close enough to
    #    the best result found, so a weak label can't fill slots with filler.
    own_slots = top_k - len(related)
    picked = [pool[0] for pool in pools if pool][:own_slots]

    best_scores = [r.score for r in related] + [r.score for r in picked]
    best = min(best_scores, default=None)
    threshold = best + QUALITY_MARGIN if best is not None else float("inf")

    extras = sorted(
        (r for pool in pools for r in pool[1:] if r.score <= threshold),
        key=lambda r: r.score,
    )
    picked += extras[: own_slots - len(picked)]

    # Final ranking by score, without duplicates.
    combined = sorted(picked + related, key=lambda r: r.score)
    return _dedupe(combined, top_k)