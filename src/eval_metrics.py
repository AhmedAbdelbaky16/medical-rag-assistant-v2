"""
Evaluation metrics: pure functions, no database, embeddings or model calls,
so the scoring itself can be checked with small hand-made inputs.

Retrieval: a result "matches" when it comes from the expected drug and its
section title contains one of the expected keywords. Labels name the same
kind of section differently ("Directions", "2.2 Recommended Dosage"), so
keywords are used instead of exact titles.

Generation: an answer "covers" a question when it mentions every expected
answer keyword (e.g. "bleeding" for ibuprofen with warfarin). This is a
rough check of content, not a judgment of correctness.
"""

from dataclasses import dataclass, field


@dataclass
class EvalQuestion:
    question: str
    expected_drug: str                       # generic or label name; "" = no drug expected
    expected_section_keywords: list[str]
    category: str = ""
    answer_keywords: list[str] = field(default_factory=list)
    in_scope: bool = True                    # False: the labels cannot answer it


# ---------------------------------------------------------------- retrieval

def result_matches(result, expected_drug: str, expected_section_keywords: list[str]) -> bool:
    """Is this search result the right drug and the right kind of section?"""
    names = f"{getattr(result, 'generic_name', None) or ''} {result.drug_name}".lower()
    if expected_drug.lower() not in names:
        return False
    title = result.section_title.lower()
    return any(kw.lower() in title for kw in expected_section_keywords)


def find_rank(results: list, eval_q: EvalQuestion) -> int | None:
    """1-based rank of the first matching result, or None."""
    for i, r in enumerate(results, 1):
        if result_matches(r, eval_q.expected_drug, eval_q.expected_section_keywords):
            return i
    return None


def compute_retrieval_metrics(results: list, eval_q: EvalQuestion,
                              k_values: tuple[int, ...] = (1, 3, 5)) -> dict:
    scored = eval_q.in_scope and bool(eval_q.expected_drug)
    rank = find_rank(results, eval_q) if scored else None
    return {
        "question": eval_q.question,
        "category": eval_q.category,
        "scored": scored,
        "rank": rank,
        "reciprocal_rank": (1.0 / rank) if rank else 0.0,
        **{f"hit@{k}": rank is not None and rank <= k for k in k_values},
    }


def aggregate_retrieval(per_question: list[dict], k_values: tuple[int, ...] = (1, 3, 5)) -> dict:
    """recall@k (share of questions with a match in the top k) and MRR, over scored questions."""
    scored = [r for r in per_question if r["scored"]]
    n = len(scored)
    if n == 0:
        return {"num_scored": 0}
    out = {"num_scored": n}
    for k in k_values:
        out[f"recall@{k}"] = sum(r[f"hit@{k}"] for r in scored) / n #[True, True, False, True]
    out["mrr"] = sum(r["reciprocal_rank"] for r in scored) / n #Mean Reciprocal Rank
    return out


def recall_by_category(per_question: list[dict], k: int = 5) -> dict:
    """recall@k per question category, to see which kinds of question fail."""
    groups: dict[str, list[dict]] = {}
    for r in per_question:
        if r["scored"]:
            groups.setdefault(r["category"] or "other", []).append(r)
    return {cat: sum(r[f"hit@{k}"] for r in rs) / len(rs) for cat, rs in sorted(groups.items())}


# ---------------------------------------------------------------- generation

def keyword_coverage(answer: str, keywords: list[str]) -> tuple[list[str], list[str]]:
    """(found, missing) expected keywords in the answer, case-insensitive."""
    text = answer.lower()
    found = [k for k in keywords if k.lower() in text]
    missing = [k for k in keywords if k.lower() not in text]
    return found, missing


def aggregate_generation(per_question: list[dict]) -> dict:
    answered = [r for r in per_question if not r.get("error")]
    n = len(answered)
    if n == 0:
        return {"num_answered": 0, "errors": len(per_question)}

    def share(items, cond):
        return sum(1 for r in items if cond(r)) / len(items) if items else None

    judged = [r for r in answered if r["faithfulness_supported"] is not None]
    with_keywords = [r for r in answered if r["answer_keywords_found"] or r["answer_keywords_missing"]]
    out_of_scope = [r for r in answered if not r["in_scope"]]
    in_scope = [r for r in answered if r["in_scope"]]

    return {
        "num_answered": n,
        "errors": len(per_question) - n,
        "faithfulness_pass_rate": share(judged, lambda r: r["faithfulness_supported"] is True),
        "faithfulness_judged": len(judged),
        "keyword_coverage_rate": share(with_keywords, lambda r: not r["answer_keywords_missing"]),
        "cited_any_source_rate": share(in_scope, lambda r: bool(r["cited_sources"])),
        "cited_expected_source_rate": share(in_scope, lambda r: r["cited_expected_source"]),
        "warning_no_citations": sum("no_citations" in r["warnings"] for r in answered),
        "warning_reassuring_language": sum("reassuring_language" in r["warnings"] for r in answered),
        "warning_insufficient_context": sum("insufficient_context" in r["warnings"] for r in answered),
        "parse_errors": sum("parse_error" in r["warnings"] for r in answered),
        "out_of_scope_declined_rate": share(out_of_scope, lambda r: r["sufficient_context"] is False),
        "avg_seconds": sum(r["seconds"] for r in answered) / n,
    }
