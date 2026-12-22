"""
Phase 8 — FastAPI backend wrapping the RAG pipeline as an HTTP service.

Run from the project root:
    uvicorn api:app --app-dir src --reload

Then:
    GET  http://localhost:8000/health   database and model status
    GET  http://localhost:8000/drugs    drugs available to ask about
    POST http://localhost:8000/ask      body: {"question": "..."}
    GET  http://localhost:8000/docs     interactive docs, generated from the
                                        Pydantic models below
"""

import logging
from contextlib import asynccontextmanager

import requests
from fastapi import FastAPI, HTTPException
from fastembed import TextEmbedding
from pydantic import BaseModel, Field

from config import EMBEDDING_MODEL_NAME, LLM_PROVIDER, MODEL_CACHE_DIR
from db import get_connection
from drug_names import format_drug_name
from embed_and_load import vector_to_pg_literal
from generate import check_faithfulness, find_reassuring_language, generate_answer, model_name
from retrieval import detect_drugs, hybrid_search

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# The embedding model is loaded once at startup and shared by every request:
# loading it per request would add seconds to each question.
_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info(f"Loading embedding model {EMBEDDING_MODEL_NAME}...")
    _state["embedder"] = TextEmbedding(
        model_name=EMBEDDING_MODEL_NAME, cache_dir=str(MODEL_CACHE_DIR)
    )
    log.info(f"API ready. Generation: {LLM_PROVIDER} ({model_name()})")
    yield
    _state.clear()


app = FastAPI(
    title="Medical RAG Assistant API",
    description=(
        "Answers questions about FDA drug labels (DailyMed), grounded in "
        "retrieved label text with citations. Educational project only — "
        "not medical advice."
    ),
    version="0.2.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------- models
# Pydantic models validate requests and also generate the /docs page.

class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    top_k: int = Field(default=5, ge=1, le=10)
    check_faithfulness: bool = Field(
        default=True,
        description="Run a second model call that checks the answer against the sources.",
    )


class SourceOut(BaseModel):
    index: int
    drug_id: int
    drug_name: str = Field(description='Display name, e.g. "Acetaminophen (equate pain reliever)"')
    section_title: str
    chunk_text: str
    distance: float
    source: str = Field(description="drug, related or general")
    cited: bool = Field(description="True if the answer text cites this source")


class FaithfulnessOut(BaseModel):
    supported: bool | None
    explanation: str


class AskResponse(BaseModel):
    question: str
    answer: str
    detected_drugs: list[str]
    sufficient_context: bool | None
    warnings: list[str] = Field(
        description="parse_error, insufficient_context, no_citations, reassuring_language"
    )
    sources: list[SourceOut]
    faithfulness: FaithfulnessOut | None
    provider: str
    model: str


class DrugOut(BaseModel):
    drug_id: int
    name: str


# ---------------------------------------------------------------- helpers

def _collect_warnings(response: dict) -> list[str]:
    """The same checks ask.py prints, as codes a frontend can show."""
    warnings = []
    if response["parse_error"]:
        warnings.append("parse_error")
    if response["sufficient_context"] is False:
        warnings.append("insufficient_context")
    if (
        response["answer"]
        and not response["parse_error"]
        and not response["cited_sources"]
        and response["sufficient_context"] is not False
    ):
        warnings.append("no_citations")
    if find_reassuring_language(response["answer"]):
        warnings.append("reassuring_language")
    return warnings


# ---------------------------------------------------------------- endpoints

@app.get("/health")
def health():
    try:
        conn = get_connection()
        try:
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*), COUNT(embedding) FROM chunks;")
            total, embedded = cur.fetchone()
        finally:
            conn.close()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {e}")

    return {
        "status": "ok",
        "chunks": total,
        "embedded_chunks": embedded,
        "embedding_model_loaded": "embedder" in _state,
        "provider": LLM_PROVIDER,
        "model": model_name(),
    }


@app.get("/drugs", response_model=list[DrugOut])
def list_drugs():
    """Every drug in the database, for a drug picker in the frontend."""
    try:
        conn = get_connection()
        try:
            cur = conn.cursor()
            cur.execute("SELECT drug_id, drug_name, generic_name FROM drugs;")
            rows = cur.fetchall()
        finally:
            conn.close()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {e}")

    drugs = [DrugOut(drug_id=d, name=format_drug_name(n, g)) for d, n, g in rows]
    return sorted(drugs, key=lambda d: d.name.lower())


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    embedder = _state.get("embedder")
    if embedder is None:
        raise HTTPException(status_code=503, detail="Embedding model not loaded yet.")

    question = request.question.strip()
    query_vector = list(embedder.query_embed([question]))[0]
    query_literal = vector_to_pg_literal(query_vector)

    # Retrieval needs the database; generation does not, so the connection
    # is closed before the (slow) model calls.
    try:
        conn = get_connection()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {e}")
    try:
        drug_matches = detect_drugs(conn, question)
        results = hybrid_search(
            conn, query_literal, question, request.top_k, drug_matches=drug_matches
        )
    finally:
        conn.close()

    detected = [m.drug_name for m in drug_matches]

    if not results:
        return AskResponse(
            question=question,
            answer="No relevant information was found for this question.",
            detected_drugs=detected,
            sufficient_context=False,
            warnings=["insufficient_context"],
            sources=[],
            faithfulness=None,
            provider=LLM_PROVIDER,
            model=model_name(),
        )

    try:
        response = generate_answer(question, results)
    except requests.ConnectionError:
        raise HTTPException(
            status_code=503,
            detail=f"Could not reach the generation service ({LLM_PROVIDER}).",
        )
    except (requests.RequestException, RuntimeError, ValueError) as e:
        raise HTTPException(status_code=502, detail=f"Generation failed: {e}")

    faithfulness = None
    if request.check_faithfulness and not response["parse_error"] and response["sources"]:
        check = check_faithfulness(response["answer"], response["context"])
        faithfulness = FaithfulnessOut(
            supported=check["supported"], explanation=check["explanation"]
        )

    sources = [
        SourceOut(
            index=i,
            drug_id=r.drug_id,
            drug_name=format_drug_name(r.drug_name, r.generic_name),
            section_title=r.section_title,
            chunk_text=r.chunk_text,
            distance=r.distance,
            source=r.source,
            cited=i in response["cited_sources"],
        )
        for i, r in enumerate(response["sources"], 1)
    ]

    return AskResponse(
        question=question,
        answer=response["answer"],
        detected_drugs=detected,
        sufficient_context=response["sufficient_context"],
        warnings=_collect_warnings(response),
        sources=sources,
        faithfulness=faithfulness,
        provider=LLM_PROVIDER,
        model=model_name(),
    )