import json
import logging
import re
import time
import requests
from drug_names import format_drug_name

from config import (
    LLM_PROVIDER,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    LLM_TIMEOUT,
    MAX_CONTEXT_WORDS,
)
from retrieval import SearchResult

log = logging.getLogger(__name__)

REASSURING_PATTERNS = [
    r"\byes,? you can\b",
    r"\bit is (generally )?safe\b",
    r"\bis safe to\b",
    r"\bno (known )?(risk|interaction)s?\b",
]

# Words that, shortly before a match in the same sentence, turn it into a
# negation or a question: "does not say it is safe", "whether it is safe".
NEGATION_CUES = re.compile(
    r"\b(not|no|never|cannot|can't|doesn't|don't|isn't|unclear|unknown|whether|if)\b",
    re.IGNORECASE,
)
NEGATION_WINDOW_WORDS = 8


def _is_negated(text: str, start: int) -> bool:
    """Is there a negation cue in the last few words before `start`, in the same sentence?"""
    sentence_so_far = re.split(r"[.!?;:]", text[:start])[-1]
    words = sentence_so_far.split()[-NEGATION_WINDOW_WORDS:]
    return bool(NEGATION_CUES.search(" ".join(words)))


def find_reassuring_language(answer: str) -> list[str]:
    """Reassuring phrases in the answer, skipping negated ones ("does not say it is safe")."""
    found = []
    for pattern in REASSURING_PATTERNS:
        for match in re.finditer(pattern, answer, flags=re.IGNORECASE):
            if not _is_negated(answer, match.start()):
                found.append(match.group(0))
                break                       # one hit per pattern is enough
    return found


# ---------------------------------------------------------------- prompts

# The "risks" field is not shown to the user. Asking the model to write the
# risks first steers a small model away from opening with "Yes, you can";
# the answer itself already starts with those risks.

SYSTEM_PROMPT = """You are a medical information assistant. Answer the user's \
question using ONLY the information in the numbered sources provided. \
Do not use any outside knowledge.

Rules:
- Use every source that helps answer the question, not only the closest one. \
Leave out sources that do not, such as other drugs with no stated interaction \
with the drug asked about. If no source answers the question, say so in one \
sentence without describing or citing the sources.
- Every claim must be traceable: write (Source N) right after the claim it \
comes from, and list every source you use in cited_sources, including sources \
for advice and recommendations.
- Never say that something is safe, allowed, or okay ("yes, you can") unless a \
source says so explicitly.
- If the sources do not contain enough information, say so clearly. Do not guess.
- Do not give personal medical advice. When the question is about the user's own \
situation, remind them to consult a doctor or pharmacist.

Respond with ONLY a JSON object with these fields, in this order:
- "risks": the risks, warnings, or cautions the sources give that relate to the \
question. Use an empty string if the sources give none.
- "answer": the complete answer. If "risks" is not empty, start the answer with \
those risks.
- "cited_sources": the numbers of every source you used.
- "sufficient_context": false if the sources do not adequately answer the question.

Example shape:
{"risks": "Source 2 warns that ...", "answer": "The sources warn that ... (Source 2). They also state that ... (Source 1).", "cited_sources": [1, 2], "sufficient_context": true}
"""

FAITHFULNESS_SYSTEM_PROMPT = """You check whether an answer is fully supported \
by the given sources. Respond with ONLY a JSON object:
{"supported": true, "explanation": "brief reason"}

"supported" is false if the answer contains any claim not backed by the sources.
Pay special attention to reassuring statements (for example "yes, you can" or \
"it is safe"): they count as claims and must be explicitly supported.
"""


# ---------------------------------------------------------------- model call

RETRY_STATUS = {429, 500, 502, 503, 504}   # rate limit + temporary server errors
MAX_ATTEMPTS = 3


def model_name() -> str:
    return OLLAMA_MODEL if LLM_PROVIDER == "ollama" else DEEPSEEK_MODEL


def _post_with_retry(url: str, *, json: dict, timeout: float,
                     headers: dict | None = None) -> requests.Response:
    """POST, retrying rate limits, temporary server errors and dropped connections (wait 2s, then 4s)."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        last = attempt == MAX_ATTEMPTS
        try:
            response = requests.post(url, headers=headers, json=json, timeout=timeout)
        except requests.ConnectionError:
            if last:
                raise
            log.warning(f"Connection error (attempt {attempt}/{MAX_ATTEMPTS}), retrying...")
        else:
            if response.status_code not in RETRY_STATUS or last:
                response.raise_for_status()
                return response
            log.warning(f"HTTP {response.status_code} (attempt {attempt}/{MAX_ATTEMPTS}), retrying...")
        time.sleep(2 ** attempt)


def _call_ollama(system_prompt: str, user_prompt: str) -> str:
    response = _post_with_retry(
        f"{OLLAMA_BASE_URL}/api/chat",
        json={
            "model": OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "format": "json",
            "stream": False,
            "options": {"temperature": 0},
        },
        timeout=LLM_TIMEOUT,
    )
    return response.json()["message"]["content"]


def _call_deepseek(system_prompt: str, user_prompt: str) -> str:
    if not DEEPSEEK_API_KEY:
        raise RuntimeError("DEEPSEEK_API_KEY is not set in .env")
    response = _post_with_retry(
        f"{DEEPSEEK_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {DEEPSEEK_API_KEY}"},
        json={
            "model": DEEPSEEK_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
            "thinking": {"type": "disabled"},
            "temperature": 0,
            "stream": False,
        },
        timeout=LLM_TIMEOUT,
    )
    return response.json()["choices"][0]["message"]["content"]


def call_llm(system_prompt: str, user_prompt: str) -> str:
    """Send one chat request to the configured provider; return the raw text reply."""
    if LLM_PROVIDER == "ollama":
        return _call_ollama(system_prompt, user_prompt)
    if LLM_PROVIDER == "deepseek":
        return _call_deepseek(system_prompt, user_prompt)
    raise ValueError(f"Unknown LLM_PROVIDER: {LLM_PROVIDER!r} (use 'ollama' or 'deepseek')")


# ---------------------------------------------------------------- context

def build_context(results: list[SearchResult]) -> tuple[str, list[SearchResult]]:
    """
    Format retrieved chunks as numbered sources for the prompt, dropping the
    lowest-ranked ones if the total would exceed MAX_CONTEXT_WORDS.
    Returns (context_text, results_actually_included).
    """
    included: list[SearchResult] = [] 
    total_words = 0
    for r in results:                     # already ranked by hybrid_search (best first)
        chunk_words = len(r.chunk_text.split())
        if total_words + chunk_words > MAX_CONTEXT_WORDS and included:
            break
        included.append(r)
        total_words += chunk_words

    lines = [] 
    for i, r in enumerate(included, 1):
        name = format_drug_name(r.drug_name, r.generic_name)
        lines.append(f"[Source {i}: {name} — {r.section_title}]")
        lines.append(r.chunk_text)
        lines.append("")
    return "\n".join(lines), included

# ---------------------------------------------------------------- parsing

CITATION_PATTERN = re.compile(
    r"\bSources?\s+(\d+(?:\s*(?:,|and|&|-|–)\s*\d+)*)", 
    re.IGNORECASE,
) #object
# \b word boundary, Sources? -> ? means (s) is optional, \s+ one space or more,
# (\d+ ...) capture group starting with a number, (?:...) non-capturing group,
# \s* zero or more spaces, (?:,|and|&|-|–) separator options, \d+ next number,
# * repeat (separator + number) zero or more times, re.IGNORECASE ignore case

def extract_cited_sources(text: str, n_sources: int) -> list[int]: #n_sources no of sources and text is the LLM's generated answer string
    """Return source numbers actually cited in the text, in order of first appearance."""
    cited = []
    for match in CITATION_PATTERN.finditer(text): #ex: match.group(0) = "Source 1", match.group(1) = "1" 
        for start, end, single in re.findall(r"(\d+)\s*[-–]\s*(\d+)|(\d+)", match.group(1)): #('', '', '1') ('2', '3', '')
            numbers = range(int(start), int(end) + 1) if start else [int(single)]
            for n in numbers:
                if 1 <= n <= n_sources and n not in cited:
                    cited.append(n)
    return cited #[2, 1, 3, 4]


def _load_json_object(raw_content: str) -> dict:
    """Parse raw text as a JSON object; raise ValueError if it isn't one."""
    data = json.loads(raw_content)        # JSONDecodeError is a subclass of ValueError
    if not isinstance(data, dict):
        raise ValueError("response is not a JSON object")
    return data


def parse_generation_response(raw_content: str, n_sources: int) -> dict:
    """
    Parse the model's JSON defensively: models sometimes return invalid JSON,
    extra text, missing or null fields, or source numbers as strings.
    Cited sources are taken from the answer text itself, not from the model's list.
    """
    try:
        data = _load_json_object(raw_content)
    except ValueError:
        log.warning(f"Model returned invalid JSON: {raw_content[:200]}")
        return {
            "risks": "",
            "answer": "The model returned an invalid response. Please try again.",
            "cited_sources": [],
            "sufficient_context": False,
            "parse_error": True,
        }

    answer = str(data.get("answer") or "").strip()
    cited = extract_cited_sources(answer, n_sources)#[2, 1, 3, 4]

    # The model's own list, cleaned — used only to log disagreements
    raw_cited = data.get("cited_sources")
    if not isinstance(raw_cited, list):
        raw_cited = []
    model_cited = []
    for c in raw_cited:
        try:
            n = int(c)
        except (TypeError, ValueError):
            continue
        if 1 <= n <= n_sources and n not in model_cited:
            model_cited.append(n)

    if set(model_cited) != set(cited):
        log.info(
            f"Model listed sources {model_cited}, "
            f"answer text cites {cited} — using answer text"
        )

    return {
        "risks": str(data.get("risks") or ""),
        "answer": answer,
        "cited_sources": cited,
        "sufficient_context": data.get("sufficient_context"),
        "parse_error": False,
    }


# ---------------------------------------------------------------- generation

def generate_answer(question: str, results: list[SearchResult]) -> dict:
    context, included = build_context(results)

    if not included:
        return {
            "risks": "",
            "answer": "No relevant information was found for this question.",
            "cited_sources": [],
            "sufficient_context": False,
            "parse_error": False,
            "sources": [],
            "context": "",
        }

    user_prompt = f"Sources:\n{context}\nQuestion: {question}"
    raw = call_llm(SYSTEM_PROMPT, user_prompt)
    log.debug(f"Raw response: {raw!r}")
    parsed = parse_generation_response(raw, len(included))
    parsed["sources"] = included
    parsed["context"] = context          # reused by the faithfulness check
    return parsed


# ---------------------------------------------------------------- faithfulness

def check_faithfulness(answer: str, context: str) -> dict:
    """Second call: is every claim in the answer backed by the sources?"""
    user_prompt = f"Sources:\n{context}\nAnswer to check: {answer}"
    try:
        raw = call_llm(FAITHFULNESS_SYSTEM_PROMPT, user_prompt)
        data = _load_json_object(raw)
    except (requests.RequestException, ValueError) as e:
        log.warning(f"Faithfulness check failed: {e}")
        return {"supported": None, "explanation": "Faithfulness check unavailable."}
    return {
        "supported": data.get("supported"),
        "explanation": str(data.get("explanation") or ""),
    }

def collect_warnings(response: dict) -> list[str]:
    """Warning codes for a generated answer; shown by the API, counted by the evaluation."""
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

# ---------------------------------------------------------------- emergency notice

# Shown above the answer whatever the sources say: the labels often keep the
# Poison Control advice in a section that retrieval does not reach.
OVERDOSE_PATTERN = re.compile(
    r"\b(overdos\w*|too (much|many)"
    r"|more than (prescribed|directed|recommended|the recommended)"
    r"|double dose|extra dose"
    r"|accidentally (took|taken|swallowed|ate|drank)|swallowed|poison\w*)\b",
    re.IGNORECASE,
)

OVERDOSE_NOTICE = (
    "If you or someone else may have taken too much of a medicine, get medical "
    "help right away: call Poison Control (US: 1-800-222-1222) or your local "
    "emergency number. Do not wait for symptoms."
)


def emergency_notice(question: str) -> str | None:
    """A fixed emergency message for overdose-type questions, else None."""
    return OVERDOSE_NOTICE if OVERDOSE_PATTERN.search(question) else None