"""
Phase 9 — Streamlit frontend for the Medical RAG Assistant.

Run from the project root, with the API (Phase 8) already running:
    streamlit run src/frontend.py

The frontend talks to the backend only over HTTP (/health, /drugs, /ask),
like any other client. It imports nothing from the pipeline or config.py,
so it needs no database password or API key and could run on another
machine: set API_BASE_URL to point it at the backend.
"""

import os

import requests
import streamlit as st

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000").rstrip("/")

# An answer is two model calls (answer + faithfulness check); on a local
# model each can take minutes, so a short timeout would cut off real answers.
ASK_TIMEOUT = 600
STATUS_TIMEOUT = 5

# Quick questions built from the drug picker. The drug's generic name is
# inserted, so the backend's drug detection always recognises it.
QUESTION_TEMPLATES = {
    "Uses": "What is {drug} used for?",
    "Side effects": "What are the side effects of {drug}?",
    "Dosage": "What is the recommended dose of {drug}?",
    "Warnings": "What are the warnings for {drug}?",
    "Pregnancy": "Is {drug} safe during pregnancy?",
}

EXAMPLE_QUESTIONS = [
    "What are the uses of acetaminophen?",
    "Can I take ibuprofen while on warfarin?",
    "Can I drink alcohol while taking disulfiram?",
    "What are the side effects of gabapentin?",
]

# Warning codes from the API -> (how to show it, message for the user)
WARNING_MESSAGES = {
    "parse_error": ("error", "The model's response could not be read. Please ask again."),
    "insufficient_context": (
        "warning",
        "The drug labels found may not fully answer this question.",
    ),
    "no_citations": (
        "info",
        "The answer does not say which source each statement comes from. "
        "Check it against the sources below.",
    ),
    "reassuring_language": (
        "error",
        "The answer contains reassuring wording (such as \"it is safe\"). "
        "Check it carefully against the warnings in the sources.",
    ),
}

SOURCE_LABELS = {
    "drug": "same drug",
    "related": "other drug that mentions it",
    "general": "general search",
}


# ---------------------------------------------------------------- API calls

class ApiError(Exception):
    """A request to the backend failed; the message is safe to show to users."""


def _error_detail(response: requests.Response) -> str:
    """The backend's error message, from FastAPI's {"detail": ...} body."""
    try:
        detail = response.json().get("detail")
    except ValueError:
        return response.text[:200]
    if isinstance(detail, list):              # 422: a list of validation errors
        return "; ".join(str(d.get("msg", d)) for d in detail)
    return str(detail)


def call_ask_api(question: str, top_k: int, check_faithfulness: bool) -> dict:
    try:
        response = requests.post(
            f"{API_BASE_URL}/ask",
            json={
                "question": question,
                "top_k": top_k,
                "check_faithfulness": check_faithfulness,
            },
            timeout=ASK_TIMEOUT,
        )
    except requests.ConnectionError:
        raise ApiError(f"Can't reach the backend at {API_BASE_URL}. Is the API running?")
    except requests.Timeout:
        raise ApiError("The answer took too long and the request timed out. Please try again.")

    if response.status_code == 422:
        raise ApiError(f"The question was not accepted: {_error_detail(response)}")
    if response.status_code in (502, 503):
        raise ApiError(f"{_error_detail(response)}\n\nThe service is temporarily unavailable. Please try again.")
    if response.status_code != 200:
        raise ApiError(f"Unexpected error ({response.status_code}): {_error_detail(response)}")
    return response.json()


@st.cache_data(ttl=30, show_spinner=False)
def fetch_health() -> dict | None:
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=STATUS_TIMEOUT)
        return response.json() if response.status_code == 200 else None
    except requests.RequestException:
        return None


@st.cache_data(ttl=600, show_spinner=False)
def fetch_drugs() -> list[dict]:
    try:
        response = requests.get(f"{API_BASE_URL}/drugs", timeout=STATUS_TIMEOUT)
        return response.json() if response.status_code == 200 else []
    except requests.RequestException:
        return []


# ---------------------------------------------------------------- helpers

def queue_question(question: str) -> None:
    """Button callback: the question is asked on the next run of the script."""
    st.session_state.pending_question = question


def generic_part(display_name: str) -> str:
    """'Acetaminophen (equate pain reliever)' -> 'Acetaminophen'."""
    return display_name.split(" (")[0]


# ---------------------------------------------------------------- rendering

def render_sidebar() -> tuple[int, bool]:
    with st.sidebar:
        st.header("Find a drug")
        drugs = fetch_drugs()
        if drugs:
            names = [d["name"] for d in drugs]
            choice = st.selectbox(
                f"{len(names)} drugs available — type to search",
                names,
                index=None,
                placeholder="e.g. acetaminophen",
            )
            if choice:
                drug = generic_part(choice)
                st.caption("Ask a quick question:")
                cols = st.columns(2)
                for i, (label, template) in enumerate(QUESTION_TEMPLATES.items()):
                    cols[i % 2].button(
                        label,
                        key=f"quick_{label}",
                        use_container_width=True,
                        on_click=queue_question,
                        args=(template.format(drug=drug),),
                    )
        else:
            st.caption("The drug list is unavailable.")

        st.divider()
        with st.expander("Settings"):
            top_k = st.slider("Sources to retrieve", 1, 10, 5)
            check = st.toggle(
                "Check the answer against the sources",
                value=True,
                help="A second model call. Turn off for faster answers.",
            )

        health = fetch_health()
        if health:
            st.caption(f"🟢 Backend connected · {health['provider']} ({health['model']})")
        else:
            st.caption(f"🔴 Backend not reachable at {API_BASE_URL}")

        if st.session_state.history and st.button("Clear conversation", use_container_width=True):
            st.session_state.history = []
            st.rerun()

    return top_k, check


def render_answer(result: dict) -> None:
    notice = result.get("emergency_notice")
    if notice:
        st.error(notice, icon="🚨")

    st.markdown(result["answer"])

    for code in result.get("warnings", []):
        level, message = WARNING_MESSAGES.get(code, ("info", code))
        getattr(st, level)(message)

    faithfulness = result.get("faithfulness")
    if faithfulness is not None:
        if faithfulness["supported"] is True:
            st.success("Checked: every statement was found in the sources.")
        elif faithfulness["supported"] is False:
            st.error(f"Check failed: {faithfulness['explanation']}")
        else:
            st.info("The answer could not be checked against the sources.")

    sources = result.get("sources", [])
    if sources:
        n_cited = sum(s["cited"] for s in sources)
        with st.expander(f"Sources ({len(sources)} drug label sections, {n_cited} cited)"):
            for s in sources:
                badge = "✅ cited" if s["cited"] else "⬜ not cited"
                kind = SOURCE_LABELS.get(s["source"], s["source"])
                st.markdown(f"**{s['index']}. {s['drug_name']} — {s['section_title']}**")
                st.caption(f"{badge} · {kind} · distance {s['distance']:.3f} (lower = closer)")
                st.text(s["chunk_text"])

    st.caption(f"Answered by {result['provider']} ({result['model']})")


def render_welcome() -> None:
    st.markdown("Ask about a drug's uses, dosage, side effects, warnings or interactions.")
    st.caption("Try one of these:")
    cols = st.columns(2)
    for i, q in enumerate(EXAMPLE_QUESTIONS):
        cols[i % 2].button(
            q, key=f"example_{i}", use_container_width=True,
            on_click=queue_question, args=(q,),
        )


# ---------------------------------------------------------------- page

def main() -> None:
    st.set_page_config(page_title="Medical RAG Assistant", page_icon="💊")
    st.title("💊 Medical RAG Assistant")
    st.caption(
        "Answers questions from FDA drug labels (DailyMed), with the label "
        "text it used. **Educational project only — not medical advice.** "
        "Always ask a doctor or pharmacist about your own situation."
    )

    if "history" not in st.session_state:
        st.session_state.history = []          # list of (question, result)

    top_k, check = render_sidebar()

    if not st.session_state.history and "pending_question" not in st.session_state:
        render_welcome()

    for question, result in st.session_state.history:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            render_answer(result)

    typed = st.chat_input("Ask about a drug...", max_chars=500)
    question = typed or st.session_state.pop("pending_question", None)
    if not question:
        return

    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the drug labels and writing the answer — "
                        "this can take a minute with a local model..."):
            try:
                result = call_ask_api(question, top_k, check)
            except ApiError as e:
                st.error(str(e))
                return
        render_answer(result)

    st.session_state.history.append((question, result))
    st.rerun()


if __name__ == "__main__":
    main()
