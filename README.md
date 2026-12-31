# Medical RAG Assistant — Build Log

A step-by-step RAG (Retrieval-Augmented Generation) project answering
questions about FDA drug labels, built from scratch to learn the full
pipeline: data ingestion → SQL → embeddings → hybrid retrieval →
generation → evaluation → deployment.

**Repo:** https://github.com/AhmedAbdelbaky16/rag-medical-assistant-v2

**⚠️ Educational project only.** This is not medical advice and should
never be used for real clinical decisions.

## Clone this repo

```bash
git clone https://github.com/AhmedAbdelbaky16/rag-medical-assistant-v2.git
cd medical-rag-assistant
```

## Status
- [x] Phase 0  — Project setup
- [x] Phase 1  — Data ingestion & cleaning
- [x] Phase 2  — Database setup (Docker + Postgres)
- [x] Phase 3  — SQL schema & structured data
- [x] Phase 4  — Tokenization & chunking
- [x] Phase 5  — Embeddings
- [x] Phase 6  — Hybrid retrieval
- [x] Phase 7  — Generation
- [x] Phase 8  — Backend API
- [x] Phase 9  — Frontend
- [x] Phase 10 — Docker Compose (full stack)
- [x] Phase 11 — Evaluation
- [x] Phase 12 — Deployment


## Phase 0/1 — Setup instructions (run these on your own machine)
This project calls the public DailyMed API, which isn't reachable from
a sandboxed dev environment — run these steps locally:

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the drug labels (~500 drugs, a few MB total)
cd src
python download_labels.py

# 4. Parse and clean them into structured JSON
python parse_labels.py
```

After step 3, check `data/raw/` — one `.xml` file per drug. After step
4, check `data/processed/` — one clean `.json` file per drug, each
broken into labeled sections (e.g. `WARNINGS`, `DOSAGE AND
ADMINISTRATION`).

## Phase 2 — Database setup

Requires [Docker Desktop](https://www.docker.com/products/docker-desktop/)
(with WSL2 backend on Windows) installed and running.

```bash
docker compose up -d
```

This starts a PostgreSQL 16 container with the `pgvector` extension
pre-installed, on `localhost:5432`. Credentials (local dev only, not
used anywhere public) are set in `docker-compose.yml`.

Verify it's running:
```bash
docker ps
docker exec -it medical-rag-db psql -U raguser -d medical_rag -c "CREATE EXTENSION IF NOT EXISTS vector; SELECT extname FROM pg_extension;"
```
You should see `vector` and `plpgsql` listed.

To stop the database:
```bash
docker compose down
```
(Data persists in a Docker volume — `docker compose down` does not
delete it. `docker compose down -v` would, if you ever want a clean
slate.)

## Phase 3 — SQL schema & structured data

Two core tables: `drugs` (one row per drug) and `sections` (one row
per label section, linked to its drug via a foreign key). See
`sql/schema.sql` for the full definitions and inline comments
explaining each design choice.

Load all parsed JSON into the database:
```bash
cd src
python load_to_db.py
```

This applies the schema (safe to re-run) and loads every file in
`data/processed/`. Re-running is idempotent — existing drugs are
updated rather than duplicated, and each drug's sections are fully
replaced from the current JSON rather than appended to.

Verify:
```bash
docker exec -it medical-rag-db psql -U raguser -d medical_rag -c "SELECT COUNT(*) FROM drugs;"
docker exec -it medical-rag-db psql -U raguser -d medical_rag -c "SELECT COUNT(*) FROM sections;"
docker exec -it medical-rag-db-v2 psql -U raguser -d medical_rag_v2 -c "SELECT d.drug_name, COUNT(s.section_id) FROM drugs d JOIN sections s ON s.drug_id = d.drug_id GROUP BY d.drug_name;"
```

**Browsing the data:** either `psql` directly via the `docker exec`
commands above, or a GUI client like [DBeaver](https://dbeaver.io/)
(free) connecting to `localhost:5433`, database `medical_rag_v2`,
user `raguser`, and the password you set in `.env`.

## Phase 4 — Tokenization & chunking

Sections vary a lot in length — some are a sentence or two, others
(like drug interaction or pharmacokinetics sections) run to thousands
of words. Chunking splits long sections into smaller, focused pieces
before embedding, since one embedding for a huge section would be a
vague "average" of many unrelated ideas, and anything past the
embedding model's input limit would be silently truncated.

Strategy (see `src/chunking.py` for the full logic):
- A section that fits within the max chunk size stays as one chunk,
  untouched.
- Longer sections are split at sentence boundaries and packed greedily
  up to a target size, with the tail of each chunk overlapping into the
  next one for continuity.
- A single "sentence" that's already too long on its own (common with
  flattened data tables that have no real sentence breaks) falls back
  to splitting by whole words, with word-level overlap.

| Setting | Value | Why |
|---|---|---|
| Target chunk size | 300 tokens | Focused enough for precise matching |
| Max chunk size | 400 tokens | Safe margin under the model's 512-token limit |
| Overlap | 50 tokens | Keeps context across chunk boundaries |

Token counts use the real tokenizer of the embedding model used in
Phase 5 (`BAAI/bge-small-en-v1.5`), so chunk sizes match what the
model will actually see. `src/chunking.py` receives a token-counting
function rather than the tokenizer itself, so the chunking logic is
independent of any specific library and easy to test.

### Run

`load_to_db.py` must have been run first — it applies `sql/schema.sql`,
which creates the `chunks` table and enables `pgvector`.

```bash
python src/chunk_and_load.py
```

The first run downloads the tokenizer from Hugging Face (small,
one-time, cached afterward). The script is safe to re-run: it deletes
each section's existing chunks before inserting new ones.

> ⚠️ Re-running `load_to_db.py` deletes all chunks (and, later, their
> embeddings) through `ON DELETE CASCADE`. Always run the pipeline in
> order: load → chunk → embed.

### Verify

```bash
docker exec medical-rag-db-v2 psql -U raguser -d medical_rag_v2 -c "SELECT COUNT(*) AS chunks, COUNT(DISTINCT section_id) AS sections, MAX(token_count) AS max_tokens, ROUND(AVG(token_count)) AS avg_tokens FROM chunks;"
```

### Results

| Metric | Value |
|---|---|
| Sections | 21,100 |
| Chunks | 35,800 |
| Sections split into multiple chunks | 3,895 (~18%) |
| Max tokens per chunk | 400 |
| Average tokens per chunk | 191 |

### Known limitation

About 1% of chunks (396) are under 5 tokens — mostly sub-headings that
the SPL format stores as standalone sections (e.g. "Data",
"Elimination"). They were kept on purpose: chunks of 5–9 tokens include
short but important text such as "Use the lowest effective dose for the
patient." Their effect on retrieval will be measured in Phase 6 before
deciding whether to filter them.

## Phase 5 — Embeddings

Generates a vector embedding for every chunk and stores it in Postgres
via `pgvector`, enabling semantic search: "find chunks whose meaning is
closest to this question," not just chunks that share its keywords.

Uses [`fastembed`](https://github.com/qdrant/fastembed) to run
`BAAI/bge-small-en-v1.5` through ONNX Runtime on the CPU, rather than
the more common `sentence-transformers` + PyTorch route — a much lighter
install, since we only need to run the model, not train it.

| Setting | Value | Why |
|---|---|---|
| Model | `bge-small-en-v1.5` (Qdrant's quantized ONNX build) | Small, fast on CPU, strong retrieval quality |
| Output | 384 dimensions, normalized to length 1 | Must match `vector(384)` in `sql/schema.sql` |
| Batch size | 32 chunks | Balances speed (parallel processing) and memory |
| Index | HNSW, cosine distance | Accurate without tuning, stays accurate as data grows |

Notes:
- `fastembed` downloads a **quantized** ONNX version of the model
  (~67MB). Its vectors are very close to the original model's, but not
  identical — so questions in Phase 6 must be embedded with the same
  `fastembed` model, never mixed with another library.
- The tokenizer bundled with it is byte-identical to the one used for
  chunking in Phase 4, so chunk token counts match what the model sees.
- Chunks are embedded with `passage_embed`; questions will use
  `query_embed`.

### Run

Requires Phase 4 to have run first (chunks must exist). Run from the
project root:

```bash
python src/embed_and_load.py
```

- The first run downloads the model into `models/` (git-ignored),
  cached afterward.
- Embedding 35,800 chunks took about an hour on a laptop CPU.
- Only chunks without an embedding are processed, and each batch is
  committed separately, so the script can be stopped and re-run — it
  continues where it left off.
- The HNSW similarity index is built at the end, once embeddings exist.

> ⚠️ Re-running `load_to_db.py` deletes all chunks and their embeddings
> (`ON DELETE CASCADE`). Always run the pipeline in order:
> load → chunk → embed.

### Verify

```bash
docker exec medical-rag-db-v2 psql -U raguser -d medical_rag_v2 -c "SELECT COUNT(*) AS total, COUNT(embedding) AS embedded FROM chunks;"
```

Expected: `total` and `embedded` are equal.

### Sanity check: semantic similarity

Taking one chunk about lactic acidosis (Entecavir, `chunk_id = 10529`)
and asking for its 5 nearest neighbours by cosine distance:

```sql
SELECT d.drug_name, s.section_title,
       ROUND((1 - (c.embedding <=> q.embedding))::numeric, 3) AS similarity,
       left(c.chunk_text, 70) AS text
FROM chunks c
JOIN drugs d    ON d.drug_id    = c.drug_id
JOIN sections s ON s.section_id = c.section_id,
     (SELECT embedding FROM chunks WHERE chunk_id = 10529) q
WHERE c.chunk_id <> 10529
ORDER BY c.embedding <=> q.embedding
LIMIT 5;
```

| Drug | Similarity | Text (start) |
|---|---|---|
| EPIVIR | 0.932 | Lactic acidosis and severe hepatomegaly with steatosis, including fata… |
| RETROVIR | 0.922 | Lactic acidosis and severe hepatomegaly with steatosis, including fata… |
| RETROVIR | 0.887 | Lactic Acidosis/Hepatomegaly with Steatosis Advise patients that lacti… |
| Entecavir | 0.885 | FULL PRESCRIBING INFORMATION WARNING: SEVERE ACUTE EXACERBATIONS OF HE… |
| Entecavir | 0.881 | Entecavir tablets can cause serious side effects including: 3. Lactic… |

The top results come from other drugs in the same class carrying the
same warning, and rows 3 and 5 match despite different, patient-facing
wording — semantic matching rather than keyword matching.

bge similarity scores tend to be high across the board, so the ranking
matters more than the absolute values; retrieval will use the top-K
nearest chunks rather than a fixed score threshold.

### Results

| Metric | Value |
|---|---|
| Chunks embedded | 35,800 |
| Dimensions | 384 |
| Index | `idx_chunks_embedding` (HNSW, `vector_cosine_ops`) |

### Known issue

Some sections got the label's "Highlights" disclaimer as their title
(e.g. "These highlights do not include all the information needed…").
It doesn't affect embeddings, since titles aren't part of the chunk
text, but should be cleaned up in the parser before titles are shown to
users in Phase 7.

## Phase 6 — Hybrid retrieval

"Hybrid" here means **drug-name detection + vector similarity**: the
question's drug names steer which chunks compete, and vector distance
ranks them. (No keyword/BM25 ranking yet.)

### The problem (found in Phase 5 testing)

Pure vector search ranks by overall meaning, so the topic of a question
can outweigh the drug it names. Asking *"what to do in case of
acetaminophen overdose?"* returned the generic *"In case of overdose, get
medical help or contact a Poison Control Center"* sentence from unrelated
OTC products — 4 of the top 5 results were the same boilerplate.

### How it evolved (each step measured with `compare_search.py`)

**Iteration 1 — strict drug filter.** Detect drug names in the question,
filter to that drug's chunks *before* ranking, and drop duplicate texts.
Fixed the boilerplate problem, but testing showed it was too strict:
- *Acetaminophen overdose:* dropped **Acetylcysteine**, the antidote,
  because it is a different drug.
- *Ibuprofen with warfarin:* all 5 results came from the warfarin label,
  and the clearest answer ("warfarin and NSAIDs on GI bleeding are
  synergistic") — found in other NSAID labels — was filtered out.

**Iteration 2 — mix of sources.**
- One pool per named drug, so no single drug takes every slot.
- **Related chunks:** up to 2 results from *other* drugs, but only if
  their text names a queried drug. This keeps the antidote and
  class-wide warnings, while boilerplate (which names no drug) stays out.
- **Cross-mention boost:** chunks that also name another queried drug
  rank higher — the core of an interaction question.

Testing showed round-robin forced weak filler in: a children's ibuprofen
label contributed an allergy alert and its box text (NDC code, pack size).

**Iteration 3 — quality threshold + packaging filter.**
- Each named drug is guaranteed only its single best chunk; any extra
  slots go to the closest remaining chunks across all drugs, and only if
  they are within `QUALITY_MARGIN` (0.06) of the best result. A query can
  return fewer than 5 results rather than pad with weak ones.
- Packaging sections ("Principal Display Panel", "Package Label") are
  excluded from search.

### Results

| Question | Pure vector search | Hybrid (iteration 3) |
|---|---|---|
| acetaminophen overdose | Antidote found, plus unrelated OTC boilerplate | Antidote (related) + the product's overdose and liver warnings; no boilerplate |
| ibuprofen with warfarin | Interaction answer found, plus a "See Table 2" fragment | Interaction answer first, both drugs represented, and the warfarin label's "7.3 Drugs that Increase Bleeding Risk" section surfaced by the boost |
| "is this drug safe during pregnancy?" (no drug named) | Pregnancy sections from various drugs | Same — falls back to plain search with deduplication |

### How it works

```
question
  → detect drug names (generic, DailyMed search name, one-word brand),
    longest match first, read from the drugs table — no hand-kept list
  → no drug named?   vector search + dedupe
  → drug(s) named:
       pool per drug (filtered first, then ranked exactly)
         + boost for chunks naming another queried drug
       related chunks: other drugs whose text names a queried drug (max 2)
       best chunk per drug guaranteed; extra slots within the quality margin
  → rank by score, dedupe, top 5
```

Tunable settings live at the top of `src/retrieval.py`
(`RELATED_SLOTS`, `CROSS_MENTION_BONUS`, `QUALITY_MARGIN`, ...). They were
tuned on a handful of questions and should be checked against a larger
evaluation set.

### Run

From the project root:

```bash
python src/compare_search.py "can I take ibuprofen with warfarin?"
```

Prints the detected drugs, then pure vector search and hybrid search side
by side. Each hybrid result is labelled `(drug)`, `(related)` or
`(general)`, and `[boosted]` marks a cross-mention boost.

### Known limitations

- **The boost matches drug names, not drug classes.** Labels often say
  "NSAIDs" or "anticoagulants" rather than "ibuprofen" or "warfarin", so
  many relevant chunks get no boost. A drug-class dictionary would help.
- **Name detection is exact.** Misspellings ("ibuprophen") and non-US
  names ("paracetamol") are not detected, and the search silently falls
  back to unfiltered results. Fuzzy matching or a synonym list would help.
- **Multi-word brand names are skipped** on purpose, because many are
  ordinary phrases ("Pain Relief", "Sinus Congestion") that would filter
  unrelated questions to one product.
- **Label choice from Phase 1 limits answers.** Ibuprofen is represented
  by a children's oral suspension, so adult-focused questions get weaker
  ibuprofen results.
- **Ambiguous questions** ("is *this* drug safe...?") have no drug to
  detect; resolving them needs conversation context (Phase 7).
- **Ranking within a drug is still plain vector similarity.** A reranker
  could improve which section of the right label comes first.

## Phase 7 — Answer generation

Retrieval finds the right label text; generation turns it into an answer.
The pipeline is **Retrieve → Augment → Generate**: the top chunks from
Phase 6 are numbered as sources, placed in the prompt with the question,
and the model must answer from those sources only, as JSON.

### One pipeline, any model

The model is a setting, not a code change. `call_llm()` in
`src/generate.py` is the only place that talks to a model, and
`LLM_PROVIDER` in `.env` picks which one:

| Provider | Where it runs | Model used | Trade-off |
|---|---|---|---|
| `ollama` | Your machine (Ollama) | `qwen3:4b-instruct` | Free and private — nothing leaves the machine; slower, weaker model |
| `deepseek` | DeepSeek API | `deepseek-flash` | Stronger and faster; costs a fraction of a cent per question, and the prompt (sources + question) is sent over the internet |

Retrieval, parsing and all safety checks are shared, so switching
providers changes only who writes the answer.

**Adding another API** means one small function next to `_call_ollama`
and `_call_deepseek`, plus one line in `call_llm`. DeepSeek uses the
OpenAI-compatible `/chat/completions` format, so `_call_deepseek` is a
starting point for most hosted models (OpenAI, Groq, Together, ...):
change the base URL, key and model name, and remove the DeepSeek-only
`thinking` parameter.

### How it evolved (each step tested on the same two questions)

**Iteration 1 — answer from sources, as JSON.** A system prompt with
rules (use only the sources, cite them, never call something safe unless
a source says so), `temperature 0`, and JSON output. Asked *"can I take
ibuprofen while on warfarin?"*, the small local model opened with
**"Yes, you can"** — and the faithfulness check passed it.

**Iteration 2 — safety by structure, not by more rules.**
- A hidden **`risks` field**, written *before* the answer, makes the
  model collect the warnings first; the answer must start with them.
  This fixed the "Yes, you can" opening.
- A **reassuring-language check** in code (regex for "yes, you can",
  "it is safe", "no interaction"...) warns the user if such wording
  appears anyway — the model's rules are not trusted on their own.

**Iteration 3 — the small-model pendulum.** Adding more rules (leave out
clinician-only details, mention healthcare professionals) made the
4B model move everything into `risks` and cut the answer short. The
prompt was reverted to the version that gave complete answers. Lesson:
a small model follows examples more than rules, and each extra rule can
break another behaviour.

**Iteration 4 — trust the text, not the model's claims.**
- **Citations are read from the answer text** (`Source 3`,
  `Sources 1-3`, `Sources 1, 2 and 4`), not from the model's own
  `cited_sources` list. DeepSeek listed a source it never mentioned in
  the answer; the user saw a ✓ they could not find. A log line now shows
  when the two disagree.
- **Citation check:** if the answer cites no source, the user is warned
  that its claims cannot be traced.
- **Defensive parsing:** invalid JSON, a JSON list instead of an object,
  `null` fields or source numbers as strings are all handled instead of
  crashing.

### Results

| Question | Qwen3 4B (Ollama) | DeepSeek Flash (API) |
|---|---|---|
| acetaminophen overdose | Complete answer using all 4 sources, including a skin-reaction warning not specific to overdose | Leads with the most urgent step (Poison Control); skipped the source that mixes the liver and skin warnings, so the 4,000 mg liver limit was lost |
| ibuprofen with warfarin | Safe answer ("not without medical supervision"), but generalised from other NSAID labels, wrote no citations in the text, and contradicted itself about whether ibuprofen is named | Used the direct evidence — the warfarin label's "7.3 Drugs that Increase Bleeding Risk", which names ibuprofen — with in-text citations; no reassuring language |

Both models passed the faithfulness check on both questions, which says
as much about the check as about the answers (see limitations).

### How it works

```
question
  → Phase 6 hybrid retrieval (local: embeddings + Postgres)
  → build_context: number the chunks as [Source N: drug — section],
    within a word budget (MAX_CONTEXT_WORDS)
  → call_llm(system prompt, sources + question)  ← Ollama or DeepSeek
  → parse JSON defensively
       risks (hidden) · answer · sufficient_context
       cited sources = "Source N" found in the answer text
  → warnings shown to the user:
       sources may be insufficient · no citations · reassuring language
  → faithfulness check: a second call asks whether every claim
    is supported by the sources
```

### Configuration

Set in `.env` (see `.env.example`):

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama` or `deepseek` |
| `OLLAMA_MODEL` | `qwen3:4b-instruct` | Any model pulled with `ollama pull` |
| `DEEPSEEK_API_KEY` | *(empty)* | Your key from platform.deepseek.com — never commit it |
| `DEEPSEEK_MODEL` | `deepseek-flash` | Model name from DeepSeek's pricing page |
| `LLM_TIMEOUT` | `300` | Seconds; the first Ollama call is slow while the model loads |

`qwen3:4b-instruct` is used rather than `qwen3:4b` because the instruct
version has no thinking mode, which keeps the JSON clean. For the same
reason DeepSeek's thinking mode is turned off in the request.

### Run

From the project root:

```bash
# local model (start Ollama first)
ollama pull qwen3:4b-instruct
python src/ask.py "can I take ibuprofen while on warfarin?"
```

To try DeepSeek for one terminal session without editing `.env`
(PowerShell):

```powershell
$env:LLM_PROVIDER="deepseek"
python src\ask.py "can I take ibuprofen while on warfarin?"
Remove-Item Env:LLM_PROVIDER
```

Prints the detected drugs, the answer, any warnings, the sources
(`[✓]` = cited in the answer text) and the faithfulness result.

### Known limitations

- **The prompt never asks for in-text citations.** It asks for a
  `cited_sources` list, and its example answer has no citations. DeepSeek
  writes them anyway; Qwen follows the prompt literally and writes none,
  so its answers trigger the citation warning. Fixing the rule and the
  example is planned for the evaluation phase, where the change can be
  measured.
- **The faithfulness judge is the same model** that wrote the answer.
  Qwen's judge passed an answer with no citations and an internal
  contradiction. A stronger or different judge model would be more
  reliable.
- **Clinician-only details reach the user** (e.g. how to dilute the
  acetylcysteine antidote). Both models do this, so it is a prompt and
  data problem, not a model-size problem.
- **One chunk can mix unrelated warnings** (liver damage and skin
  reactions in one "Warnings" chunk), so a model must keep or drop them
  together.
- **`temperature 0` is not fully repeatable.** Wording changes slightly
  between runs on both providers; the meaning did not change in testing.
- **Retrieval limits the answer.** Asked *"what are the uses of
  acetaminophen?"*, both the "Uses" and "Purpose" sections exist in the
  label but were not retrieved, so the model correctly said the sources
  did not answer the question. The cause is that chunks are embedded
  without their drug name and section title — the next step
  (contextual embeddings).
- **Privacy and cost with an API provider.** The sources and the
  question leave the machine; usage is billed per token. With Ollama,
  nothing leaves the machine and there is no cost.

  ## Improvement — Contextual embeddings

### The problem (found while testing Phase 7)

Asked *"what are the uses of acetaminophen?"*, the model answered that the
sources did not cover it. The label does have **Uses** and **Purpose**
sections, but neither was retrieved. Their text never says "uses" or the
drug's name:

> • temporarily relieves minor aches and pains due to: • the common cold
> • headache • backache ...

A reader sees the heading and the product name above that list; the
embedding did not, because each chunk was embedded on its own.

### Diagnosis (before changing anything)

1. **SQL** confirmed both sections exist and each has a chunk — so parsing,
   chunking and loading were fine; ranking was the problem.
2. **A one-chunk test** compared the question's distance to the stored
   embedding with its distance to the same chunk embedded with a header:

| Section | Stored embedding | With header | 5th result retrieved |
|---|---|---|---|
| Uses | 0.3540 | **0.2019** | 0.3266 |
| Purpose | 0.3424 | **0.2258** | 0.3266 |

Without the header both were outside the top 5; with it, **Uses** was
closer than any chunk that had been retrieved.

### The fix

**1. Embed each chunk with a header** naming the drug and section:

```
Acetaminophen (equate pain reliever) — Uses
- temporarily relieves minor aches and pains due to: ...
```

Only the embedded text changes. `chunk_text` in the database is unchanged.

**2. Show the model the same name.** With the first fix the right chunks
came back, but the model still said the sources did not cover
acetaminophen: every source was labelled `equate pain reliever`, and the
drug-name index that knows they are the same drug is used only to filter
the search, never shown to the model. Sources in the prompt (and in the
printed sources) are now labelled with the generic name too:
`[Source 1: Acetaminophen (equate pain reliever) — Uses]`.

Both use one function, `format_drug_name()` in `src/drug_names.py`, so the
embedding and the prompt always name a drug the same way.

**3. Safer search results.** `vector_search` builds each `SearchResult`
by field name instead of `SearchResult(*row)`. Adding `generic_name` to the
query by position would have silently put it in the wrong field.

### Results

Same five questions, hybrid search, before and after re-embedding:

| Question | Before | After |
|---|---|---|
| uses of acetaminophen | Uses and Purpose not retrieved | **Uses #1, Purpose #2** |
| max daily dose of ibuprofen | Directions not retrieved; 3 weak results | **Directions retrieved** |
| ibuprofen with warfarin | "7.3 Drugs that Increase Bleeding Risk" at #4 | **at #1**; interaction answer still included |
| is this drug safe during pregnancy? | Five pregnancy sections | Five pregnancy sections |
| acetaminophen overdose | Poison Control, antidote, liver warning | Poison Control **#1**, antidote, Directions — **liver warning lost** (see limitations) |

Pure vector search improved too: for the overdose question it now returns
the product's own overdose warning first, instead of the same sentence
from an unrelated OTC product.

On ten further questions (uses, side effects, dosage, an alcohol
interaction, pregnancy, storage, what to avoid, a misspelling, a non-US
name, and an off-topic question), retrieval returned the relevant sections
for every correctly named drug. *"What is paracetamol used for?"* found the
acetaminophen label with no drug detected — the embedding model treats the
two names as close in meaning, and the header puts "Acetaminophen" in the
embedded text.

### Run

Re-embed every chunk after changing `build_embedding_text`:

```bash
python src/embed_and_load.py --rebuild
```

`--rebuild` drops the similarity index, clears all embeddings, embeds every
chunk and rebuilds the index. If the run stops part-way, run it again
**without** `--rebuild`: it embeds only the chunks still missing an
embedding. Without the flag the script embeds only new chunks, as before.

### Known limitations

- **The liver warning dropped out of the overdose results.** Its distance
  rose from 0.2414 to 0.2547, while the best result improved from 0.1885 to
  0.1833, which tightened the quality cutoff (best + 0.06) to 0.2433. The
  "Warnings" header says nothing about overdose, while competing chunks
  mention it in their text. Widening `QUALITY_MARGIN` to 0.07 would not be
  enough (cutoff 0.2533); it would take 0.08 and affect every question. A
  better fix is to split mixed "Warnings" sections into their sub-warnings
  (Liver warning, Allergy alert, ...), which would also fix the Phase 7
  limitation of unrelated warnings sharing one chunk.
- **Very short chunks are dominated by the header.** "ask a health
  professional before use" (6 words) now ranks for almost any question
  about that drug.
- **With no drug detected, labels mix.** The paracetamol question also
  retrieved the children's ibuprofen "Uses" section, and the answer
  attributed ibuprofen's uses (flu, sore throat) to paracetamol. The
  faithfulness check passed it: it checks that a claim is in the sources,
  not that it is about the drug asked about. A synonym list
  (paracetamol → acetaminophen) would let detection filter to the right
  label.
- **Answers still have no in-text citations** with the local model (see
  Phase 7), which would have made the paracetamol mix-up visible.
- **Off-topic questions still reach the model.** *"What is the capital of
  France?"* returned chunks at distance ~0.53 (medical questions: ~0.11–0.30)
  and the model correctly declined; a distance cutoff could answer this
  without a model call.

  ## Phase 8 — API backend (FastAPI)

### Why a backend

Until now the pipeline ran from the terminal (`python src/ask.py "..."`).
A website cannot do that: a browser cannot run Python, load the embedding
model or connect to Postgres, and the database password and DeepSeek API
key must never be sent to a browser. The backend runs the pipeline on the
server and exposes it as an **API** — a fixed set of HTTP endpoints that
any frontend (Streamlit, a web page, an app) can call.

`src/api.py` adds no retrieval or generation logic of its own. It imports
the same functions as `ask.py` (`detect_drugs`, `hybrid_search`,
`generate_answer`, `check_faithfulness`) and returns their results as JSON
instead of printing them.

### Endpoints

| Method | Path | Returns |
|---|---|---|
| `GET` | `/health` | Database status, chunk counts, whether the embedding model is loaded, and the LLM provider and model |
| `GET` | `/drugs` | Every drug in the database with its display name, e.g. "Acetaminophen (equate pain reliever)" — for a drug picker |
| `POST` | `/ask` | Answer, detected drugs, sources (with full text and a `cited` flag), warnings, faithfulness result, provider and model |
| `GET` | `/docs` | Interactive documentation generated by FastAPI |

Request body for `/ask` (only `question` is required):

```json
{"question": "what are the uses of acetaminophen?", "top_k": 5, "check_faithfulness": true}
```

Warnings are returned as codes, so the frontend decides how to show them:
`parse_error`, `insufficient_context`, `no_citations`, `reassuring_language`.

### Status codes

| Code | When |
|---|---|
| 200 | Answer returned (also when no relevant chunks are found — the answer says so) |
| 422 | Invalid request, e.g. a question shorter than 3 or longer than 500 characters; rejected before any pipeline code runs |
| 502 | The model service answered with an error (timeout, invalid API key, no balance) |
| 503 | The database, the embedding model or the model service is unavailable |

### Design decisions

- **The embedding model is loaded once**, at startup (`lifespan`), and
  shared by every request. `ask.py` reloads it on every run.
- **The database connection is closed before the model is called**, so
  slow generation does not hold connections open.
- **Endpoints are plain `def`, not `async def`.** The database driver and
  the model calls are blocking; FastAPI runs plain `def` endpoints in a
  thread pool, so one slow question does not block other requests.
- **Request and response shapes are Pydantic models.** They validate
  input, check that responses have every field, and generate `/docs`.
- **The hidden `risks` field is not returned**, as in Phase 7.

### Run

From the project root, with the database container and Ollama running:

```bash
uvicorn api:app --app-dir src --reload
```

Then open http://localhost:8000/docs. `--reload` restarts the server when
code changes; use it for development only.

### Testing

Tested from `/docs`: the acetaminophen "uses" question returns the same
answer and the same five sources, in the same order, as `ask.py`, with the
`no_citations` warning.

While testing, `localhost:8000` first reached the **v1 API**, still running
in Docker on the same port (it reported 2,508 chunks instead of 35,800).
`netstat -ano | findstr :8000` showed three listeners; the v1 containers
were stopped with `docker stop` and set to `--restart=no`.

### Known limitations

- **No authentication or rate limiting.** Once public, anyone could send
  unlimited questions, and with DeepSeek each one is billed. Needed before
  deployment.
- **Ollama answers one question at a time** on a local machine; other
  requests wait. DeepSeek handles requests in parallel.
- **`/health` does not check the model service**, only which one is
  configured — checking it would mean a model call on every health check.
- **`detected_drugs` shows the short label name** ("equate pain reliever"),
  not the display name used for sources.
- **The warning logic exists twice**, in `ask.py` and `api.py`; it should
  move to one shared function.
- **No CORS settings.** A Streamlit frontend calls the API from the server
  and does not need them; a JavaScript page calling it from the browser
  would.

## Phase 9 — Frontend (Streamlit)

### Why Streamlit

The API returns JSON; a user needs a page with a question box, buttons and
readable answers. Streamlit builds that page in Python only — no HTML, CSS
or JavaScript to write.

### How it fits together

```
Browser  ⇄  Streamlit (port 8501)  ⇄  API (port 8000)  ⇄  Postgres + LLM
```

The browser talks only to Streamlit. Streamlit's Python code, running on
the server, calls the API over HTTP (`GET /health`, `GET /drugs`,
`POST /ask`) like any other client. `src/frontend.py` imports nothing from
the pipeline or `config.py`, so it needs no database password or API key —
only the API's address (`API_BASE_URL`).

How Streamlit works, in short:
- The browser loads Streamlit's prebuilt JavaScript app once, then keeps a
  WebSocket open to the Streamlit server.
- The Python script runs **on the server, top to bottom, on every user
  action**. Each `st.` call sends a description of an element to the
  browser, which draws it.
- Because the script reruns, the conversation is kept in
  `st.session_state` (per browser tab), and the drug list and backend
  status are cached with `st.cache_data`, so the API is not called on
  every click.

### Features

- **Example questions** on the welcome screen, chosen from tested
  questions, so a first-time visitor sees a working answer in one click.
- **Drug picker** (from `/drugs`): a searchable list of every drug, with
  quick-question buttons (Uses, Side effects, Dosage, Warnings,
  Pregnancy). Questions are written with the drug's generic name, so the
  backend's drug detection always recognises it — this replaces a synonym
  list for misspellings and non-US names.
- **Warnings in plain language**, colour-coded: reassuring wording and
  unreadable responses in red, possibly incomplete sources in yellow,
  missing citations in blue.
- **Faithfulness result**: a short success message, or the judge's reason
  when the check fails.
- **Sources** in a collapsible section: cited / not cited, whether each
  comes from the asked-about drug or another drug that mentions it, the
  distance, and the label text exactly as stored.
- **Settings**: number of sources (1–10, the API's limits) and an option
  to skip the faithfulness check for faster answers.
- **Backend status** (from `/health`) with the provider and model in use,
  and the model named under every answer.
- **Clear errors** for each API status code (422, 502, 503), an
  unreachable API and timeouts.

### Configuration

| Variable | Default | Meaning |
|---|---|---|
| `API_BASE_URL` | `http://localhost:8000` | Where the API runs; change it when the API runs on another host or container |

The request timeout is 600 seconds: an answer is two model calls, and on a
local model each can take minutes.

### Run

Two terminals, from the project root, with the database container and
Ollama running:

```bash
uvicorn api:app --app-dir src --reload
streamlit run src/frontend.py
```

Streamlit opens http://localhost:8501.

### Testing

Tested with Streamlit's `AppTest` against mocked API responses: the page
loads, an example question is sent to `/ask` and its answer, warning and
faithfulness result are shown, a drug-picker quick question sends
"What are the side effects of Acetaminophen?", and a 503 from the API
shows a readable error.

### Known limitations

- **The conversation is lost on refresh**, and each browser tab has its
  own; nothing is stored on the server.
- **Each question is answered on its own.** Follow-ups such as "is it safe
  during pregnancy?" do not know which drug was discussed before.
- **English only.** Warning texts live in one dictionary
  (`WARNING_MESSAGES`), so a translated version would change only that.
- **The drug list is cached for 10 minutes**, so newly loaded labels
  appear after the cache expires or Streamlit restarts.
- **While an answer is generated, that tab waits**; with a local model
  this can take a minute or more.

## Phase 10 — Docker

### Why

Running the project took four things: the database container, a terminal
for the API, a terminal for the frontend, and Ollama. Now one command
starts the database, the API and the frontend, with the same setup on any
machine that has Docker — the step needed before deploying to a server.

```bash
docker compose up -d --build
```

Ollama stays on the host machine: running it in Docker would add GPU and
model management this project does not need. The API container reaches it
at `host.docker.internal`, Docker's name for the machine running Docker.

### Architecture

```
[ Docker network ]
  db (5432 inside, 5433 on the host)  ⇄  api (8000)  ⇄  frontend (8501)
                                           │
                                           ▼
                                [ host ] Ollama (11434)
```

Inside the Docker network each container has its own `localhost`, so
containers reach each other by **service name**: the API connects to
`db:5432` and the frontend to `api:8000`. Every address is an environment
variable, so the same code runs inside Docker and from the venv without
changes:

| Setting | From the venv | Inside Docker |
|---|---|---|
| `POSTGRES_HOST` / `POSTGRES_PORT` | `localhost` / `5433` | `db` / `5432` |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | `http://host.docker.internal:11434` |
| `API_BASE_URL` (frontend) | `http://localhost:8000` | `http://api:8000` |

### Files

- **`.dockerignore`** — keeps the venv (several GB), `.env`, the model
  cache and local data out of the build context. Secrets are never copied
  into an image; Compose passes them to containers at run time.
- **`Dockerfile`** — one image for the API and the frontend: Python 3.12
  slim, dependencies installed before the code is copied (so code changes
  rebuild in seconds, not minutes), started with uvicorn by default.
- **`docker-compose.yml`** — three services:
  - **db** — unchanged from Phase 2. Its named volume holds the 35,800
    embedded chunks, so its name must not change.
  - **api** — waits for the database healthcheck; gets its settings from
    `.env`; mounts `./models` so the embedding model is not downloaded
    again; has its own healthcheck on `/health`, with 60 seconds to load
    the model.
  - **frontend** — the same image started with Streamlit; waits until the
    API is healthy, so the page never opens before the backend is ready.

The API and frontend are published on `127.0.0.1` only, so they are not
reachable from other machines on the network.

### Run

From the project root, with Docker Desktop and Ollama running and `.env`
filled in:

```bash
docker compose up -d --build   # build images and start everything
docker compose ps              # status and health
docker compose logs api        # logs of one service
docker compose down            # stop and remove containers (data volume kept)
```

Then open http://localhost:8501 (frontend) or http://localhost:8000/docs
(API). Switch to DeepSeek by setting `LLM_PROVIDER=deepseek` in `.env` and
running `docker compose up -d` again.

### Testing

The first build took about 2.5 minutes (installing dependencies). The
existing database container and its volume were reused untouched — the
data from earlier phases was kept. The API became healthy within seconds,
loading the embedding model from the mounted `models/` folder, and the
frontend started after it.

### Known limitations

- **Two images from one Dockerfile.** The frontend image contains
  libraries only the API needs (fastembed, pg8000), so it is larger than
  necessary. Separate Dockerfiles would make it smaller.
- **The database port is open on all interfaces** (`0.0.0.0:5433`), unlike
  the API and frontend. It should be limited to `127.0.0.1` or removed on
  a server.
- **Ollama on Windows may listen on 127.0.0.1 only.** If the API container
  cannot reach it, set the Windows environment variable
  `OLLAMA_HOST=0.0.0.0` and restart Ollama.
- **The containers run as root.** A non-root user in the Dockerfile is
  safer for deployment.

  ## Phase 11 — Evaluation

### Why

Up to now, "the answers look good" meant trying a few questions by hand.
That cannot show whether a change made things better or worse, or which
part of the pipeline is responsible when an answer is wrong. This phase
adds a fixed set of questions and scripts that score retrieval and
generation separately, so every change is measured before it is kept.

### The evaluation set

`src/eval_set.py` holds **41 questions**: 39 about drugs in the database,
across uses, dosage, contraindications, warnings, pregnancy, side effects,
interactions, overdose and storage, plus robustness questions (misspelled
"ibuprophen", the non-US name "paracetamol") and 2 out-of-scope questions
("what is the capital of France?").

Each question records the drug and label section that should answer it
(checked against the real section titles in the database), and some also
record words the answer must contain (for example "poison control" for the
overdose question).

### Scripts

| Script | What it does |
|---|---|
| `src/evaluate_retrieval.py` | Runs every question through drug detection and hybrid search only (no model calls); reports recall@1/3/5, MRR and recall by category |
| `src/evaluate_generation.py` | Runs the full pipeline (retrieval, answer, faithfulness check); reports answer-level metrics |
| `src/show_eval_misses.py` | Prints retrieval misses with the detected drugs and the 5 results |
| `src/show_generation_issues.py` | Prints answers with warnings, missing words, failed checks or a missed section |
| `src/eval_metrics.py` | The metric functions shared by the scripts |

```bash
python src/evaluate_retrieval.py --label placeholder_filter
python src/evaluate_generation.py --label deepseek_v4 --limit 3   # try 3 first
python src/show_generation_issues.py eval_runs/generation_deepseek_v4.json
```

Each run is saved to `eval_runs/<kind>_<label>.json` (git-ignored). A
label describes the state being measured, so earlier runs are never
overwritten.

### Metrics

**Retrieval** (scored on the 39 in-scope questions):
- **recall@k** — share of questions where a chunk from the right drug and
  section is in the top k results.
- **MRR** — the average of 1/rank of the first correct result (1.0 = always
  first).

**Generation**:
- **faithfulness pass rate** — share of answers the judge model found fully
  supported by the sources, over the answers it actually judged.
- **keyword coverage** — share of answers containing every required word.
- **cited any source** / **cited expected source** — the answer cites at
  least one source / cites the correct label section.
- **warning counts** — the same warning codes the API returns.
- **out-of-scope declined** — off-topic questions answered with "the
  sources do not cover this".

### Results — retrieval

| Run | Change | recall@1 | recall@3 | recall@5 | MRR |
|---|---|---|---|---|---|
| baseline | — | 0.615 | 0.795 | 0.821 | 0.699 |
| baseline_v2 | 4 wrong expected sections in the eval set corrected (no system change) | 0.692 | 0.872 | 0.872 | 0.769 |
| placeholder_filter | 47 placeholder chunks ("N/A", "Rx only", ".") excluded from search | **0.718** | **0.872** | **0.897** | **0.796** |

Reading the misses showed that some failures were mistakes in the
evaluation set itself, not in the system, so the set was corrected first
and only real system changes are compared after that. The placeholder
chunks ranked first because their contextual header ("Drug — Storage")
matched the question while the text said nothing; excluding them improved
4 questions with no regressions.

### Results — generation (DeepSeek, `deepseek-flash`)

| Run | Change | faithful | keywords | cited any | cited expected | no citations | reassuring | out of scope declined | seconds |
|---|---|---|---|---|---|---|---|---|---|
| v1b | — | 0.976 | 0.938 | 0.949 | 0.872 | 2 | 1 | 1.000 | 2.96 |
| v2 | retry on temporary API errors; reassuring check ignores negated phrases ("does not say it is safe") | 1.000 | 0.938 | 0.949 | 0.872 | 2 | 0 | 1.000 | 2.83 |
| v3 | prompt asks for "(Source N)" after each claim | 1.000 | 0.938 | **1.000** | **0.897** | **0** | 0 | 1.000 | 2.78 |
| v4 | prompt leaves out irrelevant sources; declines off-topic questions in one sentence without citing | 0.976 | 0.938 | **1.000** | **0.897** | **0** | **0** | **1.000** | **2.51** |

Final state (v4): no errors, every in-scope answer cites its sources,
90% cite the correct label section, no answer contains reassuring
wording, and both off-topic questions are declined.

What the numbers do not show, found by reading the answers:
- The one failed faithfulness check in v4 is the closing reminder to
  consult a doctor, which the prompt requires; the rest of that answer is
  cited correctly.
- Of the 5 answers flagged "insufficient context", 3 are correct
  declines (2 off-topic questions, and the only ibuprofen label is the
  children's one, so no adult maximum dose exists in the data). The other
  2 are retrieval misses, below.
- Every remaining "expected section not cited" case is a retrieval miss
  or an evaluation-set limit, not the model ignoring a source it was given.

### Emergency notice

The overdose question exposed the most dangerous gap: the label section
with the Poison Control advice ("Keep out of reach of children") is not
retrieved, so the answer could not mention it. Instead of relying on
retrieval or the model, a fixed regex on the question
(`emergency_notice` in `src/generate.py`) detects overdose-type wording
("too much", "overdose", "accidentally swallowed"…) and returns a fixed
message with the Poison Control number. It is computed before anything
that can fail, so it is shown:
- first, in red, above the answer in the UI and the CLI;
- in the API response (`emergency_notice`), and at the start of the error
  message when the model or database is unavailable (502/503).

### Known limitations

- **The judge is the same model that wrote the answer**, and it is not
  deterministic: the same answer was judged differently in two runs. The
  faithfulness rate is a useful guardrail, not proof that answers are
  correct.
- **41 questions and one run per change.** Each question is 2.4% of a
  score, and answers vary between runs even at temperature 0, so small
  differences (one question) are within noise.
- **Remaining retrieval misses:** warfarin contraindications (section 4 is
  not retrieved), the overdose question (the Poison Control section is not
  retrieved — covered by the emergency notice), and "ibuprophen" with
  warfarin (the misspelling is not detected, so the warfarin NSAID section
  is missed).
- **The evaluation set checks section titles.** The metformin storage
  answer is correct but comes from the patient leaflet, whose title does
  not contain "storage", so it counts as a miss.
- **Tables in the labels were flattened into plain text** during parsing
  (Phase 2), so dosing tables read as run-on sentences. No question in the
  set tests a table.
- **Only DeepSeek was re-evaluated** after the changes; the local Qwen
  model was not.
- **The emergency notice uses keywords**, so it can also appear for
  questions that are not about an overdose ("does ibuprofen cause too much
  bleeding?"). An extra warning was preferred to a missing one.

  ## Phase 12 — Deployment

### Where it runs

The demo is live at **https://medical.gemmaworx.com**, and embedded in
the project's case study on [gemmaworx.com](https://gemmaworx.com).

It runs on a small DigitalOcean droplet (1 vCPU, 2 GB RAM, 4 GB swap,
Ubuntu 24.04, Frankfurt) shared with the portfolio site and other
services. The server was already set up for the first version of this
project: a non-root user, UFW firewall, fail2ban, and **Caddy** as the
only public entry point, with automatic HTTPS. This phase replaced
version 1 with version 2 on the same server.

### Architecture

```
            Internet (HTTPS)
                   │
               ┌───▼───┐
               │ Caddy │   automatic HTTPS; the only public port
               └───┬───┘
   medical.gemmaworx.com → 127.0.0.1:8501
                   │
   [ Docker network ]
     frontend (Streamlit) ⇄ api (FastAPI) ⇄ db (Postgres + pgvector)
                              │
                              ▼
                        DeepSeek API
```

Every Docker port on the server is published on `127.0.0.1` only.
Docker writes its own firewall rules and bypasses UFW, so a port
published on `0.0.0.0` would be reachable from the internet even with
UFW blocking it. The database port was changed from `0.0.0.0:5433` to
`127.0.0.1:5433` before deploying: local scripts on the development
machine still reach it, other machines cannot.

### Moving the data: dump, not re-run

The pipeline (parsing, chunking, embedding 35,800 chunks) was **not**
re-run on the server: embedding on 2 GB of RAM ran out of memory in
version 1. The database built locally was copied instead:

```bash
# development machine
docker exec medical-rag-db-v2 pg_dump -U raguser -d medical_rag_v2 -Fc -f /tmp/medical_rag_v2.dump
docker cp medical-rag-db-v2:/tmp/medical_rag_v2.dump ./medical_rag_v2.dump
scp medical_rag_v2.dump <user>@<server>:~/

# server
docker cp ~/medical_rag_v2.dump medical-rag-db-v2:/tmp/
docker exec medical-rag-db-v2 pg_restore -U raguser -d medical_rag_v2 --no-owner /tmp/medical_rag_v2.dump
```

The dump is 87 MB (compressed custom format). After restoring, the
server had the same 35,800 chunks, all embedded.

### First deployment

From the server, with the old version still running:

```bash
git clone https://github.com/AhmedAbdelbaky16/medical-rag-assistant-v2.git
cd medical-rag-assistant-v2
cp .env.example .env && chmod 600 .env   # then fill in a new database
                                         # password and the DeepSeek key
docker compose build                     # slow part, old version still serving
docker compose up -d db                  # then restore the dump (above)
```

Then the switch, which takes seconds:

```bash
(cd ~/medical-rag-assistant && docker compose stop)   # old version
docker compose up -d                                  # new version
```

The new frontend uses the same port (`127.0.0.1:8501`) as the old one,
so the Caddy configuration did not change.

Secrets on the server were written without showing them on screen: the
database password is generated with `openssl rand -hex 24`, and the API
key is pasted with `read -s`. The server's database password is
different from the development machine's.

### Updating

All changes are made and committed on the development machine; the
server only pulls:

```bash
cd ~/medical-rag-assistant-v2
git pull
docker compose up -d --build     # `git pull` alone does not update running containers
```

### Rolling back

The old version's containers were stopped, not removed, and its data
volume was kept:

```bash
docker compose down
(cd ~/medical-rag-assistant && docker compose start)
```

### Testing

- `/health`: 35,800 chunks, all embedded, provider DeepSeek.
- `docker ps`: every published port on `127.0.0.1`.
- Memory with the embedding model loaded: API 295 MB, database 183 MB,
  frontend 61 MB; about 890 MB of RAM still available, the same as with
  the old version.
- In the browser: the overdose question shows the emergency notice
  above the answer, and the demo works inside the case-study iframe.

### Known limitations

- **No rate limiting.**  The cost is capped twice: a prepaid DeepSeek
  balance, and a $2 monthly spending limit on the DeepSeek project. When
  the limit is reached, answers fail with a readable error, and the
  emergency notice is still shown.
- **One small shared server.** One CPU and 2 GB of RAM shared with other
  services: fine for a demo, slow if many people ask at once, since
  each question waits for two model calls.
- **The data is a snapshot.** Loading new labels means re-running the
  pipeline on the development machine and restoring a new dump.
- **The containers run as root**, and the frontend image contains
  libraries only the API needs (Phase 10).