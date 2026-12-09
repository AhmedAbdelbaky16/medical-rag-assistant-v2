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
- [ ] Phase 6  — Hybrid retrieval
- [ ] Phase 7  — Generation
- [ ] Phase 8  — Backend API
- [ ] Phase 9  — Frontend
- [ ] Phase 10 — Docker Compose (full stack)
- [ ] Phase 11 — Evaluation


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