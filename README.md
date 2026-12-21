# Sarvam AI Document Q&A + Evaluation

A RAG-style document Q&A tool built on [Sarvam AI](https://www.sarvam.ai/)'s chat completions
API, with a full evaluation framework layered on top — gold-set scoring, LLM-as-judge
correctness/faithfulness checks, adversarial hallucination testing, retrieval-quality
measurement, and judge-reliability cross-checks. Built as hands-on practice for a Data
Scientist (Evaluations) role: the point isn't just that the Q&A tool works, it's proving
*how well* it works and documenting exactly where it doesn't.

Two ways to use it: a CLI (`python -m docqa.qa`) and a Flask web UI (`python app.py`). The web UI answers
questions about the built-in corpus by default, or about a document you upload (`.txt` or
`.pdf`) or paste — in which case only that document is used.

For the full narrative — baseline, approach, metrics, and detailed findings from building
this — see [docs/SUMMARY.md](docs/SUMMARY.md).

## Architecture

```mermaid
flowchart LR
    DOCS[("corpus/documents/\n(10 files)")] -->|"single-doc mode"| CORE
    DOCS -->|"--corpus mode"| RET
    DOCS -->|"web UI, no document"| RET
    UPLOAD["Uploaded .txt / .pdf\n(web UI)"] -->|"greater than 4,000 chars"| RET
    UPLOAD -->|"4,000 chars or less"| CORE

    subgraph RET["docqa/retrieval.py"]
        direction TB
        CHUNK["Chunk on section headers"] --> EMBED["Embed locally\n(sentence-transformers)"] --> SEARCH["Cosine similarity\ntop-k search"]
    end

    RET --> CORE

    subgraph CORE["docqa/qa.py"]
        direction TB
        PROMPT["System prompt\n(whole-doc / excerpt)"] --> CALL["chat_completion()"]
    end

    CORE --> SARVAM[("Sarvam Chat\nCompletions API")]

    CLI["CLI"] --> CORE
    CLI -.->|"--corpus"| RET
    WEB["Flask web UI\n(app.py)"] --> CORE
    WEB --> RET
```

The evaluation layer (below) sits outside this diagram — each eval script drives the pipeline
above the same way the CLI or web UI would, just programmatically and at scale.

**Design decisions worth knowing:**
- **No vector database.** At this corpus size (10 documents, ~750 chunks), embeddings live in
  memory / a pickle cache. A real vector DB would be the first thing to add if the corpus
  grew past a few hundred documents.
- **No hosted embeddings API** — Sarvam doesn't have one, so `docqa/retrieval.py` uses a local
  `sentence-transformers` model. A common hybrid pattern: local/open embeddings, hosted LLM
  for generation.
- **Structure-aware chunking with a fixed-window fallback.** Documents with numbered section
  headers (`"1. Scheme"`, `"2. Objective"`, ...) are split at those headers; oversized sections,
  and documents without that structure, fall back to 1,500-character windows with 150 characters
  of overlap. Most of the PDF-derived documents use the fallback (their headings look like
  `5.1.1`), so the chunker is a known weak point — see [docs/TUNING_LOG.md](docs/TUNING_LOG.md).
- **Per-document index cache.** Each document is stored in the cache under the SHA-256 of
  its text, with its chunks and embeddings. On every load each file is re-hashed: unchanged
  documents are reused, a changed or new document is re-chunked and re-embedded, and a
  deleted document's chunks are dropped. Editing one document re-embeds just that document
  (measured: 7 chunks instead of 746). The cache is discarded wholesale if the embedding
  model or the chunking rules change. It is a performance cache only — never part of the
  answer.
- **Stateless backend.** Neither the CLI nor the Flask app keeps conversation state
  server-side; the client (or caller) resends the document and conversation history with
  every request. The only server-side cache is a bounded, in-memory *performance* cache of
  chunk embeddings (keyed by content hash) — losing it just costs a recompute, not correctness.
- **Two evaluation axes, not one.** Every answer is judged for *correctness* (matches the
  reference answer?) and *faithfulness* (grounded in the source, no hallucination?)
  separately — an answer can fail either without failing the other, and conflating them
  hides real, different failure modes (see [docs/SUMMARY.md](docs/SUMMARY.md) for concrete examples).

## Project structure

```
app.py                      Flask web UI server (`python app.py`)
templates/index.html        Web UI front end (vanilla HTML/JS)

docqa/                      The pipeline
  paths.py                  Every folder / data-file location in one place
  retrieval.py              Chunking, local embeddings, per-document index cache, cosine search
  qa.py                     Prompts, Sarvam chat call, `ask` / `ask_corpus`, the CLI

corpus/                     The documents
  documents/                6 authored scheme summaries + 4 fetched real-world documents
  sources.json              Manifest (URL, size, SHA-256) of the fetched documents
  fetch_corpus.py           Download + verify + ingest them (they are not redistributed)
  ingest_pdf.py             PDF -> text with [Page N] markers (refuses scanned PDFs)

evals/                      Everything that measures the pipeline
  gold_qa.json              87 gold questions: type, evidence quote, dev/test split, verified flag
  edge_cases.json           12 adversarial questions (off-topic, wrong-doc, absent-detail, false-premise)
  gold.py                   Load / validate / split / human-review workflow for the gold set
  stats.py                  Wilson and bootstrap confidence intervals, exact McNemar test
  ir_metrics.py             Precision@k, recall@k, MRR, nDCG@k
  evaluate.py               Gold-set scoring: correctness + faithfulness, LLM-as-judge
  evaluate_retrieval.py     Retrieval metrics + end-to-end corpus-mode quality
  hallucination.py          Adversarial edge-case testing: hallucination + refusal behaviour
  judge_reliability.py      Cross-model judge agreement check

results/                    Latest generated reports (dev split) + test_runs.log
tests/                      Offline tests (no API key needed)
docs/                       SUMMARY.md (full write-up), TUNING_LOG.md (every change with its evidence)
hindi/                      Parked Hindi work: translation, Hindi gold questions, embedder comparison
```

Every eval script writes both a machine-readable `*_results*.json` and a human-readable
`*_report*.md` into `results/` — the reports automatically flag anything not judged correct
*and* faithful for manual review, so automation triages and a human only has to look at the
disagreements.

## Setup

Requires Python 3.10+ and a free [Sarvam AI](https://dashboard.sarvam.ai/) API key.

```bash
git clone <this-repo-url>
cd sarvam-doc-qa
pip install -r requirements.txt
cp .env.example .env        # then edit .env and set SARVAM_API_KEY=<your key>
python -m corpus.fetch_corpus   # downloads + ingests the real-world documents (long PDFs, a statute, a regulation)
```

(Alternatively, `export SARVAM_API_KEY=<your key>` instead of using `.env`.)

## Running it

### CLI — single document

```bash
python -m docqa.qa pm_kisan "How much money do farmers get per year?"
```
Answers using the named document in `corpus/documents/` as full context. Document names are the
`.txt` filenames without the extension — run with a bad name to see the valid list.

### CLI — retrieval across the whole corpus

```bash
python -m docqa.qa --corpus "Which scheme provides free LPG connections?"
```
No document name needed — retrieves the top-k (`--top-k`, default 4) most relevant chunks
across *all* documents in `corpus/documents/` and answers using only those.

### Web UI

```bash
python app.py
```
Then open **http://127.0.0.1:5000**. The page has two modes, shown in a line above the chat:
- **No document loaded** — questions are answered from the built-in corpus (everything in
  `corpus/documents/`), the same retrieval as `python -m docqa.qa --corpus`. Each retrieved chunk is
  labelled with its source document. (The first question after a cold start loads the
  embedding model; the server warms the index in the background.)
- **A document loaded** (upload a `.txt`/`.pdf` via drag-and-drop or the file picker, or
  paste text) — answers come from *that document only*; the corpus is not searched. Use
  **Clear document** to go back to corpus mode.

Then ask questions in a chat-style interface:
- Documents ≤ ~4,000 characters use the whole document as context (matches the CLI's
  single-document mode).
- Larger documents automatically switch to chunked retrieval — expand **"Retrieved
  context"** under any such answer to see exactly which chunks were used and their
  similarity scores.
- Conversation history is tracked client-side and resent with each question, so the model
  has real multi-turn context (e.g. "why did you say that earlier?").

### Evaluation suite

Every score is reported with a 95% Wilson confidence interval and broken down by question
type. Scripts default to the **dev** split — the one you may tune prompts/chunking against.
Report numbers only from `--split test`; each test run is appended to `results/test_runs.log`, so
repeated peeking is visible in the repo history. Run everything from the repo root.

```bash
python -m evals.evaluate                   # gold-set correctness + faithfulness (dev split)
python -m evals.evaluate --split test      # held-out split, for reportable numbers
python -m evals.hallucination              # adversarial hallucination + refusal testing
python -m evals.evaluate_retrieval         # retrieval hit-rate + corpus-mode end-to-end quality
python -m evals.evaluate_retrieval --retrieval-only   # just the retrieval metrics (precision/recall/MRR/nDCG@k, hit@k): no API key, no credits
python -m evals.judge_reliability          # cross-model judge agreement (reads results/eval_results_dev.json)
python -m pytest tests                     # offline tests (no API key needed)
```

Each writes its own `*_results_<split>.json` (raw) and `*_report_<split>.md` (human-readable,
with anything not judged both correct and faithful flagged for manual review) into `results/`.

### Gold-set protocol

`evals/gold_qa.json` questions carry a `type` (single_fact, numeric, multi_hop, absent,
false_premise), a verbatim `evidence` quote from the source, a frozen dev/test `split`, and a
`verified` flag. A wrong reference answer silently corrupts every score, so:

```bash
python -m evals.gold validate                      # every evidence quote must appear verbatim in its document
python -m evals.gold review --unverified-only      # writes results/gold_review.md: question, answer, evidence side by side
python -m evals.gold verify --ids pmk-1,pmk-2 --by <name>   # record that a human checked them
python -m evals.gold stats                         # counts by type / split / document
```
The quote check catches many wrong or invented reference answers mechanically, but it does
not replace a human reading question, answer and evidence together — which is what `verified`
records. Reports state how many reference answers in a run were human-verified.

## Hindi evaluation (parked)

Planned as three conditions, each compared with the English baseline: (1) Hindi question over
English documents, (2) Hindi question over a Hindi document, (3) the 12 edge cases in Hindi. The
groundwork lives in `hindi/` and is unfinished: the embedder was switched to multilingual-e5-small
after measuring that the English-only one retrieves *nothing* useful for Hindi questions (see
[docs/TUNING_LOG.md](docs/TUNING_LOG.md)); 52 of 87 gold questions are translated (with automatic
checks and a review sheet for a native speaker). **There are no Hindi scores yet — do not infer any.**
`evals.evaluate` and `evals.evaluate_retrieval` accept `--lang hi` and `--paired-hi`, and the judges
accept equivalent number formats (₹6,000 / 6000 रुपये / छह हज़ार / Devanagari digits).

## Evaluation results

Dev split only (the test split has not been used for reporting), reference answers **not yet
human-verified** (0 of 87), and samples are small, so read the confidence intervals, not the
point estimates. Full reports are in [`results/`](results/).

| Metric | Result | Run |
|---|---|---|
| Correctness, whole document given to the model (oracle) | 23/26 (88%, 95% CI 71–96%) | 2026-10-21 |
| Faithfulness, oracle mode | 26/26 (100%, 95% CI 87–100%) | 2026-10-21 |
| Retrieval, document level: hit@1 / hit@4 | 20/24 (83%) / 24/24 (100%) | 2026-12-21 |
| Retrieval, chunk level: evidence hit@4 | 17/24 (71%, 95% CI 51–85%) | 2026-12-21 |
| Ranking: precision@1 / recall@4 / MRR@10 / nDCG@4 | 0.38 / 0.73 / 0.54 / 0.57 | 2026-12-21 |

The gap between document-level hit@4 (100%) and precision@1 (0.38) is the main finding: the right
*document* is always found, but the right *chunk* is often not ranked first. That is what hybrid
search and reranking are meant to improve (next).

Not yet re-measured since the embedder, prompts and judge changed: end-to-end corpus-mode
correctness, and the edge-case hallucination test (0/12 hallucinated in September — a sample of 12
only rules out a rate above about 24%).

## Notable engineering findings

The full, detailed write-up (with root causes, evidence, and before/after numbers) is in
[docs/SUMMARY.md](docs/SUMMARY.md). Headlines:

- **Sarvam's "thinking mode" shares its token budget with the visible reply**, and can
  silently truncate a response to `null` content mid-reasoning — including once on a real
  answer, not just a judge call. Disabled by default (`reasoning_effort=None`) after testing
  showed no accuracy loss and far fewer tokens used.
- **Exact system-prompt wording measurably changes reliability, not just style.** A prompt
  fix for repetitive phrasing ("Based on the document...") initially *regressed* accuracy on
  a specific question by making the model over-refuse — caught only by re-running the full
  eval suite after the change, not by spot-checking the case it was meant to fix.
- **A chunking bug split an answer-bearing section exactly in half**, found by reading the
  actual retrieved chunk text rather than guessing from the metric, then fixed by measuring
  real section lengths across the corpus before picking a new threshold.
- **A scheme-misattribution bug (right facts, wrong scheme name) was rated "correct" by two
  independent judge models** and only caught by the *faithfulness* axis — direct evidence
  for why this project scores correctness and faithfulness separately instead of with one
  combined judgment. (Later root-caused: the corpus prompt itself contained the literal example
  "PM-KISAN provides..." and the model was parroting it — see [docs/TUNING_LOG.md](docs/TUNING_LOG.md). The
  two-axis lesson stands; the original look-alike-scheme explanation does not.)
- **A silent truncation bug**: the web UI's PDF extraction was capping uploads at 50,000
  characters with no warning — a limit left over from before retrieval mode existed. Raised
  to 400,000 chars, and truncation (if it ever happens) is now reported explicitly instead
  of silently dropping content.

## Notes

- `sarvam-m` and `sarvam-30b` are deprecated on the Chat Completions API as of late 2026 —
  only `sarvam-105b` and `sarvam-105b-conversations` remain available. `docqa/qa.py`
  defaults to `sarvam-105b`.
- No vector database, no hybrid search, no reranking, no guardrails yet — see [docs/SUMMARY.md](docs/SUMMARY.md)'s
  "Next steps" for what a larger version of this project would add next.
