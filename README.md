# Sarvam AI Document Q&A + Evaluation

A RAG-style document Q&A tool built on [Sarvam AI](https://www.sarvam.ai/)'s chat completions
API, with a full evaluation framework layered on top — gold-set scoring, LLM-as-judge
correctness/faithfulness checks, adversarial hallucination testing, retrieval-quality
measurement, and judge-reliability cross-checks. Built as hands-on practice for a Data
Scientist (Evaluations) role: the point isn't just that the Q&A tool works, it's proving
*how well* it works and documenting exactly where it doesn't.

Two ways to use it: a CLI (`qa_script.py`) and a Flask web UI (`app.py`) where you can
upload your own document (`.txt` or `.pdf`) and ask questions about it.

For the full narrative — baseline, approach, metrics, and detailed findings from building
this — see [SUMMARY.md](SUMMARY.md).

## Architecture

```mermaid
flowchart LR
    DOCS[("documents/\n(6 files)")] -->|"single-doc mode"| CORE
    DOCS -->|"--corpus mode"| RET
    UPLOAD["Uploaded .txt / .pdf\n(web UI)"] -->|"greater than 4,000 chars"| RET
    UPLOAD -->|"4,000 chars or less"| CORE

    subgraph RET["retrieval.py"]
        direction TB
        CHUNK["Chunk on section headers"] --> EMBED["Embed locally\n(sentence-transformers)"] --> SEARCH["Cosine similarity\ntop-k search"]
    end

    RET --> CORE

    subgraph CORE["qa_script.py"]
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
- **No vector database.** At this corpus size (6 documents, ~45 chunks), embeddings live in
  memory / a pickle cache. A real vector DB would be the first thing to add if the corpus
  grew past a few hundred documents.
- **No hosted embeddings API** — Sarvam doesn't have one, so `retrieval.py` uses a local
  `sentence-transformers` model. A common hybrid pattern: local/open embeddings, hosted LLM
  for generation.
- **Structure-aware chunking**, not fixed-size windows — these documents have numbered
  section headers (`"1. Scheme"`, `"2. Objective"`, ...), so sections are the natural chunk
  boundary, with a sliding-window fallback for oversized sections.
- **Stateless backend.** Neither the CLI nor the Flask app keeps conversation state
  server-side; the client (or caller) resends the document and conversation history with
  every request. The only server-side cache is a bounded, in-memory *performance* cache of
  chunk embeddings (keyed by content hash) — losing it just costs a recompute, not correctness.
- **Two evaluation axes, not one.** Every answer is judged for *correctness* (matches the
  reference answer?) and *faithfulness* (grounded in the source, no hallucination?)
  separately — an answer can fail either without failing the other, and conflating them
  hides real, different failure modes (see [SUMMARY.md](SUMMARY.md) for concrete examples).

## Project structure

```
qa_script.py           Core: prompts, Sarvam API calls, CLI (single-doc + --corpus modes)
retrieval.py           Chunking, local embeddings, cosine-similarity search
app.py                 Flask web UI (upload/paste a document, chat-style Q&A)
templates/index.html   Web UI front end (vanilla HTML/JS, no framework)

documents/             6 Indian government scheme summaries (the fixed corpus)
gold_qa.json           30 hand-written Q&A pairs with known-correct answers (5/doc)
edge_cases.json        12 adversarial questions (off-topic, wrong-doc, absent-detail, false-premise)

evaluate.py            Gold-set scoring: correctness + faithfulness, LLM-as-judge
test_hallucination.py  Adversarial edge-case testing: hallucination + refusal behavior
evaluate_retrieval.py  Retrieval hit-rate + end-to-end corpus-mode quality
judge_reliability.py   Cross-model judge agreement check

SUMMARY.md             Full write-up: baseline, approach, metrics, findings, next steps
requirements.txt       Python dependencies
.env.example           Template for SARVAM_API_KEY
```

Every eval script writes both a machine-readable `*_results.json` and a human-readable
`*_report.md` — the reports automatically flag anything not judged correct *and* faithful
for manual review, so automation triages and a human only has to look at the disagreements.

## Setup

Requires Python 3.10+ and a free [Sarvam AI](https://dashboard.sarvam.ai/) API key.

```bash
git clone <this-repo-url>
cd sarvam-doc-qa
pip install -r requirements.txt
cp .env.example .env        # then edit .env and set SARVAM_API_KEY=<your key>
```

(Alternatively, `export SARVAM_API_KEY=<your key>` instead of using `.env`.)

## Running it

### CLI — single document

```bash
python qa_script.py pm_kisan "How much money do farmers get per year?"
```
Answers using the named document in `documents/` as full context. Document names are the
`.txt` filenames without the extension — run with a bad name to see the valid list.

### CLI — retrieval across the whole corpus

```bash
python qa_script.py --corpus "Which scheme provides free LPG connections?"
```
No document name needed — retrieves the top-k (`--top-k`, default 4) most relevant chunks
across *all* documents in `documents/` and answers using only those.

### Web UI

```bash
python app.py
```
Then open **http://127.0.0.1:5000**. Upload a `.txt`/`.pdf` file (drag-and-drop or file
picker) or paste text, then ask questions in a chat-style interface:
- Documents ≤ ~4,000 characters use the whole document as context (matches the CLI's
  single-document mode).
- Larger documents automatically switch to chunked retrieval — expand **"Retrieved
  context"** under any such answer to see exactly which chunks were used and their
  similarity scores.
- Conversation history is tracked client-side and resent with each question, so the model
  has real multi-turn context (e.g. "why did you say that earlier?").

### Evaluation suite

Run in this order (each of the later scripts either reads an earlier one's output, or
reuses `qa_script`/`retrieval` directly):

```bash
python evaluate.py               # gold-set correctness + faithfulness (oracle mode)
python test_hallucination.py     # adversarial hallucination + refusal testing
python evaluate_retrieval.py     # retrieval hit-rate + corpus-mode end-to-end quality
python judge_reliability.py      # cross-model judge agreement (run evaluate.py first)
```

Each writes its own `*_results.json` (raw) and `*_report.md` (human-readable, with anything
not judged both correct and faithful flagged for manual review).

## Evaluation results

| Metric | Result |
|---|---|
| Gold-set correctness (oracle mode, 30 Q across 6 docs) | 28/30 (93%) |
| Gold-set faithfulness (oracle mode) | 30/30 (100%) |
| Edge-case hallucination rate | 0/12 (0%) |
| Edge-case appropriate-limitation rate | 12/12 (100%) |
| Retrieval hit@1 / hit@4 | 93% / 100% |
| Corpus-mode correctness / faithfulness (retrieval + generation) | 87% / 93% |
| Judge-model agreement (correctness & faithfulness) | 100% each |

## Notable engineering findings

The full, detailed write-up (with root causes, evidence, and before/after numbers) is in
[SUMMARY.md](SUMMARY.md). Headlines:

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
  combined judgment.
- **A silent truncation bug**: the web UI's PDF extraction was capping uploads at 50,000
  characters with no warning — a limit left over from before retrieval mode existed. Raised
  to 400,000 chars, and truncation (if it ever happens) is now reported explicitly instead
  of silently dropping content.

## Notes

- `sarvam-m` and `sarvam-30b` are deprecated on the Chat Completions API as of late 2026 —
  only `sarvam-105b` and `sarvam-105b-conversations` remain available. `qa_script.py`
  defaults to `sarvam-105b`.
- No vector database, no reranking, no multi-hop retrieval yet — see [SUMMARY.md](SUMMARY.md)'s
  "Next steps" for what a larger version of this project would add next.
