# Document Q&A with an evaluation harness (Sarvam AI)

A small RAG question-answering app over Indian government documents (schemes, a statute, a bank
regulation), built on [Sarvam AI](https://www.sarvam.ai/)'s chat API. The interesting part is not
the app: it is the harness that measures **how well it works and where it breaks**, with confidence
intervals, a frozen test split, and judge checks, and a log of every change with its evidence.

![Web UI answering a corpus question, with the retrieved chunks and their sources expanded](docs/ui-corpus.png)

## Key findings

- **Document-level retrieval metrics hid the real problem.** On the 24 dev questions with
  retrievable evidence, the right *document* is in the top 4 for 24/24, but the right *chunk* is
  ranked first for only 9 (precision@1 = 0.375) and all the needed evidence is in the top 4 for 17
  (71%). MRR@10 = 0.54. This is what hybrid search and reranking should improve (next).
- **Faithfulness caught a bug that correctness missed.** An answer had the right facts but named
  the wrong scheme ("PM-KISAN provides…" in a PMAY-G answer). The correctness judges rated it
  correct; only the faithfulness check flagged it. The cause was the project's own prompt, which
  contained that phrase as a style example. Removing it took misattributions from 4/18 to 0/18
  (Fisher p = 0.10: suggestive, not conclusive).
- **The judge is an instrument that needs testing too.** A faithfulness judge treated a false claim
  *inside the question* as the model's own claim and marked correct refusals "unfaithful". Fixing
  the prompt changes the instrument, so scores before and after are not strictly comparable. Two
  judges from the same model family agreed 30/30, which says little about accuracy.
- **An English-only embedder would have made Hindi results meaningless.** On 15 paired dev
  questions it found the evidence in its top 4 for 0 Hindi questions (9 English); multilingual-e5
  found it for 6 (9 English). The default was switched before any Hindi scores existed.

## Results

Dev split only (the test split has not been used for reporting). Read the intervals, not the
point estimates.

| Metric | Result | Run |
|---|---|---|
| Correctness, whole document given to the model (oracle) | 23/26 (88%, 95% CI 71–96%) | 2026-10-21 |
| Faithfulness, oracle mode | 26/26 (100%, 95% CI 87–100%) | 2026-10-21 |
| Retrieval, document level: hit@1 / hit@4 | 20/24 (83%) / 24/24 (100%) | 2026-12-21 |
| Retrieval, chunk level: evidence hit@4 | 17/24 (71%, 95% CI 51–85%) | 2026-12-21 |
| Ranking: precision@1 / recall@4 / MRR@10 / nDCG@4 | 0.38 / 0.73 / 0.54 / 0.57 | 2026-12-21 |

**Limits, stated up front**
- None of the 87 gold answers is human-verified yet; evidence quotes are checked mechanically
  against the documents, which catches many wrong answers but does not replace a human reading.
- Samples are small: 26 dev questions (24 with retrievable evidence), and only 1–2 for three of the
  five question types, so per-type numbers are very uncertain.
- The judge is the same model family as the model under test, and generation is stochastic (3 of 15
  verdicts flipped between two otherwise identical runs). Single runs cannot resolve small differences.
- Not re-measured since the embedder, prompts and judge changed: end-to-end corpus-mode correctness
  and the edge-case hallucination test (0/12 in September; 12 cases only rule out a rate above ~24%).
- There are no Hindi scores (see below). Full reports are in [`results/`](results/).

## Quickstart

Requires Python 3.10+ and a [Sarvam AI](https://dashboard.sarvam.ai/) API key. The first run
downloads a ~0.5 GB embedding model.

```bash
git clone https://github.com/akshay-paliwal/sarvam-doc-qa.git
cd sarvam-doc-qa
pip install -r requirements.txt
cp .env.example .env              # then set SARVAM_API_KEY=<your key>
python -m corpus.fetch_corpus     # downloads + checksum-verifies the 4 real-world PDFs (not redistributed)
python app.py                     # then open http://127.0.0.1:5000
```

The web UI has two modes. With **no document loaded**, questions are answered from the built-in
corpus (10 documents), and each retrieved chunk is labelled with its source. With **a document
uploaded or pasted** (`.txt` / `.pdf`), answers come from that document only. Other entry points
(run everything from the repo root):

```bash
python -m docqa.qa --corpus "Which scheme provides free LPG connections?"   # CLI over the whole corpus
python -m docqa.qa pm_kisan "How much money do farmers get per year?"       # CLI over one document
python -m evals.evaluate_retrieval --retrieval-only   # retrieval metrics: no API key, no credits
python -m pytest tests                                # 40 offline tests
```

## How it works

```mermaid
flowchart LR
    DOCS[("corpus/documents/\n(10 files)")] -->|"single-doc mode"| CORE
    DOCS -->|"--corpus mode"| RET
    DOCS -->|"web UI, no document"| RET
    UPLOAD["Uploaded .txt / .pdf\n(web UI)"] -->|"greater than 4,000 chars"| RET
    UPLOAD -->|"4,000 chars or less"| CORE

    subgraph RET["docqa/retrieval.py"]
        direction TB
        CHUNK["Chunk: section headers,\nfixed-window fallback"] --> EMBED["Embed locally\n(sentence-transformers)"] --> SEARCH["Cosine similarity\ntop-k search"]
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

- **No vector database, no hosted embeddings.** At ~750 chunks, embeddings live in memory and a
  pickle cache. Sarvam has no embeddings endpoint, so embeddings come from a local
  `sentence-transformers` model (multilingual-e5-small) and the hosted LLM does generation only.
- **Chunking is the known weak point.** Documents with numbered headings are split at them;
  everything else (most PDFs, whose headings look like `5.1.1`) falls back to 1,500-character
  windows with 150 characters of overlap, which can cut sentences and tables mid-way.
- **Per-document index cache.** Each document is cached under the SHA-256 of its text, so editing
  one document re-embeds only that document (measured: 7 chunks instead of 746) and deleted
  documents' chunks are dropped. The cache is discarded if the embedder or chunking rules change.
- **Stateless backend.** The client resends the document and conversation history on every request.
- **Two evaluation axes.** Every answer is judged for *correctness* (matches the reference?) and
  *faithfulness* (grounded in the source?) separately, because an answer can fail one without the other.

## Evaluation protocol

The gold set (`evals/gold_qa.json`) has 87 questions across 10 documents in five types
(single fact, numeric, multi-hop, absent, false premise). Every question carries a verbatim
**evidence quote**, checked mechanically against its document, and a **frozen, stratified dev/test
split** (the test split is for reporting only; each use is appended to `results/test_runs.log`).
Rates carry Wilson 95% intervals, averaged scores carry bootstrap intervals, and paired comparisons
use an exact McNemar test.

```bash
python -m evals.evaluate                    # correctness + faithfulness, whole document given (dev split)
python -m evals.evaluate_retrieval          # retrieval metrics + end-to-end corpus-mode quality
python -m evals.hallucination               # 12 adversarial questions: off-topic, wrong document, absent detail, false premise
python -m evals.judge_reliability           # agreement between two judge models
python -m evals.gold validate               # every evidence quote must appear verbatim in its document
python -m evals.gold review --unverified-only   # writes results/gold_review.md for hand verification
python -m evals.gold verify --ids pmk-1,pmk-2 --by <name>   # record that a human checked them
```

Each script writes a JSON file and a markdown report into `results/`; reports flag anything not
judged both correct and faithful for manual review.

<details>
<summary>Project structure</summary>

```
app.py                      Flask web UI server
templates/index.html        Web UI front end (vanilla HTML/JS)

docqa/                      The pipeline
  paths.py                  Every folder / data-file location in one place
  retrieval.py              Chunking, local embeddings, per-document index cache, cosine search
  qa.py                     Prompts, Sarvam chat call, `ask` / `ask_corpus`, the CLI

corpus/                     The documents
  documents/                6 authored scheme summaries + 4 fetched real-world documents
  sources.json              Manifest (URL, size, SHA-256) of the fetched documents
  fetch_corpus.py           Download + verify + ingest them
  ingest_pdf.py             PDF -> text with [Page N] markers (refuses scanned PDFs)

evals/                      Everything that measures the pipeline
  gold_qa.json, edge_cases.json   The questions
  gold.py, stats.py, ir_metrics.py   Gold-set tooling, intervals and tests, ranking metrics
  evaluate.py, evaluate_retrieval.py, hallucination.py, judge_reliability.py

results/                    Latest generated reports (dev split) + test_runs.log
tests/                      Offline tests (no API key needed)
docs/                       SUMMARY.md (full write-up), TUNING_LOG.md (every change with its evidence)
hindi/                      Parked Hindi work
```

</details>

## Hindi (parked)

Planned as three conditions (Hindi question over English documents, over a Hindi document, and the
edge cases in Hindi). The groundwork is in `hindi/`: a multilingual embedder, machine translation
with automatic quality checks (52 of 87 gold questions translated), and a review sheet for a native
speaker. **There are no Hindi scores yet; do not infer any.**

## Roadmap

1. **Hybrid search (BM25 + embeddings) and reranking**, judged on the retrieval-only metrics above
   before spending any credits on end-to-end runs.
2. **Better chunking:** sentence and paragraph boundaries, table handling (tables currently extract
   with their cells scrambled), page numbers as metadata.
3. **Guardrails:** abstain when retrieval is weak, cite the page, resist instructions hidden in
   documents, and measure the false-refusal rate alongside hallucination.
4. **Trust in the numbers:** human-verify the gold answers and add a judge from a different model
   family.
5. **Deploy:** server-side key, rate limiting, a preloaded corpus.

<details>
<summary>More findings from building it</summary>

- **Sarvam's "thinking mode" shares its token budget with the visible reply** and can silently
  truncate a response to `null` mid-reasoning, once on a real answer. It is disabled by default
  (`reasoning_effort=None`) after testing showed no accuracy loss and far fewer tokens used.
- **Exact system-prompt wording changes reliability, not just style.** A fix for repetitive phrasing
  ("Based on the document...") initially *regressed* accuracy on a question by making the model
  over-refuse, caught only by re-running the full suite, not by spot-checking the intended case.
- **A chunking bug split an answer-bearing section in half**, found by reading the retrieved chunk
  text rather than trusting the metric.
- **A silent truncation bug:** the web UI's PDF extraction capped uploads at 50,000 characters with
  no warning. The limit is now 400,000 and any truncation is reported.

Details and numbers: [docs/SUMMARY.md](docs/SUMMARY.md) and [docs/TUNING_LOG.md](docs/TUNING_LOG.md).

</details>

## Notes

- `sarvam-m` and `sarvam-30b` are deprecated on the Chat Completions API as of late 2026; only
  `sarvam-105b` and `sarvam-105b-conversations` remain. `docqa/qa.py` defaults to `sarvam-105b`.
- The fetched documents are public government publications and are not redistributed; the
  manifest records each file's URL and SHA-256 so a fresh clone rebuilds the same corpus.
