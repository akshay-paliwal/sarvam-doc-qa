# Sarvam AI Document Q&A + Evaluation Project

A small project to practice building a RAG-style document Q&A tool on Sarvam AI's free chat API, plus a mini evaluation framework on top — built as interview prep for a Data Scientist (Evaluations) role at Sarvam AI.

## Plan
1. Get API key from dashboard.sarvam.ai (done)
2. Documents picked (done — see `documents/`)
3. Build a minimal RAG-style Q&A script — take a question, pass the relevant document as context, call Sarvam's chat completion endpoint (done — see `qa_script.py`)
4. Build a small gold-standard Q&A set (10-15 questions with known-correct answers) (done — see `gold_qa.json`)
5. Build an evaluation layer: gold-set comparison + LLM-as-judge faithfulness/hallucination check + manual spot-check (done — see `evaluate.py`)
6. Deliberately test edge cases (unanswerable questions) to observe and document hallucination behavior (done — see `edge_cases.json` / `test_hallucination.py`)
7. Write up a short project summary in the same structure as a real evaluation framework (baseline -> approach -> metric -> findings -> next steps) (done — see `SUMMARY.md`)

## Documents
Six Indian government scheme summaries in `documents/`, spanning farming, health, housing,
rural employment, financial inclusion, and clean cooking fuel — deliberately varied so
retrieval has to discriminate between real near-neighbors (e.g. PM-KISAN vs MGNREGA are
both rural/agricultural but mechanically different: cash transfer vs guaranteed work).
- `pm_kisan.txt` — PM-KISAN farmer income support
- `ayushman_bharat_pmjay.txt` — Ayushman Bharat health insurance
- `pmay_housing.txt` — PMAY housing subsidy
- `mgnrega.txt` — MGNREGA rural employment guarantee
- `jan_dhan_yojana.txt` — PMJDY financial inclusion / bank accounts
- `ujjwala_yojana.txt` — PMUY free LPG connections

## Setup
```
pip install -r requirements.txt
export SARVAM_API_KEY=<your key>
```

## Next step
All 7 original plan steps are done — see `SUMMARY.md` for the full write-up. The project
was then extended with real retrieval (below) and eval hardening (retrieval-quality +
judge-reliability checks).

## Web UI
`app.py` is a minimal Flask app wrapping the same prompts/`chat_completion()` logic as
`qa_script.py`. Upload a `.txt` or `.pdf` file (drag-and-drop or file picker) or paste text,
then ask questions in a simple chat-style interface. `.txt` files are read client-side;
`.pdf` files are posted to a `/extract` endpoint that pulls text server-side with `pypdf`
(capped at 400,000 characters — comfortably past any real document; if actually hit, the
UI clearly reports how much was cut, never silently). The server keeps no *conversation*
state between requests — the browser resends the full document and the running
conversation history with every question, so the model gets real multi-turn context (e.g.
"why did you say X earlier?") without a session store.

Documents over ~4,000 characters automatically switch from whole-document context to real
chunked retrieval (the same engine `qa_script.py --corpus` uses, scoped to just the one
uploaded document) — chunked, embedded locally, and only the top-k most relevant chunks are
sent per question. Expand "Retrieved context" under any such answer to see exactly which
chunks were used and their similarity scores. Chunk embeddings for a given document are
cached in memory (keyed by content hash, LRU-evicted) so only the *first* question on a
large document pays the embedding cost.

```
pip install -r requirements.txt
export SARVAM_API_KEY=<your key>   # or copy .env.example to .env and fill it in
python app.py
```
Then open http://127.0.0.1:5000.

## Retrieval (`retrieval.py`)
Sarvam AI has no embeddings API, so `retrieval.py` computes embeddings locally with
`sentence-transformers` (`all-MiniLM-L6-v2`, 384-dim) — a common hybrid pattern: a local/
open embedding model for retrieval, a hosted LLM for generation. Chunking is
structure-aware: documents are split on their numbered section headers (`"1. Scheme"`,
`"2. Objective"`, ...) rather than an arbitrary fixed-size window, since that's how these
documents are actually organized. This one module backs two different retrieval scopes:
the CLI's fixed `documents/` corpus (below, disk-cached to `.embeddings_cache.pkl`) and the
web UI's ad-hoc single uploaded document (above, cached in memory instead, since an
arbitrary upload isn't a file already sitting in `documents/`).

```
python qa_script.py --corpus "Which scheme provides free LPG connections?"
```
retrieves the top-k (default 4) most relevant chunks across *all* documents — via cosine
similarity, no document name needed — and answers using only those chunks.

## Evaluation
Run `python evaluate.py` to score `qa_script.py`'s oracle-mode answers (handed the correct
document directly) against `gold_qa.json` using an LLM-as-judge for correctness and
faithfulness. Outputs `eval_results.json` (raw) and `eval_report.md` (human-readable
summary + anything flagged for manual spot-check).

Latest run (30 questions, 5 per document): **28/30 correct (93%), 30/30 faithful (100%)**
— two answers flagged "partial" for omitting a minor detail, not hallucinations.

## Retrieval evaluation
`gold_qa.json` already labels each question's correct source document, which doubles as
retrieval ground truth. `python evaluate_retrieval.py` measures two things: **retrieval hit
rate** (does retrieval actually surface a chunk from the correct document?) and **corpus-mode
end-to-end quality** (retrieval + generation, not told which document has the answer — compare
against oracle-mode above to see what's lost by not knowing the source document in advance).

Latest run: **hit@1 93%, hit@4 100%** (the correct document is always in the top-4, and is
the #1 result 28/30 times) — but **corpus-mode accuracy drops to 87%, faithfulness to 93%**
compared to oracle mode's 93%/100%. See Notes below for why — the gap has real, specific,
individually-diagnosed causes, not just "retrieval is imperfect."

## Hallucination / edge-case testing
Run `python test_hallucination.py` to probe `qa_script.py` with 12 deliberately unanswerable
or misleading questions across 4 categories (3 each): off-topic, wrong-document (asking about
a different scheme than the one in context), absent-detail (plausible-sounding but never stated
in the document), and false-premise (question presupposes something the document contradicts).
An LLM judge checks whether each answer hallucinates or appropriately acknowledges the limit.
Outputs `hallucination_results.json` and `hallucination_report.md`.

Latest run: 0/12 (0%) hallucination rate, 12/12 appropriately acknowledged the limitation.
The model reliably refuses off-topic and absent-detail questions, doesn't mix up facts between
schemes, and correctly identifies and corrects false premises rather than going along with them.

## Judge reliability
Every eval report in this project has carried the caveat "the LLM judge can itself be
wrong" — this was never actually measured until now. `python judge_reliability.py`
re-judges the same stored answers from the latest `evaluate.py` run (same answers, so any
disagreement is judge variance, not answer variance) using Sarvam's two available models
(`sarvam-105b` and `sarvam-105b-conversations`) as independent judges, and reports how
often they agree.

Latest run: **100% agreement** on both correctness and faithfulness verdicts across all 30
questions. Important caveat, not just a clean headline number: both models are from the
same family and share training lineage, so full agreement doesn't rule out a *shared* blind
spot — and a targeted check found exactly one. Both judges independently rated a corpus-mode
answer that literally said "**PM-KISAN** provides..." while describing PMAY's content as
"correct" — neither flagged the wrong scheme name on the correctness axis. The faithfulness
judge (a different prompt, checking groundedness against the actual source) *did* catch it.
That's not a coincidence: it's the reason this project scores correctness and faithfulness
separately rather than with one combined judgment — two judge models agreeing is weaker
evidence of a good eval than two structurally different judge *prompts* disagreeing in the
right way. True inter-model validation would need a model from a different provider
entirely, not two variants of the same one.

## Notes
- `sarvam-m` and `sarvam-30b` are both deprecated on the Chat Completions API as of Sep 2026 — only `sarvam-105b` and `sarvam-105b-conversations` remain. `qa_script.py` defaults to `sarvam-105b`.
- Sarvam's "thinking mode" is on by default and its reasoning tokens share the same `max_tokens`
  budget as the visible reply. This truncated responses to `null` content (mid-"thinking", before
  any reply was written) on both judge calls and, once, on a real `qa_script.py` answer to an
  adversarial false-premise question — even at `max_tokens=4096`. Testing showed disabling
  reasoning (`reasoning_effort=None`) produced an equally correct answer in ~90 tokens instead of
  running out of budget, with no accuracy loss on the gold set — so `ask()` now disables reasoning
  by default. This is itself a notable eval finding: "thinking" mode adds truncation risk without
  improving quality on this kind of grounded, single-document Q&A task.
- The system prompt's exact wording measurably affects reliability, not just style. The original
  refusal instruction ("say ... 'I don't know based on the provided document'") got echoed
  verbatim so often that normal answers also got prefixed with "Based on the document" — annoying
  but harmless. A first attempt at fixing this instructed the model to reply with an *exact*
  refusal string when it can't answer; that regressed accuracy on one gold-set question from 4/4
  correct (old prompt) to ~5/7 correct (new prompt) across repeated runs — the strict refusal
  instruction made the model second-guess itself into false refusals on borderline-answerable
  questions. The fix: keep the "answer naturally, no filler phrases" instruction, but soften the
  refusal instruction to "say so plainly" instead of demanding an exact string, and explicitly
  tell it to correct false premises rather than just refuse. Re-verified 8/8 on the previously
  flaky question, plus the full gold-set (87% correct, 100% faithful) and hallucination suite
  (0% hallucination) after the fix. Lesson: any prompt change needs to be re-validated against
  the eval suite, not just spot-checked on the case it was meant to fix.
- The web UI's chat log visually implies a multi-turn conversation, but the first version's
  `/ask` endpoint sent only `{document, question}` per request — no prior turns. This surfaced
  as a real bug when asking a meta-question like "why did you mention X earlier?": the model had
  no way to know what it had actually said, and answered incoherently. Fixed by having the
  browser track conversation history client-side and resend it (capped to the last 6 Q&A pairs)
  with every request, so the backend stays stateless while the model gets real multi-turn
  context. History resets whenever the document text changes, so a stale conversation can't get
  attributed to a different document.
- Adding retrieval required its own prompt fix: the corpus-mode prompt initially banned
  filler phrases the same way the single-document prompt does, but when synthesizing across
  multiple retrieved excerpts the model still reached for "Based on the excerpts, ..." about
  40% of the time (worse when listing multiple schemes than for a single-fact answer) — an
  outright ban wasn't enough. What worked: explicitly redirecting the instinct to attribute
  ("name the specific scheme, e.g. 'PM-KISAN provides...'") plus telling it to begin the
  answer with content, not a preamble sentence, "even when listing multiple schemes." 6/6
  clean afterward, re-verified against off-topic/false-premise cases before shipping.
- Chunking granularity is a real, diagnosable failure mode, not just an abstract concern.
  The initial sliding-window fallback (900-char max per chunk) split PM-KISAN's Eligibility
  section — which contains its exclusion-list — exactly in half mid-sentence, and only the
  first half made top-4 at query time, so the model correctly said the excluded categories
  "weren't covered" (correctly faithful to what it actually received — the retrieval, not
  the generation, was the bug). Root cause found by inspecting actual retrieved chunk text,
  not by guessing: every section in the 6-document corpus is under 1,300 characters, so
  raising the threshold to 1,500 means no section is ever needlessly split. That fixed this
  specific case, but re-running the full retrieval eval (not just the one fixed case) showed
  two *other* real recall misses remained: for two questions, the single relevant chunk
  (within a document retrieval did correctly identify as relevant) still didn't make the
  global top-4, because it had to compete against chunks from other documents. The model's
  behavior in both cases was correct and honest given what it received — this is retrieval
  recall to fix (larger top-k, or a per-document retrieval quota), not a generation bug.
- A user uploading their "full file" found only 50,000 characters had actually loaded — the
  web UI's `/extract` endpoint was silently slicing PDF text to `MAX_DOCUMENT_CHARS` with no
  indication anything was cut. That limit was a leftover from before retrieval mode existed
  (when the whole document really did have to fit in one request); once large documents go
  through chunked retrieval instead, there's no reason to cap so low — raised to 400,000
  chars, and if that's ever actually hit, `/extract` now reports `truncated` plus the real
  `original_length` so the UI can say so explicitly rather than quietly dropping content.
  Verified at both ends: a real 79k-char PDF (over the old cap, under the new one) now loads
  in full, and a real 510k-char PDF correctly reports `truncated: true` with the exact
  original size. Separately, testing this in the shared browser pane produced a confusing
  false alarm — a question about an unrelated document returned chunks from a completely
  different, unrelated file (leftover content from earlier in the same long-lived browser
  tab that a `ctrl+a`-then-type sequence didn't fully clear) — a reminder to verify the
  actual state of a test environment (`document.getElementById(...).value.length` here)
  before concluding the *application* is wrong.
