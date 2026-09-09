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
- `documents/pm_kisan.txt` — PM-KISAN farmer income support scheme
- `documents/ayushman_bharat_pmjay.txt` — Ayushman Bharat health insurance scheme
- `documents/pmay_housing.txt` — PMAY housing subsidy scheme

## Setup
```
export SARVAM_API_KEY=<your key>
```

## Next step
All 7 plan steps are done — see `SUMMARY.md` for the full write-up (baseline, approach,
metrics, findings, and suggested next steps for extending this project further).

## Web UI
`app.py` is a minimal Flask app wrapping the same `ask()`/`SYSTEM_PROMPT` logic as
`qa_script.py`. Upload a `.txt` file (drag-and-drop or file picker) or paste text, then ask
questions in a simple chat-style interface. The document text is never stored server-side —
the browser resends it with every question — so the backend is a single stateless `/ask`
JSON endpoint.

```
export SARVAM_API_KEY=<your key>   # or copy .env.example to .env and fill it in
python app.py
```
Then open http://127.0.0.1:5000.

## Evaluation
Run `python evaluate.py` to score `qa_script.py`'s answers against `gold_qa.json` using an
LLM-as-judge for correctness and faithfulness. Outputs `eval_results.json` (raw, machine-readable)
and `eval_report.md` (human-readable summary + anything flagged for manual spot-check).

Latest run: 14/15 correct (93%), 15/15 faithful (100%) — one answer flagged as "partial"
for omitting a minor detail (not a hallucination; judge caught the omission correctly).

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
