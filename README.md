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
`app.py` is a minimal Flask app wrapping the same `SYSTEM_PROMPT`/`chat_completion()` logic
as `qa_script.py`. Upload a `.txt` or `.pdf` file (drag-and-drop or file picker) or paste
text, then ask questions in a simple chat-style interface. `.txt` files are read
client-side; `.pdf` files are posted to a `/extract` endpoint that pulls text server-side
with `pypdf` and returns it to the browser. The server stores nothing between requests —
the browser resends the full document *and* the running conversation history with every
question, so the model has real multi-turn context (e.g. "why did you say X earlier?")
without the backend needing a session store. History resets whenever the document changes.

```
pip install -r requirements.txt
export SARVAM_API_KEY=<your key>   # or copy .env.example to .env and fill it in
python app.py
```
Then open http://127.0.0.1:5000.

## Evaluation
Run `python evaluate.py` to score `qa_script.py`'s answers against `gold_qa.json` using an
LLM-as-judge for correctness and faithfulness. Outputs `eval_results.json` (raw, machine-readable)
and `eval_report.md` (human-readable summary + anything flagged for manual spot-check).

Latest run: 13/15 correct (87%), 15/15 faithful (100%) — two answers flagged as "partial"
for omitting a minor detail (not hallucinations; judge caught the omissions correctly).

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
