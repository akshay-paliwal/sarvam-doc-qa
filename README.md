# Sarvam AI Document Q&A + Evaluation Project

A small project to practice building a RAG-style document Q&A tool on Sarvam AI's free chat API, plus a mini evaluation framework on top — built as interview prep for a Data Scientist (Evaluations) role at Sarvam AI.

## Plan
1. Get API key from dashboard.sarvam.ai (done)
2. Documents picked (done — see `documents/`)
3. Build a minimal RAG-style Q&A script — take a question, pass the relevant document as context, call Sarvam's chat completion endpoint (done — see `qa_script.py`)
4. Build a small gold-standard Q&A set (10-15 questions with known-correct answers)
5. Build an evaluation layer: gold-set comparison + LLM-as-judge faithfulness/hallucination check + manual spot-check
6. Deliberately test edge cases (unanswerable questions) to observe and document hallucination behavior
7. Write up a short project summary in the same structure as a real evaluation framework (baseline -> approach -> metric -> findings -> next steps)

## Documents
- `documents/pm_kisan.txt` — PM-KISAN farmer income support scheme
- `documents/ayushman_bharat_pmjay.txt` — Ayushman Bharat health insurance scheme
- `documents/pmay_housing.txt` — PMAY housing subsidy scheme

## Setup
```
export SARVAM_API_KEY=<your key>
```

## Next step
Build a small gold-standard Q&A set (10-15 questions with known-correct answers) for the evaluation layer.

## Notes
- `sarvam-m` and `sarvam-30b` are both deprecated on the Chat Completions API as of Sep 2026 — only `sarvam-105b` and `sarvam-105b-conversations` remain. `qa_script.py` defaults to `sarvam-105b`.
