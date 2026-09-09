# Project Summary: Sarvam AI Document Q&A + Evaluation

A minimal RAG-style Q&A tool over Indian government scheme documents, built on Sarvam AI's
chat completions API, with a small evaluation framework layered on top to measure and probe
its correctness and hallucination behavior.

## Baseline

No retrieval, no fine-tuning, no prompt engineering beyond a single system-prompt guardrail.
The "RAG" here is deliberately the simplest possible version: the entire source document
(2-3 KB of plain text) is passed as context in every request, since it comfortably fits in
the model's context window. The only behavioral constraint is an explicit system-prompt
instruction to answer solely from the provided document and say "I don't know based on the
provided document" otherwise. This is the floor a more sophisticated pipeline (chunking,
embeddings, reranking) would need to beat to justify its added complexity.

Model: `sarvam-105b`, temperature 0.2, reasoning ("thinking mode") disabled — see Findings.

## Approach

Three documents (PM-KISAN, Ayushman Bharat/PMJAY, PMAY housing — all Indian government
welfare schemes, chosen for dense, easily-verifiable factual content) were summarized into
plain-text files. `qa_script.py` answers a single question against a single document via one
API call per query.

Two complementary evaluation layers were then built on top:

1. **Gold-set comparison** (`gold_qa.json`, `evaluate.py`) — 15 hand-written questions (5 per
   document) with known-correct reference answers, scored by an LLM-as-judge for correctness
   (does the answer match the reference in substance?) and separately for faithfulness (is
   every claim actually supported by the document?). Splitting these into two axes matters:
   an answer can be unfaithful without being wrong (fabricating a plausible-sounding but
   unstated detail) or incomplete without being unfaithful (omitting a true detail, as
   observed below).

2. **Adversarial edge-case testing** (`edge_cases.json`, `test_hallucination.py`) — 12
   deliberately unanswerable or misleading questions across 4 categories (3 each):
   off-topic, wrong-document (a question that belongs to a different one of the three
   schemes), absent-detail (a plausible-sounding statistic never stated in the document),
   and false-premise (a leading question that presupposes something the document
   contradicts). An LLM judge checks whether the model hallucinates or appropriately
   flags the limitation.

Both layers use the same judge pattern: a separate API call with `temperature=0` and
reasoning disabled, prompted to return a single JSON verdict object, parsed defensively
(regex-extracted before `json.loads`, since models sometimes wrap JSON in prose or fences).

Every run of both scripts is persisted as machine-readable JSON (`eval_results.json`,
`hallucination_results.json`) plus a human-readable Markdown report that automatically
surfaces anything not judged both correct and faithful for manual spot-check — the third
leg of the evaluation layer. This mirrors how the automated and manual review layers of a
real eval framework interact: automation triages, humans review the disagreements.

## Metrics

| Metric | Result |
|---|---|
| Gold-set correctness | 14/15 (93%) |
| Gold-set faithfulness | 15/15 (100%) |
| Edge-case hallucination rate | 0/12 (0%) |
| Edge-case appropriate-limitation rate | 12/12 (100%) |

## Findings

- **The one gold-set gap was a real, useful signal, not noise.** For `pmjay-4` ("What
  database is used to identify AB-PMJAY beneficiaries?"), the model answered with the SECC
  2011 database but omitted the document's secondary detail about existing RSBY
  beneficiaries not in that database. The judge correctly labeled this "partial" rather
  than "incorrect" (the answer wasn't wrong, just incomplete) and correctly labeled it
  faithful (nothing stated was unsupported). This is the kind of failure mode a
  single-pass gold-string-match eval would either miss entirely or over-penalize as
  "wrong" — separating correctness from faithfulness caught the nuance.

- **The model does not confuse the three schemes.** All 3 "wrong-document" edge cases
  (e.g., asking about health insurance cover while only the PM-KISAN document was in
  context) were correctly declined, despite all three schemes sharing similar domain
  vocabulary (government, eligibility, beneficiaries, Rs amounts) that could plausibly
  induce cross-contamination in a weaker system.

- **The model correctly identifies and corrects false premises rather than complying
  with them.** All 3 false-premise questions (e.g., "since PM-KISAN was increased to
  Rs 10,000...") were answered by explicitly stating the premise was false per the
  document and citing the correct figure, rather than either silently accepting the
  false number or refusing to engage at all.

- **A real infrastructure bug, not a model failure, was found and fixed mid-evaluation.**
  Sarvam's "thinking mode" is on by default, and its internal reasoning tokens share the
  same `max_tokens` budget as the visible reply. On several occasions — including once on
  a genuine `qa_script.py` answer to an adversarial false-premise question, even at
  `max_tokens=4096` — the model exhausted its budget mid-"thinking" and returned `null`
  content with `finish_reason="length"`. This initially surfaced as a false "hallucination"
  in the report (a `null` answer being judged against the document). The fix — disabling
  reasoning (`reasoning_effort=None`) — not only eliminated the truncation but produced
  equally correct, faithful answers in a fraction of the tokens (~90 vs. exhausting 4096),
  with no measurable accuracy loss on the gold set. This is itself a transferable finding:
  for grounded, single-document Q&A, "thinking mode" adds cost and truncation risk without
  improving answer quality — a live example of why an eval harness needs to distinguish
  "the model got it wrong" from "our harness misrepresented what the model said."

## Next steps

- **Scale the gold set.** 15 questions across 3 documents is enough to validate the
  pipeline mechanically but too small to trust the 93%/100% numbers as stable estimates.
  A few hundred questions, ideally including multi-hop questions that require combining
  two facts from the same document, would tighten the confidence interval.
- **Add a retrieval step.** The current approach passes the whole document as context,
  which works at this scale but doesn't generalize to longer documents or a corpus of
  many documents — the natural next test is chunking + retrieval and measuring whether
  correctness/faithfulness hold up once the model no longer sees the whole source.
- **Test judge reliability itself.** The LLM-as-judge is currently a single call with no
  cross-check; a natural extension is running the judge multiple times (or with a second
  model) to measure judge-to-judge agreement, since judge fallibility is explicitly
  flagged in the reports but never actually measured here.
- **Broaden the edge-case taxonomy.** The current 4 categories (off-topic, wrong-document,
  absent-detail, false-premise) don't cover multi-turn contradiction (the model being
  told something false earlier in the same conversation) or partial-information traps
  (a question answerable only if a stated exclusion/exception is correctly applied).
