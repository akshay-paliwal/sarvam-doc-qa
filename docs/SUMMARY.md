> File paths below predate the restructure in `docs/TUNING_LOG.md` (last entry maps old to new); the commands now run as `python -m ...` from the repo root.

# Project Summary: Sarvam AI Document Q&A + Evaluation

A RAG-style Q&A tool over Indian government scheme documents, built on Sarvam AI's chat
completions API, with an evaluation framework layered on top to measure and probe its
correctness, faithfulness, and hallucination behavior. Built in two phases: a minimal
single-document baseline with a first evaluation layer (below), then extended with real
multi-document retrieval and two harder evaluation questions — does retrieval actually find
the right source, and can the judge itself be trusted (see "Phase 2" below).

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
plain-text files. `docqa/qa.py` answers a single question against a single document via one
API call per query.

Two complementary evaluation layers were then built on top:

1. **Gold-set comparison** (`evals/gold_qa.json`, `evals/evaluate.py`) — 15 hand-written questions (5 per
   document) with known-correct reference answers, scored by an LLM-as-judge for correctness
   (does the answer match the reference in substance?) and separately for faithfulness (is
   every claim actually supported by the document?). Splitting these into two axes matters:
   an answer can be unfaithful without being wrong (fabricating a plausible-sounding but
   unstated detail) or incomplete without being unfaithful (omitting a true detail, as
   observed below).

2. **Adversarial edge-case testing** (`evals/edge_cases.json`, `evals/hallucination.py`) — 12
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

## Approach — Phase 2: retrieval + eval hardening

The single-document baseline above still works exactly as described, and remains the
"oracle" mode `evals/evaluate.py` scores — but it doesn't generalize past a handful of documents
you already know the name of. Phase 2 added a real retrieval path and two harder evaluation
questions that only make sense once retrieval exists.

**The corpus grew to six documents** (added MGNREGA, PMJDY, and PMUY alongside the original
three), deliberately chosen so some pairs are close neighbors a weak retriever would
conflate — PM-KISAN and MGNREGA are both rural/agricultural but mechanically different (cash
transfer vs. guaranteed employment), which makes retrieval quality actually measurable
rather than trivially easy.

**Retrieval (`retrieval.py`)** — Sarvam has no embeddings API, so retrieval uses a local
`sentence-transformers` model (`all-MiniLM-L6-v2`) for embeddings: a standard hybrid
pattern, open/local embedding model plus hosted LLM for generation. Chunking is
structure-aware (split on the documents' own numbered section headers, not an arbitrary
fixed window) with disk-cached embeddings. `python -m docqa.qa --corpus "<question>"` retrieves
the top-k chunks across the whole corpus by cosine similarity and answers using only those
— no document name required.

**Retrieval evaluation (`evaluate_retrieval.py`)** — `evals/gold_qa.json` already labels each
question's correct source document, which doubles as retrieval ground truth for free. This
measures hit-rate (did retrieval surface the right document at all?) separately from
end-to-end corpus-mode quality (retrieval + generation, judged the same correctness/
faithfulness way as the oracle baseline) — so a quality drop can be attributed to "retrieval
missed the source" vs. "generation went wrong even with the right source in front of it."

**Judge reliability (`judge_reliability.py`)** — every report up to this point carried the
caveat "the LLM judge can itself be wrong" without ever measuring it. This re-judges the
same stored oracle-mode answers with Sarvam's two available models as two judges (same model family,
so not truly independent) and reports their agreement rate — see Findings for why the *rate* was less informative
than expected.

## Metrics

| Metric | Result |
|---|---|
| Gold-set correctness (oracle mode, 30 Q across 6 docs) | 28/30 (93%) |
| Gold-set faithfulness (oracle mode) | 30/30 (100%) |
| Edge-case hallucination rate | 0/12 (0%) |
| Edge-case appropriate-limitation rate | 12/12 (100%) |
| Retrieval hit@1 | 28/30 (93%) |
| Retrieval hit@4 | 30/30 (100%) |
| Corpus-mode correctness (retrieval + generation) | 26/30 (87%) |
| Corpus-mode faithfulness | 28/30 (93%) |
| Judge-model agreement (correctness & faithfulness) | 30/30 (100%) each |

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
  a genuine `docqa/qa.py` answer to an adversarial false-premise question, even at
  `max_tokens=4096` — the model exhausted its budget mid-"thinking" and returned `null`
  content with `finish_reason="length"`. This initially surfaced as a false "hallucination"
  in the report (a `null` answer being judged against the document). The fix — disabling
  reasoning (`reasoning_effort=None`) — not only eliminated the truncation but produced
  equally correct, faithful answers in a fraction of the tokens (~90 vs. exhausting 4096),
  with no measurable accuracy loss on the gold set. This is itself a transferable finding:
  for grounded, single-document Q&A, "thinking mode" adds cost and truncation risk without
  improving answer quality — a live example of why an eval harness needs to distinguish
  "the model got it wrong" from "our harness misrepresented what the model said."

## Findings — Phase 2

- **Retrieval finding the right document (93-100% hit rate) is not the same as retrieval
  finding the right passage.** Two of the four corpus-mode quality gaps traced to a single
  root cause: the relevant document was correctly retrieved, but the one specific chunk
  containing the actual answer didn't make the shared top-4 — it had to compete for space
  against chunks from five other documents. The model's behavior in both cases was
  correct and honest given what it actually received (it said so plainly rather than
  guessing) — this is a retrieval-recall problem to fix with a bigger top-k or a
  per-document quota, not a generation bug. Document-level hit-rate is a necessary metric
  but not sufficient; it can look perfect while chunk-level completeness still isn't.

- **A chunking bug was found by reading actual retrieved chunk text, not by guessing from
  the metric.** The initial fallback chunker split any section over 900 characters with a
  sliding window; PM-KISAN's Eligibility section (which contains its exclusion list) is
  1,289 characters and got cut exactly through the middle of that list. Only the first half
  reached the top-4 at query time, so the model correctly reported the excluded categories
  as not covered — faithful to a broken input. Root-caused by inspecting the chunks
  actually retrieved for the failing question, then confirmed by checking every section
  length in the corpus (max 1,289 chars) before picking a new threshold, rather than
  picking a bigger number and hoping.

- **A genuine scheme-misattribution bug surfaced only on the faithfulness axis, not
  correctness — which is exactly why the eval scores them separately.** One corpus-mode
  answer stated PMAY's actual women-co-ownership policy correctly, in detail, while
  literally opening with "**PM-KISAN** provides..." — right facts, wrong scheme name. Both
  the correctness judge (checks content against the reference answer) *and a second
  judge model from the same family* rated this "correct," missing the misattribution entirely
  because the underlying facts matched. Only the faithfulness judge (checks groundedness
  against the actual source) caught it. Correctness-only evaluation, even doubled up
  across two judge models, would have shipped this bug undetected.

  **Correction (2026-10-21):** the cause was not look-alike-scheme confusion. The corpus prompt
  contained the literal example "PM-KISAN provides..." and the model sometimes reproduced it
  (4/18 answers with the example vs 0/18 without, on dev questions whose retrieved chunks had
  no PM-KISAN text; Fisher p = 0.10, so suggestive rather than conclusive). The prompt has been
  fixed. The point about scoring faithfulness separately from correctness stands; the claim
  that two same-family judges share a blind spot for *scheme confusion* was built on this bug
  and should be treated as unproven. Details in [TUNING_LOG.md](TUNING_LOG.md).

- **Judge-model agreement measures judge variance, not judge accuracy — and 100% agreement
  turned out to be a static number covering a real, shared blind spot.** Re-judging the same
  30 stored answers with both of Sarvam's available models produced 100% agreement on both
  correctness and faithfulness verdicts. That sounds like strong evidence the judge is
  trustworthy, but the misattribution case above shows both models missed the
  exact same thing, because they share training lineage — agreement between near-identical
  models rules out *random* judge noise, not *systematic* judge bias. The two-axis
  correctness/faithfulness split (two structurally different prompts probing different
  things) caught what two same-family models both missed; that's stronger evidence than
  model agreement alone. Real inter-model validation would need a genuinely different judge
  — a different provider, not just a different checkpoint from the same one.

## Next steps

- **Scale the gold set further.** 30 questions across 6 documents is sturdier than the
  original 15/3 but still too small to trust these percentages as stable estimates — a few
  hundred questions, including multi-hop ones requiring two facts from *different*
  documents (now possible with a real multi-document corpus), would tighten this.
- **Fix the retrieval-recall gap directly.** Try a per-document retrieval quota (at least
  one chunk per document scoring above some threshold) or a larger top-k with a reranking
  step, and re-measure hit-rate and corpus-mode accuracy against the current 93%/100%
  document-level and 87%/93% end-to-end baseline established here.
- **Get a real second judge.** Cross-checking two variants of the same model family, as
  done here, is a weaker test than it looks — the next version should use a model from a
  different provider entirely as the second judge, specifically to test whether the
  misattribution blind spot found here is Sarvam-specific or more general.
- **Broaden the edge-case taxonomy**, now with a real corpus: multi-turn contradiction, and
  "close-neighbor" traps that deliberately target the near-neighbor document pairs (e.g.
  PM-KISAN vs. MGNREGA) to stress-test retrieval discrimination specifically, not just
  end-to-end correctness.
