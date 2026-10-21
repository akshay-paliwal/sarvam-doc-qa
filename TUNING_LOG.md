# Tuning log

Every prompt/chunking/retrieval change made while developing this project, with the dev-split
evidence behind it. Rule: tune against the **dev** split only; the held-out **test** split is
for reporting (see `test_runs.log` for every time it was used). Dev samples are small, so each
entry says what the evidence can and cannot support.

## 2026-10-21 — Baseline after adding a long look-alike document

Added the 161-page PMAY-G *Framework for Implementation* (2022, official PDF, 123 pages with
extractable text) via `ingest_pdf.py`. Corpus: 6 → 7 documents, 44 → 230 chunks; the new
document is 78% of all chunks and overlaps heavily with the existing PMAY summary. Dev split,
n=15 (8 original + 7 new questions).

| | before PMAY-G (n=8) | after (n=14–15) |
|---|---|---|
| Retrieval hit@1 | 6/8 (75%) | 9/14 (64%) |
| Retrieval hit@4 | 8/8 (100%) | 14/14 (100%) |
| Corpus-mode correctness | 7/8 (88%) | 12/15 (80%) |
| Oracle correctness (full document as context) | 8/8 | 14/15 |

What the failures looked like: (a) the right *document* is always retrieved but the right
*chunk* is not (the 7-stage construction list, pmayg-18), (b) multi-hop questions need two
chunks from different chapters and get one, (c) the structure-aware chunker degrades to fixed
1,500-character windows on this document because its headings are `5.1.1`, not `1. Title`
(median chunk length is exactly the cap). Not yet addressed — baseline recorded first.

## 2026-10-21 — Baseline on the 10-document, multi-domain corpus

Added three non-scheme documents so the corpus is no longer one domain: the DPDP Act 2023
(statute with a penalty-schedule table), a PIB explainer on the DPDP Rules (a deliberate
look-alike of the Act: paraphrase plus Rules-only facts), and the RBI KYC Master Direction
(107 pages; thresholds, and footnotes that quote *deleted* provisions). Gold set: 49 → 87
questions; dev split n=26. The real-world documents are fetched by `fetch_corpus.py`
(checksummed), not committed.

| Dev split, n=26 | full document as context | retrieval (top-4) |
|---|---|---|
| Correctness | 23/26 (88%, 95% CI 71–96%) | 19/26 (73%, 54–86%) |
| Faithfulness | 26/26 | 26/26 |
| Retrieval hit@1 / hit@4 | – | 17/24 (71%) / 23/24 (96%) |

By type (full-context / retrieval): numeric 10/10 vs 8/10; single_fact 10/11 vs 7/11;
multi_hop 0/2 vs 1/2; absent 2/2 vs 2/2; false_premise 1/1 vs 1/1.

Observations (leads, not conclusions — n is small): both PIB-explainer questions failed
retrieval (0/2) because the Act's near-identical wording outranked the explainer's chunks;
multi-hop is the weakest type in both modes; no faithfulness failures in either mode.
Retrieval is ~15 points below full-context on this slice, which is the headline question for
the held-out test run. Still untouched: chunker (fixed windows on PDFs), top-k, reranking.

## 2026-10-21 — Remove the "PM-KISAN provides..." example from the corpus prompt

**Trigger:** a dev answer to a PMAY-G question began "PM-KISAN provides... no, wait, that's a
different scheme" although all four retrieved chunks were PMAY-G. The corpus prompt contained
that literal phrase as a style example.

**Experiment:** 3 dev questions x 6 samples per prompt variant, counting answers that mention
PM-KISAN when no retrieved chunk is from PM-KISAN. With the example: 4/18. Without: 0/18.
Fisher exact p = 0.10 — suggestive, not conclusive at this n, but the mechanism is visible in
the output text itself.

**Change:** example removed from `CORPUS_SYSTEM_PROMPT`.

**Consequence for earlier claims:** the scheme-misattribution bug reported in SUMMARY.md/README
("right facts, wrong scheme name") was explained there as look-alike-scheme confusion and as
evidence for a shared judge blind spot. The more likely cause is this prompt leak. The
two-axis (correctness vs faithfulness) point still stands — only the faithfulness axis caught
it — but the explanation has been corrected there. After the change no dev answer mentions
PM-KISAN without retrieving it.

## 2026-10-21 — Faithfulness judge: ignore false claims that appear in the question

**Trigger:** on false-premise questions the judge marked correct refusals "unfaithful" because
the *question* contained a false claim ("contractors build most PMAY-G houses") and the judge
attributed it to the model (pmayg-17).

**Change:** judge prompt now states that claims in the question are not the model's claims.

**Effect (dev):** pmayg-17 and pmayg-3 corpus-mode faithfulness verdicts flipped False → True,
the intended direction. This changes the measurement instrument, so numbers from before and
after this entry are not strictly comparable.

## Run-to-run noise (read this before trusting any single dev number)

Between two consecutive oracle runs — same documents, same generator settings, only the judge
wording changed on a path where it should barely matter — 3 of 15 questions changed correctness
verdict (pmayg-12, -17, -18). Generation (temperature 0.2) and the LLM judge are both
stochastic, so a single run on ~15 questions cannot resolve differences smaller than about ±3
questions. Before drawing conclusions from a before/after comparison, repeat runs and compare
per-question flip rates; do not rely on the headline percentage.
