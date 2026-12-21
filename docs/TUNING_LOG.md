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

## 2026-10-21 — Embedder: all-MiniLM-L6-v2 → multilingual-e5-small

**Trigger:** step 2 (Hindi). The original embedder is English-only, so Hindi questions were
expected to retrieve badly, and the LLM would then be wrongly blamed. Measured directly rather
than assumed. Hindi questions are Sarvam-translated versions of the English gold questions,
asked over the *English* documents (condition 1). Dev split, paired set n=15 (answer-absent
questions excluded; only dev questions translated so far), top-4:

| Model (fp32 size, max tokens) | lang | doc hit@1 | doc hit@4 | evidence hit@4 |
|---|---|---|---|---|
| all-MiniLM-L6-v2 (91 MB, 256) | en | 10/15 | 15/15 | 9/15 |
| | hi | 2/15 | 7/15 | **0/15** |
| paraphrase-multilingual-MiniLM-L12-v2 (471 MB, 128) | en | 12/15 | 14/15 | 8/15 |
| | hi | 9/15 | 14/15 | 7/15 |
| multilingual-e5-small (471 MB, 512) | en | 14/15 | 15/15 | 9/15 |
| | hi | 13/15 | 15/15 | 6/15 |

("evidence hit@4" = the retrieved chunks contain *every* verbatim evidence quote.) 95% CIs are
wide at n=15 — see embedder_comparison_dev.md.

**What it shows**
- The English-only model's Hindi retrieval collapses: no Hindi question retrieved a chunk
  containing its answer text. Whatever Hindi score we later report with that model would have
  measured the retriever, not the LLM.
- multilingual-e5-small is near parity across languages (13/15 vs 14/15 hit@1) and no worse in
  English.
- **Document hit@k hides the real weakness.** Every model finds the right document almost
  always, but all retrieve the *right chunk* for only ~40–60% of questions, in English too.
  The bottleneck is chunk-level retrieval (granularity, ranking, k), not the language.
- **Silent truncation is real.** Models ignore text past `max_seq_length`. 310/746 chunks
  exceed MiniLM-L6's 256 tokens; 360/746 exceed the multilingual MiniLM's 128, and 6 of 21
  evidence quotes sit in the part it never reads. e5-small (512) truncates nothing.

**Decision:** default embedder = `intfloat/multilingual-e5-small` (uses its `query:`/`passage:`
prefixes). **Cost:** 471 MB fp32 vs 91 MB, which is a problem for a 512 MB free host (step 3:
int8/ONNX quantisation, a bigger host, or precomputed corpus embeddings).

**Also fixed:** the embedding cache was keyed on the corpus files only, so switching models
would have silently reused the old model's vectors. The model name is now part of the key.

**Not comparable:** every retrieval number earlier in this log used MiniLM-L6. The English
dev baseline must be re-run with the new embedder before comparing.

## 2026-10-21 — Hindi translation set (partial) and a credits blocker

`build_hindi_gold.py` translates each question with both `mayura:v1` and `sarvam-translate:v1`,
runs automatic checks (acronyms, numbers, back-translation similarity), picks the best and keeps
the alternative. Machine translation errors would otherwise look like model errors — the first
probe showed `sarvam-translate` writing "DPDP" as "डीपीपीडी" (letters transposed).

Done: 52/87 gold questions (the scheme documents, PMAY-G, and the first DPDP items; 16 of the
26 dev questions), median back-translation similarity 0.96, 2 flagged. Back-translation is only
a screen: it scored a *correct* translation of pmayg-11 at 0.87 while rendering "plains" as
"urban area", and would not catch a subtly wrong Hindi question. A native speaker must review
a sample (`python gold.py review-hi`).

Not done: the other 35 gold questions and all 12 edge cases, and every Hindi LLM run. The Sarvam
key returned `402 No credits available` on Translate and then on chat mid-run, so no further
API work was possible. Runs are resumable (translations are cached in
data/translations_cache.json). `evaluate*.py` now print and save token usage, since full-document
runs (up to ~60k tokens per call, repeated in the faithfulness judge) are the likely credit sink.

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

## 2026-12-21 — Retrieval baseline with standard ranking metrics (dense, e5-small, dev)

**Trigger:** document-level hit@k is ~100% and hides weak chunk-level retrieval, and it can't show
*ranking* quality, which hybrid search and reranking are meant to improve. Added precision@k,
recall@k, MRR and nDCG@k (chunk-level; a chunk is relevant if it contains an evidence quote whole)
and `evaluate_retrieval.py --retrieval-only` (no LLM, no credits, deterministic).

**Baseline** — `multilingual-e5-small`, dense cosine only, 24 dev questions with evidence,
current chunker, `python evaluate_retrieval.py --retrieval-only`:

| | @1 | @4 | @10 |
|---|---|---|---|
| Precision | 0.375 | 0.229 (ceiling 0.32) | 0.117 (ceiling 0.13) |
| Recall | 0.333 | 0.729 | 0.875 |
| nDCG | 0.375 | 0.572 | 0.626 |

MRR@10 = 0.539 (95% CI 0.38–0.69). Document hit@1 83%, document hit@4 100%, evidence hit@4 71%
(17/24). The first relevant chunk is ranked 1st for 9 questions, 2nd–3rd for 9, 5th–10th for 3,
and outside the top 10 for 3. Document hit@4 = 100% while chunk-level P@1 = 0.375: the right
*document* is always found, the right *chunk* is often not first.

**Notes:** n = 24, so CIs are wide; compare configurations on the same questions. Retrieval is
deterministic, so differences between runs are exact — the uncertainty is which questions were
drawn, not run-to-run noise. Correction to an earlier note: "40–60% chunk-level" came from the
15-question Hindi-paired subset (English 9/15, Hindi 6/15); on all 24 dev questions English is
71%. The test split was not used.

## 2026-12-21 — Project restructure (file paths in older entries use the old layout)

The flat root (about 40 entries, a third of them generated reports) became a small package layout.
Behaviour is unchanged: the retrieval baseline above reproduces exactly after the move, and all
tests pass. Old path to new path:

| Old | New |
|---|---|
| `qa_script.py`, `retrieval.py` | `docqa/qa.py`, `docqa/retrieval.py` (+ `docqa/paths.py`) |
| `documents/`, `sources.json`, `fetch_corpus.py`, `ingest_pdf.py` | `corpus/documents/`, `corpus/sources.json`, `corpus/fetch_corpus.py`, `corpus/ingest_pdf.py` |
| `gold.py`, `stats.py`, `ir_metrics.py`, `gold_qa.json`, `edge_cases.json` | `evals/` (same names) |
| `evaluate.py`, `evaluate_retrieval.py`, `judge_reliability.py` | `evals/` (same names) |
| `test_hallucination.py` | `evals/hallucination.py` (it is not a pytest file) |
| `translate.py`, `build_hindi_gold.py`, `compare_embedders.py`, `gold_qa_hi.json`, `data/translations_cache.json`, `embedder_comparison_dev.*` | `hindi/` |
| `*_report*.md`, `*_results*.json` | `results/` (latest dev-split only) |
| `SUMMARY.md`, `TUNING_LOG.md` | `docs/` |

Commands now run from the repo root as modules, e.g. `python -m evals.evaluate_retrieval
--retrieval-only`; `python app.py` is unchanged. Removed as superseded (still in git history): the
original unsplit 30-question reports (`eval_*`, `retrieval_eval_*`) and the September
judge-reliability report.

## 2026-12-21 — Remove the example refusal sentence from the corpus prompt (second prompt leak)

**Trigger:** in the web UI, a correct answer to "Which scheme provides free LPG connections, and to
whom?" ended with "That is not covered by what was retrieved." Re-asked 8 times with identical
retrieval (3 Ujjwala chunks, 2 irrelevant PMAY-G chunks): 3/8 answers ended with that exact
sentence after a complete, correct answer. The sentence is the example refusal that
`CORPUS_SYSTEM_PROMPT` gave in parentheses — the same mechanism as the "PM-KISAN provides..." leak.
Corroboration in stored results: every one of the 12 edge-case answers opens with the oracle
prompt's example ("That's not covered in this document."), word for word.

**Experiment** (dev split, corpus mode, top-4, 26 questions x 3 samples per variant, correctness
judged by the same judge as the evals; ~470 calls, about Rs 4.5):

| Variant | Correct (answerable, n=69) | Exact sentence among correct answers | Absent questions refused (6) |
|---|---|---|---|
| A: current prompt | 52 (75%) | 3/52 (6%) | 6/6 |
| B: example sentence removed | 53 (77%) | 0/53 | 6/6 |
| C: B + "answer every part; never add a general missing-information statement" | 50 (72%) | 0/50 | 6/6 |

**Decision:** B. The instruction in C added nothing over B and was slightly worse on correctness
(questions with at least 2 of 3 samples correct: A 18/23, B 18/23, C 16/23, within noise). After the
change the screenshot question gave 0/8 stray sentences (was 3/8), and an off-topic question
("capital of France") is still refused ("The excerpts do not contain the answer.").

**Caveats:** the effect on dev is suggestive, not conclusive (3/52 vs 0/53, Fisher p = 0.12, and all
three hits come from two questions, pmay-4 and xdoc-2, so the three samples per question are not
independent). The 3/8 -> 0/8 check is on the case that prompted the change. Some appended sentences were
arguably useful hedges (xdoc-2: the Act's text does not fix the number of Board members); without the
template the model words such hedges itself ("The Act does not specify a fixed number of members...").
Corpus-mode scores from before this entry are not strictly comparable.

**Not changed (same pattern, untested):** `SYSTEM_PROMPT` (oracle mode) and `EXCERPT_SYSTEM_PROMPT`
(web UI, long uploaded documents) still carry their example refusal sentences. In oracle mode the three
dev answers containing it were all correct refusals, so there is no evidence of stray use there yet.
Test the same way before changing them.
