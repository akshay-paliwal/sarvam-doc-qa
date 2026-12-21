# Retrieval Evaluation Report (dev, en split)

- Retrieval hit@1: 20/24 (83%, 95% CI 64%-93%) — top retrieved chunk was from the correct document
- Retrieval hit@4: 24/24 (100%, 95% CI 86%-100%) — correct document anywhere in top-4
- Evidence hit@4: 17/24 (71%, 95% CI 51%-85%) — retrieved chunks contain *every* verbatim evidence quote (the strict test; document hit@k can look perfect while this is not)
- Retrieval only: no answers were generated or judged.

## Ranking metrics
Chunk-level, binary relevance: a chunk is relevant if it contains one of the question's verbatim evidence quotes whole. Averaged over 24 of 24 questions with evidence; 95% CIs are bootstrap intervals over questions.

| Metric | @1 | @4 | @10 |
|---|---|---|---|
| Precision | 0.38 (95% CI 0.21-0.58) | 0.23 (95% CI 0.17-0.29) | 0.12 (95% CI 0.09-0.15) |
| Recall | 0.33 (95% CI 0.17-0.50) | 0.73 (95% CI 0.54-0.88) | 0.88 (95% CI 0.75-1.00) |
| nDCG | 0.38 (95% CI 0.21-0.58) | 0.57 (95% CI 0.41-0.71) | 0.63 (95% CI 0.49-0.74) |

- **MRR@10:** 0.54 (95% CI 0.38-0.69) — mean of 1/rank of the first relevant chunk (0 if it is not in the top 10).
- Precision ceiling given how many chunks hold each answer: @1 1.00, @4 0.32, @10 0.13. Most questions have one or two relevant chunks, so precision at larger k is low by construction, not a retrieval failure.

## Retrieval misses (correct document not in top-k at all)
None.
