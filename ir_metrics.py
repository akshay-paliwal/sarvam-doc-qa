"""Standard ranked-retrieval metrics for binary relevance.

Every function takes `rels`, the retrieval ranking as a list of 0/1 flags (rels[0] is the
top-ranked chunk; 1 = that chunk is relevant), and, where needed, `n_relevant`: the TOTAL number
of relevant chunks that exist in the corpus for the question (not just those that were retrieved).

  precision@k  relevant chunks in the top k / k
  recall@k     relevant chunks in the top k / n_relevant
  MRR          1 / rank of the first relevant chunk (0 if none was retrieved); averaged over questions
  nDCG@k       DCG@k / ideal DCG@k, with gain 1/log2(rank + 1) for a relevant chunk

All are defined per question and then averaged over questions. A question with no relevant chunk
(n_relevant == 0) has no defined recall or nDCG, so rank_metrics returns None for it and the
caller reports how many such questions were left out.
"""

import math


def precision_at_k(rels: list, k: int) -> float:
    return sum(rels[:k]) / k


def recall_at_k(rels: list, k: int, n_relevant: int) -> float:
    return sum(rels[:k]) / n_relevant


def reciprocal_rank(rels: list) -> float:
    for rank, r in enumerate(rels, 1):
        if r:
            return 1.0 / rank
    return 0.0


def dcg_at_k(rels: list, k: int) -> float:
    return sum(r / math.log2(rank + 1) for rank, r in enumerate(rels[:k], 1))


def ndcg_at_k(rels: list, k: int, n_relevant: int) -> float:
    ideal = dcg_at_k([1] * min(n_relevant, k), k)
    return dcg_at_k(rels, k) / ideal


def rank_metrics(rels: list, n_relevant: int, ks: tuple):
    """All four metrics for one question, or None if it has no relevant chunk at all."""
    if n_relevant == 0:
        return None
    return {
        "precision": {str(k): precision_at_k(rels, k) for k in ks},
        "recall": {str(k): recall_at_k(rels, k, n_relevant) for k in ks},
        "ndcg": {str(k): ndcg_at_k(rels, k, n_relevant) for k in ks},
        "rr": reciprocal_rank(rels),
    }
