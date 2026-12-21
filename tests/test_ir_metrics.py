"""Offline tests for the ranking metrics (values worked out by hand), the chunk-relevance finder,
the bootstrap CI, and the retrieval half of evaluate_retrieval.py with a fake retriever."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import evaluate_retrieval as er
import gold
import ir_metrics as ir
import retrieval
import stats

KS = (1, 4)


def test_answer_at_rank_two_with_a_single_relevant_chunk():
    m = ir.rank_metrics([0, 1, 0, 0], n_relevant=1, ks=KS)
    assert m["precision"] == {"1": 0.0, "4": 0.25}
    assert m["recall"] == {"1": 0.0, "4": 1.0}
    assert m["rr"] == 0.5
    assert m["ndcg"]["1"] == 0.0
    assert m["ndcg"]["4"] == pytest.approx(1 / math.log2(3))        # gain at rank 2, ideal DCG is 1


def test_two_of_three_relevant_chunks_retrieved():
    m = ir.rank_metrics([1, 0, 1, 0], n_relevant=3, ks=KS)
    assert m["precision"]["4"] == 0.5
    assert m["recall"]["4"] == pytest.approx(2 / 3)                  # denominator is ALL relevant chunks
    assert m["rr"] == 1.0
    dcg = 1 + 1 / math.log2(4)
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert m["ndcg"]["4"] == pytest.approx(dcg / ideal)


def test_perfect_ranking_has_ndcg_one_and_nothing_retrieved_scores_zero():
    assert ir.rank_metrics([1, 1, 0, 0], 2, KS)["ndcg"]["4"] == pytest.approx(1.0)
    none = ir.rank_metrics([0, 0, 0, 0], 2, KS)
    assert none["rr"] == 0 and none["recall"]["4"] == 0 and none["ndcg"]["4"] == 0


def test_recall_uses_total_relevant_not_just_those_in_the_ranking():
    assert ir.rank_metrics([1, 0, 0, 0], n_relevant=4, ks=KS)["recall"]["4"] == 0.25


def test_no_relevant_chunk_means_metrics_are_undefined():
    assert ir.rank_metrics([0, 0, 0, 0], n_relevant=0, ks=KS) is None


# ----- which chunks are relevant ----------------------------------------------------------------

def _norm(texts):
    return [gold._normalize(t) for t in texts]


def test_a_chunk_is_relevant_if_it_contains_the_quote_whole_from_the_right_document():
    texts = ["x the quick brown fox y", "brown fox jumps over", "the quick brown fox"]
    docs = ["a", "a", "b"]
    ev = [{"document": "a", "quote": "Brown  Fox".lower()}]
    assert gold.relevant_chunk_indices(ev, docs, _norm(texts)) == {0, 1}      # chunk 2 has it, but in document b


def test_a_quote_split_across_two_chunks_makes_no_chunk_relevant():
    ev = [{"document": "a", "quote": "quick brown"}]
    assert gold.relevant_chunk_indices(ev, ["a", "a"], _norm(["the quick", "brown fox"])) == set()


# ----- bootstrap CI -----------------------------------------------------------------------------

def test_mean_ci_is_reproducible_and_brackets_the_mean():
    vals = [0.0, 0.5, 1.0, 1.0, 0.33, 0.0, 1.0]
    a, b = stats.mean_ci(vals), stats.mean_ci(vals)
    assert a == b and a[1] <= a[0] <= a[2] and a[0] == pytest.approx(sum(vals) / len(vals))
    assert stats.mean_ci([0.7, 0.7, 0.7]) == pytest.approx((0.7, 0.7, 0.7))
    assert stats.mean_ci([]) == (0.0, 0.0, 0.0)


# ----- the retrieval half of evaluate_retrieval.py, with a fake retriever -----------------------

def _fixture(monkeypatch, order):
    chunks = [retrieval.Chunk(doc="d1" if i < 8 else "d2", text=f"chunk number {i} filler words") for i in range(12)]
    chunks[2].text = "the subsidy is Rs 1.20 lakh per household"
    monkeypatch.setattr(retrieval, "retrieve",
                        lambda q, ch, emb, top_k=4, model_name=None: [(ch[i], 1 - 0.01 * n) for n, i in enumerate(order[:top_k])])
    return chunks


def test_hit_rate_and_ranking_metrics_end_to_end(monkeypatch):
    chunks = _fixture(monkeypatch, order=[5, 2, 7, 0, 1, 3, 4, 6, 8, 9, 10, 11])
    items = [
        {"id": "q1", "document": "d1", "type": "numeric", "question": "q",
         "evidence": [{"document": "d1", "quote": "Rs 1.20 lakh per household"}]},
        {"id": "q2", "document": "d1", "type": "single_fact", "question": "q",
         "evidence": [{"document": "d1", "quote": "text that appears in no chunk"}]},
        {"id": "q3", "document": "d1", "type": "absent", "question": "q", "evidence": []},
    ]
    results = er.evaluate_hit_rate(items, chunks, None, top_k=4, ks=(1, 4, 10))
    assert [r["id"] for r in results] == ["q1", "q2"]                 # the absent question is skipped
    q1, q2 = results
    assert q1["n_relevant_chunks"] == 1 and q1["first_relevant_chunk_rank"] == 2
    # document-level hit@1 is True (the top chunk is from the right document) even though the chunk
    # holding the answer is only second: exactly the gap the chunk-level metrics expose
    assert q1["hit_at_1"] is True and q1["hit_at_k"] is True and q1["evidence_all_covered"] is True
    assert q1["ranking"]["rr"] == 0.5 and q1["ranking"]["precision"]["4"] == 0.25
    assert q2["ranking"] is None and q2["n_relevant_chunks"] == 0

    s = er.summarize_ranking(results, (1, 4, 10))
    assert s["n_scored"] == 1 and s["unretrievable_ids"] == ["q2"]
    assert s["mrr"][0] == 0.5 and s["recall"]["4"][0] == 1.0
    assert s["precision_ceiling"]["4"] == 0.25                        # one relevant chunk: at most 1 of 4


def test_summary_reports_the_k_that_was_actually_used(monkeypatch):
    chunks = _fixture(monkeypatch, order=list(range(12)))
    items = [{"id": "q1", "document": "d1", "type": "numeric", "question": "q",
              "evidence": [{"document": "d1", "quote": "Rs 1.20 lakh per household"}]}]
    hits = er.evaluate_hit_rate(items, chunks, None, top_k=6, ks=(1, 4))
    assert er.summarize(hits, [], top_k=6, ks=(1, 4))["top_k"] == 6
