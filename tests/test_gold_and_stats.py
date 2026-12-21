"""Offline tests (no API calls) for the gold-set tooling and the statistics helpers."""
import copy

import pytest

from evals import gold
from evals.stats import fmt_rate, mcnemar_exact, wilson_interval


def test_wilson_matches_known_values():
    low, high = wilson_interval(28, 30)
    assert abs(low - 0.787) < 0.005 and abs(high - 0.982) < 0.005
    assert wilson_interval(0, 12)[0] == 0.0 and 0.23 < wilson_interval(0, 12)[1] < 0.25
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_fmt_rate_shows_interval():
    assert fmt_rate(28, 30) == "28/30 (93%, 95% CI 79%-98%)"


def test_mcnemar_only_counts_discordant_pairs():
    r = mcnemar_exact([1, 1, 1, 0, 0], [1, 1, 0, 0, 1])
    assert (r["a_only"], r["b_only"], r["discordant"]) == (1, 1, 2)
    assert mcnemar_exact([1, 0], [1, 0])["p_value"] == 1.0


def test_committed_gold_set_is_valid():
    problems = gold.validate(gold.load_all())
    if any("not found in" in p and "evidence quote" not in p for p in problems):
        pytest.skip("real-world corpus not fetched yet: run `python -m corpus.fetch_corpus`")
    assert problems == []


def test_validator_catches_corrupted_evidence_quote():
    items = copy.deepcopy(gold.load_all())
    items[0]["evidence"][0]["quote"] += " and a sentence the document never says"
    assert any("not found verbatim" in p for p in gold.validate(items))


def test_validator_requires_evidence_except_for_absent_questions():
    items = copy.deepcopy(gold.load_all())
    items[0]["evidence"] = []
    assert any("needs at least one evidence" in p for p in gold.validate(items))
    items[0]["type"] = "absent"
    assert not any("evidence" in p for p in gold.validate(items) if p.startswith(items[0]["id"]))


def test_split_assignment_freezes_existing_and_is_stratified():
    items = copy.deepcopy(gold.load_all())
    before = {q["id"]: q["split"] for q in items}
    extra = [dict(items[0], id=f"extra-{i}", split=None) for i in range(20)]
    gold.assign_splits(items + extra)
    assert all(q["split"] == before[q["id"]] for q in items)      # nothing moved
    dev = sum(q["split"] == "dev" for q in extra)
    assert 4 <= dev <= 10                                           # ~35% of 20, not all one side


def test_unverified_items_are_flagged():
    mixed = gold.verification_banner([{"verified": True}, {"verified": False}])
    assert "1/2" in mixed and "unverified" in mixed
    assert "unverified" not in gold.verification_banner([{"verified": True}])


def test_verified_only_filter():
    items = gold.load_gold(split="all", verified_only=True)
    assert all(q["verified"] for q in items)


def test_evidence_split_across_two_chunks_is_not_covered():
    ev = [{"quote": "first half second half"}]
    assert gold.evidence_covered(ev, ["xx first half", "second half yy"]) == (0, 1)
    assert gold.evidence_covered(ev, ["xx first half second half yy"]) == (1, 1)
