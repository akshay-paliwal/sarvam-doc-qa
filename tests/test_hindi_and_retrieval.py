"""Offline tests (no API, no model downloads) for translation checks, the Hindi gold loader and
retrieval-cache keying."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gold
import translate
import retrieval


def test_acronym_check_catches_transposed_letters():
    en = "What is the penalty under the DPDP Act?"
    assert translate.check_translation(en, "डीपीपीडी अधिनियम के तहत दंड क्या है?")["acronyms_lost"] == ["DPDP"]
    assert translate.check_translation(en, "डी.पी.डी.पी. अधिनियम के तहत दंड क्या है?")["ok"]
    assert translate.check_translation(en, "DPDP अधिनियम के तहत दंड क्या है?")["ok"]


def test_word_like_names_are_not_false_flagged():
    assert translate.acronyms_in("How much does PM-KISAN pay under MGNREGA?") == ["PM"]


def test_number_check_catches_reformatted_amounts():
    r = translate.check_translation("The limit is Rs 50,000.", "सीमा 50000 रुपये है।")
    assert r["numbers_missing"] == ["50,000"] and not r["ok"]
    assert translate.check_translation("The limit is Rs 50,000.", "सीमा 50,000 रुपये है।")["ok"]


def test_long_text_is_split_below_the_model_limit(monkeypatch):
    seen = []
    monkeypatch.setattr(translate, "_load_cache", lambda: {})
    monkeypatch.setattr(translate, "_save_cache", lambda: None)
    monkeypatch.setattr(translate, "_call", lambda text, *a: seen.append(len(text)) or text)
    text = " ".join(["This is a sentence."] * 400)
    translate.translate(text, model="mayura:v1", api_key="x")
    assert len(seen) > 1 and max(seen) <= translate.LIMITS["mayura:v1"]


def test_hindi_gold_reuses_english_answer_split_and_evidence():
    hindi = gold.load_gold(split="all", lang="hi")
    english = {q["id"]: q for q in gold.load_gold(split="all", lang="en")}
    assert hindi, "gold_qa_hi.json should contain translated questions"
    for q in hindi:
        e = english[q["id"]]
        assert q["lang"] == "hi" and q["question"] != e["question"]
        assert (q["answer"], q["split"], q["type"], q["evidence"]) == (e["answer"], e["split"], e["type"], e["evidence"])


def test_evidence_split_across_two_chunks_is_not_covered():
    ev = [{"quote": "first half second half"}]
    assert gold.evidence_covered(ev, ["xx first half", "second half yy"]) == (0, 1)
    assert gold.evidence_covered(ev, ["xx first half second half yy"]) == (1, 1)


def test_cache_fingerprint_depends_on_embedding_model():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "a.txt"
        f.write_text("hello")
        a = retrieval._corpus_fingerprint([f], "model-a")
        assert a == retrieval._corpus_fingerprint([f], "model-a")
        assert a != retrieval._corpus_fingerprint([f], "model-b")
