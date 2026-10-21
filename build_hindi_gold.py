#!/usr/bin/env python3
"""Translate the English gold questions and edge cases into Hindi, with quality flags.

Each question is translated by both Sarvam models (mayura:v1 and sarvam-translate:v1), every
candidate is sanity-checked (acronyms, numbers) and back-translated to English, and the best
candidate is chosen: checks-pass first, then highest back-translation similarity. Alternatives
are kept in the output so a reviewer can swap one in. Reference *answers* stay in English (one
source of truth); only the questions are translated. Everything is cached in
data/translations_cache.json, so re-running is free and deterministic, and editing an English
question only re-translates that question.

Outputs: gold_qa_hi.json, edge_cases_hi.json  (loaded by gold.load_gold(lang="hi") and
test_hallucination.py --lang hi). `needs_review` marks translations a human should look at first;
a native speaker should still read a random sample of the *unflagged* ones too.

Usage:
    python build_hindi_gold.py
"""

import json
import sys
from pathlib import Path

from sentence_transformers import SentenceTransformer, util

import gold
from translate import QuotaExhausted, check_translation, translate

ROOT = Path(__file__).parent
MODELS = ("sarvam-translate:v1", "mayura:v1")
BT_REVIEW_THRESHOLD = 0.80   # back-translation similarity below this -> needs_review

_embedder = None


def similarity(a: str, b: str) -> float:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")   # English-vs-English only
    ea, eb = _embedder.encode([a, b], normalize_embeddings=True)
    return float(util.dot_score(ea, eb))


def translate_question(english: str) -> dict:
    candidates = {}
    for model in MODELS:
        hindi = translate(english, "en-IN", "hi-IN", model=model)
        back = translate(hindi, "hi-IN", "en-IN", model="sarvam-translate:v1")
        checks = check_translation(english, hindi)
        candidates[model] = {"hindi": hindi, "back_translation": back, "bt_similarity": round(similarity(english, back), 3), **checks}
    best = max(candidates, key=lambda m: (candidates[m]["ok"], candidates[m]["bt_similarity"], m == MODELS[0]))
    c = candidates[best]
    return {
        "question": c["hindi"],
        "translation": {
            "model": best,
            "back_translation": c["back_translation"],
            "bt_similarity": c["bt_similarity"],
            "acronyms_lost": c["acronyms_lost"],
            "numbers_missing": c["numbers_missing"],
            "needs_review": (not c["ok"]) or c["bt_similarity"] < BT_REVIEW_THRESHOLD,
            "alternatives": {m: candidates[m]["hindi"] for m in candidates if m != best},
            "reviewed": False,
            "reviewed_by": None,
        },
    }


def translate_all(rows: list, label: str) -> tuple:
    """Translate every row; stop cleanly if the Translate credits run out. Returns (done, missing_ids)."""
    done, missing = [], []
    for i, q in enumerate(rows, 1):
        if missing:                      # quota already exhausted: don't keep hammering the API
            missing.append(q["id"])
            continue
        print(f"[{label} {i}/{len(rows)}] {q['id']}", file=sys.stderr)
        try:
            done.append({"id": q["id"], "lang": "hi", "source_question": q["question"], **translate_question(q["question"])})
        except QuotaExhausted as e:
            print(f"Translate credits exhausted at {q['id']}: {e}", file=sys.stderr)
            missing.append(q["id"])
    return done, missing


def main():
    en_gold = [q for q in gold.load_all() if q.get("lang", "en") == "en"]
    edge = json.loads((ROOT / "edge_cases.json").read_text())
    results = {}
    for name, rows, out in (("gold", en_gold, "gold_qa_hi.json"), ("edge cases", edge, "edge_cases_hi.json")):
        done, missing = translate_all(rows, name)
        (ROOT / out).write_text(json.dumps(done, ensure_ascii=False, indent=2) + "\n")
        results[name] = (done, missing, len(rows))

    for name, (rows, missing, total) in results.items():
        if not rows:
            print(f"{name}: nothing translated yet ({total} pending)")
            continue
        flagged = [r["id"] for r in rows if r["translation"]["needs_review"]]
        by_model = {m: sum(r["translation"]["model"] == m for r in rows) for m in MODELS}
        sims = sorted(r["translation"]["bt_similarity"] for r in rows)
        print(f"{name}: {len(rows)}/{total} translated; chosen model {by_model}; "
              f"back-translation similarity min/median {sims[0]:.2f}/{sims[len(sims)//2]:.2f}; "
              f"{len(flagged)} flagged for review" + (f"; {len(missing)} still missing (re-run once credits are available)" if missing else ""))


if __name__ == "__main__":
    main()
