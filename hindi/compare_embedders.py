#!/usr/bin/env python3
"""Compare embedding models for retrieval, in English and in Hindi (dev split only).

Why: the default embedder (all-MiniLM-L6-v2) is English-only, so Hindi questions would retrieve
poorly and the LLM would be wrongly blamed. This measures that directly, per language, with:

  * doc hit@k         — is a chunk from the right document in the top-k? (weak: right doc != right chunk)
  * evidence hit@k    — do the retrieved chunks contain *every* verbatim evidence quote? (the real test)
  * truncation        — models silently ignore text past max_seq_length. We measure how many chunks
                        exceed it and how often the answer text lies in the ignored tail.
  * size              — parameter count / fp32 memory, because a free hosting tier has ~512 MB

Hindi condition 1 (cross-lingual): Hindi question, English documents. Absent-answer questions have
no evidence to retrieve and are excluded. Uses the dev split only — embedder choice is tuning.

Usage:
    python -m hindi.compare_embedders [--models a,b,c] [--k 4]
"""

import argparse
import json
from pathlib import Path

from docqa import retrieval
from evals import gold
from evals.stats import fmt_rate

ROOT = Path(__file__).parent   # outputs sit next to this script in hindi/
DEFAULT_MODELS = [
    "all-MiniLM-L6-v2",
    "paraphrase-multilingual-MiniLM-L12-v2",
    "intfloat/multilingual-e5-small",
]


def evaluate(model_name: str, questions_by_lang: dict, k: int) -> dict:
    chunks, embeddings = retrieval.build_index(model_name=model_name)
    model = retrieval.get_model(model_name)
    max_len = model.max_seq_length
    tok = model.tokenizer

    # --- truncation diagnostic on the corpus itself ---
    token_lens = [len(tok(c.text, add_special_tokens=False)["input_ids"]) for c in chunks]
    over = sum(1 for n in token_lens if n > max_len)

    # evidence quotes whose end falls beyond the truncation point of the chunk that holds them
    in_tail = total_quotes = 0
    for q in questions_by_lang["en"]:
        for ev in q.get("evidence", []):
            nq = gold._normalize(ev["quote"])
            for c in chunks:
                if c.doc != ev["document"]:
                    continue
                nc = gold._normalize(c.text)
                idx = nc.find(nq)
                if idx >= 0:
                    total_quotes += 1
                    prefix_tokens = len(tok(nc[: idx + len(nq)], add_special_tokens=False)["input_ids"])
                    in_tail += prefix_tokens > max_len
                    break

    result = {
        "model": model_name,
        "max_seq_length": max_len,
        "params_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "fp32_mb": round(sum(p.numel() for p in model.parameters()) * 4 / 1e6),
        "chunks": len(chunks),
        "chunks_over_limit": over,
        "evidence_quotes_in_ignored_tail": [in_tail, total_quotes],
        "languages": {},
    }

    for lang, questions in questions_by_lang.items():
        n = doc1 = dock = ev_all = 0
        for q in questions:
            gold_docs = {e["document"] for e in q["evidence"]} or {q["document"]}
            retrieved = retrieval.retrieve(q["question"], chunks, embeddings, top_k=k, model_name=model_name)
            docs = [c.doc for c, _ in retrieved]
            n += 1
            doc1 += docs[0] in gold_docs
            dock += gold_docs.issubset(set(docs))
            cov, tot = gold.evidence_covered(q["evidence"], [c.text for c, _ in retrieved])
            ev_all += cov == tot
        result["languages"][lang] = {"n": n, "doc_hit_at_1": doc1, "doc_hit_at_k": dock, "evidence_hit_at_k": ev_all}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--k", type=int, default=4)
    args = parser.parse_args()

    en_all = [q for q in gold.load_gold(split="dev", lang="en") if q["type"] != "absent"]
    hi = {q["id"]: q for q in gold.load_gold(split="dev", lang="hi") if q["type"] != "absent"}
    en_paired = [q for q in en_all if q["id"] in hi]            # same questions, both languages
    questions_by_lang = {"en": en_paired, "hi": [hi[q["id"]] for q in en_paired]}
    print(f"dev questions with evidence: {len(en_all)} English, {len(en_paired)} with a Hindi translation (paired set)")

    results = [evaluate(m, questions_by_lang, args.k) for m in args.models.split(",")]
    (ROOT / "embedder_comparison_dev.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")

    lines = [f"# Embedder comparison (dev split, k={args.k})", "",
             f"Paired set: {len(en_paired)} dev questions that have a Hindi translation (answer-absent questions excluded). "
             "Hindi = condition 1 (Hindi question, English documents).", "",
             "| Model | MB (fp32) | max tokens | lang | doc hit@1 | doc hit@k | evidence hit@k |", "|---|---|---|---|---|---|---|"]
    for r in results:
        for lang, v in r["languages"].items():
            lines.append(f"| {r['model']} | {r['fp32_mb']} | {r['max_seq_length']} | {lang} | {fmt_rate(v['doc_hit_at_1'], v['n'])} | "
                         f"{fmt_rate(v['doc_hit_at_k'], v['n'])} | {fmt_rate(v['evidence_hit_at_k'], v['n'])} |")
    lines += ["", "## Silent truncation", "", "| Model | max tokens | chunks over limit | evidence quotes in the ignored tail |", "|---|---|---|---|"]
    for r in results:
        t, n = r["evidence_quotes_in_ignored_tail"]
        lines.append(f"| {r['model']} | {r['max_seq_length']} | {r['chunks_over_limit']}/{r['chunks']} | {t}/{n} |")
    (ROOT / "embedder_comparison_dev.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
