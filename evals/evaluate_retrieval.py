#!/usr/bin/env python3
"""Retrieval-quality and end-to-end corpus-mode evaluation.

gold_qa.json already labels each question with its correct source document, which makes
it double as ground truth for retrieval, not just for answer content. Two things are
measured:

  1. Retrieval hit rate — for each gold question, does retrieval actually surface a chunk
     from the correct document in its top-k results (hit@k), and is it the very top result
     (hit@1)? This is the standard "did retrieval find the right source" RAG metric,
     independent of whether the final answer was any good.

  2. End-to-end corpus-mode quality — using qa_script.ask_corpus() (retrieval + generation,
     not told which document has the answer) instead of the oracle qa_script.ask() (handed
     the correct document directly, as evaluate.py does), judged for correctness the same
     way as evaluate.py. Faithfulness is judged against what was actually retrieved, not the
     oracle document — the question is "did the model stay grounded in what it was given,"
     not "was what it was given the right thing" (that's what the hit-rate metric is for).

Comparing this against evaluate.py's oracle-mode numbers shows how much quality is lost,
if any, by not being told which document holds the answer.

Ranking metrics (precision@k, recall@k, MRR, nDCG@k): a chunk is *relevant* to a question if it
contains one of the question's verbatim evidence quotes whole (see gold.relevant_chunk_indices),
and every question is ranked to depth max(KS). `--retrieval-only` runs just the retrieval half —
no LLM calls, no API key, no credits — which is the fast loop for tuning the retriever.

Usage:
    export SARVAM_API_KEY=<your key>
    python -m evals.evaluate_retrieval                     # retrieval + end-to-end answers (uses credits)
    python -m evals.evaluate_retrieval --retrieval-only    # retrieval metrics only (free)
"""

import argparse
import json
import os
import sys
from pathlib import Path

from docqa import qa as qa_script
from docqa import retrieval
from docqa.paths import RESULTS_DIR
from evals import gold, ir_metrics
from evals.evaluate import judge_correctness, judge_faithfulness
from evals.stats import fmt_mean, fmt_rate, mean_ci


def _suffix(lang: str) -> str:
    return "" if lang == "en" else f"_{lang}"


def results_path(split: str, lang: str = "en", retrieval_only: bool = False) -> Path:
    name = "retrieval_metrics" if retrieval_only else "retrieval_eval_results"
    return RESULTS_DIR / f"{name}_{split}{_suffix(lang)}.json"


def report_path(split: str, lang: str = "en", retrieval_only: bool = False) -> Path:
    name = "retrieval_metrics" if retrieval_only else "retrieval_eval_report"
    return RESULTS_DIR / f"{name}_{split}{_suffix(lang)}.md"


TOP_K = 4
KS = (1, 4, 10)   # cutoffs for precision/recall/nDCG; the ranking is retrieved to depth max(KS)


def evaluate_hit_rate(gold_set: list, chunks: list, embeddings, top_k: int = TOP_K, ks: tuple = KS) -> list:
    depth = max(max(ks), top_k)
    chunk_docs = [c.doc for c in chunks]
    normalized = [gold._normalize(c.text) for c in chunks]      # once per run, not once per question
    position = {id(c): i for i, c in enumerate(chunks)}
    results = []
    for item in gold_set:
        if item.get("type") == "absent":
            continue  # no document holds the answer, so "did it retrieve the source" is undefined
        ranked = retrieval.retrieve(item["question"], chunks, embeddings, top_k=depth)
        retrieved = ranked[:top_k]
        retrieved_docs = [chunk.doc for chunk, _score in retrieved]
        # A cross-document question has several source documents; hit@k then requires ALL of
        # them to be retrieved, while hit@1 only asks that the top result is one of them.
        gold_docs = {ev["document"] for ev in item.get("evidence", [])} or {item["document"]}
        ranks = [i + 1 for i, d in enumerate(retrieved_docs) if d in gold_docs]
        rank = ranks[0] if ranks else None
        covered, total_ev = gold.evidence_covered(item.get("evidence", []), [c.text for c, _ in retrieved])
        relevant = gold.relevant_chunk_indices(item.get("evidence", []), chunk_docs, normalized)
        rels = [int(position[id(c)] in relevant) for c, _ in ranked]
        results.append({
            "id": item["id"],
            "document": item["document"],
            "gold_docs": sorted(gold_docs),
            "evidence_all_covered": covered == total_ev if total_ev else None,
            "question": item["question"],
            "retrieved_docs": retrieved_docs,
            "hit_at_1": rank == 1,
            "hit_at_k": gold_docs.issubset(set(retrieved_docs)),
            "rank": rank,
            "n_relevant_chunks": len(relevant),
            "first_relevant_chunk_rank": rels.index(1) + 1 if 1 in rels else None,
            "ranking": ir_metrics.rank_metrics(rels, len(relevant), ks),
        })
    return results


def evaluate_corpus_answers(gold_set: list, model: str, judge_model: str, api_key: str, top_k: int = TOP_K) -> list:
    results = []
    for i, item in enumerate(gold_set, 1):
        print(f"[{i}/{len(gold_set)}] {item['id']}...", file=sys.stderr)
        entry = {
            "id": item["id"],
            "document": item["document"],
            "question": item["question"],
            "gold_answer": item["answer"],
        }
        try:
            result, retrieved = qa_script.ask_corpus(item["question"], model, api_key, top_k=top_k)
            model_answer = result["choices"][0]["message"]["content"]
            entry["model_answer"] = model_answer
            entry["retrieved_docs"] = [chunk.doc for chunk, _score in retrieved]

            correctness = judge_correctness(item["question"], item["answer"], model_answer, judge_model, api_key)
            entry["correctness_verdict"] = correctness.get("verdict")
            entry["correctness_reasoning"] = correctness.get("reasoning")

            # Faithfulness is judged against what was actually retrieved (not the oracle
            # document) — this measures whether the model stayed grounded in its own
            # context, which is a different question from whether retrieval found the
            # right source (that's evaluate_hit_rate's job).
            excerpts = "\n\n".join(f"[Source: {chunk.doc}]\n{chunk.text}" for chunk, _score in retrieved)
            faithfulness = judge_faithfulness(excerpts, item["question"], model_answer, judge_model, api_key)
            entry["faithful"] = faithfulness.get("faithful")
            entry["faithfulness_reasoning"] = faithfulness.get("reasoning")
        except Exception as e:
            entry["error"] = str(e)

        results.append(entry)
    return results


def summarize_ranking(hit_results: list, ks: tuple) -> dict:
    """Average the per-question ranking metrics (with bootstrap CIs). Questions with no relevant chunk
    (their evidence quote is not contained whole in any chunk) have no defined recall/nDCG: they are
    left out of these averages and listed, so the denominator is never hidden."""
    scored = [r for r in hit_results if r.get("ranking")]
    pick = lambda name, k=None: [r["ranking"][name][k] if k else r["ranking"][name] for r in scored]
    return {
        "ks": list(ks),
        "n_scored": len(scored),
        "unretrievable_ids": [r["id"] for r in hit_results if not r.get("ranking")],
        "precision": {str(k): mean_ci(pick("precision", str(k))) for k in ks},
        "recall": {str(k): mean_ci(pick("recall", str(k))) for k in ks},
        "ndcg": {str(k): mean_ci(pick("ndcg", str(k))) for k in ks},
        "mrr": mean_ci(pick("rr")),
        # the best precision@k any retriever could reach, given how few chunks hold each answer
        "precision_ceiling": {str(k): sum(min(r["n_relevant_chunks"], k) / k for r in scored) / len(scored) if scored else 0 for k in ks},
    }


def summarize(hit_results: list, answer_results: list, top_k: int = TOP_K, ks: tuple = KS) -> dict:
    n = len(hit_results)
    hit_at_1 = sum(1 for r in hit_results if r["hit_at_1"])
    hit_at_k = sum(1 for r in hit_results if r["hit_at_k"])

    scored = [r for r in answer_results if "error" not in r]
    correct = sum(1 for r in scored if r["correctness_verdict"] == "correct")
    faithful = sum(1 for r in scored if r["faithful"] is True)

    return {
        "total": n,
        "hit_at_1": hit_at_1,
        "hit_at_1_rate": hit_at_1 / n if n else 0,
        "hit_at_k": hit_at_k,
        "hit_at_k_rate": hit_at_k / n if n else 0,
        "evidence_hit_at_k": sum(1 for r in hit_results if r.get("evidence_all_covered")),
        "top_k": top_k,
        "answers_run": bool(answer_results),
        "ranking": summarize_ranking(hit_results, ks),
        "errored": len(answer_results) - len(scored),
        "correct": correct,
        "accuracy": correct / len(scored) if scored else 0,
        "faithful": faithful,
        "faithfulness_rate": faithful / len(scored) if scored else 0,
    }


def write_report(hit_results: list, answer_results: list, summary: dict, path: Path, split: str) -> None:
    n_hit = summary["total"]
    n_ans = len([r for r in answer_results if "error" not in r])
    lines = [f"# Retrieval Evaluation Report ({split} split)", ""]
    lines.append(f"- Retrieval hit@1: {fmt_rate(summary['hit_at_1'], n_hit)} — top retrieved chunk was from the correct document")
    lines.append(f"- Retrieval hit@{summary['top_k']}: {fmt_rate(summary['hit_at_k'], n_hit)} — correct document anywhere in top-{summary['top_k']}")
    lines.append(f"- Evidence hit@{summary['top_k']}: {fmt_rate(summary['evidence_hit_at_k'], n_hit)} — retrieved chunks contain *every* verbatim evidence quote (the strict test; document hit@k can look perfect while this is not)")
    if summary["answers_run"]:
        lines.append(f"- Corpus-mode (retrieval + generation) correctness: {fmt_rate(summary['correct'], n_ans)} — compare to evaluate.py's oracle mode")
        lines.append(f"- Corpus-mode faithfulness: {fmt_rate(summary['faithful'], n_ans)} — grounded in what was actually retrieved")
    else:
        lines.append("- Retrieval only: no answers were generated or judged.")
    lines.append("")

    rk = summary["ranking"]
    ks = rk["ks"]
    lines.append("## Ranking metrics")
    lines.append(f"Chunk-level, binary relevance: a chunk is relevant if it contains one of the question's verbatim evidence quotes whole. "
                 f"Averaged over {rk['n_scored']} of {n_hit} questions with evidence; 95% CIs are bootstrap intervals over questions.")
    if rk["unretrievable_ids"]:
        lines.append(f"{len(rk['unretrievable_ids'])} question(s) are left out because their evidence quote is not contained whole in any chunk "
                     f"(split by a chunk boundary, so no retriever could surface it): {', '.join(f'`{i}`' for i in rk['unretrievable_ids'])}.")
    lines.append("")
    lines.append("| Metric | " + " | ".join(f"@{k}" for k in ks) + " |")
    lines.append("|---|" + "---|" * len(ks))
    for label, key in (("Precision", "precision"), ("Recall", "recall"), ("nDCG", "ndcg")):
        lines.append(f"| {label} | " + " | ".join(fmt_mean(rk[key][str(k)]) for k in ks) + " |")
    lines.append("")
    lines.append(f"- **MRR@{max(ks)}:** {fmt_mean(rk['mrr'])} — mean of 1/rank of the first relevant chunk (0 if it is not in the top {max(ks)}).")
    lines.append("- Precision ceiling given how many chunks hold each answer: " + ", ".join(f"@{k} {rk['precision_ceiling'][str(k)]:.2f}" for k in ks)
                 + ". Most questions have one or two relevant chunks, so precision at larger k is low by construction, not a retrieval failure.")
    lines.append("")

    misses = [r for r in hit_results if not r["hit_at_k"]]
    lines.append("## Retrieval misses (correct document not in top-k at all)")
    if not misses:
        lines.append("None.")
    for r in misses:
        lines.append(f"- `{r['id']}` ({r['document']}): retrieved {r['retrieved_docs']} instead")
    lines.append("")

    flagged = [
        r for r in answer_results
        if "error" in r or r.get("correctness_verdict") != "correct" or r.get("faithful") is not True
    ]
    if summary["answers_run"]:
        lines.append("## Corpus-mode answers not judged both correct and faithful")
        if not flagged:
            lines.append("None.")
    for r in flagged:
        lines.append(f"### {r['id']} ({r['document']})")
        lines.append(f"**Q:** {r['question']}")
        if "error" in r:
            lines.append(f"**Error:** {r['error']}")
        else:
            lines.append(f"**Retrieved from:** {r['retrieved_docs']}")
            lines.append(f"**Gold:** {r['gold_answer']}")
            lines.append(f"**Model:** {r['model_answer']}")
            lines.append(f"**Correctness:** {r['correctness_verdict']} — {r['correctness_reasoning']}")
            lines.append(f"**Faithful:** {r['faithful']} — {r['faithfulness_reasoning']}")
        lines.append("")

    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality and end-to-end corpus-mode Q&A.")
    parser.add_argument("--model", default=qa_script.DEFAULT_MODEL, help="Model under test (default: %(default)s)")
    parser.add_argument("--judge-model", default=qa_script.DEFAULT_MODEL, help="Model used as judge (default: %(default)s)")
    parser.add_argument("--top-k", type=int, default=TOP_K, help="Chunks to retrieve (default: %(default)s)")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev",
                        help="Gold split to run (default: dev; 'test' is logged to test_runs.log)")
    parser.add_argument("--verified-only", action="store_true", help="only human-verified reference answers")
    parser.add_argument("--lang", choices=["en", "hi"], default="en", help="question language (hi = condition 1: Hindi question, English documents)")
    parser.add_argument("--paired-hi", action="store_true", help="(with --lang en) only questions that also have a Hindi translation")
    parser.add_argument("--retrieval-only", action="store_true",
                        help="only the retrieval metrics: no LLM calls, no API key needed, writes retrieval_metrics_*.json/.md")
    args = parser.parse_args()

    api_key = os.environ.get("SARVAM_API_KEY")
    if not api_key and not args.retrieval_only:
        sys.exit("Set SARVAM_API_KEY in your environment (or pass --retrieval-only).")

    gold_set = gold.load_gold(split=args.split, verified_only=args.verified_only, lang=args.lang)
    if args.paired_hi:
        hindi_ids = {q["id"] for q in gold.load_gold(split=args.split, lang="hi")}
        gold_set = [q for q in gold_set if q["id"] in hindi_ids]
    if not gold_set:
        sys.exit("No gold questions match those filters.")
    print(gold.verification_banner(gold_set), file=sys.stderr)
    if args.split in ("test", "all"):
        gold.log_test_run("evaluate_retrieval.py", args.split, len(gold_set))

    chunks, embeddings = retrieval.build_index()
    hit_results = evaluate_hit_rate(gold_set, chunks, embeddings, top_k=args.top_k)
    answer_results = [] if args.retrieval_only else evaluate_corpus_answers(gold_set, args.model, args.judge_model, api_key, top_k=args.top_k)
    summary = summarize(hit_results, answer_results, top_k=args.top_k)

    RESULTS_DIR.mkdir(exist_ok=True)
    out = results_path(args.split, args.lang, args.retrieval_only)
    rep_path = report_path(args.split, args.lang, args.retrieval_only)
    out.write_text(json.dumps(
        {"split": args.split, "lang": args.lang, "usage": dict(qa_script.USAGE), "summary": summary, "hit_results": hit_results, "answer_results": answer_results},
        indent=2, ensure_ascii=False,
    ))
    write_report(hit_results, answer_results, summary, rep_path, f"{args.split}, {args.lang}")

    n_ans = len([r for r in answer_results if "error" not in r])
    print(f"\n[{args.split}] Retrieval hit@1: {fmt_rate(summary['hit_at_1'], summary['total'])}")
    print(f"[{args.split}] Retrieval hit@{args.top_k}: {fmt_rate(summary['hit_at_k'], summary['total'])}")
    print(f"[{args.split}] Evidence  hit@{args.top_k}: {fmt_rate(summary['evidence_hit_at_k'], summary['total'])}")
    rk = summary["ranking"]
    print(f"[{args.split}] Ranking metrics over {rk['n_scored']} questions ({len(rk['unretrievable_ids'])} unretrievable by chunking):")
    for label, key in (("Precision", "precision"), ("Recall", "recall"), ("nDCG", "ndcg")):
        print(f"    {label:<9}" + "   ".join(f"@{k}: {rk[key][str(k)][0]:.3f}" for k in rk["ks"]))
    print(f"    MRR@{max(rk['ks'])}:  {rk['mrr'][0]:.3f}")
    if summary["answers_run"]:
        print(f"[{args.split}] Corpus-mode correctness:  {fmt_rate(summary['correct'], n_ans)}")
        print(f"[{args.split}] Corpus-mode faithfulness: {fmt_rate(summary['faithful'], n_ans)}")
    print(f"API usage: {qa_script.USAGE['calls']} calls, {qa_script.USAGE['prompt_tokens']:,} prompt + {qa_script.USAGE['completion_tokens']:,} completion tokens")
    print(f"Full results: {out.name}")
    print(f"Report: {rep_path.name}")


if __name__ == "__main__":
    main()
