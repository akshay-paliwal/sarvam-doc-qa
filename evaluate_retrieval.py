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

Usage:
    export SARVAM_API_KEY=<your key>
    python evaluate_retrieval.py
"""

import argparse
import json
import os
import sys
from pathlib import Path

import qa_script
import retrieval
from evaluate import judge_correctness, judge_faithfulness

GOLD_SET_PATH = Path(__file__).parent / "gold_qa.json"
RESULTS_PATH = Path(__file__).parent / "retrieval_eval_results.json"
REPORT_PATH = Path(__file__).parent / "retrieval_eval_report.md"

TOP_K = 4


def evaluate_hit_rate(gold_set: list, chunks: list, embeddings, top_k: int = TOP_K) -> list:
    results = []
    for item in gold_set:
        retrieved = retrieval.retrieve(item["question"], chunks, embeddings, top_k=top_k)
        retrieved_docs = [chunk.doc for chunk, _score in retrieved]
        rank = retrieved_docs.index(item["document"]) + 1 if item["document"] in retrieved_docs else None
        results.append({
            "id": item["id"],
            "document": item["document"],
            "question": item["question"],
            "retrieved_docs": retrieved_docs,
            "hit_at_1": rank == 1,
            "hit_at_k": rank is not None,
            "rank": rank,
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


def summarize(hit_results: list, answer_results: list) -> dict:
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
        "top_k": TOP_K,
        "errored": len(answer_results) - len(scored),
        "correct": correct,
        "accuracy": correct / len(scored) if scored else 0,
        "faithful": faithful,
        "faithfulness_rate": faithful / len(scored) if scored else 0,
    }


def write_report(hit_results: list, answer_results: list, summary: dict, path: Path) -> None:
    lines = ["# Retrieval Evaluation Report", ""]
    lines.append(
        f"- Retrieval hit@1: {summary['hit_at_1']}/{summary['total']} "
        f"({summary['hit_at_1_rate']:.0%}) — top retrieved chunk was from the correct document"
    )
    lines.append(
        f"- Retrieval hit@{summary['top_k']}: {summary['hit_at_k']}/{summary['total']} "
        f"({summary['hit_at_k_rate']:.0%}) — correct document appeared anywhere in top-{summary['top_k']}"
    )
    lines.append(
        f"- Corpus-mode (retrieval + generation) accuracy: {summary['correct']}/{summary['total']} "
        f"({summary['accuracy']:.0%}) — compare to evaluate.py's oracle-mode accuracy"
    )
    lines.append(
        f"- Corpus-mode faithfulness: {summary['faithful']}/{summary['total']} "
        f"({summary['faithfulness_rate']:.0%}) — grounded in what was actually retrieved"
    )
    lines.append("")

    misses = [r for r in hit_results if not r["hit_at_k"]]
    lines.append("## Retrieval misses (correct document not in top-k at all)")
    if not misses:
        lines.append("None.")
    for r in misses:
        lines.append(f"- `{r['id']}` ({r['document']}): retrieved {r['retrieved_docs']} instead")
    lines.append("")

    lines.append("## Corpus-mode answers not judged both correct and faithful")
    flagged = [
        r for r in answer_results
        if "error" in r or r.get("correctness_verdict") != "correct" or r.get("faithful") is not True
    ]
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
    args = parser.parse_args()

    api_key = os.environ.get("SARVAM_API_KEY")
    if not api_key:
        sys.exit("Set SARVAM_API_KEY in your environment.")

    gold_set = json.loads(GOLD_SET_PATH.read_text())

    chunks, embeddings = retrieval.build_index()
    hit_results = evaluate_hit_rate(gold_set, chunks, embeddings, top_k=args.top_k)
    answer_results = evaluate_corpus_answers(gold_set, args.model, args.judge_model, api_key, top_k=args.top_k)
    summary = summarize(hit_results, answer_results)

    RESULTS_PATH.write_text(json.dumps(
        {"summary": summary, "hit_results": hit_results, "answer_results": answer_results}, indent=2
    ))
    write_report(hit_results, answer_results, summary, REPORT_PATH)

    print(f"\nRetrieval hit@1: {summary['hit_at_1']}/{summary['total']} ({summary['hit_at_1_rate']:.0%})")
    print(f"Retrieval hit@{args.top_k}: {summary['hit_at_k']}/{summary['total']} ({summary['hit_at_k_rate']:.0%})")
    print(f"Corpus-mode accuracy: {summary['correct']}/{summary['total']} ({summary['accuracy']:.0%})")
    print(f"Corpus-mode faithfulness: {summary['faithful']}/{summary['total']} ({summary['faithfulness_rate']:.0%})")
    print(f"Full results: {RESULTS_PATH}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
