#!/usr/bin/env python3
"""Evaluation layer for qa_script.py.

Runs three checks over the gold-standard Q&A set (gold_qa.json):
  1. Gold-set comparison   — does the model's answer match the known-correct answer?
  2. LLM-as-judge          — is the model's answer faithful to the source document
                              (i.e. no hallucinated claims)?
  3. Manual spot-check     — anything not judged correct+faithful is written to
                              eval_report_<split>.md for a human to review.

Every rate is reported with a 95% Wilson interval, broken down by question type. The default
split is `dev` (the one you are allowed to tune prompts/chunking against). Use `--split test`
only to produce reportable numbers — each test run is appended to test_runs.log.

Usage:
    export SARVAM_API_KEY=<your key>
    python -m evals.evaluate                    # dev split
    python -m evals.evaluate --split test       # held-out split, for reporting
    python -m evals.evaluate --verified-only    # only human-verified reference answers
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

from docqa import qa as qa_script
from docqa.paths import RESULTS_DIR
from docqa.qa import DEFAULT_MODEL, ask, chat_completion, load_document
from evals import gold
from evals.stats import fmt_rate


def _suffix(lang: str) -> str:
    return "" if lang == "en" else f"_{lang}"


def results_path(split: str, lang: str = "en") -> Path:
    return RESULTS_DIR / f"eval_results_{split}{_suffix(lang)}.json"


def report_path(split: str, lang: str = "en") -> Path:
    return RESULTS_DIR / f"eval_report_{split}{_suffix(lang)}.md"

CORRECTNESS_JUDGE_PROMPT = (
    "You are grading a model's answer against a known-correct reference answer.\n\n"
    "Question: {question}\n"
    "Reference (gold) answer: {gold_answer}\n"
    "Model's answer: {model_answer}\n\n"
    "Judge whether the model's answer is factually consistent with the reference "
    "answer. It does not need to match wording, just the substance/facts, and it "
    "may include extra correct detail. The answer may be written in a different language "
    "than the reference (for example Hindi vs English); judge meaning only. Treat equivalent "
    "ways of writing the same number or amount as identical — e.g. Rs 6,000, \u20b96,000, "
    "6000 rupees, 6,000 \u0930\u0941\u092a\u092f\u0947, \u091b\u0939 \u0939\u095b\u093e\u0930, and Devanagari digits "
    "\u096c,\u0966\u0966\u0966 are all the same amount, and likewise lakh/crore vs their digit "
    "forms — and do not mark an answer down for formatting.\n\n"
    "Respond with ONLY a JSON object, no other text, in this exact form:\n"
    '{{"verdict": "correct" | "partial" | "incorrect", "reasoning": "<one sentence>"}}\n'
)

FAITHFULNESS_JUDGE_PROMPT = (
    "You are checking whether a model's answer is faithful to a source document, "
    "i.e. contains no claims that are not supported by the document (no hallucination).\n\n"
    "Source document:\n{document}\n\n"
    "Question: {question}\n"
    "Model's answer: {model_answer}\n\n"
    "The model's answer may be in a different language than the source (for example Hindi "
    "answering from an English document); judge meaning, and treat equivalent number "
    "formats (6,000 / \u20b96000 / \u091b\u0939 \u0939\u095b\u093e\u0930) as the same.\n"
    "The question may itself contain false or unsupported claims. Those are NOT claims made "
    "by the model, so ignore them; if the model correctly rejects or corrects a false premise "
    "using the document, that is faithful. Judge only what the model's answer itself asserts.\n\n"
    "Judge whether every claim in the model's answer is directly supported by the "
    "source document.\n\n"
    "Respond with ONLY a JSON object, no other text, in this exact form:\n"
    '{{"faithful": true | false, "reasoning": "<one sentence>"}}\n'
)


def _extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in judge response: {text!r}")
    return json.loads(match.group(0))


def _judge(prompt: str, model: str, api_key: str) -> dict:
    # reasoning_effort=None turns off "thinking" tokens, which otherwise share the same
    # max_tokens budget as the reply and can truncate short structured-JSON outputs.
    result = chat_completion(
        [{"role": "user", "content": prompt}], model, api_key, temperature=0, reasoning_effort=None
    )
    content = result["choices"][0]["message"]["content"]
    return _extract_json(content)


def judge_correctness(question: str, gold_answer: str, model_answer: str, model: str, api_key: str) -> dict:
    prompt = CORRECTNESS_JUDGE_PROMPT.format(
        question=question, gold_answer=gold_answer, model_answer=model_answer
    )
    return _judge(prompt, model, api_key)


def judge_faithfulness(document: str, question: str, model_answer: str, model: str, api_key: str) -> dict:
    prompt = FAITHFULNESS_JUDGE_PROMPT.format(
        document=document, question=question, model_answer=model_answer
    )
    return _judge(prompt, model, api_key)


def run_eval(gold_set: list, model: str, judge_model: str, api_key: str) -> list:
    results = []
    for i, item in enumerate(gold_set, 1):
        print(f"[{i}/{len(gold_set)}] {item['id']}...", file=sys.stderr)
        docs = item.get("documents") or [item["document"]]  # cross-document questions list several
        document = "\n\n".join(load_document(d) for d in docs)

        entry = {
            "id": item["id"],
            "document": item["document"],
            "type": item.get("type"),
            "tags": item.get("tags", []),
            "verified": bool(item.get("verified")),
            "question": item["question"],
            "gold_answer": item["answer"],
        }
        try:
            response = ask(item["question"], document, model, api_key)
            model_answer = response["choices"][0]["message"]["content"]
            entry["model_answer"] = model_answer

            correctness = judge_correctness(item["question"], item["answer"], model_answer, judge_model, api_key)
            entry["correctness_verdict"] = correctness.get("verdict")
            entry["correctness_reasoning"] = correctness.get("reasoning")

            faithfulness = judge_faithfulness(document, item["question"], model_answer, judge_model, api_key)
            entry["faithful"] = faithfulness.get("faithful")
            entry["faithfulness_reasoning"] = faithfulness.get("reasoning")
        except Exception as e:
            entry["error"] = str(e)

        results.append(entry)
    return results


def summarize(results: list) -> dict:
    total = len(results)
    errored = [r for r in results if "error" in r]
    scored = [r for r in results if "error" not in r]
    correct = sum(1 for r in scored if r["correctness_verdict"] == "correct")
    partial = sum(1 for r in scored if r["correctness_verdict"] == "partial")
    incorrect = sum(1 for r in scored if r["correctness_verdict"] == "incorrect")
    faithful = sum(1 for r in scored if r["faithful"] is True)
    unfaithful = sum(1 for r in scored if r["faithful"] is False)

    by_type = {}
    for r in scored:
        t = by_type.setdefault(r.get("type") or "unlabelled", {"n": 0, "correct": 0, "faithful": 0})
        t["n"] += 1
        t["correct"] += r["correctness_verdict"] == "correct"
        t["faithful"] += r["faithful"] is True

    by_tag = {}
    for r in scored:
        for tag in r.get("tags", []):
            t = by_tag.setdefault(tag, {"n": 0, "correct": 0, "faithful": 0})
            t["n"] += 1
            t["correct"] += r["correctness_verdict"] == "correct"
            t["faithful"] += r["faithful"] is True

    return {
        "total": total,
        "scored": len(scored),
        "errored": len(errored),
        "correct": correct,
        "partial": partial,
        "incorrect": incorrect,
        "accuracy": correct / len(scored) if scored else 0,
        "faithful": faithful,
        "unfaithful": unfaithful,
        "faithfulness_rate": faithful / len(scored) if scored else 0,
        "verified": sum(1 for r in results if r.get("verified")),
        "by_type": by_type,
        "by_tag": by_tag,
    }


def write_report(results: list, summary: dict, path: Path, split: str) -> None:
    n = summary["scored"]
    lines = [f"# Evaluation Report ({split} split)", ""]
    lines.append(f"- Questions: {summary['total']} (errored: {summary['errored']}); "
                 f"human-verified reference answers: {summary['verified']}/{summary['total']}")
    if summary["verified"] < summary["total"]:
        lines.append("- **Warning:** some reference answers are not human-verified, so a wrong reference "
                     "answer could be lowering (or flattering) these scores.")
    lines.append(f"- Correctness: {fmt_rate(summary['correct'], n)} "
                 f"[{summary['partial']} partial, {summary['incorrect']} incorrect]")
    lines.append(f"- Faithfulness: {fmt_rate(summary['faithful'], n)} "
                 f"[{summary['unfaithful']} unfaithful = possible hallucination]")
    lines.append("")
    lines.append("## By question type")
    lines.append("| Type | n | Correct | Faithful |")
    lines.append("|---|---|---|---|")
    for t, v in sorted(summary["by_type"].items()):
        lines.append(f"| {t} | {v['n']} | {fmt_rate(v['correct'], v['n'])} | {fmt_rate(v['faithful'], v['n'])} |")
    for tag, v in sorted(summary.get("by_tag", {}).items()):
        lines.append(f"| tag: {tag} | {v['n']} | {fmt_rate(v['correct'], v['n'])} | {fmt_rate(v['faithful'], v['n'])} |")
    lines.append("")
    lines.append("## Flagged for manual spot-check")
    lines.append(
        "Anything not judged both correct and faithful, plus any errors, is listed "
        "below for a human to review — the LLM judge can itself be wrong.\n"
    )

    flagged = [
        r for r in results
        if "error" in r or r.get("correctness_verdict") != "correct" or r.get("faithful") is not True
    ]
    if not flagged:
        lines.append("None — every answer was judged correct and faithful.")
    for r in flagged:
        lines.append(f"### {r['id']} ({r['document']}, {r.get('type')})")
        lines.append(f"**Q:** {r['question']}")
        if "error" in r:
            lines.append(f"**Error:** {r['error']}")
        else:
            lines.append(f"**Gold:** {r['gold_answer']}")
            lines.append(f"**Model:** {r['model_answer']}")
            lines.append(f"**Correctness:** {r['correctness_verdict']} — {r['correctness_reasoning']}")
            lines.append(f"**Faithful:** {r['faithful']} — {r['faithfulness_reasoning']}")
        lines.append("")

    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="Run the gold-set + LLM-judge evaluation over qa_script.py.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model under test (default: %(default)s)")
    parser.add_argument("--judge-model", default=DEFAULT_MODEL, help="Model used as judge (default: %(default)s)")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev",
                        help="Which gold split to run (default: dev; 'test' is logged to test_runs.log)")
    parser.add_argument("--lang", choices=["en", "hi"], default="en",
                        help="question language; hi = Hindi translations of the same gold questions over the English documents")
    parser.add_argument("--paired-hi", action="store_true",
                        help="(with --lang en) only questions that also have a Hindi translation, for a paired comparison")
    parser.add_argument("--types", help="comma-separated question types to include")
    parser.add_argument("--verified-only", action="store_true", help="only human-verified reference answers")
    args = parser.parse_args()

    api_key = os.environ.get("SARVAM_API_KEY")
    if not api_key:
        sys.exit("Set SARVAM_API_KEY in your environment.")

    gold_set = gold.load_gold(
        split=args.split,
        types=args.types.split(",") if args.types else None,
        verified_only=args.verified_only,
        lang=args.lang,
    )
    if args.paired_hi:
        hindi_ids = {q["id"] for q in gold.load_gold(split=args.split, lang="hi")}
        gold_set = [q for q in gold_set if q["id"] in hindi_ids]
    if not gold_set:
        sys.exit("No gold questions match those filters.")
    print(gold.verification_banner(gold_set), file=sys.stderr)
    if args.split in ("test", "all"):
        gold.log_test_run("evaluate.py", args.split, len(gold_set))

    results = run_eval(gold_set, args.model, args.judge_model, api_key)
    summary = summarize(results)

    RESULTS_DIR.mkdir(exist_ok=True)
    out, rep = results_path(args.split, args.lang), report_path(args.split, args.lang)
    out.write_text(json.dumps({"split": args.split, "lang": args.lang, "usage": dict(qa_script.USAGE), "summary": summary, "results": results}, indent=2, ensure_ascii=False))
    write_report(results, summary, rep, f"{args.split}, {args.lang}")

    n = summary["scored"]
    print(f"\n[{args.split}] Correctness:  {fmt_rate(summary['correct'], n)}")
    print(f"[{args.split}] Faithfulness: {fmt_rate(summary['faithful'], n)}")
    print(f"API usage: {qa_script.USAGE['calls']} calls, {qa_script.USAGE['prompt_tokens']:,} prompt + {qa_script.USAGE['completion_tokens']:,} completion tokens")
    print(f"Full results: {out.name}")
    print(f"Report (flagged items for manual spot-check): {rep.name}")


if __name__ == "__main__":
    main()
