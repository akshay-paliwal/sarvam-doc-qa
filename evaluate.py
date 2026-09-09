#!/usr/bin/env python3
"""Evaluation layer for qa_script.py.

Runs three checks over the gold-standard Q&A set (gold_qa.json):
  1. Gold-set comparison   — does the model's answer match the known-correct answer?
  2. LLM-as-judge          — is the model's answer faithful to the source document
                              (i.e. no hallucinated claims)?
  3. Manual spot-check     — anything not judged correct+faithful is written to
                              eval_report.md for a human to review.

Usage:
    export SARVAM_API_KEY=<your key>
    python evaluate.py
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

from qa_script import DEFAULT_MODEL, ask, chat_completion, load_document

GOLD_SET_PATH = Path(__file__).parent / "gold_qa.json"
RESULTS_PATH = Path(__file__).parent / "eval_results.json"
REPORT_PATH = Path(__file__).parent / "eval_report.md"

CORRECTNESS_JUDGE_PROMPT = (
    "You are grading a model's answer against a known-correct reference answer.\n\n"
    "Question: {question}\n"
    "Reference (gold) answer: {gold_answer}\n"
    "Model's answer: {model_answer}\n\n"
    "Judge whether the model's answer is factually consistent with the reference "
    "answer. It does not need to match wording, just the substance/facts, and it "
    "may include extra correct detail.\n\n"
    "Respond with ONLY a JSON object, no other text, in this exact form:\n"
    '{{"verdict": "correct" | "partial" | "incorrect", "reasoning": "<one sentence>"}}\n'
)

FAITHFULNESS_JUDGE_PROMPT = (
    "You are checking whether a model's answer is faithful to a source document, "
    "i.e. contains no claims that are not supported by the document (no hallucination).\n\n"
    "Source document:\n{document}\n\n"
    "Question: {question}\n"
    "Model's answer: {model_answer}\n\n"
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
        document = load_document(item["document"])

        entry = {
            "id": item["id"],
            "document": item["document"],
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
    return {
        "total": total,
        "errored": len(errored),
        "correct": correct,
        "partial": partial,
        "incorrect": incorrect,
        "accuracy": correct / len(scored) if scored else 0,
        "faithful": faithful,
        "unfaithful": unfaithful,
        "faithfulness_rate": faithful / len(scored) if scored else 0,
    }


def write_report(results: list, summary: dict, path: Path) -> None:
    lines = ["# Evaluation Report", ""]
    lines.append(f"- Total questions: {summary['total']} (errored: {summary['errored']})")
    lines.append(
        f"- Correctness: {summary['correct']} correct / {summary['partial']} partial / "
        f"{summary['incorrect']} incorrect  (accuracy: {summary['accuracy']:.0%})"
    )
    lines.append(
        f"- Faithfulness: {summary['faithful']} faithful / {summary['unfaithful']} unfaithful "
        f"(possible hallucination)  (faithfulness rate: {summary['faithfulness_rate']:.0%})"
    )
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
        lines.append(f"### {r['id']} ({r['document']})")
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
    args = parser.parse_args()

    api_key = os.environ.get("SARVAM_API_KEY")
    if not api_key:
        sys.exit("Set SARVAM_API_KEY in your environment.")

    gold_set = json.loads(GOLD_SET_PATH.read_text())

    results = run_eval(gold_set, args.model, args.judge_model, api_key)
    summary = summarize(results)

    RESULTS_PATH.write_text(json.dumps({"summary": summary, "results": results}, indent=2))
    write_report(results, summary, REPORT_PATH)

    print(f"\nAccuracy: {summary['correct']}/{len(results)} correct ({summary['accuracy']:.0%})")
    print(f"Faithfulness: {summary['faithful']}/{len(results)} faithful ({summary['faithfulness_rate']:.0%})")
    print(f"Full results: {RESULTS_PATH}")
    print(f"Report (flagged items for manual spot-check): {REPORT_PATH}")


if __name__ == "__main__":
    main()
