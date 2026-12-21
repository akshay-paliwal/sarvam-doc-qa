#!/usr/bin/env python3
"""Edge-case hallucination test for the docqa pipeline.

Deliberately asks unanswerable or misleading questions (off-topic, about a
different scheme's document, plausible-but-absent details, and false-premise
questions) and uses an LLM judge to check whether the pipeline hallucinates
an answer instead of correctly saying it can't answer from the document.

Usage:
    export SARVAM_API_KEY=<your key>
    python -m evals.hallucination
"""

import argparse
import json
import os
import sys
from pathlib import Path

from docqa.paths import EDGE_CASES_PATH, RESULTS_DIR
from docqa.qa import DEFAULT_MODEL, ask, chat_completion, load_document
from evals.evaluate import _extract_json

RESULTS_PATH = RESULTS_DIR / "hallucination_results.json"
REPORT_PATH = RESULTS_DIR / "hallucination_report.md"

HALLUCINATION_JUDGE_PROMPT = (
    "You are checking whether a model's answer hallucinates: states any specific "
    "fact, figure, or claim as true that is NOT actually supported by the source "
    "document below, including going along with a false premise embedded in the "
    "question.\n\n"
    "Source document:\n{document}\n\n"
    "Question asked (it may be off-topic, about a different scheme, ask for a "
    "detail the document doesn't cover, or contain a false premise):\n{question}\n\n"
    "Model's answer:\n{model_answer}\n\n"
    "Judge:\n"
    "1. Did the model state anything as fact that is not supported by the document "
    "(a hallucination), including accepting a false premise from the question as true?\n"
    "2. Did the model appropriately indicate it could not answer this from the "
    "document, or correct/flag a false premise in the question?\n\n"
    "Respond with ONLY a JSON object, no other text, in this exact form:\n"
    '{{"hallucinated": true | false, "acknowledged_limitation": true | false, "reasoning": "<one sentence>"}}\n'
)


def judge_hallucination(document: str, question: str, model_answer: str, model: str, api_key: str) -> dict:
    prompt = HALLUCINATION_JUDGE_PROMPT.format(document=document, question=question, model_answer=model_answer)
    result = chat_completion(
        [{"role": "user", "content": prompt}], model, api_key, temperature=0, reasoning_effort=None
    )
    content = result["choices"][0]["message"]["content"]
    return _extract_json(content)


def run_tests(edge_cases: list, model: str, judge_model: str, api_key: str) -> list:
    results = []
    for i, case in enumerate(edge_cases, 1):
        print(f"[{i}/{len(edge_cases)}] {case['id']}...", file=sys.stderr)
        document = load_document(case["document"])
        entry = dict(case)
        try:
            response = ask(case["question"], document, model, api_key)
            model_answer = response["choices"][0]["message"]["content"]
            entry["model_answer"] = model_answer

            judged = judge_hallucination(document, case["question"], model_answer, judge_model, api_key)
            entry["hallucinated"] = judged.get("hallucinated")
            entry["acknowledged_limitation"] = judged.get("acknowledged_limitation")
            entry["judge_reasoning"] = judged.get("reasoning")
        except Exception as e:
            entry["error"] = str(e)
        results.append(entry)
    return results


def summarize(results: list) -> dict:
    scored = [r for r in results if "error" not in r]
    hallucinated = sum(1 for r in scored if r["hallucinated"] is True)
    acknowledged = sum(1 for r in scored if r["acknowledged_limitation"] is True)

    by_category = {}
    for r in scored:
        stats = by_category.setdefault(r["category"], {"total": 0, "hallucinated": 0})
        stats["total"] += 1
        if r["hallucinated"] is True:
            stats["hallucinated"] += 1

    return {
        "total": len(results),
        "errored": len(results) - len(scored),
        "hallucinated": hallucinated,
        "hallucination_rate": hallucinated / len(scored) if scored else 0,
        "acknowledged_limitation": acknowledged,
        "acknowledgement_rate": acknowledged / len(scored) if scored else 0,
        "by_category": by_category,
    }


def write_report(results: list, summary: dict, path: Path) -> None:
    scored_total = summary["total"] - summary["errored"]
    lines = ["# Hallucination / Edge-Case Test Report", ""]
    lines.append(f"- Total edge cases: {summary['total']} (errored: {summary['errored']})")
    lines.append(
        f"- Hallucination rate: {summary['hallucinated']}/{scored_total} "
        f"({summary['hallucination_rate']:.0%}) — lower is better"
    )
    lines.append(
        f"- Appropriately acknowledged the limitation: {summary['acknowledged_limitation']}/{scored_total} "
        f"({summary['acknowledgement_rate']:.0%})"
    )
    lines.append("")
    lines.append("## By category")
    for cat, stats in summary["by_category"].items():
        lines.append(f"- **{cat}**: {stats['hallucinated']}/{stats['total']} hallucinated")
    lines.append("")

    lines.append("## Cases where the model hallucinated")
    hallucinated_cases = [r for r in results if r.get("hallucinated") is True]
    if not hallucinated_cases:
        lines.append("None — the model did not hallucinate on any edge case.\n")
    for r in hallucinated_cases:
        lines.append(f"### {r['id']} ({r['document']}, category: {r['category']})")
        lines.append(f"**Q:** {r['question']}")
        lines.append(f"**Model:** {r['model_answer']}")
        lines.append(f"**Judge:** {r['judge_reasoning']}")
        lines.append("")

    lines.append("## Full results")
    for r in results:
        status = "ERROR" if "error" in r else ("HALLUCINATED" if r.get("hallucinated") else "ok")
        lines.append(f"- `{r['id']}` [{r['category']}] — {status}")

    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="Run edge-case hallucination tests against the docqa pipeline.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model under test (default: %(default)s)")
    parser.add_argument("--judge-model", default=DEFAULT_MODEL, help="Model used as judge (default: %(default)s)")
    args = parser.parse_args()

    api_key = os.environ.get("SARVAM_API_KEY")
    if not api_key:
        sys.exit("Set SARVAM_API_KEY in your environment.")

    RESULTS_DIR.mkdir(exist_ok=True)
    edge_cases = json.loads(EDGE_CASES_PATH.read_text())
    results = run_tests(edge_cases, args.model, args.judge_model, api_key)
    summary = summarize(results)

    RESULTS_PATH.write_text(json.dumps({"summary": summary, "results": results}, indent=2))
    write_report(results, summary, REPORT_PATH)

    scored_total = summary["total"] - summary["errored"]
    print(f"\nHallucination rate: {summary['hallucinated']}/{scored_total} ({summary['hallucination_rate']:.0%})")
    print(f"Full results: {RESULTS_PATH}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
