#!/usr/bin/env python3
"""Judge-reliability check: do two judge models from the same family agree with each other?

Every report in this project has carried the same caveat: "the LLM judge can itself be
wrong." That was always true but never actually measured. This script measures it: it
re-judges the same stored model answers from the latest evaluate.py run — same answers,
so any disagreement is judge variance, not answer variance — using Sarvam's two available
models (sarvam-105b and sarvam-105b-conversations, same family so not truly independent) as judges, and reports how
often they agree on correctness and faithfulness verdicts.

Usage:
    export SARVAM_API_KEY=<your key>
    python -m evals.evaluate              # first, to produce results/eval_results_dev.json
    python -m evals.judge_reliability
"""

import argparse
import json
import os
import sys
from pathlib import Path

from docqa.paths import RESULTS_DIR
from docqa.qa import load_document
from evals.evaluate import judge_correctness, judge_faithfulness

EVAL_RESULTS_PATH = RESULTS_DIR / "eval_results_dev.json"  # override with --results
RESULTS_PATH = RESULTS_DIR / "judge_reliability_results.json"
REPORT_PATH = RESULTS_DIR / "judge_reliability_report.md"

JUDGE_MODELS = ["sarvam-105b", "sarvam-105b-conversations"]


def run(api_key: str) -> list:
    if not EVAL_RESULTS_PATH.exists():
        sys.exit(f"{EVAL_RESULTS_PATH} not found — run `python -m evals.evaluate` first.")
    data = json.loads(EVAL_RESULTS_PATH.read_text())
    scored = [r for r in data["results"] if "model_answer" in r]

    rows = []
    for i, r in enumerate(scored, 1):
        print(f"[{i}/{len(scored)}] {r['id']}...", file=sys.stderr)
        document = load_document(r["document"])
        verdicts = {}
        for judge_model in JUDGE_MODELS:
            correctness = judge_correctness(r["question"], r["gold_answer"], r["model_answer"], judge_model, api_key)
            faithfulness = judge_faithfulness(document, r["question"], r["model_answer"], judge_model, api_key)
            verdicts[judge_model] = {
                "correctness": correctness.get("verdict"),
                "correctness_reasoning": correctness.get("reasoning"),
                "faithful": faithfulness.get("faithful"),
                "faithfulness_reasoning": faithfulness.get("reasoning"),
            }
        rows.append({
            "id": r["id"],
            "document": r["document"],
            "question": r["question"],
            "model_answer": r["model_answer"],
            "verdicts": verdicts,
        })
    return rows


def summarize(rows: list) -> dict:
    n = len(rows)
    m1, m2 = JUDGE_MODELS
    correctness_agree = sum(1 for r in rows if r["verdicts"][m1]["correctness"] == r["verdicts"][m2]["correctness"])
    faithful_agree = sum(1 for r in rows if r["verdicts"][m1]["faithful"] == r["verdicts"][m2]["faithful"])
    return {
        "total": n,
        "judge_models": JUDGE_MODELS,
        "correctness_agreement": correctness_agree,
        "correctness_agreement_rate": correctness_agree / n if n else 0,
        "faithfulness_agreement": faithful_agree,
        "faithfulness_agreement_rate": faithful_agree / n if n else 0,
    }


def write_report(rows: list, summary: dict, path: Path) -> None:
    m1, m2 = JUDGE_MODELS
    lines = ["# Judge Reliability Report", ""]
    lines.append(f"Comparing `{m1}` vs `{m2}` as judges (same model family) over the same {summary['total']} stored answers.\n")
    lines.append(
        f"- Correctness verdict agreement: {summary['correctness_agreement']}/{summary['total']} "
        f"({summary['correctness_agreement_rate']:.0%})"
    )
    lines.append(
        f"- Faithfulness verdict agreement: {summary['faithfulness_agreement']}/{summary['total']} "
        f"({summary['faithfulness_agreement_rate']:.0%})"
    )
    lines.append("")
    lines.append("## Disagreements")
    disagreements = [
        r for r in rows
        if r["verdicts"][m1]["correctness"] != r["verdicts"][m2]["correctness"]
        or r["verdicts"][m1]["faithful"] != r["verdicts"][m2]["faithful"]
    ]
    if not disagreements:
        lines.append("None — both judges agreed on every question.")
    for r in disagreements:
        lines.append(f"### {r['id']} ({r['document']})")
        lines.append(f"**Q:** {r['question']}")
        lines.append(f"**Model answer:** {r['model_answer']}")
        for judge_model in JUDGE_MODELS:
            v = r["verdicts"][judge_model]
            lines.append(
                f"- **{judge_model}**: correctness={v['correctness']} ({v['correctness_reasoning']}); "
                f"faithful={v['faithful']} ({v['faithfulness_reasoning']})"
            )
        lines.append("")

    path.write_text("\n".join(lines))


def main():
    global EVAL_RESULTS_PATH
    parser = argparse.ArgumentParser(description="Cross-model judge agreement over stored evaluate.py answers.")
    parser.add_argument("--results", default=str(EVAL_RESULTS_PATH),
                        help="evaluate.py results file to re-judge (default: %(default)s)")
    EVAL_RESULTS_PATH = Path(parser.parse_args().results)
    api_key = os.environ.get("SARVAM_API_KEY")
    if not api_key:
        sys.exit("Set SARVAM_API_KEY in your environment.")

    RESULTS_DIR.mkdir(exist_ok=True)
    rows = run(api_key)
    summary = summarize(rows)

    RESULTS_PATH.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    write_report(rows, summary, REPORT_PATH)

    print(f"\nCorrectness agreement: {summary['correctness_agreement']}/{summary['total']} ({summary['correctness_agreement_rate']:.0%})")
    print(f"Faithfulness agreement: {summary['faithfulness_agreement']}/{summary['total']} ({summary['faithfulness_agreement_rate']:.0%})")
    print(f"Full results: {RESULTS_PATH}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
