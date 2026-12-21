#!/usr/bin/env python3
"""Gold-set loading, validation, dev/test splitting, and human-verification workflow.

Why this exists: a wrong reference answer silently corrupts every score computed against it,
and tuning prompts/chunking on the same questions you report on inflates the numbers. So:

  * Every question carries `evidence` — verbatim quote(s) from the source document. `validate`
    checks mechanically that each quote really appears in the document, which catches a large
    share of wrong or hallucinated reference answers (especially if an LLM drafted them).
    It does NOT replace human review: a quote can exist and still not support the answer.
  * `verified` stays false until a human has checked question + answer + evidence together
    (`review` writes a sheet to make that fast; `verify` records who and when).
  * `split` is dev or test, stratified by (document, type) and frozen once assigned, so adding
    questions later never moves an existing one. Tune on dev; report numbers from test.
  * Running on the test split is appended to test_runs.log, so repeated peeking is visible.

Usage:
    python -m evals.gold validate              # schema + evidence-quote checks + split coverage
    python -m evals.gold split                 # assign dev/test to any question without a split
    python -m evals.gold review [--split test] # write gold_review.md for hand verification
    python -m evals.gold verify --ids a,b --by NAME
    python -m evals.gold stats
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import unicodedata
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path

from docqa.paths import DOCS_DIR, GOLD_HI_PATH, GOLD_PATH, RESULTS_DIR, ROOT, TEST_LOG

REVIEW_PATH = RESULTS_DIR / "gold_review.md"
REVIEW_HI_PATH = RESULTS_DIR / "gold_review_hi.md"

TYPES = ("single_fact", "numeric", "multi_hop", "absent", "false_premise")
SPLITS = ("dev", "test")
DEV_PERCENT = 35  # share of questions assigned to dev; the rest are held-out test


def _normalize(text: str) -> str:
    """Collapse whitespace and unify quote/dash variants so hard-wrapped lines and curly
    quotes don't cause false 'quote not found' errors. Content is otherwise unchanged."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip()


def load_all(path: Path = GOLD_PATH) -> list:
    return json.loads(Path(path).read_text())


def load_gold(split=None, types=None, verified_only=False, lang="en", path: Path = GOLD_PATH) -> list:
    """Load gold questions, optionally filtered. split='all' or None means no split filter."""
    items = load_all(path)
    if lang == "hi":
        # Hindi questions reuse the English item's answer, evidence, type and split, so every
        # Hindi/English pair is the same question in the same split (needed for paired tests).
        hindi = {r["id"]: r for r in json.loads(GOLD_HI_PATH.read_text())} if GOLD_HI_PATH.exists() else {}
        items = [
            {**q, "lang": "hi", "question": hindi[q["id"]]["question"], "source_question": q["question"],
             "translation": hindi[q["id"]]["translation"]}
            for q in items if q.get("lang", "en") == "en" and q["id"] in hindi
        ]
    elif lang:
        items = [q for q in items if q.get("lang", "en") == lang]
    if split and split != "all":
        items = [q for q in items if q.get("split") == split]
    if types:
        items = [q for q in items if q.get("type") in set(types)]
    if verified_only:
        items = [q for q in items if q.get("verified")]
    return items


def _hash_key(question_id: str) -> int:
    return int(hashlib.sha256(question_id.encode()).hexdigest()[:8], 16)


def validate(items: list, docs_dir: Path = DOCS_DIR) -> list:
    problems = []
    seen = set()
    doc_cache = {}

    def doc_text(name):
        if name not in doc_cache:
            p = docs_dir / f"{name}.txt"
            doc_cache[name] = _normalize(p.read_text()) if p.exists() else None
        return doc_cache[name]

    for q in items:
        qid = q.get("id", "<missing id>")
        if qid in seen:
            problems.append(f"{qid}: duplicate id")
        seen.add(qid)
        for field in ("id", "document", "question", "answer", "type"):
            if not q.get(field):
                problems.append(f"{qid}: missing '{field}'")
        if q.get("type") not in TYPES:
            problems.append(f"{qid}: type {q.get('type')!r} not in {TYPES}")
        if q.get("split") not in SPLITS:
            problems.append(f"{qid}: split {q.get('split')!r} not in {SPLITS} (run `python -m evals.gold split`)")
        for d in q.get("documents") or [q.get("document", "")]:
            if doc_text(d) is None:
                problems.append(f"{qid}: document {d!r} not found in {docs_dir}")

        evidence = q.get("evidence", [])
        if q.get("type") == "absent":
            if evidence:
                problems.append(f"{qid}: type 'absent' should have no evidence (nothing supports an answer)")
        elif not evidence:
            problems.append(f"{qid}: needs at least one evidence quote")
        for ev in evidence:
            text = doc_text(ev.get("document", ""))
            if text is None:
                problems.append(f"{qid}: evidence document {ev.get('document')!r} not found")
            elif _normalize(ev.get("quote", "")) not in text:
                problems.append(f"{qid}: evidence quote not found verbatim in {ev['document']}: {ev.get('quote', '')[:70]!r}")
        if q.get("verified") and not (q.get("verified_by") and q.get("verified_on")):
            problems.append(f"{qid}: verified=true needs verified_by and verified_on")
    return problems


def evidence_covered(evidence: list, chunk_texts: list) -> tuple:
    """How many of a question's verbatim evidence quotes appear whole inside some chunk?
    A quote split across two chunks counts as not covered — the model would see only half."""
    haystack = [_normalize(t) for t in chunk_texts]
    covered = sum(1 for ev in evidence if any(_normalize(ev["quote"]) in h for h in haystack))
    return covered, len(evidence)


def relevant_chunk_indices(evidence: list, chunk_docs: list, normalized_chunks: list) -> set:
    """Indices of the chunks that are relevant to a question: those that contain at least one of its
    evidence quotes whole, and come from that quote's document. `normalized_chunks` are chunk texts
    already passed through _normalize (do that once per run, not once per question). Relevance is
    defined by the quote text, not by chunk ids, so it stays comparable when the chunker changes.
    A quote split across two chunks is contained whole in neither, so it makes no chunk relevant."""
    quotes = [(ev.get("document"), _normalize(ev["quote"])) for ev in evidence]
    return {
        i for i, (doc, text) in enumerate(zip(chunk_docs, normalized_chunks))
        if any(doc == d and q in text for d, q in quotes)
    }


def assign_splits(items: list) -> int:
    """Give every question without a split a dev/test label, stratified by (document, type)
    so neither split is missing a document or question type. Existing assignments are never
    changed, so adding questions later cannot silently move one from test into dev. New items
    within a stratum are visited in hash order (not id order) so which question lands in dev
    is arbitrary rather than 'always the first one listed'."""
    strata = {}
    for q in items:
        strata.setdefault((q.get("document"), q.get("type")), []).append(q)
    changed = 0
    for group in strata.values():
        assigned = [q for q in group if q.get("split") in SPLITS]
        dev_count = sum(1 for q in assigned if q["split"] == "dev")
        total = len(assigned)
        for q in sorted((q for q in group if q.get("split") not in SPLITS), key=lambda q: _hash_key(q["id"])):
            target_dev = round(DEV_PERCENT / 100 * (total + 1))
            q["split"] = "dev" if dev_count < target_dev else "test"
            dev_count += q["split"] == "dev"
            total += 1
            changed += 1
    return changed


def log_test_run(script: str, split: str, n: int) -> None:
    """Append an auditable line whenever the held-out test split is used."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT, timeout=5
        ).stdout.strip() or "unknown"
    except Exception:
        commit = "unknown"
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(TEST_LOG, "a") as f:
        f.write(f"{stamp}\t{script}\tsplit={split}\tn={n}\tcommit={commit}\n")


def verification_banner(items: list) -> str:
    n_ver = sum(1 for q in items if q.get("verified"))
    note = "" if n_ver == len(items) else "  <-- unverified reference answers can silently corrupt scores"
    return f"human-verified gold answers: {n_ver}/{len(items)}{note}"


def _write_review(items: list, path: Path) -> None:
    lines = ["# Gold-set review sheet", "",
             "For each item check three things together: (1) the question is clear and answerable from the",
             "document, (2) the reference answer is correct **and complete**, (3) the evidence quote",
             "actually supports the answer. Then record it with `python -m evals.gold verify --ids ... --by YOU`.", ""]
    for q in items:
        mark = "x" if q.get("verified") else " "
        lines.append(f"## [{mark}] `{q['id']}` — {q['document']} · {q['type']} · {q.get('split', '?')}")
        lines.append(f"**Q:** {q['question']}")
        lines.append(f"**Reference answer:** {q['answer']}")
        if q.get("evidence"):
            for ev in q["evidence"]:
                lines.append(f"> {ev['quote']}  \n> *({ev['document']})*")
        else:
            lines.append("*(no evidence — absent-answer question: confirm the document really does not say this)*")
        lines.append("")
    path.write_text("\n".join(lines))


def _print_stats(items: list) -> None:
    print(f"{len(items)} questions")
    for label, key in (("by type", "type"), ("by split", "split"), ("by document", "document")):
        print(f"  {label}: {dict(sorted(Counter(q.get(key) for q in items).items()))}")
    cells = Counter((q.get("split"), q.get("type")) for q in items)
    print("  split x type:", {f"{s}/{t}": n for (s, t), n in sorted(cells.items(), key=str)})
    print("  " + verification_banner(items))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate")
    sub.add_parser("split")
    sub.add_parser("stats")
    rv = sub.add_parser("review")
    rv.add_argument("--split", choices=["dev", "test", "all"], default="all")
    rv.add_argument("--unverified-only", action="store_true")
    rh = sub.add_parser("review-hi", help="sheet for a native Hindi speaker: flagged translations + a random sample of the rest")
    rh.add_argument("--sample", type=int, default=12)
    vf = sub.add_parser("verify")
    vf.add_argument("--ids", required=True, help="comma-separated question ids")
    vf.add_argument("--by", required=True)
    args = parser.parse_args()

    items = load_all()

    if args.cmd == "validate":
        problems = validate(items)
        _print_stats(items)
        for p in problems:
            print("  PROBLEM:", p)
        sys.exit(1 if problems else 0)
    elif args.cmd == "split":
        n = assign_splits(items)
        GOLD_PATH.write_text(json.dumps(items, indent=2, ensure_ascii=False) + "\n")
        print(f"assigned split to {n} question(s)")
        _print_stats(items)
    elif args.cmd == "stats":
        _print_stats(items)
    elif args.cmd == "review":
        chosen = [q for q in items if args.split == "all" or q.get("split") == args.split]
        if args.unverified_only:
            chosen = [q for q in chosen if not q.get("verified")]
        _write_review(chosen, REVIEW_PATH)
        print(f"wrote {REVIEW_PATH.name} with {len(chosen)} item(s)")
    elif args.cmd == "review-hi":
        import random
        hindi = json.loads(GOLD_HI_PATH.read_text())
        flagged = [r for r in hindi if r["translation"]["needs_review"]]
        rest = [r for r in hindi if not r["translation"]["needs_review"]]
        sample = random.Random(0).sample(rest, min(args.sample, len(rest)))
        lines = ["# Hindi translation review sheet", "",
                 "Please read each Hindi question and say whether it asks *the same thing* as the English one",
                 "(same numbers, same named scheme/Act, same scope) and reads as natural Hindi. The back-translation",
                 "is machine-made and can itself be wrong, so trust your own reading. If an alternative is better,",
                 "say which. The first section is flagged by automatic checks; the second is a random sample of",
                 "unflagged ones, because the checks miss things.", ""]
        for title, rows in (("Flagged by automatic checks", flagged), ("Random sample of unflagged", sample)):
            lines.append(f"## {title} ({len(rows)})")
            for r in rows:
                t = r["translation"]
                lines += ["", f"### `{r['id']}`  (model: {t['model']}, back-translation similarity {t['bt_similarity']})",
                          f"- EN: {r['source_question']}", f"- HI: {r['question']}", f"- back-translation: {t['back_translation']}"]
                for m, alt in t.get("alternatives", {}).items():
                    lines.append(f"- alternative ({m}): {alt}")
                if t["acronyms_lost"] or t["numbers_missing"]:
                    lines.append(f"- check failed: acronyms {t['acronyms_lost']}, numbers {t['numbers_missing']}")
            lines.append("")
        REVIEW_HI_PATH.write_text("\n".join(lines))
        print(f"wrote {REVIEW_HI_PATH.name}: {len(flagged)} flagged + {len(sample)} sampled of {len(hindi)} translated")
    elif args.cmd == "verify":
        wanted = {i.strip() for i in args.ids.split(",") if i.strip()}
        known = {q["id"] for q in items}
        if wanted - known:
            sys.exit(f"unknown ids: {sorted(wanted - known)}")
        for q in items:
            if q["id"] in wanted:
                q.update(verified=True, verified_by=args.by, verified_on=date.today().isoformat())
        GOLD_PATH.write_text(json.dumps(items, indent=2, ensure_ascii=False) + "\n")
        print(f"marked {len(wanted)} question(s) verified by {args.by}")


if __name__ == "__main__":
    main()
