#!/usr/bin/env python3
"""Download and ingest the real-world documents listed in sources.json.

These documents are public government publications, but this repo does not redistribute them:
`corpus/documents_src/` and the derived `documents/*.txt` for them are git-ignored. Run this once after
cloning to rebuild the same corpus the gold set was written against. Each download is checked
against the SHA-256 recorded in sources.json, because gold-set evidence quotes are verbatim —
if a publisher silently updates a PDF, the gold answers could stop matching and you want to know.

Usage:
    python -m corpus.fetch_corpus                 # fetch anything missing, verify, ingest
    python -m corpus.fetch_corpus --allow-mismatch   # keep going if a checksum differs (then re-run `python -m evals.gold validate`)
"""

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

from corpus.ingest_pdf import ingest
from docqa.paths import DOCS_DIR, SOURCE_PDFS_DIR as SRC_DIR, SOURCES_JSON


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--allow-mismatch", action="store_true", help="continue when a checksum differs")
    args = parser.parse_args()

    SRC_DIR.mkdir(exist_ok=True)
    problems = 0
    for entry in json.loads(SOURCES_JSON.read_text()):
        pdf = SRC_DIR / entry["pdf"]
        txt = DOCS_DIR / f"{entry['name']}.txt"
        if txt.exists() and pdf.exists():
            print(f"ok       {entry['name']} (already present)")
            continue
        if not pdf.exists():
            print(f"fetching {entry['name']} ({entry['bytes']:,} bytes) from {entry['url']}")
            req = urllib.request.Request(entry["url"], headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                pdf.write_bytes(resp.read())
        if sha256_of(pdf) != entry["sha256"]:
            problems += 1
            print(f"CHECKSUM MISMATCH for {entry['pdf']}: the publisher may have updated the file, "
                  "so gold evidence quotes may no longer match. Run `python -m evals.gold validate`.", file=sys.stderr)
            if not args.allow_mismatch:
                sys.exit(1)
        r = ingest(pdf, entry["name"], entry["url"])
        print(f"ingested {entry['name']}: {r['kept']}/{r['pages']} pages")
    print("done" if not problems else f"done with {problems} checksum mismatch(es)")


if __name__ == "__main__":
    main()
