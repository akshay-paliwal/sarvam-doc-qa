#!/usr/bin/env python3
"""Turn a source PDF into a corpus text file under documents/.

Keeps the original PDF in corpus/documents_src/ (provenance) and writes documents/<name>.txt with
`[Page N]` markers so a retrieved chunk — and a gold-set evidence quote — can be traced back
to a page. Pages with almost no extractable text (scans, blank pages, pure images) are
dropped and reported; a PDF that is mostly empty is a scanned document and needs OCR, which
this tool deliberately does not attempt.

Usage:
    python -m corpus.ingest_pdf corpus/documents_src/some.pdf --name some_doc --source-url https://...
"""

import argparse
import re
import sys
from pathlib import Path

from pypdf import PdfReader

from docqa.paths import DOCS_DIR, ROOT
MIN_PAGE_CHARS = 50


def clean_page(text: str) -> str:
    text = text.replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def ingest(pdf_path: Path, name: str, source_url: str = "") -> dict:
    reader = PdfReader(str(pdf_path))
    parts, dropped = [], []
    for number, page in enumerate(reader.pages, 1):
        text = clean_page(page.extract_text() or "")
        if len(text) < MIN_PAGE_CHARS:
            dropped.append(number)
            continue
        parts.append(f"[Page {number}]\n{text}")

    if not parts or len(dropped) > 0.6 * len(reader.pages):
        sys.exit(f"{pdf_path.name}: {len(dropped)}/{len(reader.pages)} pages have no extractable text — "
                 "this looks like a scanned PDF and would need OCR.")

    header = f"SOURCE DOCUMENT: {pdf_path.name}" + (f" ({source_url})" if source_url else "")
    out = DOCS_DIR / f"{name}.txt"
    out.write_text(header + "\n\n" + "\n\n".join(parts) + "\n")
    return {"output": out, "pages": len(reader.pages), "kept": len(parts), "dropped": dropped,
            "chars": out.stat().st_size}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--name", required=True, help="corpus document name (becomes documents/<name>.txt)")
    parser.add_argument("--source-url", default="")
    args = parser.parse_args()
    r = ingest(args.pdf, args.name, args.source_url)
    print(f"wrote {r['output'].relative_to(ROOT)}: {r['kept']}/{r['pages']} pages kept, "
          f"{r['chars']:,} bytes; dropped pages: {r['dropped']}")


if __name__ == "__main__":
    main()
