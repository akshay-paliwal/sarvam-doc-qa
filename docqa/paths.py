"""Every folder and data-file location in one place, so no module computes its own `Path(__file__)`."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# corpus
DOCS_DIR = ROOT / "corpus" / "documents"              # the .txt files the pipeline reads
SOURCE_PDFS_DIR = ROOT / "corpus" / "documents_src"   # downloaded PDFs (git-ignored)
SOURCES_JSON = ROOT / "corpus" / "sources.json"       # manifest: URL + SHA-256 of each fetched PDF

# evaluation data and outputs
GOLD_PATH = ROOT / "evals" / "gold_qa.json"
EDGE_CASES_PATH = ROOT / "evals" / "edge_cases.json"
RESULTS_DIR = ROOT / "results"
TEST_LOG = RESULTS_DIR / "test_runs.log"              # appended whenever the held-out test split is used

# parked Hindi work
GOLD_HI_PATH = ROOT / "hindi" / "gold_qa_hi.json"
EDGE_CASES_HI_PATH = ROOT / "hindi" / "edge_cases_hi.json"
TRANSLATIONS_CACHE = ROOT / "hindi" / "translations_cache.json"
