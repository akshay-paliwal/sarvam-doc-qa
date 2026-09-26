#!/usr/bin/env python3
"""Chunking, embedding, and cosine-similarity retrieval over the documents/ corpus.

Sarvam AI does not currently offer an embeddings endpoint, so embeddings are computed
locally with sentence-transformers (all-MiniLM-L6-v2, 384-dim) — a common hybrid pattern:
a local/open embedding model for retrieval, a hosted LLM for generation. Embeddings are
cached to disk and only recomputed when the corpus changes.

Chunking is structure-aware: these documents use numbered section headers ("1. Scheme",
"2. Objective", ...), so sections are used as the natural chunk boundary instead of an
arbitrary fixed-size window, with a sliding-window fallback for oversized sections or
documents without that structure.
"""

import hashlib
import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

DOCS_DIR = Path(__file__).parent / "documents"
CACHE_PATH = Path(__file__).parent / ".embeddings_cache.pkl"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

_SECTION_SPLIT = re.compile(r"\n(?=\d+\.\s+[A-Z])")

_model = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


@dataclass
class Chunk:
    doc: str  # document name without extension, e.g. "pm_kisan"
    text: str


def chunk_document(text: str, max_chars: int = 1500, overlap: int = 150) -> list:
    """Split on numbered section headers; sliding-window any section still too long."""
    sections = [s.strip() for s in _SECTION_SPLIT.split(text.strip()) if s.strip()]
    if not sections:
        sections = [text.strip()]

    chunks = []
    for section in sections:
        if len(section) <= max_chars:
            chunks.append(section)
            continue
        start = 0
        while start < len(section):
            end = start + max_chars
            chunks.append(section[start:end])
            start = end - overlap
    return chunks


def _corpus_fingerprint(doc_paths: list) -> str:
    """Hash of (filename, mtime, size) for every doc, to detect when the cache is stale."""
    parts = [f"{p.name}:{p.stat().st_mtime_ns}:{p.stat().st_size}" for p in sorted(doc_paths)]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def build_index(docs_dir: Path = DOCS_DIR, cache_path: Path = CACHE_PATH, use_cache: bool = True):
    """Returns (chunks: list[Chunk], embeddings: np.ndarray of shape (n_chunks, dim))."""
    doc_paths = sorted(docs_dir.glob("*.txt"))
    fingerprint = _corpus_fingerprint(doc_paths)

    if use_cache and cache_path.exists():
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        if cached.get("fingerprint") == fingerprint:
            return cached["chunks"], cached["embeddings"]

    chunks = []
    for path in doc_paths:
        text = path.read_text()
        for chunk_text in chunk_document(text):
            chunks.append(Chunk(doc=path.stem, text=chunk_text))

    model = get_model()
    embeddings = model.encode([c.text for c in chunks], normalize_embeddings=True)
    embeddings = np.asarray(embeddings, dtype=np.float32)

    if use_cache:
        with open(cache_path, "wb") as f:
            pickle.dump({"fingerprint": fingerprint, "chunks": chunks, "embeddings": embeddings}, f)

    return chunks, embeddings


def retrieve(query: str, chunks: list, embeddings: np.ndarray, top_k: int = 4) -> list:
    """Returns the top_k (Chunk, score) pairs most similar to the query, highest first."""
    model = get_model()
    query_vec = model.encode([query], normalize_embeddings=True)[0]
    # Embeddings are L2-normalized, so dot product == cosine similarity.
    scores = embeddings @ query_vec
    top_indices = np.argsort(-scores)[:top_k]
    return [(chunks[i], float(scores[i])) for i in top_indices]


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        sys.exit("Usage: python retrieval.py \"<query>\"")
    chunks, embeddings = build_index()
    print(f"Indexed {len(chunks)} chunks from {len(set(c.doc for c in chunks))} documents.\n")
    for chunk, score in retrieve(sys.argv[1], chunks, embeddings):
        print(f"[{score:.3f}] {chunk.doc}")
        print(f"  {chunk.text[:150]}...")
        print()
