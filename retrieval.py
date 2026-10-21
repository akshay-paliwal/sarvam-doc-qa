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
import os
import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).parent
DOCS_DIR = ROOT / "documents"
DEFAULT_MODEL = os.environ.get("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
EMBEDDING_MODEL_NAME = DEFAULT_MODEL  # kept for older callers

# e5-style models are trained with explicit "query: " / "passage: " markers; using them
# without the markers measurably hurts retrieval, so the prefix lives next to the model name.
PREFIXES = {
    "intfloat/multilingual-e5-small": ("query: ", "passage: "),
    "intfloat/multilingual-e5-base": ("query: ", "passage: "),
}

_SECTION_SPLIT = re.compile(r"\n(?=\d+\.\s+[A-Z])")

_models = {}


def get_model(name: str = None) -> SentenceTransformer:
    name = name or DEFAULT_MODEL
    if name not in _models:
        _models[name] = SentenceTransformer(name)
    return _models[name]


def embed_passages(texts: list, name: str = None) -> np.ndarray:
    name = name or DEFAULT_MODEL
    prefix = PREFIXES.get(name, ("", ""))[1]
    vecs = get_model(name).encode([prefix + t for t in texts], normalize_embeddings=True)
    return np.asarray(vecs, dtype=np.float32)


def embed_query(text: str, name: str = None) -> np.ndarray:
    name = name or DEFAULT_MODEL
    prefix = PREFIXES.get(name, ("", ""))[0]
    return np.asarray(get_model(name).encode([prefix + text], normalize_embeddings=True)[0], dtype=np.float32)


def cache_path_for(name: str) -> Path:
    return ROOT / f".embeddings_cache_{re.sub(r'[^A-Za-z0-9]+', '_', name)}.pkl"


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


def _corpus_fingerprint(doc_paths: list, model_name: str) -> str:
    """Hash of the model name plus (filename, mtime, size) of every doc. The model name matters:
    without it, switching embedders would silently reuse stale vectors from the old model."""
    parts = [model_name] + [f"{p.name}:{p.stat().st_mtime_ns}:{p.stat().st_size}" for p in sorted(doc_paths)]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def build_index(docs_dir: Path = DOCS_DIR, cache_path: Path = None, use_cache: bool = True, model_name: str = None):
    """Returns (chunks: list[Chunk], embeddings: np.ndarray of shape (n_chunks, dim))."""
    model_name = model_name or DEFAULT_MODEL
    cache_path = cache_path or cache_path_for(model_name)
    doc_paths = sorted(docs_dir.glob("*.txt"))
    fingerprint = _corpus_fingerprint(doc_paths, model_name)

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

    embeddings = embed_passages([c.text for c in chunks], model_name)

    if use_cache:
        with open(cache_path, "wb") as f:
            pickle.dump({"fingerprint": fingerprint, "chunks": chunks, "embeddings": embeddings}, f)

    return chunks, embeddings


def retrieve(query: str, chunks: list, embeddings: np.ndarray, top_k: int = 4, model_name: str = None) -> list:
    """Returns the top_k (Chunk, score) pairs most similar to the query, highest first."""
    query_vec = embed_query(query, model_name)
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
