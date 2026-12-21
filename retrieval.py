#!/usr/bin/env python3
"""Chunking, embedding, and cosine-similarity retrieval over the documents/ corpus.

Sarvam AI does not currently offer an embeddings endpoint, so embeddings are computed locally
with sentence-transformers (default: intfloat/multilingual-e5-small) — a common hybrid pattern:
a local/open embedding model for retrieval, a hosted LLM for generation.

Chunking is structure-aware: documents that use numbered section headers ("1. Scheme",
"2. Objective", ...) are split at those headers, with a sliding-window fallback for oversized
sections or documents without that structure (which includes most of the PDF-derived ones).

The index is cached on disk *per document*. Each document is stored under the SHA-256 of its
text, together with its chunks and their embeddings. On every load, each document is re-hashed:
unchanged documents are reused, a changed or new document is re-chunked and re-embedded, and a
deleted document's chunks are dropped from the cache. Nothing else is recomputed. The cache is
also invalidated wholesale if the embedding model or the chunking rules change.
"""

import hashlib
import os
import pickle
import re
import threading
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
MAX_CHARS = 1500
OVERLAP = 150
CACHE_FORMAT = 2
# Bump when chunk_document's logic changes in a way the parameters above don't capture, so cached
# chunks made by the old logic are discarded instead of silently reused.
CHUNKER_VERSION = 1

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
    return ROOT / f".index_cache_{re.sub(r'[^A-Za-z0-9]+', '_', name)}.pkl"


@dataclass
class Chunk:
    doc: str  # document name without extension, e.g. "pm_kisan"
    text: str


def chunk_document(text: str, max_chars: int = MAX_CHARS, overlap: int = OVERLAP) -> list:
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


def _chunker_signature() -> str:
    return f"v{CHUNKER_VERSION}|{MAX_CHARS}|{OVERLAP}|{_SECTION_SPLIT.pattern}"


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _read_cache(cache_path: Path, model_name: str, signature: str) -> dict:
    """Per-document entries from disk ({name: {hash, chunks, embeddings}}), or {} if the file is
    missing, unreadable, or was written for a different model or chunking scheme."""
    if not cache_path.exists():
        return {}
    try:
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
    except Exception:
        return {}
    if (cached.get("format"), cached.get("model"), cached.get("chunker")) != (CACHE_FORMAT, model_name, signature):
        return {}
    return cached["docs"]


def _write_cache(cache_path: Path, model_name: str, signature: str, docs: dict) -> None:
    tmp = cache_path.with_suffix(".tmp")      # write-then-rename: a crash never leaves a half-written cache
    with open(tmp, "wb") as f:
        pickle.dump({"format": CACHE_FORMAT, "model": model_name, "chunker": signature, "docs": docs}, f)
    os.replace(tmp, cache_path)


_index_lock = threading.RLock()
_memory = {}     # (cache_path, model, chunker signature) -> {"docs": ..., "flat": ...}; skips disk reads per question


def update_index(docs_dir: Path = DOCS_DIR, cache_path: Path = None, use_cache: bool = True, model_name: str = None):
    """Bring the index in line with docs_dir, recomputing only what changed.

    Returns (chunks, embeddings, stats). stats lists the documents that were `reused`, `added`,
    `rebuilt` (content changed) or `removed` (file deleted), and how many chunks were embedded.
    With use_cache=False nothing is read from or written to the cache (everything is recomputed).
    """
    model_name = model_name or DEFAULT_MODEL
    cache_path = cache_path or cache_path_for(model_name)
    signature = _chunker_signature()
    mem_key = (str(cache_path), model_name, signature)

    with _index_lock:
        if not use_cache:
            cached = {}
        elif mem_key in _memory:
            cached = _memory[mem_key]["docs"]
        else:
            cached = _read_cache(cache_path, model_name, signature)

        docs = {}
        stats = {"reused": [], "added": [], "rebuilt": [], "removed": [], "chunks_embedded": 0}
        for path in sorted(docs_dir.glob("*.txt")):
            text = path.read_text()
            if not text.strip():
                continue
            digest = _hash_text(text)
            old = cached.get(path.stem)
            if old and old["hash"] == digest:
                docs[path.stem] = old
                stats["reused"].append(path.stem)
                continue
            chunk_texts = chunk_document(text)
            docs[path.stem] = {"hash": digest, "chunks": chunk_texts, "embeddings": embed_passages(chunk_texts, model_name)}
            stats["rebuilt" if old else "added"].append(path.stem)
            stats["chunks_embedded"] += len(chunk_texts)
        stats["removed"] = sorted(set(cached) - set(docs))

        if use_cache:
            changed = stats["added"] or stats["rebuilt"] or stats["removed"]
            if changed or not cache_path.exists():
                _write_cache(cache_path, model_name, signature, docs)

            flat_key = tuple((name, docs[name]["hash"]) for name in sorted(docs))
            mem = _memory.get(mem_key)
            if mem and mem["flat"][0] == flat_key:
                _memory[mem_key]["docs"] = docs
                return mem["flat"][1], mem["flat"][2], stats
        else:
            flat_key = None

        chunks = [Chunk(doc=name, text=t) for name in sorted(docs) for t in docs[name]["chunks"]]
        embeddings = np.vstack([docs[name]["embeddings"] for name in sorted(docs)]) if docs else np.zeros((0, 0), dtype=np.float32)
        if use_cache:
            _memory[mem_key] = {"docs": docs, "flat": (flat_key, chunks, embeddings)}
        return chunks, embeddings, stats


def build_index(docs_dir: Path = DOCS_DIR, cache_path: Path = None, use_cache: bool = True, model_name: str = None):
    """Returns (chunks: list[Chunk], embeddings: np.ndarray of shape (n_chunks, dim))."""
    chunks, embeddings, _stats = update_index(docs_dir, cache_path, use_cache, model_name)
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
