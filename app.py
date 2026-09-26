#!/usr/bin/env python3
"""Minimal Flask web UI for qa_script.py — upload any text and ask questions about it.

There's no server-side *conversation* state: the client resends the full document, and the
running conversation history, with every question, so the backend stays a stateless /ask
endpoint while the model still gets multi-turn context. The one exception is a small,
bounded in-memory cache of chunk embeddings (below) — a performance cache, not conversation
memory: it's keyed by the document's own content hash, evicted on an LRU basis, and lost on
restart, so it never changes what the endpoint returns, only how fast.

Documents at or under RETRIEVAL_THRESHOLD_CHARS are still handled the original way (the
whole document as context, single system_prompt). Longer documents automatically switch to
retrieval mode: chunked (by qa_script/retrieval.py's structure-aware chunker), embedded
locally, and only the top-k most relevant chunks for each specific question are sent as
context — the same real retrieval qa_script.py's --corpus mode uses, but scoped to one
ad-hoc uploaded document instead of the fixed documents/ corpus. The retrieved chunks (and
their similarity scores) are returned alongside the answer so the UI can show exactly what
the model was given.

Usage:
    export SARVAM_API_KEY=<your key>    # or put it in a .env file, see .env.example
    python app.py
Then open http://127.0.0.1:5000
"""

import hashlib
import os
import sys
from collections import OrderedDict
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from pypdf import PdfReader

import retrieval
from qa_script import DEFAULT_MODEL, EXCERPT_SYSTEM_PROMPT, SYSTEM_PROMPT, chat_completion


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


_load_dotenv(Path(__file__).parent / ".env")

app = Flask(__name__)

MAX_DOCUMENT_CHARS = 400_000  # ~70k words; retrieval mode handles this via chunking, not
# by stuffing it all into one request — this cap exists only to bound local embedding time
# for one enormous upload, not because the model has to see it all at once.
MAX_HISTORY_MESSAGES = 12  # last 6 Q&A pairs, to bound context size/cost
RETRIEVAL_THRESHOLD_CHARS = 4000  # ~700-800 words; above this, switch to chunked retrieval
RETRIEVAL_TOP_K = 5

_chunk_cache = OrderedDict()  # sha256(document text) -> (chunks, embeddings); LRU-evicted
_CHUNK_CACHE_MAX = 20


def _get_chunks_and_embeddings(document: str):
    key = hashlib.sha256(document.encode()).hexdigest()
    if key in _chunk_cache:
        _chunk_cache.move_to_end(key)
        return _chunk_cache[key]

    chunk_texts = retrieval.chunk_document(document)
    chunks = [retrieval.Chunk(doc="uploaded", text=t) for t in chunk_texts]
    embeddings = retrieval.get_model().encode([c.text for c in chunks], normalize_embeddings=True)

    _chunk_cache[key] = (chunks, embeddings)
    _chunk_cache.move_to_end(key)
    if len(_chunk_cache) > _CHUNK_CACHE_MAX:
        _chunk_cache.popitem(last=False)
    return chunks, embeddings


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/extract")
def extract_endpoint():
    file = request.files.get("file")
    if file is None or not file.filename:
        return jsonify(error="No file uploaded."), 400

    try:
        reader = PdfReader(file.stream)
        text = "\n\n".join(page.extract_text() or "" for page in reader.pages).strip()
    except Exception as e:
        return jsonify(error=f"Could not read PDF: {e}"), 400

    if not text:
        return jsonify(error="No extractable text found in this PDF (it may be scanned/image-only)."), 400

    original_length = len(text)
    truncated = original_length > MAX_DOCUMENT_CHARS
    if truncated:
        text = text[:MAX_DOCUMENT_CHARS]

    return jsonify(text=text, truncated=truncated, original_length=original_length, limit=MAX_DOCUMENT_CHARS)


@app.post("/ask")
def ask_endpoint():
    data = request.get_json(silent=True) or {}
    document = (data.get("document") or "").strip()
    question = (data.get("question") or "").strip()
    history = data.get("history") or []

    if not document:
        return jsonify(error="No document text provided."), 400
    if not question:
        return jsonify(error="No question provided."), 400
    if len(document) > MAX_DOCUMENT_CHARS:
        return jsonify(error=f"Document too long ({len(document)} chars, max {MAX_DOCUMENT_CHARS})."), 400

    api_key = os.environ.get("SARVAM_API_KEY")
    if not api_key:
        return jsonify(error="Server is missing SARVAM_API_KEY."), 500

    # The client resends prior turns so the model has conversation context (e.g. "the
    # answer you gave earlier") — the server still stores nothing between requests.
    prior_turns = [
        {"role": turn["role"], "content": turn["content"]}
        for turn in history
        if isinstance(turn, dict) and turn.get("role") in ("user", "assistant") and turn.get("content")
    ][-MAX_HISTORY_MESSAGES:]

    retrieval_info = None
    if len(document) > RETRIEVAL_THRESHOLD_CHARS:
        chunks, embeddings = _get_chunks_and_embeddings(document)
        top_k = min(RETRIEVAL_TOP_K, len(chunks))
        retrieved = retrieval.retrieve(question, chunks, embeddings, top_k=top_k)
        excerpts = "\n\n".join(f"[Excerpt {i + 1}]\n{chunk.text}" for i, (chunk, _score) in enumerate(retrieved))
        system_content = EXCERPT_SYSTEM_PROMPT.format(excerpts=excerpts)
        retrieval_info = {
            "total_chunks": len(chunks),
            "top_k": top_k,
            "chunks": [{"text": chunk.text, "score": round(float(score), 3)} for chunk, score in retrieved],
        }
    else:
        system_content = SYSTEM_PROMPT.format(document=document)

    messages = [
        {"role": "system", "content": system_content},
        *prior_turns,
        {"role": "user", "content": question},
    ]
    try:
        result = chat_completion(messages, DEFAULT_MODEL, api_key, reasoning_effort=None)
    except Exception as e:
        return jsonify(error=f"Sarvam API error: {e}"), 502

    answer = result["choices"][0]["message"]["content"]
    if answer is None:
        return jsonify(error="Empty response from model (truncated) — try rephrasing the question."), 502

    response = {"answer": answer.strip()}
    if retrieval_info is not None:
        response["retrieval"] = retrieval_info
    return jsonify(**response)


if __name__ == "__main__":
    if not os.environ.get("SARVAM_API_KEY"):
        sys.exit("Set SARVAM_API_KEY in your environment before starting the server.")
    app.run(debug=True, port=5000)
