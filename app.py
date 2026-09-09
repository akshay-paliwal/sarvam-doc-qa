#!/usr/bin/env python3
"""Minimal Flask web UI for qa_script.py — upload any text and ask questions about it.

The document text never leaves the browser except in the /ask request itself; there's
no server-side storage, so the client resends the full document with every question.

Usage:
    export SARVAM_API_KEY=<your key>    # or put it in a .env file, see .env.example
    python app.py
Then open http://127.0.0.1:5000
"""

import os
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from pypdf import PdfReader

from qa_script import DEFAULT_MODEL, SYSTEM_PROMPT, chat_completion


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

MAX_DOCUMENT_CHARS = 50_000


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
    if len(text) > MAX_DOCUMENT_CHARS:
        text = text[:MAX_DOCUMENT_CHARS]

    return jsonify(text=text)


@app.post("/ask")
def ask_endpoint():
    data = request.get_json(silent=True) or {}
    document = (data.get("document") or "").strip()
    question = (data.get("question") or "").strip()

    if not document:
        return jsonify(error="No document text provided."), 400
    if not question:
        return jsonify(error="No question provided."), 400
    if len(document) > MAX_DOCUMENT_CHARS:
        return jsonify(error=f"Document too long ({len(document)} chars, max {MAX_DOCUMENT_CHARS})."), 400

    api_key = os.environ.get("SARVAM_API_KEY")
    if not api_key:
        return jsonify(error="Server is missing SARVAM_API_KEY."), 500

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(document=document)},
        {"role": "user", "content": question},
    ]
    try:
        result = chat_completion(messages, DEFAULT_MODEL, api_key, reasoning_effort=None)
    except Exception as e:
        return jsonify(error=f"Sarvam API error: {e}"), 502

    answer = result["choices"][0]["message"]["content"]
    if answer is None:
        return jsonify(error="Empty response from model (truncated) — try rephrasing the question."), 502

    return jsonify(answer=answer)


if __name__ == "__main__":
    if not os.environ.get("SARVAM_API_KEY"):
        sys.exit("Set SARVAM_API_KEY in your environment before starting the server.")
    app.run(debug=True, port=5000)
