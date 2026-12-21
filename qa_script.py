#!/usr/bin/env python3
"""RAG-style Q&A over the documents/ corpus using Sarvam AI's chat completion API.

Two modes:
  1. Single-document mode (the original, still used by evaluate.py/test_hallucination.py):
     the whole named document is passed as context — no retrieval needed at this scale.
  2. Corpus mode (--corpus): retrieval.py embeds and chunks every document in documents/,
     and only the top-k most relevant chunks (across all documents) are passed as context.
     Use this when you don't know (or don't want to specify) which document has the answer.

Usage:
    export SARVAM_API_KEY=<your key>
    python qa_script.py pm_kisan "How much money do farmers get per year?"
    python qa_script.py --corpus "Which scheme provides free LPG connections?"
"""

import argparse
import os
import sys
from pathlib import Path

import requests

API_URL = "https://api.sarvam.ai/v1/chat/completions"
DEFAULT_MODEL = "sarvam-105b"

# Running tally of API usage in this process; eval scripts print and save it, because long-document
# runs (full document in the prompt, and again in the faithfulness judge) burn credits fast.
USAGE = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
DOCS_DIR = Path(__file__).parent / "documents"

SYSTEM_PROMPT = (
    "You are a knowledgeable assistant answering questions using only the document below. "
    "Read the whole document carefully before answering, and answer naturally and directly — "
    "the way you would if you had simply read and understood the material yourself. Do not "
    "preface answers with filler phrases like \"Based on the document\" or \"According to the "
    "document\". Reply in the language the question is written in. Never use outside knowledge, and never guess. If the document does not contain "
    "the answer, say so plainly (for example: \"That's not covered in this document.\") — and if "
    "the question assumes something the document contradicts, briefly correct it using what the "
    "document actually says.\n\n"
    "DOCUMENT:\n{document}"
)

CORPUS_SYSTEM_PROMPT = (
    "You are a knowledgeable assistant answering questions using only the excerpts below, "
    "retrieved from a corpus of government scheme documents and each labeled with its source. "
    "Read all excerpts carefully before answering. Begin your answer directly with the content "
    "itself — even when listing multiple schemes — never with a preamble sentence like \"Based "
    "on the excerpts...\" or \"According to the provided information...\". When you reference "
    "where something comes from, name the specific scheme "
    "rather than referring to \"the excerpts\" or \"the document\". Reply in the language the question is written in. Never use outside knowledge, "
    "and never guess. If the excerpts do not contain the answer, say so plainly (for example: "
    "\"That is not covered by what was retrieved.\") — and if the question assumes something the "
    "excerpts contradict, briefly correct it using what they actually say.\n\n"
    "EXCERPTS:\n{excerpts}"
)

EXCERPT_SYSTEM_PROMPT = (
    "You are a knowledgeable assistant answering questions using only the excerpts below, "
    "retrieved from a longer document. Read all excerpts carefully before answering. Begin "
    "your answer directly with the content itself — never with a preamble sentence like "
    "\"Based on the excerpts...\" or \"According to the provided information...\". Reply in the language the question is written in. Never use "
    "outside knowledge, and never guess. If the excerpts do not contain the answer, say so "
    "plainly (for example: \"That is not covered by what was retrieved.\") — and if the "
    "question assumes something the excerpts contradict, briefly correct it using what they "
    "actually say.\n\n"
    "EXCERPTS:\n{excerpts}"
)


def load_document(name: str) -> str:
    path = DOCS_DIR / (name if name.endswith(".txt") else f"{name}.txt")
    if not path.exists():
        available = sorted(p.stem for p in DOCS_DIR.glob("*.txt"))
        raise FileNotFoundError(f"No document '{name}'. Available: {', '.join(available)}")
    return path.read_text()


def chat_completion(
    messages: list,
    model: str,
    api_key: str,
    temperature: float = 0.2,
    reasoning_effort: str | None = "low",
    max_tokens: int = 4096,
) -> dict:
    headers = {
        "api-subscription-key": api_key,
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "reasoning_effort": reasoning_effort,
        "max_tokens": max_tokens,
    }
    resp = requests.post(API_URL, headers=headers, json=payload, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    u = data.get("usage") or {}
    USAGE["calls"] += 1
    USAGE["prompt_tokens"] += u.get("prompt_tokens") or 0
    USAGE["completion_tokens"] += u.get("completion_tokens") or 0
    return data


def ask(question: str, document: str, model: str, api_key: str) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(document=document)},
        {"role": "user", "content": question},
    ]
    # reasoning_effort=None: "thinking" tokens share the max_tokens budget with the
    # reply and add truncation risk (see README notes) without improving answer
    # quality on this kind of grounded, single-document Q&A.
    result = chat_completion(messages, model, api_key, reasoning_effort=None)
    choice = result["choices"][0]
    if choice["message"]["content"] is None:
        raise ValueError(
            f"Empty response content (finish_reason={choice.get('finish_reason')!r}) — "
            "likely truncated by max_tokens before the model finished 'thinking'."
        )
    choice["message"]["content"] = choice["message"]["content"].strip()
    return result


def corpus_excerpts(retrieved: list) -> str:
    """Format retrieved (Chunk, score) pairs as source-labelled excerpts for CORPUS_SYSTEM_PROMPT."""
    return "\n\n".join(f"[Source: {chunk.doc}]\n{chunk.text}" for chunk, _score in retrieved)


def ask_corpus(question: str, model: str, api_key: str, top_k: int = 4) -> dict:
    """Answer a question via retrieval across every document in documents/, rather than one
    named document. Returns (api_result, retrieved) so callers can inspect what was retrieved."""
    import retrieval  # lazy: avoids loading the embedding model for single-document mode

    chunks, embeddings = retrieval.build_index()
    retrieved = retrieval.retrieve(question, chunks, embeddings, top_k=top_k)

    messages = [
        {"role": "system", "content": CORPUS_SYSTEM_PROMPT.format(excerpts=corpus_excerpts(retrieved))},
        {"role": "user", "content": question},
    ]
    result = chat_completion(messages, model, api_key, reasoning_effort=None)
    choice = result["choices"][0]
    if choice["message"]["content"] is None:
        raise ValueError(
            f"Empty response content (finish_reason={choice.get('finish_reason')!r}) — "
            "likely truncated by max_tokens before the model finished 'thinking'."
        )
    choice["message"]["content"] = choice["message"]["content"].strip()
    return result, retrieved


def main():
    parser = argparse.ArgumentParser(description="Ask a question about the scheme document corpus via Sarvam AI.")
    parser.add_argument("document", nargs="?", help="Document name (omit this when using --corpus)")
    parser.add_argument("question", help="Question to ask")
    parser.add_argument("--corpus", action="store_true", help="Retrieve across the whole documents/ corpus instead of one named document")
    parser.add_argument("--top-k", type=int, default=4, help="Chunks to retrieve in --corpus mode (default: 4)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Sarvam model (default: {DEFAULT_MODEL})")
    args = parser.parse_args()

    api_key = os.environ.get("SARVAM_API_KEY")
    if not api_key:
        sys.exit("Set SARVAM_API_KEY in your environment.")

    if args.corpus:
        result, retrieved = ask_corpus(args.question, args.model, api_key, top_k=args.top_k)
        sources = ", ".join(sorted({chunk.doc for chunk, _score in retrieved}))
        print(f"[retrieved from: {sources}]\n", file=sys.stderr)
    else:
        if not args.document:
            sys.exit("Provide a document name, or pass --corpus to search the whole corpus.")
        try:
            document = load_document(args.document)
        except FileNotFoundError as e:
            sys.exit(str(e))
        result = ask(args.question, document, args.model, api_key)

    answer = result["choices"][0]["message"]["content"]
    print(answer)


if __name__ == "__main__":
    main()
