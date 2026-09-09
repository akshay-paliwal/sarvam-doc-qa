#!/usr/bin/env python3
"""Minimal RAG-style Q&A over a single document using Sarvam AI's chat completion API.

Usage:
    export SARVAM_API_KEY=<your key>
    python qa_script.py pm_kisan "How much money do farmers get per year?"
"""

import argparse
import os
import sys
from pathlib import Path

import requests

API_URL = "https://api.sarvam.ai/v1/chat/completions"
DEFAULT_MODEL = "sarvam-105b"
DOCS_DIR = Path(__file__).parent

SYSTEM_PROMPT = (
    "You are a knowledgeable assistant answering questions using only the document below. "
    "Read the whole document carefully before answering, and answer naturally and directly — "
    "the way you would if you had simply read and understood the material yourself. Do not "
    "preface answers with filler phrases like \"Based on the document\" or \"According to the "
    "document\". Never use outside knowledge, and never guess. If the document does not contain "
    "the answer, say so plainly (for example: \"That's not covered in this document.\") — and if "
    "the question assumes something the document contradicts, briefly correct it using what the "
    "document actually says.\n\n"
    "DOCUMENT:\n{document}"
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
    return resp.json()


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


def main():
    parser = argparse.ArgumentParser(description="Ask a question about a scheme document via Sarvam AI.")
    parser.add_argument("document", help="Document name, e.g. pm_kisan, ayushman_bharat_pmjay, pmay_housing")
    parser.add_argument("question", help="Question to ask")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Sarvam model (default: {DEFAULT_MODEL})")
    args = parser.parse_args()

    api_key = os.environ.get("SARVAM_API_KEY")
    if not api_key:
        sys.exit("Set SARVAM_API_KEY in your environment.")

    try:
        document = load_document(args.document)
    except FileNotFoundError as e:
        sys.exit(str(e))

    result = ask(args.question, document, args.model, api_key)
    answer = result["choices"][0]["message"]["content"]
    print(answer)


if __name__ == "__main__":
    main()
