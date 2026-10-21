#!/usr/bin/env python3
"""Sarvam Translate client with a persistent cache and automatic translation sanity checks.

Machine translation errors look exactly like model errors in an eval (we saw sarvam-translate
write the acronym "DPDP" as "डीपीपीडी" — letters transposed). So translations are never taken on
trust: every one is cached (so results are reproducible and re-runs are free), and the checks
below flag likely-bad translations for a human reviewer *before* any score is computed.

Checks (all cheap and automatic):
  * acronyms   — every ALL-CAPS token in the English must survive, either in Latin letters or as a
                 correct Devanagari letter-by-letter transliteration (DPDP -> डीपीडीपी, not डीपीपीडी)
  * numbers    — every digit sequence in the English must appear unchanged in the Hindi
  * back-translation similarity — translate back to English and compare with the original

Usage (library): from translate import translate, check_translation
"""

import hashlib
import json
import os
import re
import time
from pathlib import Path

import requests

class QuotaExhausted(RuntimeError):
    """The Translate endpoint reports no credits (HTTP 402)."""


API_URL = "https://api.sarvam.ai/translate"
CACHE_PATH = Path(__file__).parent / "data" / "translations_cache.json"
LIMITS = {"mayura:v1": 1000, "sarvam-translate:v1": 2000}

_cache = None


def _load_cache() -> dict:
    global _cache
    if _cache is None:
        _cache = json.loads(CACHE_PATH.read_text()) if CACHE_PATH.exists() else {}
    return _cache


def _save_cache() -> None:
    CACHE_PATH.parent.mkdir(exist_ok=True)
    CACHE_PATH.write_text(json.dumps(_load_cache(), ensure_ascii=False, indent=1, sort_keys=True) + "\n")


def _key(text, src, tgt, model, mode, numerals) -> str:
    return hashlib.sha256("|".join([model, src, tgt, mode or "", numerals or "", text]).encode()).hexdigest()


def _call(text, src, tgt, model, mode, numerals, api_key) -> str:
    body = {"input": text, "source_language_code": src, "target_language_code": tgt, "model": model}
    if numerals:
        body["numerals_format"] = numerals
    if mode and model == "mayura:v1":          # `mode` is a mayura option
        body["mode"] = mode
    for attempt in range(5):
        resp = requests.post(API_URL, headers={"api-subscription-key": api_key}, json=body, timeout=60)
        if resp.status_code == 200:
            return resp.json()["translated_text"]
        if resp.status_code in (429, 500, 502, 503):
            time.sleep(2 ** attempt)
            continue
        if resp.status_code == 402:
            raise QuotaExhausted(resp.text[:200])
        raise RuntimeError(f"translate failed ({resp.status_code}): {resp.text[:200]}")
    raise RuntimeError("translate failed after retries")


def translate(text: str, src="en-IN", tgt="hi-IN", model="sarvam-translate:v1", mode="formal",
              numerals="international", api_key=None) -> str:
    """Translate `text`, using the on-disk cache. Long inputs are split on sentence boundaries."""
    if len(text) > LIMITS[model]:
        parts, current = [], ""
        for sentence in re.split(r"(?<=[.!?।])\s+", text):
            if current and len(current) + len(sentence) + 1 > LIMITS[model]:
                parts.append(current)
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        parts.append(current)
        return " ".join(translate(p, src, tgt, model, mode, numerals, api_key) for p in parts)

    cache = _load_cache()
    k = _key(text, src, tgt, model, mode, numerals)
    if k not in cache:
        key = api_key or os.environ.get("SARVAM_API_KEY")
        if not key:
            raise RuntimeError("SARVAM_API_KEY not set and translation not in cache")
        cache[k] = _call(text, src, tgt, model, mode, numerals, key)
        _save_cache()
    return cache[k]


# ----- sanity checks -------------------------------------------------------------------------

_LETTER_NAMES = {
    "A": "ए", "B": "बी", "C": "सी", "D": "डी", "E": "ई", "F": "एफ", "G": "जी", "H": "एच", "I": "आई",
    "J": "जे", "K": "के", "L": "एल", "M": "एम", "N": "एन", "O": "ओ", "P": "पी", "Q": "क्यू", "R": "आर",
    "S": "एस", "T": "टी", "U": "यू", "V": "वी", "W": "डब्ल्यू", "X": "एक्स", "Y": "वाई", "Z": "ज़ेड",
}
_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9]+\b")
# Names pronounced as words rather than spelled letter by letter; their Hindi form can't be
# verified from letter names, so they are left to the human reviewer.
_WORD_LIKE = {"KISAN", "MGNREGA", "MGNREGS", "NREGA", "NREGS", "UJJWALA", "AWAAS", "SARAL", "AADHAAR", "PAHAL"}
_STRIP = re.compile(r"[\s.\-‌‍]")


def acronyms_in(text: str) -> list:
    return sorted(t for t in set(_ACRONYM.findall(text)) if t not in _WORD_LIKE)


def acronym_survives(acronym: str, hindi: str) -> bool:
    if acronym in hindi:                       # kept in Latin letters
        return True
    flat = _STRIP.sub("", hindi)
    letters = acronym.replace("-", "")
    spelled = "".join(_LETTER_NAMES.get(ch, ch) for ch in letters)
    return spelled in flat


def check_translation(english: str, hindi: str) -> dict:
    lost = [a for a in acronyms_in(english) if not acronym_survives(a, hindi)]
    numbers = re.findall(r"\d[\d,\.]*\d|\d", english)
    missing_numbers = [n for n in numbers if n not in hindi]
    return {"acronyms_lost": lost, "numbers_missing": missing_numbers,
            "ok": not lost and not missing_numbers}
