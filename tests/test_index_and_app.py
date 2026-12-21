"""Offline tests (no API, no model downloads) for the per-document index cache and for the web app's
two modes. A tiny deterministic fake embedder stands in for the real model, and counts what it is
asked to embed — that count is how we prove that unchanged documents are not re-embedded."""
import hashlib
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app as webapp
import retrieval

DOC_A = "1. Alpha scheme\nAlpha pays farmers money every year.\n2. Alpha eligibility\nOnly farmers qualify for alpha."
DOC_B = "1. Beta scheme\nBeta gives free gas connections to households.\n2. Beta eligibility\nHouseholds below the poverty line."
DOC_C = "1. Gamma scheme\nGamma provides housing for rural families."


def _fake_vec(text: str) -> np.ndarray:
    v = np.zeros(512, dtype=np.float32)
    for word in text.lower().split():       # md5, not hash(): Python's str hash changes between runs
        v[int(hashlib.md5(word.encode()).hexdigest(), 16) % 512] += 1.0
    n = np.linalg.norm(v)
    return v / n if n else v


@pytest.fixture
def env(tmp_path, monkeypatch):
    embedded = []

    def fake_passages(texts, name=None):
        embedded.extend(texts)
        return np.stack([_fake_vec(t) for t in texts]) if texts else np.zeros((0, 512), dtype=np.float32)

    monkeypatch.setattr(retrieval, "embed_passages", fake_passages)
    monkeypatch.setattr(retrieval, "embed_query", lambda text, name=None: _fake_vec(text))
    monkeypatch.setattr(retrieval, "_memory", {})
    docs = tmp_path / "docs"
    docs.mkdir()
    for name, text in (("a", DOC_A), ("b", DOC_B), ("c", DOC_C)):
        (docs / f"{name}.txt").write_text(text)
    return {"docs": docs, "cache": tmp_path / "index.pkl", "embedded": embedded}


def build(env, **kw):
    return retrieval.update_index(env["docs"], env["cache"], model_name=kw.pop("model_name", "fake"), **kw)


# ----- per-document index cache ---------------------------------------------------------------

def test_first_build_embeds_everything_and_second_build_embeds_nothing(env):
    _, _, stats = build(env)
    assert sorted(stats["added"]) == ["a", "b", "c"] and stats["chunks_embedded"] > 0
    env["embedded"].clear()
    _, _, stats = build(env)
    assert env["embedded"] == [] and sorted(stats["reused"]) == ["a", "b", "c"]
    assert not (stats["added"] or stats["rebuilt"] or stats["removed"])


def test_editing_one_document_re_embeds_only_that_document(env):
    build(env)
    env["embedded"].clear()
    (env["docs"] / "b.txt").write_text(DOC_B + "\n3. Beta amendment\nThe subsidy was raised.")
    chunks, _, stats = build(env)
    assert stats["rebuilt"] == ["b"] and sorted(stats["reused"]) == ["a", "c"]
    assert all("Beta" in t or "subsidy" in t for t in env["embedded"]) and env["embedded"]
    assert any("subsidy was raised" in c.text for c in chunks)


def test_stale_chunks_are_removed_from_the_cache_file(env):
    build(env)
    (env["docs"] / "b.txt").write_text("1. Beta scheme\nCompletely rewritten text about beta.")
    (env["docs"] / "c.txt").unlink()
    chunks, embeddings, stats = build(env)

    assert stats["removed"] == ["c"] and stats["rebuilt"] == ["b"]
    assert {c.doc for c in chunks} == {"a", "b"} and len(chunks) == len(embeddings)
    on_disk = pickle.loads(env["cache"].read_bytes())
    assert sorted(on_disk["docs"]) == ["a", "b"]
    assert "gas connections" not in " ".join(on_disk["docs"]["b"]["chunks"])    # old text of b is gone too


def test_touching_a_file_without_changing_its_text_does_not_re_embed(env):
    build(env)
    env["embedded"].clear()
    (env["docs"] / "a.txt").write_text(DOC_A)         # new mtime, identical content
    _, _, stats = build(env)
    assert env["embedded"] == [] and "a" in stats["reused"]


def test_cache_survives_a_process_restart(env, monkeypatch):
    build(env)
    env["embedded"].clear()
    monkeypatch.setattr(retrieval, "_memory", {})     # a new process has no in-memory index
    _, _, stats = build(env)
    assert env["embedded"] == [] and sorted(stats["reused"]) == ["a", "b", "c"]


def test_a_different_embedding_model_does_not_reuse_the_cache(env):
    build(env, model_name="model-1")
    env["embedded"].clear()
    _, _, stats = build(env, model_name="model-2")    # same cache file, different model
    assert sorted(stats["added"]) == ["a", "b", "c"] and env["embedded"]


def test_a_changed_chunking_scheme_invalidates_the_cache(env, monkeypatch):
    build(env)
    env["embedded"].clear()
    monkeypatch.setattr(retrieval, "_chunker_signature", lambda: "a-different-chunker")
    _, _, stats = build(env)
    assert sorted(stats["added"]) == ["a", "b", "c"] and env["embedded"]


def test_use_cache_false_recomputes_and_writes_nothing(env):
    _, _, stats = build(env, use_cache=False)
    assert sorted(stats["added"]) == ["a", "b", "c"] and not env["cache"].exists()


def test_empty_documents_are_skipped_and_a_corrupt_cache_is_ignored(env):
    (env["docs"] / "empty.txt").write_text("   \n")
    env["cache"].write_bytes(b"not a pickle")
    chunks, _, stats = build(env)
    assert {c.doc for c in chunks} == {"a", "b", "c"} and sorted(stats["added"]) == ["a", "b", "c"]


def test_retrieval_finds_the_right_document_from_the_index(env):
    chunks, embeddings, _ = build(env)
    top = retrieval.retrieve("free gas connections for households", chunks, embeddings, top_k=1)
    assert top[0][0].doc == "b"


# ----- web app: corpus mode vs uploaded-document mode ------------------------------------------

@pytest.fixture
def client(env, monkeypatch):
    sent = {}

    def fake_chat(messages, model, api_key, **kw):
        sent["messages"] = messages
        return {"choices": [{"message": {"content": " fake answer "}}]}

    def forbidden_build_index(*a, **kw):
        raise AssertionError("the corpus must not be searched when a document is provided")

    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    monkeypatch.setattr(webapp, "chat_completion", fake_chat)
    monkeypatch.setattr(webapp.retrieval, "build_index",      # same module object as `retrieval`
                        lambda *a, **kw: retrieval.update_index(env["docs"], env["cache"], model_name="fake")[:2])
    c = webapp.app.test_client()
    c.sent, c.forbid_corpus = sent, lambda: monkeypatch.setattr(webapp.retrieval, "build_index", forbidden_build_index)
    return c


def test_no_document_answers_from_the_corpus_with_source_labels(client):
    r = client.post("/ask", json={"question": "free gas connections for households"})
    body = r.get_json()
    assert r.status_code == 200 and body["source"] == "corpus" and body["answer"] == "fake answer"
    assert body["retrieval"]["chunks"][0]["doc"] == "b"
    system = client.sent["messages"][0]["content"]
    assert "[Source: b]" in system and "EXCERPTS:" in system


def test_uploaded_short_document_is_used_alone(client):
    client.forbid_corpus()
    r = client.post("/ask", json={"question": "What is X?", "document": "X is a short test document."})
    body = r.get_json()
    assert r.status_code == 200 and body["source"] == "document" and "retrieval" not in body
    assert "X is a short test document." in client.sent["messages"][0]["content"]


def test_uploaded_long_document_uses_retrieval_over_that_document_only(client):
    client.forbid_corpus()
    long_doc = "\n".join(f"{i}. Section {i}\n" + ("filler text about nothing. " * 40) for i in range(1, 12))
    r = client.post("/ask", json={"question": "section 3", "document": long_doc})
    body = r.get_json()
    assert r.status_code == 200 and body["source"] == "document" and body["retrieval"]["chunks"]
    assert all(c["doc"] == "uploaded" for c in body["retrieval"]["chunks"])


def test_blank_document_counts_as_no_document_and_empty_question_is_rejected(client):
    assert client.post("/ask", json={"question": "gamma housing", "document": "   "}).get_json()["source"] == "corpus"
    assert client.post("/ask", json={"question": "  "}).status_code == 400


def test_corpus_listing_endpoint(client, env, monkeypatch):
    monkeypatch.setattr(webapp.retrieval, "DOCS_DIR", env["docs"])
    names = [d["name"] for d in client.get("/corpus").get_json()["documents"]]
    assert names == ["a", "b", "c"]
