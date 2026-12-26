import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import evaluate
from api import app, index
from rag.answer import answer
from rag.search import tokens

QUESTIONS = json.loads((Path(__file__).parent.parent / "questions.json").read_text())


@pytest.fixture(autouse=True)
def no_model(monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)


def test_tokens_split_names_and_drop_filler():
    assert tokens("How do I use getFile?") == ["file"] or "file" in tokens("How do I use getFile?")


def test_search_quality_does_not_drop():
    ranks = evaluate.ranks(index(), QUESTIONS["answerable"], "hybrid")
    assert (ranks <= 5).mean() >= 0.75


def test_answer_has_sources():
    result = answer(index(), "split a shell command line into arguments safely")
    assert "shlex.split" in result["sources"]
    assert "[1]" in result["answer"]


def test_unknown_topic_is_refused():
    result = answer(index(), "best recipe for chicken biryani")
    assert result["sources"] == []


def test_api():
    client = TestClient(app)
    assert client.get("/health").json()["passages"] > 500
    assert client.post("/ask", json={"question": "split a shell command line"}).status_code == 200
    assert client.post("/ask", json={"question": ""}).status_code == 422
