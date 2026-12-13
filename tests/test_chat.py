"""Tests for the customer service chatbot (fallback mode, no API key)."""

from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_chat_returns_reply_without_api_key(monkeypatch):
    # Keep this test isolated without changing the environment for other tests.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    resp = client.post("/chat", json={"message": "I want a refund"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["reply"], "expected a non-empty reply"
    assert "refund" in data["reply"].lower()
    assert data["mode"] == "fallback"


def test_chat_fallback_for_unknown_message():
    resp = client.post("/chat", json={"message": "asdkjghasdf"})
    assert resp.status_code == 200
    assert resp.json()["reply"]


def test_index_serves_html():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "chat" in resp.text.lower()


def test_empty_message_handled():
    resp = client.post("/chat", json={"message": "   "})
    assert resp.status_code == 200
    assert resp.json()["reply"]
