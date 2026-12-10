"""Offline FastAPI endpoint & OpenAPI contract tests using dependency overrides."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.agent import RAGAgent
from app.config import Settings
from app.main import AppState, app, get_app_state
from app.observability import ObservabilityManager
from tests.test_agent import FakeOpenAI, FakeRetriever


@pytest.fixture()
def client():
    settings = Settings(langfuse_public_key="", langfuse_secret_key="", chat_model="gpt-4o-mini")
    obs = ObservabilityManager(settings)
    fake_llm = FakeOpenAI([
        json.dumps({"route": "retrieve", "reason": "technical", "source_type": None, "domain": None, "needs_expansion": False}),
        "High-dimensional spaces become sparse [Dimensionality reduction].",
        "Naive answer without citations.",
    ])
    retriever = FakeRetriever(openai_client=fake_llm, scores=[0.88])
    agent = RAGAgent(settings, retriever, obs)  # type: ignore[arg-type]
    state = AppState(settings=settings, obs=obs, retriever=retriever, agent=agent)  # type: ignore[arg-type]

    app.dependency_overrides[get_app_state] = lambda: state
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def test_static_ui_and_health_endpoints(client: TestClient):
    assert client.get("/").status_code == 200
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["documents"] == 66
    assert body["chunks"] == 1613
    assert body["chat_model"] == "gpt-4o-mini"


def test_chat_traces_feedback_and_clear_lifecycle(client: TestClient):
    # Production request
    chat_res = client.post("/api/chat", json={"query": "Explain curse of dimensionality", "mode": "advanced"})
    assert chat_res.status_code == 200
    data = chat_res.json()
    assert data["mode"] == "advanced"
    assert data["route"] == "retrieve"
    assert data["blocked"] is False
    trace_id = data["trace"]["trace_id"]

    # Trace list returns recorded trace
    traces_res = client.get("/api/traces?limit=10")
    assert traces_res.status_code == 200
    assert len(traces_res.json()) == 1
    assert traces_res.json()[0]["trace_id"] == trace_id

    # Feedback succeeds for known trace, 404 for unknown trace
    fb_ok = client.post("/api/feedback", json={"trace_id": trace_id, "score": 1.0, "comment": "clear"})
    assert fb_ok.status_code == 200
    assert fb_ok.json()["status"] == "recorded"

    fb_missing = client.post("/api/feedback", json={"trace_id": "nonexistent", "score": 0.0})
    assert fb_missing.status_code == 404

    # Clear traces empties buffer
    cleared = client.delete("/api/traces")
    assert cleared.status_code == 200
    assert cleared.json() == {"status": "cleared", "cleared": 1}
    assert client.get("/api/traces").json() == []


def test_api_request_validation_bounds(client: TestClient):
    assert client.post("/api/chat", json={"query": "", "mode": "advanced"}).status_code == 422
    assert client.post("/api/chat", json={"query": "hi", "mode": "invalid"}).status_code == 422
    assert client.get("/api/traces?limit=0").status_code == 422
    assert client.get("/api/traces?limit=101").status_code == 422
    assert client.post("/api/feedback", json={"trace_id": "x", "score": 1.5}).status_code == 422
