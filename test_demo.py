from datetime import date

import pytest
from fastapi.testclient import TestClient

import main
from demo_limits import DailyCap, TokenBucket

client = TestClient(main.app)
SESSION = "demo-test-session-001"
ANSWER = {"reply": "Order 4521 has shipped.", "needs_human": False, "sources": [], "trace": ["planner"]}


@pytest.fixture(autouse=True)
def fresh_limits(monkeypatch):
    monkeypatch.setattr(main, "demo_bucket", TokenBucket(capacity=10, refill_per_second=0))
    monkeypatch.setattr(main, "demo_daily", DailyCap(100))
    monkeypatch.setattr(main, "pending_review", lambda customer_id: None)
    monkeypatch.setattr(main, "run_turn", lambda text, customer_id: ANSWER)


def test_demo_chat_needs_no_api_key():
    response = client.post("/demo-api/chat", json={"session_id": SESSION, "message": "Where is 4521?"})
    assert response.status_code == 200
    assert response.json()["reply"] == "Order 4521 has shipped."


def test_demo_cannot_touch_real_customers():
    response = client.post("/demo-api/chat", json={"session_id": "ravi", "message": "Hi"})
    assert response.status_code == 422
    assert client.get("/demo-api/review/ravi").status_code == 422
    assert client.post("/demo-api/review", json={"session_id": "ravi", "action": "approve"}).status_code == 422


def test_long_messages_are_rejected():
    response = client.post("/demo-api/chat", json={"session_id": SESSION, "message": "x" * 301})
    assert response.status_code == 422


def test_rate_limit_returns_429_without_calling_ai(monkeypatch):
    monkeypatch.setattr(main, "demo_bucket", TokenBucket(capacity=1, refill_per_second=0))
    calls = []
    monkeypatch.setattr(main, "run_turn", lambda text, customer_id: calls.append(text) or ANSWER)

    first = client.post("/demo-api/chat", json={"session_id": SESSION, "message": "one"})
    second = client.post("/demo-api/chat", json={"session_id": SESSION, "message": "two"})
    assert first.status_code == 200
    assert second.status_code == 429
    assert calls == ["one"]


def test_daily_cap_resets_on_a_new_day():
    today = [date(2026, 12, 8)]
    cap = DailyCap(2, today=lambda: today[0])
    assert [cap.allow(), cap.allow(), cap.allow()] == [True, True, False]
    today[0] = date(2026, 12, 9)
    assert cap.allow() is True


def test_visitors_have_separate_buckets():
    bucket = TokenBucket(capacity=1, refill_per_second=0)
    assert bucket.allow("1.1.1.1") is True
    assert bucket.allow("1.1.1.1") is False
    assert bucket.allow("2.2.2.2") is True


def test_demo_page_is_served():
    response = client.get("/demo/")
    assert response.status_code == 200
    assert "SupportPilot" in response.text
