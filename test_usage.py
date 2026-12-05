import logging
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import main
import usage

client = TestClient(main.app)


def fake_response(model="gpt-4o-mini-2024-07-18", input_tokens=1000, output_tokens=500):
    return SimpleNamespace(
        model=model,
        usage=SimpleNamespace(prompt_tokens=input_tokens, completion_tokens=output_tokens),
    )


def test_cost_matches_model_snapshot_by_prefix():
    cost = usage.estimate_cost("gpt-4o-mini-2024-07-18", 1_000_000, 1_000_000)
    assert cost == pytest.approx(0.15 + 0.60)


def test_unknown_model_has_no_price():
    assert usage.estimate_cost("mystery-model", 100, 100) is None


def test_usage_adds_up_per_request():
    totals = usage.start_request_usage()
    usage.log_usage(fake_response(), "planner")
    usage.log_usage(fake_response(), "draft")
    assert totals["ai_calls"] == 2
    assert totals["input_tokens"] == 2000
    assert totals["output_tokens"] == 1000
    assert totals["cost_usd"] > 0


def test_missing_usage_never_crashes():
    usage.log_usage(SimpleNamespace(), "anything")


def test_unknown_price_is_flagged_in_the_log(caplog):
    with caplog.at_level(logging.INFO, logger="supportpilot.usage"):
        usage.log_usage(fake_response(model="mystery-model"), "planner")
    assert caplog.records[-1].price_known is False


def test_every_response_gets_a_request_id():
    response = client.get("/health")
    assert len(response.headers["X-Request-ID"]) == 12


def test_safe_request_id_is_kept_and_unsafe_one_replaced():
    kept = client.get("/health", headers={"X-Request-ID": "n8n-run-42"})
    assert kept.headers["X-Request-ID"] == "n8n-run-42"

    replaced = client.get("/health", headers={"X-Request-ID": "not safe <script>"})
    assert replaced.headers["X-Request-ID"] != "not safe <script>"
