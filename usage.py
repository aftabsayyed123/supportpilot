import logging
from contextvars import ContextVar

logger = logging.getLogger("supportpilot.usage")

# USD per 1 million tokens: (input, output). Check https://openai.com/api/pricing when you change models.
PRICE_PER_MILLION = {
    "gpt-4o-mini": (0.15, 0.60),
    "text-embedding-3-small": (0.02, 0.0),
}

_request_usage: ContextVar[dict | None] = ContextVar("request_usage", default=None)


def start_request_usage() -> dict:
    totals = {"ai_calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
    _request_usage.set(totals)
    return totals


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    for name in sorted(PRICE_PER_MILLION, key=len, reverse=True):
        if model.startswith(name):
            input_price, output_price = PRICE_PER_MILLION[name]
            return (input_tokens * input_price + output_tokens * output_price) / 1_000_000
    return None


def log_usage(response, step: str) -> None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return
    model = getattr(response, "model", "unknown")
    input_tokens = getattr(usage, "prompt_tokens", 0) or 0
    output_tokens = getattr(usage, "completion_tokens", 0) or 0
    cost = estimate_cost(model, input_tokens, output_tokens)

    logger.info("openai_call", extra={
        "step": step,
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": round(cost or 0.0, 6),
        "price_known": cost is not None,
    })

    totals = _request_usage.get()
    if totals is not None:
        totals["ai_calls"] += 1
        totals["input_tokens"] += input_tokens
        totals["output_tokens"] += output_tokens
        totals["cost_usd"] = round(totals["cost_usd"] + (cost or 0.0), 6)