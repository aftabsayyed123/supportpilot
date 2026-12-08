from typing import Literal

from fastapi import Depends, HTTPException
from fastapi import Path as ApiPath
from fastapi import Request
from fastapi.staticfiles import StaticFiles
from openai import APIError
from pydantic import BaseModel, Field
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from support_graph import pending_review, resume_review, run_turn

import logging
import os
import re
import secrets
import time
import uuid

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from classify import EmailClassification, classify_email
from demo_limits import DailyCap, TokenBucket
from logging_setup import setup_logging
from rag import Answer, answer_question
from usage import start_request_usage

load_dotenv()
API_KEY = os.getenv("SUPPORTPILOT_API_KEY")

app = FastAPI(title="SupportPilot API", version="0.6.0")

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(key: str | None = Security(api_key_header)):
    if not API_KEY:
        raise HTTPException(status_code=500, detail="Server API key is not configured")
    if key is None or not secrets.compare_digest(key, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


class EmailRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


@app.get("/")
def root():
    return {"service": "SupportPilot API", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post(
    "/classify",
    response_model=EmailClassification,
    dependencies=[Depends(verify_api_key)],
)
def classify(request: EmailRequest):
    result = classify_email(request.text)
    if result is None:
        raise HTTPException(
            status_code=502,
            detail="AI returned an invalid or incomplete response",
        )
    return result


@app.post(
    "/answer",
    response_model=Answer,
    dependencies=[Depends(verify_api_key)],
)
def answer(request: QuestionRequest):
    try:
        result = answer_question(request.question)
    except (ResponseHandlingException, UnexpectedResponse):
        raise HTTPException(status_code=503, detail="Knowledge base is unavailable")
    if result is None:
        raise HTTPException(
            status_code=502,
            detail="AI returned an invalid or incomplete response",
        )
    return result
# ---------- SupportPilot chat + human review ----------

REVIEW_PENDING_REPLY = (
    "Thanks for your patience. A support specialist is reviewing your message "
    "and will reply here shortly."
)
STILL_REVIEWING_REPLY = (
    "We're still reviewing your previous message. A support specialist will reply here shortly."
)

CustomerId = Field(min_length=1, max_length=64, pattern=r"^[\w.@-]+$")


class ChatRequest(BaseModel):
    customer_id: str = CustomerId
    message: str = Field(min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    status: Literal["answered", "pending_review", "ticket_created"]
    reply: str
    needs_human: bool
    ticket_id: str | None = None
    draft: str | None = None
    sources: list[dict] = Field(default_factory=list)
    trace: list[str] = Field(default_factory=list)


class ReviewRequest(BaseModel):
    action: Literal["approve", "edit", "reject"]
    text: str = Field(default="", max_length=2000)


class PendingReview(BaseModel):
    customer_id: str
    customer_message: str
    draft: str | None


def to_chat_response(result: dict) -> ChatResponse:
    ticket_id = result.get("ticket_id")
    return ChatResponse(
        status="ticket_created" if ticket_id else "answered",
        reply=result["reply"],
        needs_human=result.get("needs_human", False),
        ticket_id=ticket_id,
        sources=result.get("sources", []),
        trace=result.get("trace", []),
    )


@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(verify_api_key)])
def chat(request: ChatRequest):
    if pending_review(request.customer_id):
        return ChatResponse(status="pending_review", reply=STILL_REVIEWING_REPLY, needs_human=True)

    try:
        result = run_turn(request.message, request.customer_id)
    except (ResponseHandlingException, UnexpectedResponse):
        raise HTTPException(status_code=503, detail="Knowledge base is unavailable. Try again shortly.")
    except APIError:
        raise HTTPException(status_code=502, detail="The AI service failed. Try again shortly.")

    review = pending_review(request.customer_id)
    if review:
        return ChatResponse(
            status="pending_review",
            reply=REVIEW_PENDING_REPLY,
            needs_human=True,
            draft=review["draft"],
            trace=result.get("trace", []),
        )
    return to_chat_response(result)


@app.get("/reviews/{customer_id}", response_model=PendingReview, dependencies=[Depends(verify_api_key)])
def get_review(customer_id: str):
    review = pending_review(customer_id)
    if review is None:
        raise HTTPException(status_code=404, detail="No review is waiting for this customer.")
    return PendingReview(customer_id=customer_id, **review)


@app.post("/reviews/{customer_id}", response_model=ChatResponse, dependencies=[Depends(verify_api_key)])
def submit_review(customer_id: str, decision: ReviewRequest):
    if pending_review(customer_id) is None:
        raise HTTPException(status_code=404, detail="No review is waiting for this customer.")
    result = resume_review(customer_id, decision.model_dump())
    return to_chat_response(result)


# ---------- request logging ----------

setup_logging(os.getenv("LOG_LEVEL", "INFO"))
request_logger = logging.getLogger("supportpilot.request")
SAFE_REQUEST_ID = re.compile(r"^[\w-]{1,64}$")
QUIET_PATHS = {"/health"}


@app.middleware("http")
async def log_requests(request, call_next):
    incoming_id = request.headers.get("X-Request-ID", "")
    request_id = incoming_id if SAFE_REQUEST_ID.match(incoming_id) else uuid.uuid4().hex[:12]
    totals = start_request_usage()
    started = time.perf_counter()

    try:
        response = await call_next(request)
    except Exception:
        request_logger.exception("request_failed", extra={
            "request_id": request_id, "method": request.method, "path": request.url.path,
        })
        raise

    duration_ms = round((time.perf_counter() - started) * 1000)
    response.headers["X-Request-ID"] = request_id
    level = logging.DEBUG if request.url.path in QUIET_PATHS else logging.INFO
    request_logger.log(level, "request_done", extra={
        "request_id": request_id,
        "method": request.method,
        "path": request.url.path,
        "status": response.status_code,
        "duration_ms": duration_ms,
        **totals,
    })
    return response


# ---------- public client demo ----------

DEMO_DAILY_LIMIT = int(os.getenv("DEMO_DAILY_LIMIT", "300"))
DEMO_ID_PATTERN = r"^demo-[\w-]{8,59}$"

demo_bucket = TokenBucket(capacity=10, refill_per_second=1 / 30)
demo_daily = DailyCap(DEMO_DAILY_LIMIT)


class DemoChatRequest(BaseModel):
    session_id: str = Field(pattern=DEMO_ID_PATTERN)
    message: str = Field(min_length=1, max_length=300)


class DemoReviewRequest(BaseModel):
    session_id: str = Field(pattern=DEMO_ID_PATTERN)
    action: Literal["approve", "edit", "reject"]
    text: str = Field(default="", max_length=500)


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    first = forwarded.split(",")[0].strip()
    if first:
        return first
    return request.client.host if request.client else "unknown"


def check_demo_limits(request: Request) -> None:
    if not demo_bucket.allow(client_ip(request)):
        raise HTTPException(status_code=429, detail="You're sending messages quickly. Please wait a minute and try again.")
    if not demo_daily.allow():
        raise HTTPException(status_code=429, detail="The demo has reached today's limit. Please try again tomorrow.")


@app.post("/demo-api/chat", response_model=ChatResponse)
def demo_chat(body: DemoChatRequest, request: Request):
    check_demo_limits(request)
    return chat(ChatRequest(customer_id=body.session_id, message=body.message))


@app.get("/demo-api/review/{session_id}", response_model=PendingReview)
def demo_get_review(session_id: str = ApiPath(pattern=DEMO_ID_PATTERN)):
    return get_review(session_id)


@app.post("/demo-api/review", response_model=ChatResponse)
def demo_submit_review(body: DemoReviewRequest):
    return submit_review(body.session_id, ReviewRequest(action=body.action, text=body.text))


app.mount("/demo", StaticFiles(directory="site", html=True), name="demo")
