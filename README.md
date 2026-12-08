# SupportPilot

AI customer-support agent for a demo e-commerce store (NovaCart), rebuilt in Python from my n8n SupportPilot workflow.
It answers policy questions from a knowledge base, looks up orders securely, escalates upset customers to a human
reviewer, and logs every ticket to Google Sheets through n8n.

**[▶ Try the live demo](https://54-206-181-199.sslip.io/demo/)** · deployed with Docker Compose and Caddy HTTPS

![SupportPilot live demo](docs/images/supportpilot-demo.png)

## What it does
- **Plans each message** with a LangGraph agent: order lookup, policy question, both in parallel, or escalation
- **Answers policy questions with RAG** over help-centre docs in Qdrant, citing sources, with a score threshold and a safe handoff when the docs don't cover the question
- **Looks up orders with tool calling**, but only when the order number *and* the customer's email match
- **Remembers each customer's conversation** separately, keyed by customer ID
- **Human-in-the-loop:** for damaged items, wrong items or legal threats, the AI drafts an empathetic reply, the graph pauses, and a human approves, edits or rejects it before anything is sent
- **Creates tickets** with an ID and the customer's email, saved to a local CSV backup and sent to an n8n webhook that writes them to Google Sheets
- **Classifies support emails** into category, urgency and whether a human is needed, validated with Pydantic

## Architecture
```mermaid
flowchart LR
    C[Customer] --> N1[n8n Chat]
    N1 -->|POST /chat| API[FastAPI]
    API --> G[LangGraph agent]
    G --> O[Order lookup tool]
    G --> R[RAG: Qdrant + OpenAI]
    G --> H{Escalate?}
    H -->|yes| P[Pause for human review]
    REV[Reviewer] -->|GET/POST /reviews/id| API
    P --> T[Create ticket]
    T --> CSV[CSV backup]
    T -->|webhook| N2[n8n] --> S[Google Sheets]
```
Python owns the AI logic; n8n owns channels and integrations.

## Tech
Python 3.14 · OpenAI API · LangGraph · FastAPI · Pydantic · Qdrant · n8n · Docker Compose · Caddy · GitHub Actions · pytest

## API
| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Health check (public) |
| POST | `/classify` | Classify a support email |
| POST | `/answer` | Answer a policy question with sources |
| POST | `/chat` | Talk to the agent: `{"customer_id", "message"}` |
| GET | `/reviews/{customer_id}` | See a draft waiting for human review |
| POST | `/reviews/{customer_id}` | Approve, edit or reject the draft |

All endpoints except `/health` require an `X-API-Key` header. Interactive docs: `http://127.0.0.1:8000/docs`

`/chat` returns a `status` of `answered`, `pending_review` or `ticket_created`, so a caller such as n8n can branch on it with one node.

## Run locally
1. Create a virtual environment and install the dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Copy the settings file and fill in your keys:
   ```bash
   cp .env.example .env
   ```
3. Start Qdrant and load the knowledge base:
   ```bash
   docker run -d --name qdrant -p 6333:6333 qdrant/qdrant
   python ingest.py
   ```
4. Start the API:
   ```bash
   uvicorn main:app --reload
   ```

## Run with Docker
```bash
docker build -t supportpilot .
docker run -d --name supportpilot -p 8000:8000 --env-file .env \
  -e QDRANT_URL=http://host.docker.internal:6333 supportpilot
```
Use values without quotes in `.env`. Docker passes them through literally.

## Testing and evaluation
```bash
pytest -q            # 42 tests, no real AI, Qdrant or n8n calls
python eval_rag.py   # 21-case RAG evaluation set
```
- Tests mock the AI, the vector database and the webhook, so they are fast and free to run
- The eval set checks answers, sources, required facts, forbidden claims and prompt-injection attempts

## Safety and design choices
- Secrets live in `.env` (never committed); `.env.example` lists the settings needed
- Order lookups require a matching email, and a wrong email looks exactly like a missing order
- AI output and human reviewer input are both validated; anything invalid falls back to a safe message
- Two layers of escalation: the AI planner plus a keyword check in code
- AI drafts never promise refunds, dates or outcomes; a human decides
- The ticket log never blocks the customer's reply; if n8n is down, the CSV keeps the ticket
- The container runs as a non-root user and has a health check

## n8n workflows
Exports are in `n8n/`:
- **SupportPilot – Chat:** customer chat → `/chat` → reply, with a reviewer email notification when a review is needed
- **SupportPilot – Ticket Logger:** webhook → Google Sheets
- **Classify via API:** sends an email to `/classify`

## Roadmap
- [x] AI email classifier with validation
- [x] FastAPI endpoint called from n8n
- [x] RAG over help-centre docs (Qdrant) with evaluation
- [x] Tool calling for secure order lookup
- [x] LangGraph agent with memory and human review
- [x] Tickets to Google Sheets via n8n
- [x] Docker
- [x] Docker Compose (API + Qdrant) with persistent memory
- [x] CI with GitHub Actions (tests, Docker build, smoke test)
- [x] Cloud deployment with Caddy HTTPS and a public demo page with rate limits
- [x] Structured logging, AI cost tracking, log rotation and backups
