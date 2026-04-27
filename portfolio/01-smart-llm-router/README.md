# 🚦 Smart LLM Router for WhatsApp

A production-ready FastAPI service designed to act as the routing brain for a multi-tenant WhatsApp AI Agent. This service classifies incoming intents using a blazing-fast edge model and routes complex queries to a heavy reasoning model, optimizing both latency and API unit economics.

## 🏗️ Architecture & Features
* **Modular Design:** Strict separation of concerns (Infrastructure, Economics, Classification, Routing).
* **Dynamic Routing:** Uses Few-Shot Prompting on a sub-second edge model (`gemma4:e2b`) to classify intents.
* **Cost Tracking:** Intercepts OpenAI-compatible API responses to track input/output tokens and calculate exact USD costs per transaction.
* **Pydantic Validation:** Strict API contracts for inbound webhooks (`QueryRequest`) and outbound telemetry (`QueryResponse`).
* **Environment Security:** Built with `python-dotenv` to ensure zero hardcoded secrets.

## 📂 Project Structure
```text
├── src/
│   ├── models.py        # Pydantic schemas
│   ├── classifier.py    # Intent classification logic
│   ├── router.py        # Heavy vs Cheap logic branching
│   ├── client.py        # Secure OpenAI API initialization
│   └── cost_tracker.py  # Token economics math
├── main.py              # FastAPI application edge
└── .env                 # Environment variables (git-ignored)