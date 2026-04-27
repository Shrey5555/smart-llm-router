# models.py
from pydantic import BaseModel, Field

# ── Input Schema (What the Webhook sends us) ─────────────────────
class QueryRequest(BaseModel):
    message: str = Field(..., description="The raw WhatsApp message from the user")
    client_id: str = Field(..., description="The unique ID of the customer/business")

# ── Output Schema (What we send back/log to our DB) ────────────────
class QueryResponse(BaseModel):
    answer: str
    intent: str
    model_used: str  # CRITICAL: Was it the cheap router or the heavy generator?
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_seconds: float