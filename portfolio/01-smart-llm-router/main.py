# main.py
from fastapi import FastAPI
import time
from src.models import QueryRequest, QueryResponse
from src.cost_tracker import calculate_cost
from src.classifier import classify_intent
from src.router import route_and_generate


app = FastAPI(title="Smart LLM Router API")

# ── The Main API Endpoint ─────────────────────────────────────────────
@app.post("/query", response_model=QueryResponse)
async def process_whatsapp_query(request: QueryRequest):
    start_time = time.time()
    
    # Track totals across multiple LLM calls
    total_input_tokens = 0
    total_output_tokens = 0
    
    # STEP 1: Classify the Intent (Call the cheap, fast model)
    print(f"[{request.client_id}] Routing message: {request.message}")
    
    route_result = classify_intent(request.message, request.client_id)
    intent = route_result["intent"]
    total_input_tokens += route_result["input_tokens"]
    total_output_tokens += route_result["output_tokens"]
    ROUTER_MODEL = "gemma4:e2b"
        
    print(f"[{request.client_id}] Intent classified as: {intent}")

    # STEP 2: Route and Generate
    answer_result = route_and_generate(request.message, intent, request.client_id)
    total_input_tokens += answer_result["input_tokens"]
    total_output_tokens += answer_result["output_tokens"]
    target_model = answer_result["model_used"]

    # STEP 3: Calculate final metrics
    total_cost = calculate_cost(total_input_tokens, total_output_tokens)
    latency = time.time() - start_time
    
    return QueryResponse(
        answer=answer_result["answer"],
        intent=intent,
        model_used=f"Router: {ROUTER_MODEL} | Gen: {target_model}",
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
        cost_usd=total_cost,
        latency_seconds=latency
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)