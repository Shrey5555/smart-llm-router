# src/router.py
from src.client import get_llm_response

FAST_MODEL = "gemma4:e2b"
HEAVY_MODEL = "qwen2.5:7b"

CHEAP_ANSWER_PROMPT = """
You are a friendly WhatsApp assistant for a business. 
Keep your answer under 2 sentences. Be concise.
Customer Message: "{user_message}"
"""

HEAVY_ANSWER_PROMPT = """
You are an expert CA and business consultant for an Indian SMB.
The customer has a complex query regarding taxes or complaints.
Think step-by-step, provide accurate information, and maintain a highly professional tone.
Customer Message: "{user_message}"
"""

def route_and_generate(message: str, intent: str, client_id: str) -> dict:
    """Routes to the correct model based on intent and generates the answer."""
    print(f"[{client_id}] Routing based on intent: {intent}")
    
    if intent in ["GST_TAX_QUERY", "COMPLAINT_ESCALATION"]:
        target_model = HEAVY_MODEL
        prompt = HEAVY_ANSWER_PROMPT.format(user_message=message)
        max_len = 500
    else:
        target_model = FAST_MODEL 
        prompt = CHEAP_ANSWER_PROMPT.format(user_message=message)
        max_len = 100

    print(f"[{client_id}] Generating answer using {target_model}...")
    result = get_llm_response(
        model_name=target_model,
        prompt=prompt,
        max_tokens=max_len,
        temperature=0.3
    )
    
    return {
        "answer": result["text"],
        "model_used": target_model,
        "input_tokens": result["input_tokens"],
        "output_tokens": result["output_tokens"]
    }