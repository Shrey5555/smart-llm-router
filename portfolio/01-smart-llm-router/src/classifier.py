# src/classifier.py
from src.client import get_llm_response

# We use the fast edge model just for classification
FAST_MODEL = "gemma4:e2b" 

CLASSIFIER_PROMPT = """
Classify the following customer WhatsApp message into exactly ONE of these categories:
GST_TAX_QUERY | PAYMENT_QUERY | COMPLAINT_ESCALATION | GENERAL_INFO

Examples:
Message: "Cotton fabric pe GST kitna lagega?" 
Output: GST_TAX_QUERY

Message: "Mera payment 3 din se pending dikha raha hai" 
Output: PAYMENT_QUERY

Message: "Your service is terrible, I want to talk to a real person!" 
Output: COMPLAINT_ESCALATION

Message: "Office kab tak khula rehta hai?" 
Output: GENERAL_INFO

Now classify this new message. Respond with ONLY the category name and nothing else.
Message: "{user_message}"
Output:
"""

def classify_intent(message: str, client_id: str) -> dict:
    """Returns the intent string and the tokens used to calculate it."""
    print(f"[{client_id}] Classifying intent...")
    
    result = get_llm_response(
        model_name=FAST_MODEL,
        prompt=CLASSIFIER_PROMPT.format(user_message=message),
        max_tokens=15,
        temperature=0.0
    )
    
    intent = result["text"].strip()
    
    # Safety fallback: If the model hallucinates a weird category, default to general
    valid_intents = ["GST_TAX_QUERY", "PAYMENT_QUERY", "COMPLAINT_ESCALATION", "GENERAL_INFO"]
    if intent not in valid_intents:
        intent = "GENERAL_INFO"
        
    return {
        "intent": intent,
        "input_tokens": result["input_tokens"],
        "output_tokens": result["output_tokens"]
    }