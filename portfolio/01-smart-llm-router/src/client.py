# src/client.py
import os
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables securely from .env
load_dotenv()

# Initialize the global client
client = OpenAI(
    base_url="http://localhost:11434/v1",  # Pointing to local Ollama for now
    api_key=os.getenv("OPENAI_API_KEY", "ollama") # Fallback to "ollama" if env is missing
)

def get_llm_response(model_name: str, prompt: str, max_tokens: int, temperature: float = 0.0) -> dict:
    """Generic wrapper to call the LLM and return text + token usage."""
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature
    )
    
    return {
        "text": response.choices[0].message.content.strip(),
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens
    }