# src/cost_tracker.py

# Current pricing for Claude Haiku / Llama 3 8B tier models
INPUT_COST_PER_M = 0.25  # USD per million tokens
OUTPUT_COST_PER_M = 1.25 # USD per million tokens

def calculate_cost(input_tokens: int, output_tokens: int) -> float:
    """Calculates the exact USD cost of an LLM transaction."""
    cost = ((input_tokens * INPUT_COST_PER_M) + (output_tokens * OUTPUT_COST_PER_M)) / 1_000_000
    return cost