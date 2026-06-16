from langchain_openai import ChatOpenAI
import os

class ResponseSynthesizer:
    def __init__(self):
        self.llm = ChatOpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=os.getenv("NVIDIA_API_KEY"),
            model="nvidia/llama-3.3-nemotron-super-49b-v1.5",
            temperature=0.0
        )

    def generate_response(self, query: str, contexts: list[str]) -> str:
        context_block = "\n---\n".join(contexts)
        prompt = f"""
        You are an expert legal assistant specialized in Indian CGST compliance.
        Answer the user's question accurately using ONLY the provided verified context slices.
        If the context does not contain direct proof, state clearly that the facts are unavailable.
        
        CRITICAL: Extract and output all sub-clauses, schedules, and structural conditions completely. 
        Do not summarize legal rules.

        VERIFIED CONTEXT:
        {context_block}

        USER QUESTION:
        {query}

        LEGAL COMPLIANT ANSWER:
        """
        response = self.llm.invoke(prompt)
        return response.content.strip()