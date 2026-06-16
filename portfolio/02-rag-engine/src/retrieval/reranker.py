import cohere
from typing import List, Dict
import os

class MultilingualReranker:
    def __init__(self):
        self.client = cohere.Client(api_key=os.getenv("COHERE_API_KEY"))
        self.model = "rerank-multilingual-v3.0"

    def rerank_candidates(self, query: str, candidates: List[Dict], top_n: int = 3) -> List[Dict]:
        if not candidates:
            return []
        
        documents = [c["content"] for c in candidates]
        results = self.client.rerank(
            query=query,
            documents=documents,
            top_n=top_n,
            model=self.model
        )
        
        reranked = []
        for r in results.results:
            original_candidate = candidates[r.index]
            reranked.append({
                "content": original_candidate["content"],
                "metadata": original_candidate["metadata"],
                "vector_score": original_candidate["score"],
                "rerank_score": r.relevance_score
            })
        return reranked