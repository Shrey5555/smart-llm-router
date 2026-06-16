import numpy as np
from typing import List, Dict

class VectorSearchEngine:
    def __init__(self):
        # Local mock storage mirror for clean standalone repository testing
        self.vector_database: List[Dict] = []

    def upsert_vectors(self, chunks: List[Dict], embeddings: List[List[float]]):
        for chunk, embedding in zip(chunks, embeddings):
            self.vector_database.append({
                "content": chunk["content"],
                "metadata": chunk["metadata"],
                "vector": np.array(embedding)
            })

    def query_top_k(self, query_vector: List[float], top_k: int = 5) -> List[Dict]:
        if not self.vector_database:
            return []
        
        q_vec = np.array(query_vector)
        results = []
        
        for idx, item in enumerate(self.vector_database):
            doc_vec = item["vector"]
            score = np.dot(doc_vec, q_vec) / (np.linalg.norm(doc_vec) * np.linalg.norm(q_vec))
            results.append({
                "content": item["content"],
                "metadata": item["metadata"],
                "score": float(score),
                "id": idx
            })
            
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]