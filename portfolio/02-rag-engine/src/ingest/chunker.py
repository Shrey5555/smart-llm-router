from typing import List, Dict

class AdvancedChunker:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_by_structural_boundaries(self, text: str, metadata: Dict) -> List[Dict]:
        """Splits document by paragraph structures to maintain Indic sentence integrity."""
        paragraphs = text.split("\n\n")
        chunks = []
        current_chunk = []
        current_length = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            para_len = len(para)  # Character baseline fallback for cross-lingual stability
            
            if current_length + para_len > self.chunk_size and current_chunk:
                chunks.append({
                    "content": " ".join(current_chunk),
                    "metadata": metadata
                })
                current_chunk = current_chunk[-1:] if self.chunk_overlap > 0 else []
                current_length = sum(len(c) for c in current_chunk)

            current_chunk.append(para)
            current_length += para_len

        if current_chunk:
            chunks.append({
                "content": " ".join(current_chunk),
                "metadata": metadata
            })
        return chunks