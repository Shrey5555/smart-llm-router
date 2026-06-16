from typing import List, Dict
from src.ingest.chunker import AdvancedChunker

class IngestionPipeline:
    def __init__(self, chunk_size: int = 1000):
        self.chunker = AdvancedChunker(chunk_size=chunk_size)

    def process_raw_document(self, raw_text: str, document_url: str) -> List[Dict]:
        """Decoupled ingestion worker accepting raw string injections."""
        metadata = {"source_url": document_url, "processed_version": "1.2"}
        return self.chunker.chunk_by_structural_boundaries(raw_text, metadata)