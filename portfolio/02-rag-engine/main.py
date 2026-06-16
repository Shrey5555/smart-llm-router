# main.py
import os
from dotenv import load_dotenv

# 🚨 Bootstrap the environment before loading any internal modules!
load_dotenv()

from src.ingest.pipeline import IngestionPipeline
from src.retrieval.embedder import MultilingualEmbedder
from src.retrieval.searcher import VectorSearchEngine
from src.retrieval.reranker import MultilingualReranker
from src.generation.synthesizer import ResponseSynthesizer
from src.evaluation.evaluate import RAGEvaluator

def main():
# ... rest of the code remains exactly the same
    print("🎬 Starting Production Decoupled Multilingual RAG Loop...")
    
    # 1. Mocking incoming source streaming pipeline
    raw_document = """
    CGST Act, 2017 S. 7 Scope of supply. (1) For the purposes of this Act, the expression supply includes–– 
    (a) all forms of supply of goods or services or both such as sale, transfer, barter, exchange, licence, rental, lease or disposal made or agreed to be made for a consideration by a person in the course or furtherance of business;
    (b) import of services for a consideration whether or not in the course or furtherance of business; and 
    (c) the activities specified in Schedule I, made or agreed to be made without a consideration;
    """
    
    ingestor = IngestionPipeline(chunk_size=400)
    embedder = MultilingualEmbedder()
    database = VectorSearchEngine()
    reranker = MultilingualReranker()
    generator = ResponseSynthesizer()
    evaluator = RAGEvaluator()
    
    # Execution: Processing & Ingestion
    chunks = ingestor.process_raw_document(raw_document, "https://cbic.gov.in/cgst-act.pdf")
    chunk_strings = [c["content"] for c in chunks]
    embeddings = embedder.embed_documents(chunk_strings)
    database.upsert_vectors(chunks, embeddings)
    
    # Execution: Multilingual Query Routing
    user_query = "कपड़े पर GST कितना है?" # Querying in Hindi against English chunks
    query_vector = embedder.embed_query(user_query)
    candidates = database.query_top_k(query_vector, top_k=5)
    
    # Execution: Cross-lingual Reranking
    refined_context = reranker.rerank_candidates(user_query, candidates, top_n=2)
    context_strings = [c["content"] for c in refined_context]
    
    # Execution: Factual Synthesis
    final_answer = generator.generate_response(user_query, context_strings)
    
    print(f"\n✨ Generated Answer:\n{final_answer}")
    
    # Execution: Triangulation Engineering Evaluation Tracking
    test_case = {
        "question": user_query,
        "answer": final_answer,
        "contexts": context_strings,
        "ground_truth": "Supply includes all forms of supply for consideration in business, import of services, and specific activities in Schedule I without consideration."
    }
    
    # Workaround runtime attribute patch for old global evaluator calls inside Ragas 0.1.x
    evaluator.llm = evaluator.judge_llm 
    
    print("\n⚖️ Running Evaluation Stack...")
    report = evaluator.execute_complete_suite(test_case)
    print("\n📈 Final Telemetry Matrix Logs Captured:")
    print(report)

if __name__ == "__main__":
    main()