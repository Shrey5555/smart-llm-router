import json
import time
import os
from dotenv import load_dotenv

load_dotenv()

# THE MISSING IMPORTS: Tell this script where your decoupled modules live
from src.retrieval.embedder import MultilingualEmbedder
from src.retrieval.searcher import VectorSearchEngine
from src.retrieval.reranker import MultilingualReranker
from src.generation.synthesizer import ResponseSynthesizer
from src.evaluation.evaluate import RAGEvaluator

def calculate_averages(results: list) -> dict:
    if not results:
        return {}
    
    keys = ["ragas_faithfulness", "ragas_relevancy", "ragas_precision", "bert_score_f1", "llm_judge_score"]
    averages = {}
    for key in keys:
        valid_scores = [r[key] for r in results if r.get(key) is not None and str(r.get(key)) != 'nan']
        if valid_scores:
            averages[f"avg_{key}"] = sum(valid_scores) / len(valid_scores)
        else:
            averages[f"avg_{key}"] = 0.0
    return averages

def run_evaluation_batch(dataset: list, batch_name: str, components: dict):
    print(f"\n" + "="*60)
    print(f"🚀 STARTING BATCH: {batch_name.upper()} ({len(dataset)} Questions)")
    print("="*60)
    
    completed_results = []
    
    for i, item in enumerate(dataset):
        print(f"\n--- {batch_name} | Question {i+1}/{len(dataset)} ---")
        print(f"Q: {item['question']}")
        
        try:
            # 1. E2E Retrieval
            print("🔍 Retrieving context from Vector DB...")
            query_vector = components["embedder"].embed_query(item["question"])
            candidates = components["database"].query_top_k(query_vector, top_k=5)
            
            refined_context = components["reranker"].rerank_candidates(item["question"], candidates, top_n=2)
            actual_contexts = [c["content"] for c in refined_context]
            
            # 2. Generation
            print("⏳ Generating answer...")
            generated_answer = components["synthesizer"].generate_response(item["question"], actual_contexts)
            
            # 3. Evaluation
            print("⚖️ Evaluating E2E Pipeline...")
            test_case = {
                "question": item["question"],
                "answer": generated_answer,
                "contexts": actual_contexts,
                "ground_truth": item["ground_truth"]
            }
            metrics = components["evaluator"].execute_complete_suite(test_case)
            metrics["question_id"] = item["id"]
            completed_results.append(metrics)
            
            print(f"✅ Success | Judge: {metrics['llm_judge_score']}/5 | BERT F1: {metrics['bert_score_f1']:.4f}")
            time.sleep(5)  # API Throttling
            
        except Exception as e:
            print(f"\n⚠️ CIRCUIT BREAKER TRIPPED in {batch_name}: {str(e)}")
            break

    # Aggregation
    if completed_results:
        averages = calculate_averages(completed_results)
        os.makedirs("benchmarks", exist_ok=True)
        filename = f"benchmarks/{batch_name}_results.json"
        
        with open(filename, "w") as f:
            json.dump({
                "total_processed": len(completed_results),
                "averages": averages,
                "raw_results": completed_results
            }, f, indent=4)
        print(f"\n💾 {batch_name.upper()} report saved to {filename}")

def main():
    # 1. Initialize Pipeline Components
    components = {
        "embedder": MultilingualEmbedder(),
        "database": VectorSearchEngine(),
        "reranker": MultilingualReranker(),
        "synthesizer": ResponseSynthesizer(),
        "evaluator": RAGEvaluator()
    }
    components["evaluator"].llm = components["evaluator"].judge_llm
    
    # 2. Load Dataset
    try:
        with open("data/eval_dataset.json", "r", encoding="utf-8") as f:
            full_dataset = json.load(f)
    except FileNotFoundError:
        print("❌ Error: data/eval_dataset.json not found.")
        return

    # 3. Auto-Populate Database (Mocking Ingestion)
    print("📥 Populating Vector DB with all contexts...")
    all_unique_contexts = set()
    for item in full_dataset:
        for ctx in item.get("contexts", []):
            all_unique_contexts.add(ctx)
            
    chunks = [{"content": c, "metadata": {}} for c in all_unique_contexts]
    if chunks:
        embeddings = components["embedder"].embed_documents([c["content"] for c in chunks])
        components["database"].upsert_vectors(chunks, embeddings)

    # 4. Cohort Splitting
    # Convert IDs to int safely just in case they are strings in the JSON
    english_dataset = [item for item in full_dataset if int(item.get("id", 0)) <= 100]
    indic_dataset = [item for item in full_dataset if int(item.get("id", 0)) >= 101]

    # 5. Execute Batches
    if english_dataset:
        run_evaluation_batch(english_dataset, "english_baseline", components)
    if indic_dataset:
        run_evaluation_batch(indic_dataset, "indic_baseline", components)

    print("\n🏁 ALL BATCHES COMPLETED.")

if __name__ == "__main__":
    main()