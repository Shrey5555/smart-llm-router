import os
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import OllamaEmbeddings
from bert_score import score as b_score
import json

class RAGEvaluator:
    def __init__(self):
        self.judge_llm = ChatOpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=os.getenv("NVIDIA_API_KEY"),
            model="nvidia/llama-3.3-nemotron-super-49b-v1.5",
            temperature=0.0
        )
        self.judge_embeddings = OllamaEmbeddings(
            base_url="http://localhost:11434", 
            model="nomic-embed-text"
        )

    def run_llm_judge(self, question: str, answer: str, ground_truth: str) -> int:
        prompt = f"""
        Compare the GENERATED ANSWER against the GROUND TRUTH for the given QUESTION.
        QUESTION: {question}
        GROUND TRUTH: {ground_truth}
        GENERATED ANSWER: {answer}
        
        Rate the answer from 1 to 5:
        1: Wrong or hallucinates.
        2: Major omissions of critical legal facts or schedules.
        3: Partially correct but lacks nuances.
        4: Mostly correct but missing minor context.
        5: Completely accurate extraction.
        
        Respond with ONLY a single integer.
        """
        try:
            res = self.judge_llm.invoke(prompt)
            return int(res.content.strip())
        except Exception:
            return 2

    def execute_complete_suite(self, test_case: dict) -> dict:
        # Ragas formatting configuration
        dataset = Dataset.from_list([test_case])
        ragas_res = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy, context_precision],
            llm=self.llm, # Fallback mapping injection for v0.1.22
            embeddings=self.judge_embeddings
        )
        
        # Local BertScore execution
        _, _, F1 = b_score([test_case["answer"]], [test_case["ground_truth"]], lang="en", verbose=False)
        
        # Human Proxy Logic Execution
        j_score = self.run_llm_judge(test_case["question"], test_case["answer"], test_case["ground_truth"])
        
        metrics = {
            "ragas_faithfulness": float(ragas_res["faithfulness"]),
            "ragas_relevancy": float(ragas_res["answer_relevancy"]),
            "ragas_precision": float(ragas_res["context_precision"]),
            "bert_score_f1": float(F1.mean()),
            "llm_judge_score": j_score
        }
        
        # Save metrics to disc immediately to build project telemetry logs
        os.makedirs("benchmarks", exist_ok=True)
        with open("benchmarks/eval_results.json", "w") as f:
            json.dump(metrics, f, indent=4)
            
        return metrics