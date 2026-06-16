# Multilingual RAG Engine (Indic NLP Optimized)

A production-grade Retrieval-Augmented Generation (RAG) pipeline designed to process complex legal documents (Indian CGST Circulars) and answer user queries across English, Hindi, and Hinglish. 

Built as Portfolio Project 2 of the AI Engineering Mastery Plan.

## Architecture Highlights
* **Decoupled Modular Design:** Strict separation of Ingestion, Retrieval, Generation, and Evaluation layers.
* **Cross-Lingual Retrieval:** Utilizes Cohere's `embed-multilingual-v3.0` to project English corpus chunks and Hindi/Hinglish queries into a shared vector space, eliminating the need for query translation.
* **Structural Chunking:** Defends against Indic token-bloat (Hindi text consumes ~2.36x more tokens than English) by chunking on structural boundaries rather than strict token limits to prevent semantic fragmentation.
* **Hybrid Reranking:** Implements a two-stage retrieval pipeline, fetching top-K with cosine similarity and refining with a cross-encoder (`rerank-multilingual-v3.0`).

## Evaluation Triangulation (Baseline Metrics)

Evaluation is automated using a Triangulation Matrix: semantic vectors (BERTScore), strict hallucination checks (Ragas), and a human proxy Judge LLM (Llama 3.3 70B).

### Domain Pipeline Cohort Analysis (GST Circulars)
*Benchmark executed over 130 queries via an automated E2E pipeline with rate-limit circuit breakers.*

| Metric | English Cohort (n=100) | Indic Cohort (n=30) | Notes on Degradation |
|---|---|---|---|
| **Context Precision** | 0.672 | 0.583 | Cohere handles cross-lingual semantic matching well with minimal degradation. |
| **BERTScore F1** | 0.844 | 0.788 | High semantic overlap maintained across languages. |
| **LLM-as-Judge (1-5)**| 3.53 | 3.23 | Factual completeness drops slightly when synthesizing English context into Indic outputs. |
| **Ragas Relevancy** | 0.530 | 0.272 | *Critical finding:* Significant drop. Generation LLM struggles to map complex Hinglish intent to English legal facts without explicit translation instructions. |

*Note: Next iteration targets prompt refactoring in the `generation` module to explicitly enforce language-matching (translating English context to the user's native query language) to recover the Relevancy score.*

## Project Structure
```text
src/
├── ingest/         # Structural text chunking
├── retrieval/      # Cohere Multilingual Embeddings + Vector Search
├── generation/     # Llama-3.3-Nemotron Synthesis
└── evaluation/     # RAGAS + BERTScore + LLM Judge Pipeline