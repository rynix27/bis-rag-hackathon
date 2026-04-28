# BIS x Sigma Squad - Submission Pack

## Project Title

BIS Standards Discovery Assistant

## Team Name

riftstack

## Tagline

AI-powered RAG co-pilot that maps product descriptions to relevant BIS standards in seconds.

## 150-Word Abstract

Indian Micro and Small Enterprises (MSEs) often spend days manually identifying which Bureau of Indian Standards (BIS) regulations apply to their products. We built a hackathon-ready AI recommendation engine that dramatically reduces this effort using a Retrieval-Augmented Generation (RAG) pipeline. Our system ingests BIS standards data, chunks and embeds documents, retrieves the most relevant standards for a product query, reranks results for precision, and generates concise recommendations with rationale. The assistant is explainable by design: every recommendation is backed by retrieved evidence and similarity scores. We expose the solution through both a Streamlit demo interface and a FastAPI backend for easy integration into compliance workflows. We also evaluate quality using challenge-aligned metrics such as Hit Rate @3, MRR @5, and latency. This approach improves accessibility, reduces compliance discovery time, and creates a scalable foundation for faster regulatory readiness across thousands of Indian MSEs.

## Problem Statement

- MSE teams struggle to map products to the right BIS standards quickly.
- Manual search through standards documents is time-consuming and error-prone.
- Compliance delays can impact market readiness and quality assurance.

## Proposed Solution

- Natural-language input for product descriptions.
- Two-stage retrieval:
  - Hybrid semantic + lexical retrieval for recall.
  - Cross-encoder reranking for top-k precision.
- RAG generation layer returns top standards with one-line reasons.
- Explainable evidence panel with ranked retrieved chunks.

## Architecture (Form-Ready Paragraph)

Our architecture follows an end-to-end RAG design. Ingestion module (`ingest.py`) loads BIS standards data, converts records into chunks, and generates embeddings to build a local vector index. Retrieval module (`retriever.py`) performs hybrid ranking using semantic similarity and lexical overlap, then applies cross-encoder reranking to improve precision in the top results. Generation module (`rag.py`) synthesizes user-friendly recommendations from retrieved evidence with concise rationale. Evaluation module (`evaluate.py`) benchmarks retrieval and response quality using Hit Rate @3, MRR @5, and latency. The system is delivered via a Streamlit app (`app.py`) for live demonstrations and a FastAPI service (`api.py`) for integration into external platforms.

## Innovation (Form-Ready Paragraph)

The key innovation is practical precision for compliance use-cases: we combine fast hybrid retrieval with a second-stage cross-encoder reranker, which improves ranking quality for domain-specific standards terminology. Unlike black-box answers, our assistant provides evidence-backed recommendations with traceable retrieved passages and scores, making outputs more trustworthy for real-world compliance teams. This balance of speed, explainability, and ranking quality makes the prototype hackathon-feasible while still demonstrating production-oriented design.

## Deployment (Form-Ready Paragraph)

The solution runs fully locally with Python and open-source models, making it lightweight and easy to reproduce. `run_demo.py` provides one-command startup, automatically builds the index when missing, and launches either Streamlit, FastAPI, or both. For production, the same architecture can be deployed as containerized services with caching, managed model hosting, and monitoring for response latency and retrieval performance.

## Real-World Impact (Form-Ready Paragraph)

This assistant can reduce BIS standards discovery from days to minutes for MSE operators, consultants, and quality teams. Faster identification of relevant standards accelerates product readiness, lowers compliance friction, and improves consistency in documentation workflows. At scale, the platform can become a digital compliance co-pilot that supports inclusive growth by helping smaller businesses access regulatory intelligence previously limited by time and expertise constraints.

## Evaluation Metrics

- Hit Rate @3
- MRR @5
- End-to-end latency (ms)

### Latest Run (Current Local Setup)

- num_queries: 3
- hit_rate_at_3: 1.0
- mrr_at_5: 1.0
- avg_latency_ms: 3183.5

Command:

```bash
python evaluate.py
```

## Demo Script (Short Version)

1. Enter product description in the Streamlit app.
2. Click "Recommend Standards."
3. Show top BIS recommendations and one-line reasons.
4. Open evidence cards and highlight similarity + latency.
5. Close with impact: faster compliance for MSEs.

## Repository Highlights

- `ingest.py` - data ingestion and vector index creation
- `retriever.py` - hybrid retrieval + cross-encoder reranking
- `rag.py` - recommendation generation with rationale
- `evaluate.py` - metrics benchmarking
- `app.py` - Streamlit demo UI
- `api.py` - FastAPI backend
- `run_demo.py` - one-command launcher
- `PITCH_SCRIPT.md` and `PPT_ONE_PAGER.md` - presentation assets

## Optional Future Enhancements

- Add official full BIS corpus with richer metadata filters
- Multilingual support (English/Hindi) for broader usability
- Cross-encoder fine-tuning on BIS-labeled relevance pairs
- Human feedback loop for continuous retrieval improvement
