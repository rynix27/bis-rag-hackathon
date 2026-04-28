# BIS Standards Discovery Assistant - Slide Content Pack

## Slide 1 - Title

**BIS Standards Discovery Assistant**  
AI-powered RAG engine for faster MSE compliance

Team: `riftstack`  
Hackathon: BIS x Sigma Squad AI Hackathon

---

## Slide 2 - Problem

- MSEs spend days manually finding applicable BIS standards.
- Compliance discovery is fragmented and hard to navigate.
- Delays impact product launch speed and audit readiness.

**Need:** A fast, accurate, explainable standards recommendation assistant.

---

## Slide 3 - Solution

- User submits product description in natural language.
- System retrieves top relevant BIS documents from indexed corpus.
- RAG layer returns top 3-5 recommendations with rationale.
- Evidence cards make output auditable and easy to trust.

**Outcome:** Compliance discovery in seconds, not days.

---

## Slide 4 - Architecture

- **Ingestion:** `ingest.py` -> chunk + embed BIS standards.
- **Retrieval:** `retriever.py` -> semantic + lexical hybrid retrieval.
- **Advanced Ranking:** cross-encoder reranking for top-k precision.
- **Generation:** `rag.py` -> recommendation text + rationale.
- **Interfaces:** `app.py` (Streamlit) + `api.py` (FastAPI).

---

## Slide 5 - Demo Script

1. Input query: "I manufacture reinforced concrete blocks using OPC cement and natural aggregates."
2. Click recommend.
3. Show ranked BIS standards with one-line reasoning.
4. Open retrieved evidence pane and similarity scores.
5. Highlight response latency and explainability.

---

## Slide 6 - Evaluation (Judging Alignment)

- **Hit Rate @3:** Measures if relevant standard appears in top 3.
- **MRR @5:** Measures rank quality among top 5.
- **Latency:** End-to-end response speed for usability.

Use `python evaluate.py` to print benchmark summary.

**Current local benchmark (demo dataset):**
- Hit Rate @3: 1.0
- MRR @5: 1.0
- Avg latency: 3183.5 ms

---

## Slide 7 - Innovation + Impact

- Two-stage retrieval boosts practical relevance.
- Explainable evidence-backed recommendations.
- API-ready design for integration into compliance portals.

**Impact:** Accelerates compliance discovery for thousands of Indian MSEs.

---

## Slide 8 - Roadmap

- Add full official BIS dataset + metadata filtering.
- Add multilingual support (English + Hindi).
- Add stronger evaluation benchmark and human feedback loop.
- Deploy with caching + monitoring for production.

---

## Backup Q&A

- **How do you ensure trust?**  
  Recommendations are grounded in retrieved BIS evidence.

- **How is this scalable?**  
  FastAPI + vector index architecture supports production deployment.

- **What makes this different?**  
  Hybrid retrieval + cross-encoder reranking + explainable output.
