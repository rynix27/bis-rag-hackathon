# 3-Minute Hackathon Pitch Script

## 0:00 - 0:30 | Problem

"Indian MSEs struggle to identify applicable BIS standards quickly. Manual discovery can take days, slows product launches, and increases compliance risk."

## 0:30 - 1:10 | Solution

"We built a BIS Standards Discovery Assistant using RAG.  
The user enters a product description, and our system retrieves and recommends the top BIS standards with clear rationale in seconds."

## 1:10 - 1:50 | Architecture Walkthrough

- `ingest.py`: builds a searchable knowledge index from BIS documents.
- `retriever.py`: hybrid retrieval (semantic + lexical) for high recall.
- **Advanced layer**: cross-encoder reranking improves precision for top results.
- `rag.py`: generates user-friendly recommendations from retrieved evidence.
- `app.py` and `api.py`: Streamlit demo + FastAPI service for integration.

## 1:50 - 2:30 | Demo Flow

1. Enter example: "I manufacture reinforced concrete blocks using OPC cement and natural aggregates."
2. Click recommend.
3. Show top standards (example: `IS 383`, `IS 269`, `IS 456`) with one-line reasons.
4. Highlight evidence cards and response latency.

## 2:30 - 2:50 | Evaluation Metrics

"We benchmarked using hackathon-aligned metrics:
- Hit Rate @3
- MRR @5
- Latency

These metrics prove both retrieval quality and usability in real workflows."

## 2:50 - 3:00 | Impact + Closing

"This can reduce compliance discovery time from days to minutes for thousands of MSEs.  
With official BIS datasets and deployment, it becomes a practical compliance co-pilot."

---

## Q&A Backup Lines

- "Why this is reliable?" -> "Every recommendation is grounded in retrieved BIS evidence."
- "How scalable?" -> "FastAPI + vector index supports production deployment and caching."
- "What next?" -> "Metadata filters, larger curated benchmark, multilingual support, and policy updates."
