# BIS Standards Discovery RAG (Hackathon-Ready)

AI-powered recommendation engine that maps product descriptions to the most relevant BIS standards for Indian MSEs.

## Problem

MSEs spend significant time manually searching BIS documentation to identify applicable standards for their products. This creates delays in compliance and increases operational friction.

## Solution

This project builds an end-to-end RAG pipeline:

1. Ingest BIS standards data (CSV)
2. Chunk and embed content
3. Retrieve top relevant standards for a user query
4. Generate concise recommendations with rationale
5. Evaluate with retrieval metrics (`Hit Rate @3`, `MRR @5`, latency)
6. Serve via a simple Streamlit app
7. Expose backend via FastAPI for integration

## Architecture

- `config.py`: Central settings and paths
- `utils.py`: Shared helpers (I/O, timing, directory setup)
- `ingest.py`: Dataset loading, chunking, embedding generation, index build
- `retriever.py`: Vector retrieval + hybrid semantic/lexical reranking (advanced feature)
- `rag.py`: Prompt construction and final recommendation generation
- `evaluate.py`: Automated metric benchmarking
- `app.py`: Streamlit demo UI
- `api.py`: FastAPI endpoints for programmatic usage
- `PITCH_SCRIPT.md`: 3-minute judging-aligned demo narrative
- `PPT_ONE_PAGER.md`: ready-to-paste slide content pack
- `SUBMISSION.md`: hackathon form-ready writeup pack
- `run_demo.py`: one-command launcher for app/API
- `data/eval_queries.json`: Sample evaluation set

## Advanced Feature Included

**Two-stage Retrieval** in `retriever.py`:

- Uses semantic embedding similarity as primary signal
- Adds lexical overlap score for precision on standards-specific terms
- Applies light diversity bias to reduce duplicate category recommendations
- Applies cross-encoder reranking for stronger top-k precision

This improves top-k relevance for short or noisy queries.

## Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Run

### 1) Build index

```bash
python ingest.py
```

If `data/bis_standards.csv` is missing, a small demo BIS dataset is auto-generated.

### 2) Evaluate retrieval quality

```bash
python evaluate.py
```

Expected output shape:

```text
Evaluation Results:
- num_queries: 3
- hit_rate_at_3: 1.0
- mrr_at_5: 1.0
- avg_latency_ms: 3183.5
```

### 3) Launch demo app

```bash
streamlit run app.py
```

### 4) Run backend API

```bash
uvicorn api:app --reload --port 8000
```

Test:

```bash
curl -X POST "http://127.0.0.1:8000/recommend" ^
  -H "Content-Type: application/json" ^
  -d "{\"query\":\"I manufacture reinforced concrete blocks using OPC cement and natural aggregates.\",\"top_k\":5}"
```

### 5) One-command launcher

```bash
# Starts Streamlit (builds index if missing)
python run_demo.py

# API only
python run_demo.py --mode api --port 8000

# Both API and Streamlit
python run_demo.py --mode both --port 8000
```

## Demo Flow

1. Enter product description
2. Click **Recommend Standards**
3. Review generated recommendations
4. Inspect retrieved evidence and similarity scores

## Notes for Submission

- Add official BIS dataset to `data/bis_standards.csv` with columns:
  - `standard_id`
  - `title`
  - `category`
  - `description`
  - `keywords` (optional)
- Include screenshots and evaluation table in your presentation.

## Improvement Ideas

1. Add metadata filters (category, year, standard type)
2. Add domain taxonomy-aware reranking for category-specific standards
3. Add query intent classifier (product type -> domain subset)
4. Add conversation memory for iterative compliance Q&A
5. Add caching and autoscaling for API deployment
