from typing import Any, Dict, List

from fastapi import FastAPI
from pydantic import BaseModel, Field

from config import ENABLE_CROSS_ENCODER, FAST_DEMO_MODE, GENERATION_MODEL
from rag import BISRAGPipeline
from utils import timed_call


app = FastAPI(
    title="BIS Standards Discovery API",
    description="RAG-powered BIS standards recommendation service for MSE compliance support.",
    version="1.0.0",
)

pipeline = BISRAGPipeline(top_k=5)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=8, description="Product description or compliance query")
    top_k: int = Field(default=5, ge=3, le=10, description="Number of standards to return")


class QueryResponse(BaseModel):
    query: str
    answer: str
    rationale: str
    retrieved: List[Dict[str, Any]]
    latency_ms: float


@app.get("/health")
def health() -> Dict[str, str]:
    return {
        "status": "ok",
        "generation_model": GENERATION_MODEL,
        "cross_encoder_enabled": str(ENABLE_CROSS_ENCODER).lower(),
        "fast_demo_mode": str(FAST_DEMO_MODE).lower(),
    }


@app.post("/recommend", response_model=QueryResponse)
def recommend(payload: QueryRequest) -> QueryResponse:
    response, latency_ms = timed_call(pipeline.answer, payload.query)
    return QueryResponse(
        query=response.query,
        answer=response.answer,
        rationale=response.rationale,
        retrieved=response.retrieved[: payload.top_k],
        latency_ms=round(latency_ms, 2),
    )
