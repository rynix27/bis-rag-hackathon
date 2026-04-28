import argparse
import statistics
from typing import Dict, List

from config import EVAL_FILE
from rag import BISRAGPipeline
from utils import read_json, timed_call


def hit_at_k(retrieved_ids: List[str], expected_ids: List[str], k: int) -> float:
    top_k = set(retrieved_ids[:k])
    return 1.0 if any(eid in top_k for eid in expected_ids) else 0.0


def reciprocal_rank(retrieved_ids: List[str], expected_ids: List[str], k: int) -> float:
    for idx, sid in enumerate(retrieved_ids[:k], start=1):
        if sid in expected_ids:
            return 1.0 / idx
    return 0.0


def evaluate_queries(eval_rows: List[Dict]) -> Dict:
    pipeline = BISRAGPipeline(top_k=5)
    hits, mrrs, latencies = [], [], []

    for row in eval_rows:
        response, latency_ms = timed_call(pipeline.answer, row["query"])
        retrieved_ids = [d["standard_id"] for d in response.retrieved]
        expected_ids = row["expected_standard_ids"]
        hits.append(hit_at_k(retrieved_ids, expected_ids, k=3))
        mrrs.append(reciprocal_rank(retrieved_ids, expected_ids, k=5))
        latencies.append(latency_ms)

    return {
        "num_queries": len(eval_rows),
        "hit_rate_at_3": round(sum(hits) / len(hits), 4) if hits else 0.0,
        "mrr_at_5": round(sum(mrrs) / len(mrrs), 4) if mrrs else 0.0,
        "avg_latency_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate BIS RAG retrieval/generation quality.")
    parser.add_argument("--eval_file", type=str, default=str(EVAL_FILE), help="JSON file with eval queries.")
    args = parser.parse_args()
    rows = read_json(args.eval_file)
    results = evaluate_queries(rows)
    print("Evaluation Results:")
    for k, v in results.items():
        print(f"- {k}: {v}")
