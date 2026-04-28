from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from config import (
    CHUNKS_FILE,
    EMBEDDING_MODEL,
    EMBEDDINGS_FILE,
    ENABLE_CROSS_ENCODER,
    RERANKER_MODEL,
)
from utils import read_jsonl


@dataclass
class RetrievalResult:
    standard_id: str
    title: str
    category: str
    text: str
    score: float


class BISRetriever:
    def __init__(
        self,
        embedding_model: str = EMBEDDING_MODEL,
        use_cross_encoder: bool = ENABLE_CROSS_ENCODER,
        reranker_model: str = RERANKER_MODEL,
    ) -> None:
        self.encoder = SentenceTransformer(embedding_model)
        self.use_cross_encoder = use_cross_encoder
        self.reranker: Optional[CrossEncoder] = None
        self.reranker_model = reranker_model
        self.docs = read_jsonl(CHUNKS_FILE)
        self.embeddings = np.load(EMBEDDINGS_FILE)

        if len(self.docs) != len(self.embeddings):
            raise ValueError("Chunks and embeddings length mismatch.")

    def search(self, query: str, top_k: int = 5, rerank_candidates: int = 12) -> List[RetrievalResult]:
        q = self.encoder.encode([query], normalize_embeddings=True)[0]
        semantic_scores = self.embeddings @ q
        lexical_scores = self._lexical_overlap_scores(query)
        # Advanced feature: dynamic hybrid scoring for better precision
        scores = 0.8 * semantic_scores + 0.2 * lexical_scores
        top_idx = np.argsort(scores)[::-1][: max(rerank_candidates, top_k)]

        candidates: List[Tuple[Dict, float]] = []
        seen_categories = set()
        for idx in top_idx:
            row: Dict = self.docs[int(idx)]
            category = row["category"]
            score = float(scores[idx])
            # Encourage category diversity to avoid redundant recommendations
            if category in seen_categories:
                score *= 0.97
            else:
                seen_categories.add(category)
            candidates.append((row, score))

        reranked_candidates = self._rerank_with_cross_encoder(query, candidates)
        results = [
            RetrievalResult(
                standard_id=row["standard_id"],
                title=row["title"],
                category=row["category"],
                text=row["text"],
                score=float(score),
            )
            for row, score in reranked_candidates[:top_k]
        ]
        return results

    def _lexical_overlap_scores(self, query: str) -> np.ndarray:
        q_tokens = set(query.lower().split())
        scores = np.zeros(len(self.docs), dtype=np.float32)
        for i, doc in enumerate(self.docs):
            d_tokens = set(doc["text"].lower().split())
            union_size = len(q_tokens | d_tokens) or 1
            scores[i] = len(q_tokens & d_tokens) / union_size
        return scores

    def _rerank_with_cross_encoder(
        self,
        query: str,
        candidates: List[Tuple[Dict, float]],
    ) -> List[Tuple[Dict, float]]:
        if not candidates:
            return []

        if not self.use_cross_encoder:
            return sorted(candidates, key=lambda x: x[1], reverse=True)

        try:
            if self.reranker is None:
                self.reranker = CrossEncoder(self.reranker_model)

            pairs = [(query, row["text"]) for row, _ in candidates]
            ce_scores = self.reranker.predict(pairs)

            fused = []
            for (row, hybrid_score), ce_score in zip(candidates, ce_scores):
                # Cross-encoder adds stronger query-doc relevance on top of fast retrieval.
                fused_score = 0.65 * float(hybrid_score) + 0.35 * float(ce_score)
                fused.append((row, fused_score))
            return sorted(fused, key=lambda x: x[1], reverse=True)
        except Exception:
            # Keep the app robust for low-resource systems.
            return sorted(candidates, key=lambda x: x[1], reverse=True)
