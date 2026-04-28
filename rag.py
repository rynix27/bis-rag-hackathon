from dataclasses import asdict, dataclass
from typing import Dict, List

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from config import FAST_DEMO_MODE, GENERATION_MODEL, MAX_NEW_TOKENS, RERANK_CANDIDATES, TOP_K
from retriever import BISRetriever, RetrievalResult


@dataclass
class RAGResponse:
    query: str
    answer: str
    rationale: str
    retrieved: List[Dict]


class BISRAGPipeline:
    def __init__(self, top_k: int = TOP_K, rerank_candidates: int = RERANK_CANDIDATES) -> None:
        self.top_k = top_k
        self.rerank_candidates = rerank_candidates
        self.retriever = BISRetriever()
        self.tokenizer = AutoTokenizer.from_pretrained(GENERATION_MODEL)
        self.generator = AutoModelForSeq2SeqLM.from_pretrained(GENERATION_MODEL)

    def _build_prompt(self, query: str, docs: List[RetrievalResult]) -> str:
        context = "\n".join(
            [
                f"[{i + 1}] {d.standard_id} | {d.title} | {d.category}\n"
                f"Details: {d.text}"
                for i, d in enumerate(docs)
            ]
        )

        return (
            "You are a BIS standards assistant for Indian MSEs.\n"
            "Given product requirement and retrieved standards context, recommend top 3-5 best matching standards.\n"
            "Return concise answer with standard IDs and one-line reason per standard.\n\n"
            f"User query:\n{query}\n\n"
            f"Retrieved context:\n{context}\n\n"
            "Output format:\n"
            "Recommendations:\n"
            "- <standard id>: <reason>\n"
            "- ...\n"
            "Rationale: <short overall justification>"
        )

    def answer(self, query: str) -> RAGResponse:
        hits = self.retriever.search(query, top_k=self.top_k, rerank_candidates=self.rerank_candidates)
        prompt = self._build_prompt(query, hits)
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        output_ids = self.generator.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            num_beams=1 if FAST_DEMO_MODE else 2,
        )
        output = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        if "IS " not in output:
            fallback_lines = [f"- {h.standard_id}: {h.title}" for h in hits[: min(5, len(hits))]]
            output = "Recommendations:\n" + "\n".join(fallback_lines)

        rationale = "Retrieved standards are ranked by semantic match against the product description."
        retrieved = [{**asdict(h), "score": round(h.score, 4)} for h in hits]

        return RAGResponse(query=query, answer=output, rationale=rationale, retrieved=retrieved)
