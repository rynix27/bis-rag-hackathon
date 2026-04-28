import argparse
from typing import Dict, List

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CHUNKS_FILE,
    DATA_DIR,
    EMBEDDING_MODEL,
    EMBEDDINGS_FILE,
    INDEX_DIR,
    METADATA_FILE,
    RAW_DATA_FILE,
)
from utils import ensure_dirs, write_json, write_jsonl


def make_dummy_dataset() -> pd.DataFrame:
    rows = [
        {
            "standard_id": "IS 383:2016",
            "title": "Coarse and fine aggregate for concrete",
            "category": "Aggregates",
            "description": "Covers grading, quality, and testing requirements for natural and manufactured aggregates for concrete.",
            "keywords": "aggregate, concrete, grading, sieve, fineness modulus",
        },
        {
            "standard_id": "IS 269:2015",
            "title": "Ordinary Portland Cement specification",
            "category": "Cement",
            "description": "Defines chemical and physical requirements of ordinary Portland cement and conformity criteria.",
            "keywords": "cement, compressive strength, setting time, clinker",
        },
        {
            "standard_id": "IS 2062:2011",
            "title": "Hot rolled medium and high tensile structural steel",
            "category": "Steel",
            "description": "Specification for weldable structural steel with mechanical, chemical, and dimensional criteria.",
            "keywords": "steel, tensile, structural, yield strength, welding",
        },
        {
            "standard_id": "IS 456:2000",
            "title": "Plain and reinforced concrete code of practice",
            "category": "Concrete",
            "description": "General structural design and durability provisions for plain and reinforced concrete.",
            "keywords": "reinforced concrete, structural design, durability, mix design",
        },
    ]
    return pd.DataFrame(rows)


def load_dataset() -> pd.DataFrame:
    ensure_dirs([DATA_DIR])
    if RAW_DATA_FILE.exists():
        return pd.read_csv(RAW_DATA_FILE)

    df = make_dummy_dataset()
    df.to_csv(RAW_DATA_FILE, index=False)
    return df


def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    words = text.split()
    if len(words) <= chunk_size:
        return [text]

    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        chunk = words[i : i + chunk_size]
        if not chunk:
            break
        chunks.append(" ".join(chunk))
        if i + chunk_size >= len(words):
            break
    return chunks


def build_chunks(df: pd.DataFrame) -> List[Dict]:
    docs: List[Dict] = []
    for _, row in df.iterrows():
        merged_text = (
            f"Standard ID: {row['standard_id']}. "
            f"Title: {row['title']}. "
            f"Category: {row['category']}. "
            f"Description: {row['description']}. "
            f"Keywords: {row.get('keywords', '')}."
        )
        for idx, text_chunk in enumerate(chunk_text(merged_text, CHUNK_SIZE, CHUNK_OVERLAP)):
            docs.append(
                {
                    "chunk_id": f"{row['standard_id']}_chunk_{idx}",
                    "standard_id": row["standard_id"],
                    "title": row["title"],
                    "category": row["category"],
                    "text": text_chunk,
                }
            )
    return docs


def build_index() -> None:
    ensure_dirs([INDEX_DIR])
    df = load_dataset()
    docs = build_chunks(df)

    model = SentenceTransformer(EMBEDDING_MODEL)
    texts = [d["text"] for d in docs]
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)

    write_jsonl(CHUNKS_FILE, docs)
    np.save(EMBEDDINGS_FILE, embeddings)
    write_json(
        METADATA_FILE,
        {
            "embedding_model": EMBEDDING_MODEL,
            "num_docs": len(docs),
            "vector_dim": int(embeddings.shape[1]),
        },
    )
    print(f"Index built with {len(docs)} chunks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest BIS standards dataset and build vector index.")
    _ = parser.parse_args()
    build_index()
