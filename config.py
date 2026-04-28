from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
INDEX_DIR = BASE_DIR / "index"
LOGS_DIR = BASE_DIR / "logs"

RAW_DATA_FILE = DATA_DIR / "bis_standards.csv"
CHUNKS_FILE = INDEX_DIR / "chunks.jsonl"
EMBEDDINGS_FILE = INDEX_DIR / "embeddings.npy"
METADATA_FILE = INDEX_DIR / "metadata.json"
EVAL_FILE = DATA_DIR / "eval_queries.json"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GENERATION_MODEL = "google/flan-t5-small"

CHUNK_SIZE = 550
CHUNK_OVERLAP = 80
TOP_K = 5
RERANK_CANDIDATES = 8
ENABLE_CROSS_ENCODER = False
MAX_NEW_TOKENS = 96
FAST_DEMO_MODE = True
SEED = 42
