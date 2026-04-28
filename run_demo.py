import argparse
import subprocess
import sys
from pathlib import Path
from typing import List

from config import CHUNKS_FILE, EMBEDDINGS_FILE


def run_command(command: List[str]) -> None:
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def ensure_index() -> None:
    if CHUNKS_FILE.exists() and EMBEDDINGS_FILE.exists():
        print("Index found. Skipping ingest step.")
        return
    print("Index missing. Building index with ingest.py ...")
    run_command([sys.executable, "ingest.py"])


def main() -> None:
    parser = argparse.ArgumentParser(description="One-command launcher for BIS RAG demo.")
    parser.add_argument(
        "--mode",
        choices=["streamlit", "api", "both"],
        default="streamlit",
        help="Which service to run.",
    )
    parser.add_argument("--port", type=int, default=8000, help="API port for FastAPI mode.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    if Path.cwd() != project_root:
        print(f"Tip: run from project root: {project_root}")

    ensure_index()

    if args.mode == "streamlit":
        print("Starting Streamlit demo...")
        run_command([sys.executable, "-m", "streamlit", "run", "app.py"])
        return

    if args.mode == "api":
        print("Starting FastAPI service...")
        run_command([sys.executable, "-m", "uvicorn", "api:app", "--reload", "--port", str(args.port)])
        return

    print("Starting both services (Streamlit + FastAPI)...")
    api_process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api:app", "--reload", "--port", str(args.port)]
    )
    try:
        run_command([sys.executable, "-m", "streamlit", "run", "app.py"])
    finally:
        api_process.terminate()
        api_process.wait(timeout=10)


if __name__ == "__main__":
    main()
