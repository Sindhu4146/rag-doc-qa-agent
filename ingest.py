"""
ingest.py
Run this once (or whenever documents change) to build the FAISS index.

Usage:
    python ingest.py                     # indexes ./sample_docs
    python ingest.py --folder my_docs    # indexes a custom folder
"""

import argparse
from rag_core import build_index

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default=None, help="Folder containing .txt/.pdf docs")
    args = parser.parse_args()

    n_chunks, n_docs = build_index(args.folder)
    print(f"Done. {n_docs} document(s) -> {n_chunks} chunk(s). Index saved to data/index.faiss")
