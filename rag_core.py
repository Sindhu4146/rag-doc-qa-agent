"""
rag_core.py
Core building blocks for the Simple RAG Document Q&A Agent.

Pipeline:
  1. Load .txt/.pdf documents from a folder
  2. Split into overlapping chunks
  3. Embed chunks with a local sentence-transformers model
  4. Store vectors in a FAISS index (persisted to disk)
  5. At query time: embed the question, retrieve top-k chunks,
     pass them to Groq's Llama 3 with an instruction to cite sources
"""

import os
import json
import pickle
from dataclasses import dataclass, asdict
from typing import List

import numpy as np
# NOTE: faiss and sentence_transformers are imported lazily inside the functions
# that need them (build_index, _load_index, _get_model). This keeps chunk_text,
# load_documents, and build_prompt importable and unit-testable in any
# environment, even one without those (larger, slower-to-install) packages.

# ---------- Config ----------
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"   # small, fast, runs locally/CPU
CHUNK_SIZE = 800          # characters per chunk
CHUNK_OVERLAP = 150       # characters of overlap between chunks
TOP_K = 4                 # chunks retrieved per query

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
INDEX_PATH = os.path.join(DATA_DIR, "index.faiss")
META_PATH = os.path.join(DATA_DIR, "meta.pkl")


@dataclass
class Chunk:
    id: int
    doc_name: str
    chunk_index: int
    text: str


def _read_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def _read_pdf(path: str) -> str:
    from pypdf import PdfReader
    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def load_documents(folder: str) -> List[tuple]:
    """Returns list of (doc_name, full_text) for every supported file in folder."""
    docs = []
    for fname in sorted(os.listdir(folder)):
        fpath = os.path.join(folder, fname)
        if not os.path.isfile(fpath):
            continue
        if fname.lower().endswith(".txt"):
            docs.append((fname, _read_txt(fpath)))
        elif fname.lower().endswith(".pdf"):
            docs.append((fname, _read_pdf(fpath)))
    return docs


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Simple sliding-window character chunker. Good enough for a 24-hour build;
    see TRADEOFFS.md for why we didn't use a semantic/sentence-aware splitter."""
    text = " ".join(text.split())  # normalize whitespace
    if len(text) <= size:
        return [text] if text.strip() else []
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start = end - overlap
    return [c for c in chunks if c.strip()]


def build_index(folder: str = None):
    import faiss
    from sentence_transformers import SentenceTransformer

    folder = folder or os.path.join(os.path.dirname(__file__), "sample_docs")
    os.makedirs(DATA_DIR, exist_ok=True)

    documents = load_documents(folder)
    if not documents:
        raise ValueError(f"No .txt or .pdf files found in {folder}")

    model = SentenceTransformer(EMBED_MODEL_NAME)

    all_chunks: List[Chunk] = []
    cid = 0
    for doc_name, text in documents:
        for idx, ctext in enumerate(chunk_text(text)):
            all_chunks.append(Chunk(id=cid, doc_name=doc_name, chunk_index=idx, text=ctext))
            cid += 1

    texts = [c.text for c in all_chunks]
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    embeddings = embeddings.astype("float32")
    faiss.normalize_L2(embeddings)  # so inner product = cosine similarity

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, INDEX_PATH)
    with open(META_PATH, "wb") as f:
        pickle.dump([asdict(c) for c in all_chunks], f)

    print(f"Indexed {len(all_chunks)} chunks from {len(documents)} documents.")
    return len(all_chunks), len(documents)


def _load_index():
    import faiss

    if not os.path.exists(INDEX_PATH) or not os.path.exists(META_PATH):
        raise FileNotFoundError(
            "No index found. Run `python ingest.py` first to build the index."
        )
    index = faiss.read_index(INDEX_PATH)
    with open(META_PATH, "rb") as f:
        meta = pickle.load(f)
    return index, meta


_model_cache = None


def _get_model():
    from sentence_transformers import SentenceTransformer

    global _model_cache
    if _model_cache is None:
        _model_cache = SentenceTransformer(EMBED_MODEL_NAME)
    return _model_cache


def retrieve(question: str, top_k: int = TOP_K):
    import faiss

    index, meta = _load_index()
    model = _get_model()
    q_emb = model.encode([question], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(q_emb)
    scores, indices = index.search(q_emb, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        chunk = meta[idx]
        results.append({**chunk, "score": float(score)})
    return results


def build_prompt(question: str, chunks: List[dict]) -> str:
    context_blocks = []
    for i, c in enumerate(chunks, start=1):
        context_blocks.append(
            f"[Source {i}: {c['doc_name']}, chunk {c['chunk_index']}]\n{c['text']}"
        )
    context = "\n\n".join(context_blocks)

    prompt = f"""You are a document Q&A assistant. Answer the question using ONLY the
context provided below. If the answer is not contained in the context, say
"I don't have enough information in the provided documents to answer that."

For every factual claim in your answer, cite the source in square brackets
like [Source 1], [Source 2], etc., matching the numbering below. Use the
minimum number of citations needed.

Context:
{context}

Question: {question}

Answer (with inline [Source N] citations):"""
    return prompt


def generate_answer(question: str, top_k: int = TOP_K):
    from groq import Groq

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError("GROQ_API_KEY environment variable is not set.")

    chunks = retrieve(question, top_k=top_k)
    if not chunks:
        return {
            "answer": "I don't have enough information in the provided documents to answer that.",
            "sources": [],
        }

    prompt = build_prompt(question, chunks)
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=600,
    )
    answer_text = response.choices[0].message.content

    sources = [
        {
            "label": f"Source {i+1}",
            "doc_name": c["doc_name"],
            "chunk_index": c["chunk_index"],
            "score": round(c["score"], 3),
            "excerpt": c["text"][:300] + ("..." if len(c["text"]) > 300 else ""),
        }
        for i, c in enumerate(chunks)
    ]

    return {"answer": answer_text, "sources": sources}
