# Simple RAG Document Q&A Agent

A minimal, end-to-end Retrieval-Augmented Generation agent: ask questions about a folder of
documents and get answers grounded in retrieved chunks, with inline citations back to the
source document and chunk.

## How it works

```
sample_docs/*.txt  --chunk-->  embeddings (local)  --> FAISS index (data/)
                                                              |
question --embed--> similarity search --> top-k chunks --> Groq Llama 3 --> cited answer
```

- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`, runs locally/CPU, no API cost.
- **Vector store**: FAISS (in-memory, flat index, cosine similarity via normalized inner product).
- **LLM**: Groq's `llama-3.3-70b-versatile`, prompted to answer only from context and cite
  `[Source N]` for every claim.
- **UI**: Streamlit - enter a question, see the answer and the exact chunks it was grounded in.

## Setup (5 minutes)

1. **Clone/copy this folder**, then create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Get a free Groq API key**: https://console.groq.com/keys

3. **Set the environment variable**:
   ```bash
   cp .env.example .env
   # then edit .env and paste your key into GROQ_API_KEY=...
   ```

4. **Build the index** (uses the 3 sample docs in `sample_docs/` by default):
   ```bash
   python ingest.py
   ```
   You should see: `Indexed N chunks from 3 documents.`

5. **Run the app**:
   ```bash
   streamlit run app.py
   ```
   Open the local URL Streamlit prints (usually http://localhost:8501).

6. Try the questions in `questions.json`, or ask your own.

## Using your own documents

Replace the files in `sample_docs/` with your own `.txt` or `.pdf` files (or point `ingest.py`
at another folder: `python ingest.py --folder my_docs`), then re-run `python ingest.py` to
rebuild the index. Click "Rebuild index" in the app sidebar as a shortcut instead of restarting.

## Files

| File | Purpose |
|---|---|
| `rag_core.py` | Chunking, embedding, indexing, retrieval, prompt construction, generation |
| `ingest.py` | CLI to (re)build the FAISS index |
| `app.py` | Streamlit UI |
| `questions.json` | 10-question test set covering factual lookup, cross-document, summarization, and out-of-scope cases |
| `sample_docs/` | 3 sample internal-policy documents used for testing |
| `TRADEOFFS.md` | Design decisions and known limitations |

## Known limitations

- Chunking is character-based, not sentence/semantic aware - it can occasionally split a
  sentence mid-way. See `TRADEOFFS.md`.
- FAISS index is rebuilt from scratch each time (`ingest.py`), not incrementally updated.
- No re-ranking step after retrieval - top-k is purely cosine similarity from MiniLM embeddings.
- Tested only on `.txt` and text-based `.pdf` files; scanned/image-only PDFs are not OCR'd.
- Single-turn Q&A - no conversation memory across questions yet.
