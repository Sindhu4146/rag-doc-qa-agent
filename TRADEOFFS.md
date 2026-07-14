# Design Notes & Tradeoffs

## Embedding model: local MiniLM vs. hosted API embeddings
Chose `sentence-transformers/all-MiniLM-L6-v2` (runs on CPU, no API key, ~80MB download)
over an API-based embedding model (e.g. OpenAI). This keeps the project runnable offline
after the first model download, with zero embedding cost - important for a 24-hour build
where reviewers need to run it quickly. Tradeoff: retrieval quality is a step below larger
embedding models, especially on nuanced or paraphrased questions.

## Vector store: FAISS flat index vs. a managed vector DB (Chroma, Pinecone, Weaviate)
A flat `IndexFlatIP` (brute-force cosine similarity) is exact and simple to reason about,
with no extra service to run. For the sample doc set (tens of chunks), search is instant.
Tradeoff: this doesn't scale past a few hundred thousand chunks without switching to an
approximate index (IVF/HNSW) - a reasonable next step, not needed for this scope.

## Chunking: fixed-size character windows vs. semantic/sentence-aware splitting
Used a sliding window (800 chars, 150 overlap) rather than a sentence- or heading-aware
splitter. This is fast, dependency-light, and predictable, but can occasionally cut a
sentence across two chunks, which slightly hurts citation precision on edge cases. A
future improvement would chunk on paragraph/heading boundaries and cap by token count
rather than characters.

## LLM: Groq Llama 3 vs. GPT-4/Claude via API
Groq's `llama-3.3-70b-versatile` was chosen for speed (low latency, generous free tier)
and because it's already part of the existing toolchain. The prompt explicitly instructs
the model to answer only from provided context and to decline when the answer isn't in
the documents, which reduces (but doesn't eliminate) hallucination risk - no automated
faithfulness check is run on outputs in this version.

## Citation approach: inline [Source N] tags vs. structured JSON citations
Chose inline bracket citations in the generated text (matched against a numbered source
list shown in the UI) because it's simple to prompt for and easy for a human to verify by
expanding the source panel. A more rigorous approach would have the LLM return structured
JSON with per-claim source IDs, enabling automated citation-accuracy scoring - left as a
follow-up given the time budget.

## Retrieval depth: fixed top-k vs. adaptive/re-ranked retrieval
Top-k is a user-adjustable slider (default 4) rather than a fixed or dynamically-decided
value. There's no cross-encoder re-ranking step after the initial similarity search, so
retrieval quality depends entirely on the embedding model's first-pass ranking.

## What's explicitly NOT handled (honesty over hiding gaps)
- No OCR for scanned/image PDFs.
- No conversation memory - each question is independent.
- No automated evaluation harness scoring answers against `questions.json`'s
  `expected_source` field; verification was done manually.
- No incremental indexing - adding one new document means re-embedding everything.
- No guardrail against prompt injection if a malicious document is added to the corpus.
