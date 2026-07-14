import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Doc Q&A Agent", page_icon="", layout="centered")
st.title(" Simple RAG Document Q&A Agent")
st.caption("Ask questions about the sample documents. Every answer is grounded in retrieved chunks with citations.")

# --- sidebar: index status & rebuild ---
with st.sidebar:
    st.header("Index")
    index_exists = os.path.exists("data/index.faiss")
    st.write("Status:", "[OK] Ready" if index_exists else "[X] Not built yet")
    if st.button("Rebuild index from sample_docs/"):
        with st.spinner("Building index..."):
            from rag_core import build_index
            n_chunks, n_docs = build_index()
        st.success(f"Indexed {n_chunks} chunks from {n_docs} documents.")

    st.divider()
    st.subheader("Sample questions")
    try:
        import json
        with open("questions.json") as f:
            qs = json.load(f)
        for q in qs[:6]:
            st.caption(f"- {q['question']}")
    except FileNotFoundError:
        pass

if not os.environ.get("GROQ_API_KEY"):
    st.warning("GROQ_API_KEY is not set. Add it to a `.env` file (see .env.example) before asking questions.")

question = st.text_input("Your question", placeholder="e.g. How many days of paid leave do employees get?")
top_k = st.slider("Number of chunks to retrieve", 2, 8, 4)

if st.button("Ask") and question.strip():
    if not os.path.exists("data/index.faiss"):
        st.error("No index found. Click 'Rebuild index' in the sidebar first.")
    else:
        with st.spinner("Retrieving relevant chunks and generating answer..."):
            try:
                from rag_core import generate_answer
                result = generate_answer(question, top_k=top_k)
            except Exception as e:
                st.error(f"Error: {e}")
                result = None

        if result:
            st.subheader("Answer")
            st.write(result["answer"])

            st.subheader("Sources retrieved")
            for s in result["sources"]:
                with st.expander(f"{s['label']} - {s['doc_name']} (chunk {s['chunk_index']}, similarity {s['score']})"):
                    st.write(s["excerpt"])
