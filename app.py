import hashlib
import json
import os
from pathlib import Path

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader

load_dotenv()

# Configuration
EMBED_MODEL = "gemini-embedding-001"
GEN_MODEL = "gemini-3.5-flash-lite"
CACHE_DIR = Path(".embedding_cache")
CACHE_DIR.mkdir(exist_ok=True)
CACHE_FILE = CACHE_DIR / "streamlit_cache.json"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 4

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


# --- Helpers: Caching, Chunking, Embedding ---
def load_cache() -> dict:
    if CACHE_FILE.exists():
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    return {}


def save_cache(cache: dict) -> None:
    CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_text_from_pdf(uploaded_file) -> str:
    reader = PdfReader(uploaded_file)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks


def embed_texts(texts: list[str], cache: dict) -> list[np.ndarray]:
    vectors = []
    updated = False
    for t in texts:
        h = text_hash(t)
        if h in cache:
            vectors.append(np.array(cache[h], dtype=np.float32))
        else:
            resp = client.models.embed_content(model=EMBED_MODEL, contents=t)
            vec = resp.embeddings[0].values
            cache[h] = vec
            vectors.append(np.array(vec, dtype=np.float32))
            updated = True
    if updated:
        save_cache(cache)
    return vectors


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 0.0


def retrieve(query: str, chunks: list[dict], vectors: list[np.ndarray], top_k: int = TOP_K) -> list[dict]:
    resp = client.models.embed_content(model=EMBED_MODEL, contents=query)
    q_vec = np.array(resp.embeddings[0].values, dtype=np.float32)
    scored = [(cosine_similarity(q_vec, v), c) for v, c in zip(vectors, chunks)]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k]]


def generate_answer(query: str, retrieved_chunks: list[dict]) -> tuple[str, list[str]]:
    context = "\n\n".join(
       [f"]\n{c['text']}" for c in retrieved_chunks]
    )
    prompt = f"""You are DocuMind, a precise document Q&A assistant.
Answer the user's question using ONLY the provided context below.
GUARDRAIL: If the answer cannot be found in the provided context, say clearly:
"I cannot answer this based on the loaded documents."
Do NOT invent facts or use outside knowledge.

Context:
{context}

Question: {query}
Answer:"""

    resp = client.models.generate_content(model=GEN_MODEL, contents=prompt)
    sources = sorted({c["source"] for c in retrieved_chunks})
    return resp.text, sources


# --- Streamlit UI ---
st.set_page_config(page_title="DocuMind", page_icon="📄", layout="wide")
st.title("📄 DocuMind — Document Q&A")

# Initialize session state
for key, default in [
    ("chunks", []),
    ("vectors", []),
    ("doc_stats", {}),
    ("processed_files", set()),
    ("messages", []),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# File Uploader (Step 1 & 2)
uploaded_files = st.file_uploader(
    "Upload one or more PDF documents", type=["pdf"], accept_multiple_files=True
)

if uploaded_files:
    cache = load_cache()
    for f in uploaded_files:
        if f.name not in st.session_state.processed_files:
            with st.spinner(f"Processing {f.name}..."):
                raw_text = extract_text_from_pdf(f)
                text_chunks = chunk_text(raw_text)
                vecs = embed_texts(text_chunks, cache)

                for c_text, vec in zip(text_chunks, vecs):
                    st.session_state.chunks.append({"text": c_text, "source": f.name})
                    st.session_state.vectors.append(vec)

                st.session_state.doc_stats[f.name] = len(text_chunks)
                st.session_state.processed_files.add(f.name)

# Sidebar (Step 3)
with st.sidebar:
    st.header("Loaded Documents")
    if st.session_state.doc_stats:
        for doc_name, count in st.session_state.doc_stats.items():
            st.markdown(f"- **{doc_name}** — `{count}` chunks")
        st.caption(f"Total chunks indexed: {len(st.session_state.chunks)}")
    else:
        st.info("No documents loaded yet.")

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption(f"**Sources:** {', '.join(msg['sources'])}")

# Chat input (Step 1, 4, 5)
if prompt := st.chat_input("Ask a question about your uploaded PDFs..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if not st.session_state.chunks:
            answer = "Please upload at least one PDF before asking questions."
            sources = []
        else:
            with st.spinner("Searching documents..."):
                top_chunks = retrieve(
                    prompt, st.session_state.chunks, st.session_state.vectors
                )
                answer, sources = generate_answer(prompt, top_chunks)

        st.markdown(answer)
        if sources and "cannot answer this based on the loaded documents" not in answer.lower():
            st.caption(f"**Sources:** {', '.join(sources)}")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources if "cannot answer" not in answer.lower() else [],
        }
    )