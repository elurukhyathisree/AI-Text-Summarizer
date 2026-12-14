import os
import json
import time
import hashlib
import numpy as np
from pathlib import Path
from pypdf import PdfReader
from google import genai
from google.genai import types
from google.genai.errors import ServerError
from dotenv import load_dotenv

load_dotenv()

# Initialize the Google Gen AI SDK client
client = genai.Client()

CACHE_DIR = Path(".embedding_cache")
CACHE_DIR.mkdir(exist_ok=True)


# 1. Extract full text from a PDF
def extract_text(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    pages_text = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages_text.append(text)
    return "\n".join(pages_text)


# 2. Split text into overlapping chunks with source metadata
def chunk_text(text: str, source_name: str, size: int = 500, overlap: int = 50) -> list[dict]:
    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = start + size
        chunk_str = text[start:end].strip()
        if chunk_str:
            chunks.append({
                "source": source_name,
                "text": chunk_str
            })
        start += (size - overlap)

    return chunks


# 3. Generate embeddings using Gemini's current embedding model
def embed(text: str) -> list[float]:
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    return response.embeddings[0].values


def embed_batch(texts: list[str]) -> list[list[float]]:
    all_embeddings = []
    for i in range(0, len(texts), 100):
        batch = texts[i:i + 100]
        response = client.models.embed_content(
            model="gemini-embedding-001",
            contents=batch,
        )
        all_embeddings.extend([emb.values for emb in response.embeddings])
    return all_embeddings


# 8. Hash-keyed per-file embedding cache
def get_file_hash(filepath: str) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_or_embed_pdf(pdf_path: str) -> list[dict]:
    path = Path(pdf_path)
    filename = path.name
    file_hash = get_file_hash(pdf_path)
    cache_file = CACHE_DIR / f"{filename}_{file_hash[:12]}.json"

    # Return cached chunks + embeddings if unchanged
    if cache_file.exists():
        print(f"[Cache Hit] Loading embeddings for {filename}")
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    # Otherwise extract, chunk, batch-embed, and cache
    print(f"[Embedding] Processing {filename}...")
    raw_text = extract_text(pdf_path)
    chunks = chunk_text(raw_text, source_name=filename, size=500, overlap=50)

    if chunks:
        texts = [c["text"] for c in chunks]
        vectors = embed_batch(texts)
        for chunk, vec in zip(chunks, vectors):
            chunk["embedding"] = vec

    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(chunks, f)

    return chunks


# 4. Cosine similarity and Top-K retrieval
def cosine_similarity(a: list[float], b: list[float]) -> float:
    vec_a = np.array(a, dtype=np.float32)
    vec_b = np.array(b, dtype=np.float32)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def retrieve(question: str, all_chunks: list[dict], top_k: int = 3) -> list[dict]:
    question_vec = embed(question)
    scored_chunks = []

    for chunk in all_chunks:
        score = cosine_similarity(question_vec, chunk["embedding"])
        scored_chunks.append((score, chunk))

    # Sort descending by similarity score
    scored_chunks.sort(key=lambda x: x[0], reverse=True)
    return [item[1] for item in scored_chunks[:top_k]]


# 5. Grounded RAG prompt & generation (with 503 retry + model fallback)
def generate_grounded_answer(question: str, retrieved_chunks: list[dict]) -> tuple[str, list[str]]:
    context_blocks = []
    sources_used = set()

    for i, chunk in enumerate(retrieved_chunks, 1):
        sources_used.add(chunk["source"])
        context_blocks.append(f"[Chunk {i} | Source: {chunk['source']}]\n{chunk['text']}")

    formatted_context = "\n\n---\n\n".join(context_blocks)

    prompt = f"""You are a strict document Q&A assistant. Answer the user's question ONLY using the provided context below.
If the answer cannot be found in the context, respond with exactly: "Not found in the documents."
Do not use outside knowledge or make assumptions.

CONTEXT:
{formatted_context}

QUESTION:
{question}
"""

    candidate_models = ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-4-hydrogen"]

    last_error = None
    for model_name in candidate_models:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                )
            )
            return response.text.strip(), sorted(list(sources_used))
        except ServerError as e:
            last_error = e
            print(f"[Notice] {model_name} overloaded (503), trying fallback model...")
            time.sleep(1)

    raise last_error


# 6 & 7. Interactive /ask CLI loop
def main():
    pdf_files = list(Path("docs").glob("*.pdf"))
    if not pdf_files:
        print("Place 2-3 PDF files inside a './docs' folder and re-run.")
        return

    all_chunks = []
    for pdf in pdf_files:
        all_chunks.extend(load_or_embed_pdf(str(pdf)))

    print(f"\nLoaded {len(all_chunks)} total chunks from {len(pdf_files)} documents.")
    print("Commands: /ask <question>  |  /quit\n")

    while True:
        user_input = input("> ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"/quit", "/exit"}:
            break

        if user_input.startswith("/ask "):
            question = user_input[5:].strip()
            if not question:
                print("Please provide a question after /ask.")
                continue

            top_chunks = retrieve(question, all_chunks, top_k=3)
            answer, sources = generate_grounded_answer(question, top_chunks)

            print(f"\nAnswer:\n{answer}")
            if "not found in the documents" not in answer.lower():
                print(f"\nSources referenced: {', '.join(sources)}\n")
            else:
                print()
        else:
            print("Unknown command. Use: /ask <your question>")


if __name__ == "__main__":
    main()