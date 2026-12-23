import json
from pathlib import Path

from app import (
    chunk_text,
    embed_texts,
    extract_text_from_pdf,
    generate_answer,
    load_cache,
    retrieve,
)

TEST_PDF_DIR = Path("docs")
EVAL_FILE = Path("eval_questions.json")


def build_index():
    cache = load_cache()
    chunks, vectors = [], []
    for pdf_path in sorted(TEST_PDF_DIR.glob("*.pdf")):
        text = extract_text_from_pdf(str(pdf_path))
        text_chunks = chunk_text(text)
        vecs = embed_texts(text_chunks, cache)
        for c_text, vec in zip(text_chunks, vecs):
            chunks.append({"text": c_text, "source": pdf_path.name})
            vectors.append(vec)
    return chunks, vectors


def run_evaluation():
    chunks, vectors = build_index()
    eval_items = json.loads(EVAL_FILE.read_text(encoding="utf-8"))

    passed = 0
    print(f"Running {len(eval_items)} evaluation checks...\n")

    for i, item in enumerate(eval_items, 1):
        q = item["question"]
        expected = item["expected_keyword"].lower()

        top_chunks = retrieve(q, chunks, vectors)
        answer, sources = generate_answer(q, top_chunks)

        ok = expected in answer.lower()
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1

        print(f"[{status}] Q{i}: {q}")
        print(f"       Expected keyword: '{expected}' | Sources: {sources}")
        if not ok:
            print(f"       Got: {answer.strip()[:160]}...")
        print()

    print(f"Summary: {passed}/{len(eval_items)} passed ({(passed/len(eval_items))*100:.0f}%)")


if __name__ == "__main__":
    run_evaluation()