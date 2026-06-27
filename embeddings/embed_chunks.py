"""
embeddings/embed_chunks.py

Loads the chunked dataset (data/chunks.jsonl), generates embeddings with a
lightweight multilingual sentence-transformer, and writes the vectors +
preserved metadata to embeddings/embeddings.jsonl (and a numpy matrix for
fast bulk loading).

Why intfloat/multilingual-e5-small (see AUDIT_REPORT.md for full comparison):
- Dataset is 100% French legal/administrative text -> need real multilingual
  semantic coverage, not just English-tuned models.
- 118M params, 384-dim output -> same footprint class as MiniLM-L6, runs
  comfortably on CPU, ~5-10ms/sentence on a laptop.
- Strong multilingual retrieval performance (MIRACL / MTEB multilingual),
  noticeably better on French than all-MiniLM-L6-v2 or bge-small-en-v1.5,
  both of which are English-only models with weak French representations.

NOTE: e5 models expect a "query: " / "passage: " prefix convention. We apply
"passage: " to chunks at index time and "query: " to user questions at
query time (see rag/retriever.py).
"""

import json
import os
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

MODEL_NAME = os.environ.get("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "chunks.jsonl"
OUT_DIR = Path(__file__).resolve().parent
OUT_JSONL = OUT_DIR / "embeddings.jsonl"
OUT_NPY = OUT_DIR / "embeddings.npy"
OUT_IDS = OUT_DIR / "ids.json"

BATCH_SIZE = 32


def load_chunks(path: Path):
    chunks = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            chunks.append(json.loads(line))
    return chunks


def build_passage_text(chunk: dict) -> str:
    """
    e5 models benefit from the 'passage: ' prefix. We embed the raw chunk
    text (which already carries a [Source: ...] header baked in upstream) --
    this header acts as light context injection and helps retrieval for
    queries like "que dit la CNRC sur ...".
    """
    return f"passage: {chunk['text']}"


def main():
    print(f"Loading chunks from {DATA_PATH}")
    chunks = load_chunks(DATA_PATH)
    print(f"Loaded {len(chunks)} chunks")

    print(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    texts = [build_passage_text(c) for c in chunks]

    print("Encoding...")
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,  # cosine similarity == dot product
        convert_to_numpy=True,
    )

    print(f"Embeddings shape: {embeddings.shape}")

    # Save numpy matrix (fast bulk reload) + parallel id list
    np.save(OUT_NPY, embeddings)
    ids = [c["id"] for c in chunks]
    with open(OUT_IDS, "w", encoding="utf-8") as f:
        json.dump(ids, f, ensure_ascii=False)

    # Save a human-inspectable jsonl with vector + full metadata preserved
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for chunk, vec in tqdm(zip(chunks, embeddings), total=len(chunks), desc="Writing jsonl"):
            record = {
                "id": chunk["id"],
                "doc_id": chunk["doc_id"],
                "text": chunk["text"],
                "metadata": chunk["metadata"],
                "embedding": vec.tolist(),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Saved: {OUT_JSONL}")
    print(f"Saved: {OUT_NPY}")
    print(f"Saved: {OUT_IDS}")
    print("Done. Next: python vector_db/build_index.py")


if __name__ == "__main__":
    main()
