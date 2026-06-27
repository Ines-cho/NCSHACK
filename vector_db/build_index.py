"""
vector_db/build_index.py

Builds a persistent ChromaDB collection from embeddings/embeddings.jsonl.

Why ChromaDB over raw FAISS for this hackathon:
- Native metadata filtering (where={"doc_type": "costs"}) without writing
  any extra index/lookup code -- FAISS only gives you vector ids, you'd
  have to roll your own metadata store on top.
- Persistent client = one folder on disk, zero external services, trivial
  to demo on a laptop or commit to a repo for judges to run.
- Good enough performance at this dataset size (~120 chunks). FAISS only
  starts to matter at 100k+ vectors, which is not this hackathon's problem.

Metadata stored per chunk (flattened, Chroma only accepts str/int/float/bool):
  doc_id, source_url, authority, doc_type, source_tier, language,
  topics (joined string), extraction_quality, costs_mentioned,
  deadlines_mentioned, legal_refs_mentioned
"""

import json
from pathlib import Path

import chromadb
from chromadb.config import Settings

EMBEDDINGS_PATH = Path(__file__).resolve().parent.parent / "embeddings" / "embeddings.jsonl"
DB_DIR = Path(__file__).resolve().parent / "chroma_store"
COLLECTION_NAME = "algeria_company_creation"


def flatten_metadata(meta: dict, doc_id: str) -> dict:
    topics = meta.get("topics", []) or []
    return {
        "doc_id": doc_id,
        "source_url": meta.get("source_url", ""),
        "authority": meta.get("authority", ""),
        "doc_type": meta.get("doc_type", ""),
        "source_tier": int(meta.get("source_tier", 0) or 0),
        "language": meta.get("language", ""),
        "topics": ",".join(topics),
        "extraction_quality": meta.get("extraction_quality", ""),
        "costs_mentioned": bool(meta.get("costs_mentioned", False)),
        "deadlines_mentioned": bool(meta.get("deadlines_mentioned", False)),
        "legal_refs_mentioned": bool(meta.get("legal_refs_mentioned", False)),
    }


def main():
    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(
            f"{EMBEDDINGS_PATH} not found. Run embeddings/embed_chunks.py first."
        )

    client = chromadb.PersistentClient(path=str(DB_DIR), settings=Settings(anonymized_telemetry=False))

    # Fresh build every time -> idempotent, safe to re-run during a hackathon
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    ids, documents, embeddings, metadatas = [], [], [], []

    with open(EMBEDDINGS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            ids.append(record["id"])
            documents.append(record["text"])
            embeddings.append(record["embedding"])
            metadatas.append(flatten_metadata(record["metadata"], record["doc_id"]))

    print(f"Inserting {len(ids)} chunks into Chroma collection '{COLLECTION_NAME}'...")

    # Chroma's add() handles batching internally fine at this scale
    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    print(f"Done. Collection count: {collection.count()}")
    print(f"Persisted at: {DB_DIR}")


if __name__ == "__main__":
    main()
