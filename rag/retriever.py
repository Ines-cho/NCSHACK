"""
rag/retriever.py

Wraps the ChromaDB collection for semantic search + metadata filtering.
Embeds the user's query with the same model used at index time
(intfloat/multilingual-e5-small), using the "query: " prefix convention.
"""

from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-small"
DB_DIR = Path(__file__).resolve().parent.parent / "vector_db" / "chroma_store"
COLLECTION_NAME = "algeria_company_creation"


class Retriever:
    def __init__(self, model_name: str = MODEL_NAME, db_dir: Path = DB_DIR):
        self.model = SentenceTransformer(model_name)
        client = chromadb.PersistentClient(path=str(db_dir), settings=Settings(anonymized_telemetry=False))
        self.collection = client.get_collection(COLLECTION_NAME)

    def embed_query(self, query: str):
        vec = self.model.encode(
            f"query: {query}",
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vec.tolist()

    def search(
        self,
        query: str,
        top_k: int = 5,
        where: Optional[dict] = None,
    ) -> list[dict]:
        """
        Returns a list of dicts: {id, text, metadata, distance}
        `where` accepts a Chroma filter dict, e.g. {"doc_type": "costs"}
        or {"source_tier": 1}. See api/main.py for usage from query params.
        """
        query_vec = self.embed_query(query)

        results = self.collection.query(
            query_embeddings=[query_vec],
            n_results=top_k,
            where=where,
        )

        hits = []
        for i in range(len(results["ids"][0])):
            hits.append(
                {
                    "id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i],
                }
            )
        return hits


if __name__ == "__main__":
    r = Retriever()
    for h in r.search("Quels documents pour créer une SARL ?", top_k=3):
        print(h["id"], round(h["distance"], 3), h["metadata"]["authority"])
