"""
rag/pipeline.py

Orchestrates: question -> retriever -> top chunks -> [relevance gate] ->
generator -> answer+sources. This is the single entry point used by the
FastAPI layer and by eval/run_eval.py.

RELEVANCE GATE (bug fix, see CHANGELOG note below):
ChromaDB's .query() always returns top_k results no matter how unrelated
the question is to the dataset -- there's no built-in "nothing matches"
signal. A first version of this pipeline fed those top_k chunks straight
to the generator regardless of how distant they actually were, which meant
a completely out-of-scope question (e.g. "prix d'un visa pour la France")
still got an extractive/LLM answer built from whatever happened to be
closest -- never the intended "I don't have this information" refusal.
This was caught by eval/run_eval.py's refusal_correctness metric reading
0.0 on a real run.

Fix: after retrieval, check the best (lowest) cosine distance. If even the
closest chunk is farther than RELEVANCE_DISTANCE_THRESHOLD, skip the
generator entirely and return the standard refusal message -- no LLM call,
no extractive guess, just an honest "not in scope."

Calibration: the right threshold depends on your actual embedding model's
distance distribution on YOUR data, not a number I can responsibly hardcode
from training-time intuition. Default below is a reasonable starting point
for `intfloat/multilingual-e5-small` with Chroma's cosine space, but you
should calibrate it with your own eval set before the demo:
  1. Run `python eval/run_eval.py` once.
  2. Open eval/eval_results.json (or watch the printed retrieved_chunks
     distances) and compare the best distance on eval_28 (the deliberately
     out-of-scope question) against the best distances on in-scope
     questions (eval_01..eval_27).
  3. Pick a threshold that sits between the two clusters; set it via the
     RELEVANCE_DISTANCE_THRESHOLD env var (or edit the default below).
"""

import os

from rag.generator import Generator
from rag.retriever import Retriever

RELEVANCE_DISTANCE_THRESHOLD = float(os.environ.get("RELEVANCE_DISTANCE_THRESHOLD", "0.55"))
REFUSAL_MESSAGE = "Je ne dispose pas de cette information dans mes sources actuelles."


class RAGPipeline:
    def __init__(self, top_k: int = 5, relevance_threshold: float = RELEVANCE_DISTANCE_THRESHOLD):
        self.retriever = Retriever()
        self.generator = Generator()
        self.top_k = top_k
        self.relevance_threshold = relevance_threshold

    def answer(self, question: str, top_k: int | None = None, where: dict | None = None) -> dict:
        k = top_k or self.top_k
        chunks = self.retriever.search(question, top_k=k, where=where)

        best_distance = min((c["distance"] for c in chunks), default=None)
        out_of_scope = best_distance is None or best_distance > self.relevance_threshold

        if out_of_scope:
            result = {
                "answer": REFUSAL_MESSAGE,
                "sources": [],
                "llm_used": False,
                "out_of_scope": True,
            }
        else:
            result = self.generator.generate(question, chunks)
            result["out_of_scope"] = False

        result["best_distance"] = round(best_distance, 4) if best_distance is not None else None

        result["retrieved_chunks"] = [
            {
                "id": c["id"],
                "doc_id": c["metadata"]["doc_id"],
                "authority": c["metadata"]["authority"],
                "source_url": c["metadata"]["source_url"],
                "distance": round(c["distance"], 4),
                "preview": c["text"][:160].replace("\n", " ") + "...",
            }
            for c in chunks
        ]
        result["question"] = question
        return result


if __name__ == "__main__":
    pipeline = RAGPipeline()
    for q in [
        "Quels documents sont nécessaires pour créer une SARL en Algérie ?",
        "Quel est le prix d'un visa étudiant pour la France ?",  # out-of-scope sanity check
    ]:
        out = pipeline.answer(q)
        print("QUESTION:", q)
        print("OUT_OF_SCOPE:", out["out_of_scope"], "| best_distance:", out.get("best_distance"))
        print("ANSWER:\n", out["answer"][:500])
        print("-" * 60)
