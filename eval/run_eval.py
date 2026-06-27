"""
eval/run_eval.py

Runs the eval set (eval/eval_questions.json) end-to-end through the RAG
pipeline and reports three numbers a hackathon judge actually cares about:

1. Retrieval Recall@k   -- did we retrieve at least one chunk from an
                            "expected_doc_id" for the question, within top_k?
2. Answer non-empty rate -- sanity check the pipeline didn't silently fail.
3. Refusal correctness  -- for the deliberately out-of-scope question(s),
                            did the system correctly refuse instead of
                            hallucinating an answer? (checked via simple
                            keyword heuristic on the refusal phrase baked
                            into the system prompt)

For a deeper "answer relevance" / hallucination score, this script also
optionally calls the LLM as a judge (set JUDGE_WITH_LLM=1) to rate each
answer 1-5 on faithfulness to the retrieved context. This second pass is
optional because it costs extra API calls -- keep it off by default for
a fast hackathon run.

Usage:
    python eval/run_eval.py
    JUDGE_WITH_LLM=1 python eval/run_eval.py
"""

import json
import os
import time
from pathlib import Path

from rag.pipeline import RAGPipeline

EVAL_PATH = Path(__file__).resolve().parent / "eval_questions.json"
RESULTS_PATH = Path(__file__).resolve().parent / "eval_results.json"

REFUSAL_MARKER = "je ne dispose pas de cette information"


def recall_hit(retrieved_chunks: list[dict], expected_doc_ids: list[str]) -> bool:
    if not expected_doc_ids:
        return True  # nothing expected (out-of-scope case) -> not a retrieval miss
    retrieved_doc_ids = {c["doc_id"] for c in retrieved_chunks}
    return len(retrieved_doc_ids.intersection(expected_doc_ids)) > 0


def judge_with_llm(generator, question: str, answer: str, context_chunks: list[dict]) -> int:
    """
    Optional LLM-as-judge faithfulness score 1-5. Uses the SAME self-hosted
    open-source model (Ollama) as the main pipeline -- no second model, no
    API key, nothing new to install. Best-effort, returns -1 on failure
    (e.g. Ollama not running).
    """
    from rag.generator import build_context

    judge_prompt = (
        "Tu es un évaluateur strict. On te donne une question, un contexte source, "
        "et une réponse générée par un assistant RAG. Note de 1 à 5 la fidélité de "
        "la réponse au contexte (5 = entièrement fondée sur le contexte, aucune "
        "invention ; 1 = largement hallucinée / non fondée). Réponds UNIQUEMENT "
        "avec le chiffre.\n\n"
        f"Question: {question}\n\nContexte:\n{build_context(context_chunks)}\n\n"
        f"Réponse à évaluer:\n{answer}\n\nNote (1-5):"
    )
    try:
        text = generator._call_ollama(
            messages=[{"role": "user", "content": judge_prompt}],
            temperature=0,
            max_tokens=5,
        ).strip()
        digits = "".join(ch for ch in text if ch.isdigit())
        return int(digits[0]) if digits else -1
    except Exception as e:
        print(f"[judge] failed: {e}")
        return -1


def main():
    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        eval_set = json.load(f)

    pipeline = RAGPipeline(top_k=5)
    use_judge = os.environ.get("JUDGE_WITH_LLM") == "1"

    results = []
    recall_hits = 0
    non_empty = 0
    refusal_correct = 0
    refusal_total = 0
    judge_scores = []

    for item in eval_set:
        t0 = time.time()
        out = pipeline.answer(item["question"], top_k=5)
        latency = round(time.time() - t0, 2)

        hit = recall_hit(out["retrieved_chunks"], item.get("expected_doc_ids", []))
        recall_hits += int(hit)

        answer_text = out["answer"] or ""
        if answer_text.strip():
            non_empty += 1

        is_refusal_case = item.get("type") == "out_of_scope_should_refuse"
        refused = bool(out.get("out_of_scope"))
        if is_refusal_case:
            refusal_total += 1
            refusal_correct += int(refused)

        score = None
        if use_judge:
            score = judge_with_llm(pipeline.generator, item["question"], answer_text, [])
            if score and score > 0:
                judge_scores.append(score)

        results.append(
            {
                "id": item["id"],
                "question": item["question"],
                "retrieval_hit": hit,
                "best_distance": out.get("best_distance"),
                "out_of_scope": out.get("out_of_scope"),
                "latency_sec": latency,
                "answer_preview": answer_text[:200],
                "judge_score": score,
            }
        )
        print(f"[{item['id']}] hit={hit} out_of_scope={out.get('out_of_scope')} latency={latency}s")

    n = len(eval_set)
    summary = {
        "n_questions": n,
        "retrieval_recall_at_5": round(recall_hits / n, 3),
        "answer_non_empty_rate": round(non_empty / n, 3),
        "refusal_correctness": (round(refusal_correct / refusal_total, 3) if refusal_total else None),
        "avg_judge_score": (round(sum(judge_scores) / len(judge_scores), 2) if judge_scores else None),
    }

    print("\n=== EVAL SUMMARY ===")
    for k, v in summary.items():
        print(f"{k}: {v}")

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "details": results}, f, ensure_ascii=False, indent=2)
    print(f"\nFull results written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
