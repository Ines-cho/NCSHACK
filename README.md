# Algeria Company Creation Copilot — RAG Backend (Hackathon MVP)

A lean, demo-ready RAG system answering questions about company creation in
Algeria (SARL/EURL/SPA, CNRC, NIF, taxation, startup incentives) grounded
strictly in the provided source dataset.

## Architecture

```
User Question
   │
   ▼
Retriever (rag/retriever.py)
   - embeds query with intfloat/multilingual-e5-small
   - cosine search over ChromaDB collection (+ optional metadata filter)
   │
   ▼
Top-k relevant chunks (with full metadata: authority, source_url, tier...)
   │
   ▼
Generator (rag/generator.py)
   - builds a French system+user prompt that forces "answer only from context"
   - calls a self-hosted, fully open-source LLM (Mistral-7B-Instruct-v0.3,
     Apache 2.0, served locally via Ollama) at low temperature
   - falls back to extractive answer if Ollama isn't running / model not pulled
   │
   ▼
Final answer + cited sources + retrieved chunk previews
```

```
backend/
├── data/
│   └── chunks.jsonl                 # <- your existing chunked dataset (copied as-is)
├── embeddings/
│   └── embed_chunks.py              # loads chunks -> generates embeddings -> saves
├── vector_db/
│   └── build_index.py               # builds persistent ChromaDB collection
├── rag/
│   ├── retriever.py                 # semantic search + metadata filtering
│   ├── generator.py                 # self-hosted open-source LLM call (Ollama) + prompt + fallback
│   └── pipeline.py                  # orchestrates retriever -> generator
├── api/
│   └── main.py                      # FastAPI app (/ask, /health, /topics)
├── eval/
│   ├── eval_questions.json          # 28 realistic French questions w/ expected sources
│   └── run_eval.py                  # retrieval recall, refusal correctness, LLM-judge
├── scripts/
│   └── merge_oversplit_doc.py       # OPTIONAL fix for cnrc_tarifs over-chunking (see audit)
└── requirements.txt
```

## Setup

```bash
cd backend
python -m venv venv && source venv/bin/activate   # or use conda
pip install -r requirements.txt

# --- LLM: 100% open-source, self-hosted (no API key, no cloud account) ---
# 1. Install Ollama: https://ollama.com (one-line installer, Linux/Mac/Windows)
# 2. Pull the open-weight model (Apache 2.0 license, ~4.4GB quantized):
ollama pull mistral:7b-instruct-v0.3
# 3. Ollama runs a local server automatically on http://localhost:11434
#    (or start it manually with `ollama serve`)
```

No API key, no internet dependency at inference time, no per-request cost —
everything after the initial model pull runs fully offline on your machine.
If you need to point at a different self-hosted server (vLLM, Hugging Face
TGI, llama.cpp server — they all expose the same OpenAI-compatible shape),
just set `OLLAMA_BASE_URL` and `OLLAMA_MODEL` env vars; no code change needed.

## Run (first time / after any dataset change)

```bash
# 1. (Recommended, ~5s) fix the cnrc_tarifs over-chunking — see AUDIT_REPORT.md
#    Verified result: 70 chunks -> 25 for that one doc; 120 -> 75 total.
python scripts/merge_oversplit_doc.py

# 2. Generate embeddings (~1-2 min on CPU)
python embeddings/embed_chunks.py

# 3. Build the vector index
python vector_db/build_index.py

# 4. Make sure the local LLM is actually running before testing the pipeline --
#    "Connection refused on :11434" means Ollama isn't started yet:
ollama list                              # should show mistral:7b-instruct-v0.3
ollama serve                             # if not already running in the background

# 5. Sanity-check the pipeline from the command line (also tests the
#    out-of-scope refusal gate with a visa question)
python rag/pipeline.py

# 6. Run evaluation, then CALIBRATE the relevance threshold:
python eval/run_eval.py
#    Open eval/eval_results.json and compare "best_distance" for eval_28
#    (the deliberately out-of-scope question) against eval_01..eval_27.
#    If eval_28's distance isn't clearly higher than the in-scope ones,
#    adjust the threshold:
RELEVANCE_DISTANCE_THRESHOLD=0.5 python eval/run_eval.py
# deeper, optional (uses the same local model, no extra cost):
JUDGE_WITH_LLM=1 python eval/run_eval.py

# 7. Launch the API
uvicorn api.main:app --reload --port 8000
```

**Important:** steps 1-3 must be re-run together any time `data/chunks.jsonl`
changes (e.g. after running the merge script) — the embeddings and the
Chroma index need to stay in sync with the chunk file they were built from.

## Demo call

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Quels documents pour créer une SARL ?"}'
```

Optional metadata filter (e.g. only official tier-1 sources about costs):

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Quels sont les frais d'\''immatriculation ?", "doc_type": "costs", "source_tier": 1}'
```

## Hackathon demo tips

- Run `embed_chunks.py` + `build_index.py` once **before** the demo, not live —
  the first model download (~470MB) takes a minute, don't eat into demo time.
- Keep a terminal open with `python rag/pipeline.py` as a backup if the API/UI
  has any hiccup live — it proves the core pipeline works in 2 seconds.
- Lead with a question that highlights metadata filtering
  (`doc_type=costs`) — it's a visible differentiator vs. a "plain ChatGPT
  with PDFs" demo.
- Show the out-of-scope refusal (eval_28: "prix d'un visa étudiant pour la
  France") live — it's the single best way to prove "reduces hallucination"
  to judges in 10 seconds.
- The LLM runs 100% locally via Ollama, so a flaky venue wifi won't break
  the demo at all (only the initial `ollama pull` needs internet — do that
  the night before). If Ollama itself hiccups (not started, model not
  pulled), the generator's automatic fallback to extractive answers means
  the demo degrades gracefully instead of crashing.

See **AUDIT_REPORT.md** for the full dataset audit, model comparison
rationale, and evaluation methodology.
