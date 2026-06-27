# Audit Report & Architecture Decisions — Algeria Company Creation RAG Copilot

## 1. Dataset Audit

Source: `algeria_rag_dataset_complete.zip` → `chunks/chunks.jsonl` (120 chunks,
32 source documents), cross-checked against `processed/validation_report.md`
and `processed/source_registry.json`.

### 1.1 Chunk structure — ✅ Good

Each chunk is a well-formed JSON object:
```
id, doc_id, chunk_index, text, char_count, token_est, qa_pairs[], metadata{}
```
- Token sizes are healthy for retrieval: 134–490 tokens, avg ~404. No chunk
  exceeds the chunker's own 512-token ceiling (`chunks_over_512t: 0` in
  `chunk_manifest.json`).
- Every chunk's `text` field is prefixed with a `[Source: ... | Tier: ... |
  Type: ... | Sujets: ...]` header baked directly into the text. This is a
  nice touch — it gives the embedding model extra topical signal and gives
  the LLM citation context even if metadata were dropped somewhere downstream.

### 1.2 Metadata quality — ✅ Good, well above what most hackathon datasets have

`metadata` carries 29 fields per chunk: `source_url`, `authority`,
`doc_type`, `source_tier` (1=official/2=semi-official/3=vetted blog),
`language`, `topics[]`, `legal_refs[]`, `costs_mentioned`,
`deadlines_mentioned`, `legal_refs_mentioned`, `extraction_quality`,
`topic_labels_fr[]`, `key_entities` (authorities, laws_cited), etc.
This is already richer than most teams build in a hackathon — it directly
enables the metadata-filtering requirement (task 4) for free.

Minor gaps found:
- 4/120 chunks have empty `topics` (flagged "NO TOPICS TAGGED" in the
  validation report: `anade_guide`, `ansej_guide_startup`,
  `costs_creation_synthese`, `legal_procedures_synthese`). Low priority —
  these chunks are still findable via semantic search, just not via the
  `topics` filter.
- `legal_refs` is populated on only 73/120 chunks; fine for an MVP, but if
  you have time, that's the field worth manually enriching first since
  judges may probe "which law says X" questions.

### 1.3 Source traceability — ✅ Strong

Every chunk traces back to: a `source_url`, an `authority` (e.g. "Ministère
du Commerce", "CNRC", "AAPI / Startup Algeria"), a `source_tier`, and a
`content_hash`/`source_hash` recorded in `manifest.jsonl` /
`source_registry.json`. This is exactly what's needed for the "cite sources"
requirement — no extra plumbing needed, just surface `metadata.authority` +
`metadata.source_url` next to every answer.

Tier distribution (chunk-weighted): Tier 1 (official gov) = 105/120 (87.5%),
Tier 2 = 7, Tier 3 = 8. Good — the dataset is dominated by authoritative
sources, which matters for a legal-procedure copilot.

### 1.4 The one real issue: severe chunk imbalance on `cnrc_tarifs`

**Finding:** one single document, `cnrc_tarifs` (Ministère du Commerce —
tarifs RC), accounts for **70 of 120 chunks (58% of the entire dataset)**.
Every other document contributes 1–9 chunks. Several `cnrc_tarifs` chunks
are also short (down to 624 chars) and cut mid-word (e.g. one chunk begins
`"pital est fixé librement..."` — the chunker sliced through "ca|pital").

**Why this matters:** in nearest-neighbour retrieval, a single
over-represented document statistically dominates top-k results for almost
any query, "drowning out" SARL/EURL/SPA legal-form chunks even on queries
that aren't really about fees. This is the single highest-leverage fix
available before embedding.

**Recommendation (included, optional):** `scripts/merge_oversplit_doc.py`
merges consecutive `cnrc_tarifs` chunks back up to ~1500 chars (matching the
dataset average), cutting it down from 70 to roughly 8–10 chunks. Takes
~10 seconds to run, no data loss (full backup written automatically). This
is the only dataset change recommended — everything else in the dataset is
solid as-is.

### 1.5 Other validation-report warnings (informational, no action required for MVP)

- 7 chunks flagged `extraction_quality: low` (mostly ANADE pages with short
  scraped content) — still usable, just thinner content to retrieve.
- No Arabic-language sources for `company_creation`, `SARL`, `CNRC`, `NIF` —
  the validation report itself already flags this and recommends a
  multilingual embedding model (which independently confirms the model
  choice in section 2 below). If you later add Arabic sources, no
  pipeline change is needed — the chosen embedding model already supports it.

---

## 2. Embedding Model Selection

| Model | Params | Dim | French quality | Notes |
|---|---|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | 22M | 384 | ❌ Weak — English-only training data | Fastest, but loses meaning on French legal phrasing |
| `BAAI/bge-small-en-v1.5` | 33M | 384 | ❌ Weak — "en" in the name is not a typo | Excellent on English MTEB, not built for French |
| **`intfloat/multilingual-e5-small`** ✅ chosen | 118M | 384 | ✅ Strong — trained on 100+ languages incl. French | Same 384-dim footprint as the other two, still CPU-friendly (~5-10ms/sentence), top-tier multilingual retrieval benchmarks |
| `BAAI/bge-m3` | 568M | 1024 | ✅ Very strong | Better than e5-small but 5x heavier — overkill for ~120 chunks on a hackathon laptop |
| `paraphrase-multilingual-MiniLM-L12-v2` | 118M | 384 | ⚠️ Decent but older/weaker than e5-small on retrieval benchmarks | Reasonable fallback if e5-small underperforms in practice |

**Decision: `intfloat/multilingual-e5-small`.**
The dataset is **100% French** legal/administrative text. `all-MiniLM-L6-v2`
and `bge-small-en-v1.5` are both English-centric — using either would be the
single biggest quality bottleneck in this whole pipeline, worse than model
or vector-DB choice. e5-small keeps the same lightweight footprint
(118M params, 384-dim, CPU-friendly, no GPU needed) while actually
understanding French. Note: the dataset's own `validation_report.md`
independently flags multilingual embedding as a requirement — this
confirms the choice rather than introducing a new opinion.

One implementation detail to respect: e5 models expect `"query: "` /
`"passage: "` prefixes on the input text (handled in
`embed_chunks.py` / `retriever.py`) — skipping this measurably hurts
retrieval quality with e5 models specifically.

---

## 3. Vector Database: ChromaDB over FAISS

| Requirement | FAISS | ChromaDB |
|---|---|---|
| Similarity search | ✅ excellent at scale | ✅ excellent at this scale (~120 vectors) |
| Metadata filtering | ❌ none built-in — you'd hand-roll an id→metadata dict | ✅ native `where={...}` filters |
| Source retrieval | ❌ manual id lookup table | ✅ documents + metadata returned with every query |
| Setup for a demo | Extra glue code, still need a metadata store | One `PersistentClient(path=...)` — a folder on disk |
| Performance at 120 chunks | Irrelevant — both are sub-millisecond | Irrelevant — both are sub-millisecond |

FAISS becomes the right call once you're past ~100k+ vectors and need raw
ANN speed. At ~120 chunks, that advantage is moot, and ChromaDB gives the
metadata-filtering + source-retrieval requirements "for free" — directly
matching task 4's stated requirements with the least code.

---

## 4. RAG Pipeline & Hallucination Reduction

`rag/pipeline.py` wires `retriever.py` → `generator.py`:

1. Query embedded with the same e5-small model (`"query: "` prefix) and run
   through ChromaDB cosine search (top-k=5 default, configurable, with
   optional `doc_type` / `source_tier` filters).
2. Retrieved chunk texts (which already carry their `[Source: ...]` header)
   are concatenated into a context block with explicit authority/doc_id tags.
3. The system prompt (`generator.py::SYSTEM_PROMPT`) enforces, in French:
   - answer **only** from the supplied context,
   - explicit fallback phrase ("Je ne dispose pas de cette information dans
     mes sources actuelles") instead of guessing when context doesn't cover it,
   - mandatory `[Source: <authority>, <doc_id>]` citation per claim,
   - surface any `[needs_human_verification]` markers found in the dataset
     (the original dataset already flags a few facts as needing
     reconfirmation, e.g. startup-label exemption duration — the prompt
     passes that caution through to the end user instead of silently
     dropping it).
4. Generation runs at `temperature=0.1` (low, to minimize creative drift).
5. **Reliability fallback:** if the local Ollama server isn't running or
   the model hasn't been pulled yet (only realistic failure modes now that
   the LLM is self-hosted — there's no API key or network dependency to
   fail), the pipeline returns an extractive answer built directly from the
   top retrieved chunk rather than crashing the demo.

---

## 5. LLM Selection — Open-Source, Self-Hostable (jury requirement)

**Correction from the previous draft:** the original recommendation
(`mistral-small-latest` via Mistral's hosted "La Plateforme" API) is
Mistral AI's **closed commercial model** — its weights are not published
and it cannot be self-hosted. It does not satisfy a jury requirement that
the LLM/API be open source. The pipeline now uses an actually open,
self-hostable model instead.

| Model | License / openness | Self-hostable | French quality | Hardware | Notes |
|---|---|---|---|---|---|
| ~~`mistral-small-latest` (Mistral cloud)~~ | ❌ Closed, proprietary weights | ❌ No — API-only | Excellent | N/A | **Excluded** — fails the open-source/self-host requirement |
| **Mistral-7B-Instruct-v0.3** ✅ chosen | ✅ **Apache 2.0** — fully open weights on Hugging Face | ✅ Yes — Ollama / vLLM / TGI / llama.cpp | ✅ Excellent — same publisher and French register as the closed model, just the open release | Runs on CPU (slow) or a modest consumer GPU; ~4.4GB quantized via Ollama | Best balance of quality, true openness, and low hardware footprint |
| Mixtral-8x7B-Instruct-v0.1 | ✅ Apache 2.0 | ✅ Yes | ✅ Excellent, slightly better than 7B | ❌ 47B total params (MoE) — needs real GPU memory | Good upgrade path later, too heavy for "low hardware requirements" now |
| Llama-3.1-8B-Instruct | ⚠️ Meta Llama 3.1 Community License — **not OSI-approved open source** (acceptable-use policy + >700M-MAU commercial restriction) | ✅ Yes, technically | ⚠️ Decent, slightly weaker than Mistral on formal French legal register | Similar footprint to Mistral-7B | Open-*weight*, but its license has real restrictions — risky to call "open source" in front of a jury that's specifically checking |
| CroissantLLM (1.3B) | ✅ Apache 2.0, purpose-built bilingual FR/EN | ✅ Yes, very easy (tiny) | ⚠️ Lower than the 7B models, but solid for a model this size, and French-native by design | Extremely low — runs comfortably on a laptop CPU | Strong fallback if venue hardware is very constrained; mention as a backup option in your pitch |

**Decision: Mistral-7B-Instruct-v0.3, Apache 2.0, self-hosted via Ollama.**
This is a genuinely open-source, freely redistributable, locally-runnable
model — no API key, no cloud account, no vendor lock-in, and nothing to
explain away if a jury member asks "show me the license." Ollama is the
simplest possible way to self-host it for a hackathon: `ollama pull
mistral:7b-instruct-v0.3`, then a local HTTP endpoint
(`http://localhost:11434`) that `rag/generator.py` talks to via the
OpenAI-compatible `/v1/chat/completions` shape. Because that shape is a
de facto standard among self-hosted servers, swapping to vLLM or Hugging
Face TGI later is a `OLLAMA_BASE_URL` / `OLLAMA_MODEL` env change, not a
code change.

A note on Llama: Meta's Llama models are *open-weight* but the Llama
Community License is not OSI-approved open source (it carries usage
restrictions, including a clause for very large-scale commercial deployers).
If your jury is strict about the "open source" label specifically (not just
"can be self-hosted"), Mistral-7B-Instruct's Apache 2.0 license is the
safer, unambiguous choice.

CroissantLLM is flagged as a backup talking point: if your demo machine
turns out to have very limited RAM/CPU at the venue, it's a fully open,
French-native, much smaller model you can swap in with no architecture
change — same `Generator` interface, just a different `OLLAMA_MODEL`.

---

## 6. Evaluation

`eval/eval_questions.json` — 28 realistic French questions covering every
required topic (SARL/EURL/SPA comparisons, CNRC, NIF, taxation, startup
incentives, costs, deadlines, social security affiliation, legal texts),
plus **one deliberately out-of-scope question** (visa pricing) used as a
hallucination tripwire.

`eval/run_eval.py` measures, per run:
- **Retrieval Recall@5** — did the retriever pull back at least one chunk
  from a question's known-correct source document?
- **Answer non-empty rate** — pipeline-health sanity check.
- **Refusal correctness** — for the out-of-scope question, did the system
  correctly say "I don't have this information" instead of inventing an
  answer? This is the most direct hallucination-rate proxy available
  without manual grading.
- **Optional LLM-as-judge faithfulness score (1–5)** — gated behind
  `JUDGE_WITH_LLM=1` since it costs extra API calls; off by default for a
  fast hackathon iteration loop.

Run before the demo, save `eval/eval_results.json`, and quote the recall +
refusal numbers directly in your pitch — "X% retrieval recall, correctly
refuses out-of-scope questions" is a strong, concrete hallucination claim.

---

## 7. Architecture Decision: Statute / Document Verification

The brief mentions experts recommending "an API such as GammaPhotoAPI" for
document/image analysis (e.g. verifying scanned statuts). **Note: this is
not a service I can verify or find documentation for, and I'd recommend not
betting a hackathon demo on an unverified third-party API.** If document/
image verification (e.g. OCR-checking a scanned `statuts` PDF against the
expected legal-form template) is still in scope for your demo, two
well-documented, easy-to-integrate alternatives:
- **Tesseract OCR** (open-source, runs locally, no API key, good enough for
  printed French admin documents) for raw text extraction.
- An open-weight multimodal model such as **LLaVA** or **Qwen2-VL**
  (both self-hostable via Ollama, same pattern as the text LLM above) if
  you want a single self-hosted stack for both text and document/image
  understanding, fully consistent with the open-source-hosting requirement.
This is flagged as a "nice-to-have, time-permitting" addition — it sits
outside the core RAG pipeline and isn't required to demo a working
text-based copilot.

---

## 8. Summary — What to run, in order

```bash
cd backend
pip install -r requirements.txt
ollama pull mistral:7b-instruct-v0.3   # one-time, ~4.4GB, needs internet
python scripts/merge_oversplit_doc.py   # optional, fixes the cnrc_tarifs imbalance
python embeddings/embed_chunks.py
python vector_db/build_index.py
python eval/run_eval.py
uvicorn api.main:app --reload --port 8000
```

Full folder structure, package list, and demo tips are in `README.md`.

**Bottom line:** the dataset is hackathon-ready as delivered — rich
metadata, full source traceability, sane chunk sizes everywhere except one
document. The one real fix (`cnrc_tarifs` re-merge) takes 10 seconds and
is optional but recommended. Everything else above is additive
architecture, not dataset rework, in line with "do not rebuild the
pipeline."
