"""
api/main.py

Minimal FastAPI surface for the demo:
  GET  /health                 -> liveness check
  POST /ask                    -> { question, top_k?, filters? } -> answer + sources
  GET  /topics                 -> list available metadata filter values (for a demo UI dropdown)

Run from backend/ root:
    uvicorn api.main:app --reload --port 8000

Then POST to http://localhost:8000/ask
  {"question": "Quels documents pour créer une SARL ?"}
"""

from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag.pipeline import RAGPipeline

app = FastAPI(title="Algeria Company Creation Copilot - RAG API", version="0.1.0")

# Wide-open CORS for hackathon demo purposes only.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline: Optional[RAGPipeline] = None


@app.on_event("startup")
def load_pipeline():
    global pipeline
    pipeline = RAGPipeline(top_k=5)
    print("RAG pipeline loaded and ready.")


class AskRequest(BaseModel):
    question: str
    top_k: Optional[int] = 5
    doc_type: Optional[str] = None  # e.g. "costs", "procedure_guide", "required_documents"
    source_tier: Optional[int] = None  # 1 = official gov, 2 = semi-official, 3 = vetted blog


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list
    retrieved_chunks: list
    llm_used: bool
    out_of_scope: bool = False
    best_distance: Optional[float] = None


@app.get("/health")
def health():
    return {"status": "ok", "pipeline_loaded": pipeline is not None}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    where = {}
    if req.doc_type:
        where["doc_type"] = req.doc_type
    if req.source_tier:
        where["source_tier"] = req.source_tier
    where = where or None

    result = pipeline.answer(req.question, top_k=req.top_k, where=where)
    return result


@app.get("/topics")
def topics():
    """Static list for demo UI filters -- mirrors validation_report.md coverage."""
    return {
        "doc_types": [
            "procedure_guide",
            "costs",
            "required_documents",
            "incentives_guide",
            "legal_text",
            "tax_guide",
        ],
        "source_tiers": {1: "Officiel (gouvernement)", 2: "Semi-officiel / PDF", 3: "Blog juridique vérifié"},
        "topics": [
            "company_creation",
            "SARL",
            "EURL",
            "SPA",
            "CNRC",
            "NIF",
            "taxation",
            "startup_incentives",
            "required_documents",
            "costs",
            "legal_procedures",
            "social_security",
        ],
    }
