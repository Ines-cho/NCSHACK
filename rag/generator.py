"""
rag/generator.py

LLM integration layer. Primary provider: a 100% open-source, self-hostable
model — Mistral-7B-Instruct-v0.3 (Apache 2.0 license, open weights),
served locally via Ollama.

WHY THIS CHANGE (jury requirement: the LLM/API used must be open-source
and self-hostable, not a closed proprietary endpoint):
- `mistral-small-latest` (used in the previous version of this pipeline)
  is Mistral AI's hosted commercial model — its weights are NOT published,
  it cannot be self-hosted, and it isn't open source. It doesn't satisfy
  "API open source pour host."
- Mistral-7B-Instruct-v0.3 IS fully open source: Apache 2.0 license, weights
  published on Hugging Face, can be downloaded and run on your own machine
  with no API key and no external dependency at all. Same publisher
  (Mistral AI), same strong French legal/administrative register, just the
  open-weight release instead of the closed commercial one.
- Ollama is the simplest way to self-host it for a hackathon: one CLI
  command to pull the model, one local HTTP endpoint
  (http://localhost:11434), runs on CPU (slow but workable) or a modest
  GPU, no cloud account, no rate limits, no network needed at all during
  the live demo.

This module talks to Ollama's OpenAI-compatible chat endpoint, so swapping
to any other self-hosted open-source server (vLLM, Hugging Face TGI,
llama.cpp server) later is just an OLLAMA_BASE_URL / env change — no code
change needed, since they all speak the same /v1/chat/completions shape.

Setup (see README.md for full instructions):
    1. Install Ollama: https://ollama.com
    2. ollama pull mistral:7b-instruct-v0.3
    3. ollama serve   (usually already running as a background service)
"""

import os

import requests

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "mistral:7b-instruct-v0.3")
REQUEST_TIMEOUT = 60

SYSTEM_PROMPT = """Tu es un copilote juridique spécialisé dans la création d'entreprise en Algérie \
(SARL, EURL, SPA, CNRC, NIF, fiscalité, incitations startup).

RÈGLES STRICTES :
1. Réponds UNIQUEMENT à partir des extraits fournis dans le contexte ci-dessous.
2. Si l'information n'est pas dans le contexte, dis clairement : \
"Je ne dispose pas de cette information dans mes sources actuelles." \
Ne complète JAMAIS avec des connaissances générales non vérifiées.
3. Cite systématiquement la source de chaque affirmation importante, au format \
[Source: <autorité>, <doc_id>].
4. Sois clair, structuré (listes à puces si pertinent), et précis sur les démarches, \
documents, coûts et délais.
5. Si le contexte contient une mention "[needs_human_verification]", signale à \
l'utilisateur que ce point doit être reconfirmé auprès de l'autorité compétente.
"""

USER_TEMPLATE = """Question : {question}

Contexte (extraits récupérés depuis la base documentaire) :
{context}

Réponds à la question en respectant strictement les règles ci-dessus."""


def build_context(chunks: list[dict]) -> str:
    blocks = []
    for c in chunks:
        meta = c["metadata"]
        header = f"[{meta.get('authority', 'Source inconnue')} | doc_id={c.get('doc_id', meta.get('doc_id',''))} | tier={meta.get('source_tier','?')}]"
        blocks.append(f"{header}\n{c['text']}")
    return "\n\n---\n\n".join(blocks)


def extractive_fallback(question: str, chunks: list[dict]) -> str:
    """Used only if the self-hosted LLM is unreachable (Ollama not running,
    model not pulled yet, etc). Keeps the demo alive instead of crashing."""
    if not chunks:
        return "Je ne dispose pas de cette information dans mes sources actuelles."
    top = chunks[0]
    meta = top["metadata"]
    return (
        f"(Mode hors-ligne — réponse extractive, LLM local indisponible)\n\n"
        f"{top['text'][:800]}\n\n"
        f"[Source: {meta.get('authority', 'inconnue')}, {top.get('doc_id', '')}]"
    )


class Generator:
    """
    Talks to a locally self-hosted, fully open-source LLM via Ollama's
    OpenAI-compatible API. No API key, no external network call required.
    """

    def __init__(self, model: str = OLLAMA_MODEL, base_url: str = OLLAMA_BASE_URL):
        self.model = model
        self.base_url = base_url.rstrip("/")

    def _call_ollama(self, messages: list[dict], temperature: float = 0.1, max_tokens: int = 700) -> str:
        resp = requests.post(
            f"{self.base_url}/v1/chat/completions",
            json={
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False,
            },
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    def is_available(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=3)
            return r.status_code == 200
        except Exception:
            return False

    def generate(self, question: str, chunks: list[dict]) -> dict:
        context = build_context(chunks)
        sources = [
            {
                "doc_id": c.get("doc_id", c["metadata"].get("doc_id", "")),
                "authority": c["metadata"].get("authority", ""),
                "source_url": c["metadata"].get("source_url", ""),
            }
            for c in chunks
        ]

        try:
            answer = self._call_ollama(
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": USER_TEMPLATE.format(question=question, context=context),
                    },
                ],
                temperature=0.1,  # low temp -> reduce hallucination/drift
                max_tokens=700,
            )
            return {"answer": answer, "sources": sources, "llm_used": True, "model": self.model}
        except Exception as e:
            print(f"[generator] Local LLM call failed (is `ollama serve` running? "
                  f"is `{self.model}` pulled?), falling back: {e}")
            return {
                "answer": extractive_fallback(question, chunks),
                "sources": sources,
                "llm_used": False,
                "error": str(e),
            }
