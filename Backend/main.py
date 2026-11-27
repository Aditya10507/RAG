# ============================================================
# FILE: Backend/main.py
# PURPOSE: FastAPI server. Exposes /chat so the portfolio
#          Frontend can send a recruiter question and get back
#          an answer + sources. Also /health for quick checks.
# NOTE: all logs are ASCII-only (uvicorn on Windows uses cp1252).
# UPDATED: CORS locked to live Vercel portfolio domain
# ============================================================

# ============================================================
# PART 1 — IMPORTS
# ============================================================

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:
    from Backend.rag import answer_question
except ImportError:
    from rag import answer_question

# ============================================================
# PART 2 — APP SETUP
# ============================================================

app = FastAPI(
    title="Aditya Singh - Personal RAG Assistant",
    description="Answers recruiter questions on behalf of Aditya using grounded RAG + live GitHub.",
)

# ✅ UPDATED: CORS restricted to your live Vercel portfolio domain.
# Wildcard "*" is unsafe for production; this ensures only your
# portfolio can call the /chat endpoint.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://portfolio-frontend-orpin-one.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

# ============================================================
# PART 3 — REQUEST / RESPONSE SHAPES
# ============================================================

class ChatRequest(BaseModel):
    """The JSON body the Frontend sends: {"question": "..." }"""
    question: str

class ChatResponse(BaseModel):
    """The JSON body we send back to the Frontend."""
    answer: str
    sources: list
    used_github: bool

# ============================================================
# PART 4 — ENDPOINTS
# ============================================================

@app.get("/health")
def health():
    """Quick ping so you can confirm the server is alive in a browser."""
    return {"status": "ok", "service": "personal-rag-assistant"}

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """
    Receives one recruiter question, runs the full RAG pipeline
    (embed -> retrieve -> rerank -> maybe GitHub -> LLM), and
    returns the answer plus the sources it was grounded on.
    """
    print(f"[chat] question: {req.question[:80]}")

    result = answer_question(req.question)

    print(f"[chat] answered. sources={result['sources']}")

    return ChatResponse(
        answer=result["answer"],
        sources=result["sources"],
        used_github=result["used_github"],
    )

# ============================================================
# PART 5 — RUN (only when executed directly, not on import)
# ============================================================

if __name__ == "__main__":
    import uvicorn
    print("Starting Personal RAG Assistant server on http://127.0.0.1:8000")
    print("Docs (auto-generated Swagger UI): http://127.0.0.1:8000/docs")
    uvicorn.run(app, host="127.0.0.1", port=8000)