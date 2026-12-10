"""
FastAPI Production RAG Server:
  - GET  /              -> Production Chat + Live Trace Inspector Web UI
  - GET  /docs          -> Interactive OpenAPI / Swagger UI
  - GET  /api/health    -> System status (corpus size, Langfuse, Cohere)
  - POST /api/chat      -> Run Naive PoC or Full Production Agentic RAG
  - GET  /api/traces    -> Recent trace waterfall records
  - POST /api/feedback  -> Log user thumbs-up/down score locally + to Langfuse

Run with:
  uv run uvicorn app.main:app --reload
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.agent import RAGAgent
from app.config import get_settings
from app.observability import ObservabilityManager
from app.retriever import ProductionRetriever

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, examples=["What is the name of the 2011 CNN by Ciresan, Meier, Masci, Gambardella, and Schmidhuber?"])
    mode: Literal["advanced", "naive"] = Field(default="advanced", description="Compare 'advanced' (Full Production) vs 'naive' (PoC)")
    top_k: int = Field(default=3, ge=1, le=10)


class FeedbackRequest(BaseModel):
    trace_id: str
    score: float = Field(..., ge=0.0, le=1.0, description="1.0 = thumbs up, 0.0 = thumbs down")
    comment: str = ""


class HealthResponse(BaseModel):
    status: str
    documents: int
    chunks: int
    openai_connected: bool
    cohere_connected: bool
    langfuse_connected: bool
    chat_model: str


_state: Dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    obs = ObservabilityManager(settings)
    retriever = ProductionRetriever(settings)
    agent = RAGAgent(settings, retriever, obs)
    _state["settings"] = settings
    _state["obs"] = obs
    _state["retriever"] = retriever
    _state["agent"] = agent
    yield
    if obs.langfuse is not None:
        obs.langfuse.flush()


app = FastAPI(
    title="Production RAG Assistant — O'Reilly Workshop Capstone",
    description="Hybrid Search + Metadata Filtering + Query Expansion + Reranking + Security Guardrails + Agentic Routing + Langfuse Observability",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def serve_ui():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    ret: ProductionRetriever = _state["retriever"]
    obs: ObservabilityManager = _state["obs"]
    settings = _state["settings"]
    return HealthResponse(
        status="ok",
        documents=ret.num_docs,
        chunks=ret.num_chunks,
        openai_connected=ret.openai_client is not None,
        cohere_connected=ret.cohere_client is not None,
        langfuse_connected=obs.langfuse_connected,
        chat_model=settings.chat_model,
    )


@app.post("/api/chat")
def chat(req: ChatRequest) -> Dict[str, Any]:
    agent: RAGAgent = _state["agent"]
    result = agent.run(req.query, mode=req.mode, top_k=req.top_k)
    return result.to_dict()


@app.get("/api/traces")
def list_traces(limit: int = 25) -> List[Dict[str, Any]]:
    obs: ObservabilityManager = _state["obs"]
    return obs.list_traces(limit=limit)


@app.post("/api/feedback")
def submit_feedback(req: FeedbackRequest) -> Dict[str, Any]:
    obs: ObservabilityManager = _state["obs"]
    ok = obs.record_feedback(req.trace_id, req.score, req.comment)
    if not ok:
        raise HTTPException(status_code=404, detail="Trace ID not found")
    return {"status": "recorded", "trace_id": req.trace_id, "score": req.score}
