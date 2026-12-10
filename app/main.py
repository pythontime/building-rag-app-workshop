"""
FastAPI Production RAG Server:
  - GET    /              -> Production Chat + Observability Inspector Web UI
  - GET    /static/*      -> Stylesheet & modular frontend JS
  - GET    /docs          -> Interactive OpenAPI / Swagger UI
  - GET    /api/health    -> System status (corpus size, Langfuse, Cohere)
  - POST   /api/chat      -> Run Naive PoC or Full Production Agentic RAG
  - GET    /api/traces    -> Recent trace waterfall records
  - DELETE /api/traces    -> Clear in-memory trace history
  - POST   /api/feedback  -> Log user thumbs-up/down score locally + to Langfuse

Run with:
  uv run uvicorn app.main:app --reload
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.agent import RAGAgent
from app.config import Settings, get_settings
from app.observability import ObservabilityManager
from app.retriever import ProductionRetriever

STATIC_DIR = Path(__file__).resolve().parent / "static"


@dataclass
class AppState:
    settings: Settings
    obs: ObservabilityManager
    retriever: ProductionRetriever
    agent: RAGAgent


# ---------------------------------------------------------------------------
# API Request & Response Schemas (visible in /docs OpenAPI UI)
# ---------------------------------------------------------------------------


class ChatRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        examples=["What is the name of the 2011 CNN by Ciresan, Meier, Masci, Gambardella, and Schmidhuber?"],
    )
    mode: Literal["advanced", "naive"] = Field(
        default="advanced",
        description="Compare 'advanced' (Full Production) vs 'naive' (PoC)",
    )
    top_k: int = Field(default=3, ge=1, le=10)


class SourceItem(BaseModel):
    title: str
    source_type: str
    domain: str
    chunk_index: int
    score: float
    snippet: str


class SpanResponse(BaseModel):
    name: str
    kind: str
    start_ms: float
    duration_ms: float
    status: str
    depth: int = 0
    parent: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TraceResponse(BaseModel):
    trace_id: str
    timestamp: str
    query: str
    mode: str
    status: str
    route: str
    total_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    langfuse_url: Optional[str] = None
    feedback_score: Optional[float] = None
    spans: List[SpanResponse] = Field(default_factory=list)


class ChatResponse(BaseModel):
    answer: str
    mode: str
    route: str
    blocked: bool = False
    blocked_reason: Optional[str] = None
    pii_redacted: List[str] = Field(default_factory=list)
    output_warnings: List[str] = Field(default_factory=list)
    extracted_filter: Dict[str, Any] = Field(default_factory=dict)
    query_rewrites: List[str] = Field(default_factory=list)
    retried: bool = False
    sources: List[SourceItem] = Field(default_factory=list)
    trace: TraceResponse


class FeedbackRequest(BaseModel):
    trace_id: str
    score: float = Field(..., ge=0.0, le=1.0, description="1.0 = thumbs up, 0.0 = thumbs down")
    comment: str = ""


class FeedbackResponse(BaseModel):
    status: str
    trace_id: str
    score: float


class ClearTracesResponse(BaseModel):
    status: str
    cleared: int


class HealthResponse(BaseModel):
    status: str
    documents: int
    chunks: int
    openai_connected: bool
    cohere_connected: bool
    langfuse_connected: bool
    chat_model: str


# ---------------------------------------------------------------------------
# Application Lifespan & Dependency Injection
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(application: FastAPI):
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s [%(name)s] %(message)s")

    settings = get_settings()
    obs = ObservabilityManager(settings)
    retriever = ProductionRetriever(settings)
    agent = RAGAgent(settings, retriever, obs)
    application.state.rag = AppState(settings=settings, obs=obs, retriever=retriever, agent=agent)
    yield
    if obs.langfuse is not None:
        obs.langfuse.flush()


def get_app_state(request: Request) -> AppState:
    return request.app.state.rag


app = FastAPI(
    title="Production RAG Assistant — O'Reilly Workshop Capstone",
    description=(
        "Hybrid Search + Metadata Filtering + Query Expansion + Reranking + "
        "Security Guardrails + Agentic Routing + Langfuse Observability"
    ),
    version="1.0.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health", response_model=HealthResponse)
def health(state: AppState = Depends(get_app_state)) -> HealthResponse:
    return HealthResponse(
        status="ok",
        documents=state.retriever.num_docs,
        chunks=state.retriever.num_chunks,
        openai_connected=state.retriever.openai_client is not None,
        cohere_connected=state.retriever.cohere_client is not None,
        langfuse_connected=state.obs.langfuse_connected,
        chat_model=state.settings.chat_model,
    )


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest, state: AppState = Depends(get_app_state)) -> Dict[str, Any]:
    result = state.agent.run(req.query, mode=req.mode, top_k=req.top_k)
    return result.to_dict()


@app.get("/api/traces", response_model=List[TraceResponse])
def list_traces(
    limit: int = Query(default=25, ge=1, le=100),
    state: AppState = Depends(get_app_state),
) -> List[Dict[str, Any]]:
    return state.obs.list_traces(limit=limit)


@app.delete("/api/traces", response_model=ClearTracesResponse)
def clear_traces(state: AppState = Depends(get_app_state)) -> ClearTracesResponse:
    cleared = state.obs.clear_traces()
    return ClearTracesResponse(status="cleared", cleared=cleared)


@app.post("/api/feedback", response_model=FeedbackResponse)
def submit_feedback(req: FeedbackRequest, state: AppState = Depends(get_app_state)) -> FeedbackResponse:
    if not state.obs.record_feedback(req.trace_id, req.score, req.comment):
        raise HTTPException(status_code=404, detail="Trace ID not found")
    return FeedbackResponse(status="recorded", trace_id=req.trace_id, score=req.score)
