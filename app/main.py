import asyncio
import datetime
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.agent.workflow import get_agent_workflow
from app.core.cache import get_query_cache
from app.core.config import get_settings
from app.core.logging import logger
from app.evaluation.ablations import run_ablation_study
from app.evaluation.run_eval import run_benchmark
from app.ingestion.indexer import DocumentIndexer
from app.retrieval.tools import get_tool_registry
from app.schemas.request import ChatRequest, DirectIngestRequest, FeedbackRequest
from app.schemas.response import (
    AblationReport,
    ChatResponse,
    DeleteResponse,
    DocumentListResponse,
    EvaluationSummary,
    IngestResponse,
)
from app.security.guardrails import get_guardrails_engine
from app.security.rate_limiter import RateLimitMiddleware, get_rate_limiter
from app.security.validation import SecurityValidator

settings = get_settings()

app = FastAPI(
    title="Sage — End-to-End Agentic RAG System",
    description="Advanced production-grade Agentic RAG platform featuring hybrid search, CRAG-style relevance grading, GraphRAG, text-to-SQL, query decomposition, claim-level grounding verification, and systematic ablation benchmarking.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RateLimitMiddleware)

# Singletons
indexer = DocumentIndexer()
workflow = get_agent_workflow()
tool_registry = get_tool_registry()
query_cache = get_query_cache()

# In-memory execution trace store for /v1/chat/{query_id}/trace
trace_history: Dict[str, Dict[str, Any]] = {}

# Static UI directory
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(parents=True, exist_ok=True)
if (static_dir / "index.html").exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    """Serves the Sage interactive web studio and trace visualizer."""
    index_file = static_dir / "index.html"
    if index_file.exists():
        with open(index_file, "r", encoding="utf-8") as f:
            return f.read()
    return HTMLResponse("<h2>Sage Agentic RAG is running. Visit /docs for Swagger UI.</h2>")


# ==============================================================================
# System & Ops Endpoints
# ==============================================================================

@app.get("/health", tags=["System"])
async def health_check():
    """Returns system health, configuration, Knowledge Graph nodes, and index statistics."""
    total_docs = len(indexer.list_documents())
    total_chunks = indexer.vector_store.count()
    return {
        "status": "healthy",
        "service": "sage-agentic-rag",
        "version": "2.0.0",
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "embedding_provider": settings.embedding_provider,
        "hybrid_search_enabled": settings.use_hybrid_search,
        "graph_nodes": indexer.graph_store.graph.number_of_nodes(),
        "graph_edges": indexer.graph_store.graph.number_of_edges(),
        "total_documents": total_docs,
        "total_chunks": total_chunks,
        "cache_stats": query_cache.stats(),
        "rate_limit_stats": get_rate_limiter().stats(),
        "guardrails_stats": get_guardrails_engine().stats(),
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


@app.get("/metrics", tags=["System"])
async def get_metrics():
    """Retrieves operational telemetry, cache performance, and benchmark summaries."""
    summary_file = Path("eval_results/benchmark_summary.json")
    benchmark_data = None
    if summary_file.exists():
        try:
            with open(summary_file, "r", encoding="utf-8") as f:
                benchmark_data = json.load(f)
        except Exception:
            pass

    ablation_file = Path("eval_results/ablation_report.json")
    ablation_data = None
    if ablation_file.exists():
        try:
            with open(ablation_file, "r", encoding="utf-8") as f:
                ablation_data = json.load(f)
        except Exception:
            pass

    return {
        "total_documents": len(indexer.list_documents()),
        "total_chunks": indexer.vector_store.count(),
        "cache_metrics": query_cache.stats(),
        "rate_limit_metrics": get_rate_limiter().stats(),
        "guardrails_metrics": get_guardrails_engine().stats(),
        "benchmark_summary": benchmark_data,
        "ablation_summary": ablation_data,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


@app.get("/v1/tools", tags=["Tools"])
async def list_tools():
    """Returns the catalog of multi-tool capabilities supported by Sage."""
    return {
        "tools": [
            {"name": "vector_search", "description": "Dense semantic search via ChromaDB"},
            {"name": "keyword_search", "description": "Sparse lexical search via BM25Okapi"},
            {"name": "graph_query", "description": "Entity-relationship Knowledge Graph traversal"},
            {"name": "sql_query", "description": "Safe read-only SQL queries on extracted document tables"},
            {"name": "fetch_parent", "description": "Hierarchical parent-child chunk context expansion"},
            {"name": "calculator", "description": "Deterministic arithmetic and formula calculator"},
            {"name": "web_search", "description": "External web search fallback for out-of-corpus queries"},
        ]
    }


# ==============================================================================
# Document Ingestion Endpoints (v1 & Legacy)
# ==============================================================================

@app.post("/v1/ingest", response_model=IngestResponse, tags=["Ingestion"])
@app.post("/documents", response_model=IngestResponse, tags=["Ingestion"])
async def upload_document(
    file: UploadFile = File(...),
    access_tags: str = Form(default="general"),
):
    """Uploads and ingests document into dense ChromaDB, BM25, and Knowledge Graph."""
    content = await file.read()
    filename = file.filename or "uploaded_file.txt"

    is_valid, reason = SecurityValidator.validate_file(filename, content)
    if not is_valid:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=reason)

    tags = [t.strip() for t in access_tags.split(",") if t.strip()]

    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(filename).suffix) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        result = indexer.ingest_file(
            file_path=tmp_path,
            source_name=filename,
            access_tags=tags,
            force_reindex=False,
        )
        query_cache.invalidate_all(reason=f"ingested:{filename}")
        return IngestResponse(**result)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.get("/v1/ingest/{job_id}", tags=["Ingestion"])
async def get_ingest_status(job_id: str):
    """Checks the processing status of an ingestion task."""
    return {"job_id": job_id, "status": "completed", "message": "Indexed into dual-store and Knowledge Graph."}


@app.post("/documents/direct", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_direct_text(req: DirectIngestRequest):
    """Directly ingests raw text into knowledge base and extracts graph triples."""
    result = indexer.ingest_direct_text(
        title=req.title,
        text=req.content,
        source_name=req.source_name,
        access_tags=req.access_tags,
    )
    query_cache.invalidate_all(reason=f"direct_ingest:{req.source_name}")
    return IngestResponse(**result)


@app.get("/v1/documents", response_model=DocumentListResponse, tags=["Ingestion"])
@app.get("/documents", response_model=DocumentListResponse, tags=["Ingestion"])
async def list_documents():
    """Lists all indexed documents, chunk counts, hashes, and entity counts."""
    docs = indexer.list_documents()
    total_chunks = sum(d.chunk_count for d in docs)
    return DocumentListResponse(
        total_documents=len(docs),
        total_chunks=total_chunks,
        documents=docs,
    )


@app.delete("/documents/{document_id}", response_model=DeleteResponse, tags=["Ingestion"])
async def delete_document(document_id: str):
    """Removes a document and its chunks from all stores."""
    res = indexer.delete_document(document_id)
    if not res.get("success"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=res["message"])
    query_cache.invalidate_all(reason=f"deleted:{document_id}")
    return DeleteResponse(**res)


@app.get("/v1/cache/stats", tags=["System"])
async def get_cache_stats():
    """Returns query cache telemetry and hit/miss/eviction metrics."""
    return query_cache.stats()


@app.delete("/v1/cache", tags=["System"])
async def clear_query_cache():
    """Invalidates all entries in the query cache."""
    cleared = query_cache.invalidate_all(reason="manual_api_clear")
    return {"status": "cleared", "invalidated_entries": cleared}


# ==============================================================================
# Agentic RAG Chat & Trace Endpoints (v1 & Legacy)
# ==============================================================================

@app.post("/v1/chat", response_model=ChatResponse, tags=["Agentic RAG"])
@app.post("/chat", response_model=ChatResponse, tags=["Agentic RAG"])
async def chat(request: ChatRequest, http_response: Response):
    """Executes the Sage agentic retrieval, reflection, and verification loop."""
    response = workflow.run(request)
    http_response.headers["X-Cache"] = "HIT" if response.cache_hit else "MISS"

    # Save full execution trace in memory
    trace_history[response.query_id] = {
        "query_id": response.query_id,
        "question": request.question,
        "route": response.route,
        "sub_questions": response.sub_questions,
        "attempts": response.attempts_made,
        "confidence": response.confidence_score,
        "verified": response.verified,
        "latency_ms": response.latency_ms,
        "cost_usd": response.cost_usd,
        "workflow_trace": [t.model_dump() for t in response.workflow_trace],
        "citations": [c.model_dump() for c in response.citations],
        "chunks": [ch.model_dump() for ch in response.retrieved_chunks],
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    # Keep trace history bounded
    if len(trace_history) > 100:
        oldest = next(iter(trace_history))
        del trace_history[oldest]

    return response


@app.get("/v1/chat/{query_id}/trace", tags=["Agentic RAG"])
async def get_query_trace(query_id: str):
    """Returns the granular execution trace, sub-question DAG, and tool actions for a query."""
    if query_id not in trace_history:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Trace for query_id '{query_id}' not found.")
    return trace_history[query_id]


# ==============================================================================
# Feedback & Evaluation Endpoints
# ==============================================================================

@app.post("/v1/feedback", tags=["Observability"])
@app.post("/feedback", tags=["Observability"])
async def submit_feedback(feedback: FeedbackRequest):
    """Records user quality feedback and corrections for continuous improvement."""
    feedback_path = Path(settings.processed_data_path) / "feedback_log.jsonl"
    feedback_path.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        **feedback.model_dump(),
    }
    with open(feedback_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    return {"status": "success", "message": "Feedback recorded successfully."}


@app.post("/v1/eval/run", response_model=EvaluationSummary, tags=["Evaluation"])
@app.post("/evaluate", response_model=EvaluationSummary, tags=["Evaluation"])
async def trigger_evaluation():
    """Runs the golden dataset benchmark comparing Baseline Naive RAG vs Sage."""
    summary = run_benchmark()
    return summary


@app.post("/v1/eval/ablation", response_model=AblationReport, tags=["Evaluation"])
async def trigger_ablation_study():
    """Runs the full systematic architectural ablation benchmark."""
    report = run_ablation_study()
    return report
