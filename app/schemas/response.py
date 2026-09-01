from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class Citation(BaseModel):
    """Claim-level citation strictly referencing verified retrieved context."""
    source_name: str = Field(..., description="Filename or identifier of the source document")
    page_number: Optional[int] = Field(default=None, description="Page number if applicable")
    chunk_id: str = Field(..., description="Deterministic chunk ID (e.g. doc-p1-c0)")
    quote: str = Field(..., description="Exact supporting quotation from the chunk")
    is_valid: bool = Field(default=True, description="Whether citation passed post-generation validation")


class RetrievedChunkInfo(BaseModel):
    """Metadata and excerpt of a retrieved chunk."""
    chunk_id: str
    source_name: str
    page_number: Optional[int] = None
    snippet: str
    text: Optional[str] = None
    parent_id: Optional[str] = None
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None


class WorkflowStep(BaseModel):
    """Execution step log in the agentic reflection loop."""
    step_name: str
    details: Dict[str, Any] = Field(default_factory=dict)
    duration_ms: float = 0.0


class ChatResponse(BaseModel):
    """Complete response returned by the Sage Agentic RAG system."""
    query_id: str
    answer: str
    abstained: bool = False
    abstention_reason: Optional[str] = None
    citations: List[Citation] = Field(default_factory=list)
    retrieved_chunks: List[RetrievedChunkInfo] = Field(default_factory=list)
    attempts_made: int = 1
    route: str = "simple"
    sub_questions: List[str] = Field(default_factory=list)
    graph_entities: List[Dict[str, Any]] = Field(default_factory=list)
    sql_result: Optional[Dict[str, Any]] = None
    rewritten_queries: List[str] = Field(default_factory=list)
    workflow_trace: List[WorkflowStep] = Field(default_factory=list)
    verified: bool = True
    confidence_score: float = 0.95
    latency_ms: float = 0.0
    cache_hit: bool = False
    cost_usd: float = 0.0
    steps: int = 1


class DocumentMetadata(BaseModel):
    """Metadata attached to an ingested document."""
    document_id: str
    source_name: str
    file_type: str
    file_size_bytes: int
    content_hash: str
    chunk_count: int
    created_at: str
    access_tags: List[str] = Field(default_factory=lambda: ["general"])
    entities_extracted: int = 0


class DocumentListResponse(BaseModel):
    """Response listing all indexed documents."""
    total_documents: int
    total_chunks: int
    documents: List[DocumentMetadata]


class IngestResponse(BaseModel):
    """Response returned upon ingesting a document."""
    document_id: str
    source_name: str
    chunks_created: int
    status: str
    message: str


class DeleteResponse(BaseModel):
    """Response returned upon deleting a document."""
    document_id: str
    chunks_deleted: int
    success: bool
    message: str


class EvaluationSummary(BaseModel):
    """Evaluation summary metrics comparing Baseline vs Agentic RAG."""
    total_samples: int
    baseline_recall_at_k: float
    agentic_recall_at_k: float
    baseline_faithfulness: float
    agentic_faithfulness: float
    citation_validity_rate: float
    abstention_accuracy: float
    avg_latency_baseline_ms: float
    avg_latency_agentic_ms: float
    timestamp: str


class AblationRow(BaseModel):
    """A row in the systematic ablation study table."""
    configuration: str
    context_recall: float
    faithfulness: float
    answer_correctness: float
    avg_latency_ms: float
    cost_per_query_usd: float


class AblationReport(BaseModel):
    """Full ablation report across architectural techniques."""
    timestamp: str
    benchmark_samples: int
    rows: List[AblationRow]
