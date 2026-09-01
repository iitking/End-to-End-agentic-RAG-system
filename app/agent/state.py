from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field
from app.schemas.response import Citation, WorkflowStep


class AgentState(BaseModel):
    """Encapsulates the full execution state and history for Sage's Agentic RAG state machine."""

    query_id: str
    original_question: str
    user_id: str = "default_user"
    acl_groups: List[str] = Field(default_factory=lambda: ["general"])
    access_tags: Optional[List[str]] = None

    # Routing & Planning
    route: Literal["direct", "simple", "multihop", "sql", "web"] = "simple"
    sub_questions: List[str] = Field(default_factory=list)
    search_query: str = ""
    queries: List[str] = Field(default_factory=list)

    # Retrieval & Evidence
    retrieved_chunks: List[Dict[str, Any]] = Field(default_factory=list)
    graph_entities: List[Dict[str, Any]] = Field(default_factory=list)
    sql_result: Optional[Dict[str, Any]] = None

    # Iterative Loops & Grading
    attempts: int = 0
    max_attempts: int = 3
    loops: int = 0
    grade: Literal["good", "partial", "bad"] = "good"
    evidence_sufficient: bool = False
    evidence_confidence: float = 0.0
    missing_information: Optional[str] = None
    rewritten_queries: List[str] = Field(default_factory=list)

    # Generation & Verification
    answer: Optional[str] = None
    citations: List[Citation] = Field(default_factory=list)
    verified: bool = True
    abstained: bool = False
    abstention_reason: Optional[str] = None

    # Observability & Tracing
    workflow_trace: List[WorkflowStep] = Field(default_factory=list)
    use_agentic_loop: bool = True
    cache_hit: bool = False
    cost_usd: float = 0.0
