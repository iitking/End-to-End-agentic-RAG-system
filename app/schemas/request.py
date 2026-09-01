from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """User query request for the Sage Agentic RAG pipeline."""
    question: str = Field(..., min_length=2, max_length=1500, description="User question or prompt")
    user_id: str = Field(default="default_user", description="Identifier of the requester")
    tenant_id: str = Field(default="default_tenant", description="Tenant or organization boundary")
    access_tags: Optional[List[str]] = Field(default=None, description="RBAC tags for document security filtering")
    acl_groups: Optional[List[str]] = Field(default=None, description="User ACL groups for permission-aware retrieval")
    use_agentic_loop: bool = Field(default=True, description="True for Sage multi-step reflection; False for Naive RAG baseline")
    max_attempts: Optional[int] = Field(default=None, ge=1, le=5, description="Override maximum retrieval attempts")
    force_route: Optional[Literal["direct", "simple", "multihop", "sql", "web"]] = Field(
        default=None, description="Explicit route override"
    )
    enable_cache: bool = Field(default=True, description="Whether to check semantic query cache")
    stream: bool = Field(default=False, description="Whether to stream response tokens via SSE")


class FeedbackRequest(BaseModel):
    """User feedback for answer quality and correctness."""
    query_id: str = Field(..., description="Unique ID of the query transaction")
    is_positive: bool = Field(..., description="True if answer was helpful and correct")
    score: Optional[int] = Field(default=None, ge=1, le=5, description="Optional 1-5 rating")
    comment: Optional[str] = Field(default=None, max_length=1000, description="Optional feedback details")


class DirectIngestRequest(BaseModel):
    """Direct text content ingestion without file upload."""
    title: str = Field(..., min_length=2, max_length=200)
    content: str = Field(..., min_length=10)
    source_name: str = Field(default="direct_input.txt")
    access_tags: Optional[List[str]] = Field(default_factory=lambda: ["general"])
