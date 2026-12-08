from functools import lru_cache
from typing import List, Literal, Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM Settings
    llm_provider: Literal["groq", "gemini", "openai", "ollama", "mock"] = Field(
        default="ollama",
        description="LLM provider: groq, gemini, openai, ollama, or mock for offline testing"
    )
    llm_model: str = Field(default="qwen2.5:3b")
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    llm_max_tokens: int = Field(default=1024, ge=64, le=8192)

    # API Keys
    groq_api_key: Optional[str] = Field(default=None)
    gemini_api_key: Optional[str] = Field(default=None)
    openai_api_key: Optional[str] = Field(default=None)
    ollama_base_url: str = Field(default="http://localhost:11434")

    # Embeddings
    embedding_provider: Literal["chroma_default", "openai", "mock"] = Field(
        default="chroma_default"
    )
    embedding_model: str = Field(default="all-MiniLM-L6-v2")

    # Storage & Persistence
    vector_store_path: str = Field(default="./data/vector_store")
    chroma_collection_name: str = Field(default="agentic_rag_knowledge_base")
    processed_data_path: str = Field(default="./data/processed")

    # Chunking & Hierarchical Expansion
    chunk_size: int = Field(default=700, ge=100, le=4000)
    chunk_overlap: int = Field(default=100, ge=0, le=1000)
    parent_chunk_size: int = Field(default=1400, ge=500, le=6000)
    child_chunk_size: int = Field(default=400, ge=100, le=1500)

    # Retrieval
    retrieval_top_k: int = Field(default=5, ge=1, le=20)
    bm25_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    vector_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    use_hybrid_search: bool = Field(default=True)
    use_reranker: bool = Field(default=True)
    rerank_top_n: int = Field(default=3, ge=1, le=10)
    enable_graph_rag: bool = Field(default=True)
    enable_sql_agent: bool = Field(default=True)
    enable_cache: bool = Field(default=True)
    cache_ttl_seconds: int = Field(default=3600)


    # Agentic Loop Controls
    max_retrieval_attempts: int = Field(default=3, ge=1, le=5)
    evidence_confidence_threshold: float = Field(default=0.65, ge=0.0, le=1.0)

    # Security & Guardrails
    max_upload_size_mb: int = Field(default=25, ge=1, le=100)
    allowed_extensions: List[str] = Field(default=["pdf", "docx", "txt", "md"])
    enforce_strict_citations: bool = Field(default=True)
    sanity_check_injections: bool = Field(default=True)
    enable_guardrails: bool = Field(default=True)
    max_query_chars: int = Field(default=4000, ge=50, le=20000)
    redact_pii_in_input: bool = Field(default=True)
    redact_pii_in_output: bool = Field(default=True)

    # Rate Limiting
    enable_rate_limiting: bool = Field(default=True)
    rate_limit_requests_per_minute: int = Field(default=60, ge=1, le=10000)
    rate_limit_chat_per_minute: int = Field(default=20, ge=1, le=5000)
    rate_limit_ingest_per_minute: int = Field(default=10, ge=1, le=1000)
    rate_limit_eval_per_minute: int = Field(default=5, ge=1, le=500)

    # Observability
    log_level: str = Field(default="INFO")
    app_host: str = Field(default="0.0.0.0")
    app_port: int = Field(default=8000)


@lru_cache()
def get_settings() -> Settings:
    """Return a cached instance of application settings."""
    return Settings()
