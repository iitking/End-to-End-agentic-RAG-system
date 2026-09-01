import pytest
from app.ingestion.chunker import DocumentChunk
from app.retrieval.bm25 import BM25IndexManager
from app.retrieval.retriever import HybridRetriever
from app.retrieval.vector_store import VectorStoreManager


def test_bm25_exact_keyword_retrieval(tmp_path):
    bm25 = BM25IndexManager(persist_dir=tmp_path)

    chunks = [
        DocumentChunk(
            chunk_id="c1",
            document_id="doc1",
            source_name="guide.md",
            page_number=1,
            chunk_index=0,
            text="Kubernetes cluster requires etcd encryption and TLS 1.3.",
            token_count=10,
            created_at="2026-01-01",
            access_tags=["general"],
        ),
        DocumentChunk(
            chunk_id="c2",
            document_id="doc1",
            source_name="guide.md",
            page_number=2,
            chunk_index=1,
            text="PostgreSQL database credentials must be rotated every 30 days.",
            token_count=10,
            created_at="2026-01-01",
            access_tags=["database"],
        ),
    ]

    bm25.add_chunks(chunks)

    # Search for exact technical term
    hits = bm25.query("Kubernetes etcd", top_k=2)
    assert len(hits) > 0
    assert hits[0][0]["chunk_id"] == "c1"

    # Search with access tags
    db_hits = bm25.query("credentials", top_k=2, access_tags=["database"])
    assert len(db_hits) == 1
    assert db_hits[0][0]["chunk_id"] == "c2"


def test_reciprocal_rank_fusion_math():
    retriever = HybridRetriever()
    dense_results = [
        ({"chunk_id": "c1", "text": "Chunk 1 text"}, 0.95),
        ({"chunk_id": "c2", "text": "Chunk 2 text"}, 0.85),
    ]
    sparse_results = [
        ({"chunk_id": "c2", "text": "Chunk 2 text"}, 12.5),
        ({"chunk_id": "c3", "text": "Chunk 3 text"}, 8.0),
    ]

    fused = retriever._reciprocal_rank_fusion(dense_results, sparse_results, w_dense=0.6, w_sparse=0.4)
    assert len(fused) == 3

    # Chunk c2 was ranked in both dense and sparse, so its combined RRF should be elevated
    c2_entry = next(item for item in fused if item["chunk_id"] == "c2")
    assert c2_entry["rrf_score"] > 0.0
