import re
from typing import Any, Dict, List, Optional
from app.core.config import get_settings
from app.core.logging import logger
from app.retrieval.bm25 import get_bm25_index
from app.retrieval.reranker import CrossChunkReranker
from app.retrieval.vector_store import get_vector_store


class HybridRetriever:
    """Production hybrid retrieval pipeline combining dense semantic search and sparse BM25 with Reciprocal Rank Fusion."""

    RRF_K = 60  # Standard smoothing constant for Reciprocal Rank Fusion

    def __init__(self):
        self.settings = get_settings()
        self.vector_store = get_vector_store()
        self.bm25_index = get_bm25_index()
        self.reranker = CrossChunkReranker()

    def normalize_query(self, query: str) -> str:
        """Strips punctuation artifacts and collapses whitespaces."""
        cleaned = re.sub(r"[^\w\s\-\.\?]", " ", query)
        return " ".join(cleaned.split()).strip()

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        access_tags: Optional[List[str]] = None,
        use_hybrid: Optional[bool] = None,
        use_rerank: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        k = top_k or self.settings.retrieval_top_k
        hybrid_enabled = use_hybrid if use_hybrid is not None else self.settings.use_hybrid_search
        rerank_enabled = use_rerank if use_rerank is not None else self.settings.use_reranker

        normalized_query = self.normalize_query(query)
        if not normalized_query:
            return []

        # Pull candidate pool
        pool_size = max(k * 2, 10)

        # 1. Dense Semantic Retrieval
        dense_results = self.vector_store.query_dense(
            query=normalized_query,
            top_k=pool_size,
            access_tags=access_tags,
        )

        if not hybrid_enabled:
            # Vector-only retrieval
            formatted = []
            for meta, score in dense_results[:k]:
                item = dict(meta)
                item["dense_score"] = score
                item["rrf_score"] = score
                formatted.append(item)
            return formatted

        # 2. Sparse Lexical BM25 Retrieval
        sparse_results = self.bm25_index.query(
            query=normalized_query,
            top_k=pool_size,
            access_tags=access_tags,
        )

        # 3. Reciprocal Rank Fusion (RRF)
        merged_candidates = self._reciprocal_rank_fusion(
            dense_results=dense_results,
            sparse_results=sparse_results,
            w_dense=self.settings.vector_weight,
            w_sparse=self.settings.bm25_weight,
        )

        # 4. Optional Reranking
        if rerank_enabled and merged_candidates:
            rerank_n = min(self.settings.rerank_top_n, len(merged_candidates))
            return self.reranker.rerank(normalized_query, merged_candidates, top_n=rerank_n)

        return merged_candidates[:k]

    def _reciprocal_rank_fusion(
        self,
        dense_results: List[Any],
        sparse_results: List[Any],
        w_dense: float = 0.6,
        w_sparse: float = 0.4,
    ) -> List[Dict[str, Any]]:
        """Merges two ranked lists using weighted Reciprocal Rank Fusion: RRF = sum(w / (k + rank))."""
        rrf_scores: Dict[str, float] = {}
        candidate_map: Dict[str, Dict[str, Any]] = {}

        # Process dense ranks
        for rank, (meta, score) in enumerate(dense_results):
            cid = meta.get("chunk_id")
            if not cid:
                continue
            rrf_contrib = w_dense * (1.0 / (self.RRF_K + rank + 1))
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + rrf_contrib

            if cid not in candidate_map:
                candidate_map[cid] = dict(meta)
            candidate_map[cid]["dense_score"] = score
            candidate_map[cid]["dense_rank"] = rank + 1

        # Process sparse ranks
        for rank, (meta, score) in enumerate(sparse_results):
            cid = meta.get("chunk_id")
            if not cid:
                continue
            rrf_contrib = w_sparse * (1.0 / (self.RRF_K + rank + 1))
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + rrf_contrib

            if cid not in candidate_map:
                candidate_map[cid] = dict(meta)
            candidate_map[cid]["sparse_score"] = score
            candidate_map[cid]["sparse_rank"] = rank + 1

        # Attach final RRF score and sort
        fused: List[Dict[str, Any]] = []
        for cid, score in rrf_scores.items():
            item = candidate_map[cid]
            item["rrf_score"] = round(score, 5)
            fused.append(item)

        fused.sort(key=lambda x: x["rrf_score"], reverse=True)
        return fused
