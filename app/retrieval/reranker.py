import re
from typing import Any, Dict, List, Tuple
from app.core.config import get_settings
from app.core.logging import logger


class CrossChunkReranker:
    """Reranks candidate retrieved chunks using lexical alignment, entity coverage, and token density."""

    def __init__(self):
        self.settings = get_settings()

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_n: int = 3,
    ) -> List[Dict[str, Any]]:
        """Scores candidate chunks based on lexical match, positional relevance, and semantic clues."""
        if not candidates:
            return []

        query_terms = set(re.findall(r"\b\w{3,}\b", query.lower()))
        scored_candidates: List[Tuple[Dict[str, Any], float]] = []

        for candidate in candidates:
            text = candidate.get("text", "").lower()
            if not text:
                continue

            # 1. Exact term matches (Jaccard-like overlap of substantive tokens)
            doc_terms = set(re.findall(r"\b\w{3,}\b", text))
            intersection = query_terms.intersection(doc_terms)
            term_overlap_score = len(intersection) / max(len(query_terms), 1)

            # 2. Phrase matching bonus (bigrams or consecutive query word pairs)
            phrase_bonus = 0.0
            query_words = list(query_terms)
            for i in range(len(query_words) - 1):
                bigram = f"{query_words[i]} {query_words[i+1]}"
                if bigram in text:
                    phrase_bonus += 0.15

            # 3. Base RRF or vector score contribution
            base_score = float(candidate.get("rrf_score", candidate.get("dense_score", 0.5)))

            # Composite rerank score (clamped between 0.0 and 1.0)
            composite_score = (0.5 * base_score) + (0.35 * term_overlap_score) + (0.15 * min(phrase_bonus, 0.5))
            candidate_copy = dict(candidate)
            candidate_copy["rerank_score"] = round(min(1.0, max(0.0, composite_score)), 4)
            scored_candidates.append((candidate_copy, candidate_copy["rerank_score"]))

        # Sort descending by rerank score
        scored_candidates.sort(key=lambda x: x[1], reverse=True)
        return [c for c, _ in scored_candidates[:top_n]]
