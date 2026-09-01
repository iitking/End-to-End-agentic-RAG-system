from typing import Any, Dict, List, Set
from app.schemas.response import Citation


class EvaluationMetrics:
    """Computes deterministic and empirical RAG evaluation metrics."""

    @staticmethod
    def recall_at_k(retrieved_ids: List[str], ground_truth_ids: List[str], k: int = 5) -> float:
        """Recall@k: Proportion of expected relevant chunk IDs found in top-k retrieved chunks."""
        if not ground_truth_ids:
            return 1.0  # Void / unanswerable questions have empty ground truth chunks

        top_k_set = set(retrieved_ids[:k])
        hits = len(set(ground_truth_ids).intersection(top_k_set))
        return hits / len(ground_truth_ids)

    @staticmethod
    def mrr(retrieved_ids: List[str], ground_truth_ids: List[str]) -> float:
        """Mean Reciprocal Rank (MRR): 1 / rank of the first relevant chunk."""
        if not ground_truth_ids:
            return 1.0

        for rank, cid in enumerate(retrieved_ids):
            if cid in ground_truth_ids:
                return 1.0 / (rank + 1)
        return 0.0

    @staticmethod
    def citation_validity_rate(citations: List[Citation], retrieved_chunks: List[Dict[str, Any]]) -> float:
        """Measures what percentage of citations exist in the retrieved context with valid quotes."""
        if not citations:
            return 1.0

        valid_count = sum(1 for c in citations if c.is_valid)
        return valid_count / len(citations)

    @staticmethod
    def abstention_accuracy(is_abstained: bool, should_abstain: bool) -> float:
        """1.0 if system abstained when it should have (or answered when it should have); 0.0 otherwise."""
        return 1.0 if is_abstained == should_abstain else 0.0

    @staticmethod
    def lexical_faithfulness(answer: str, context: str) -> float:
        """Estimates factual overlap ratio between answer noun/verb terms and provided evidence context."""
        if not answer or not context:
            return 0.0

        import re
        ans_words = set(re.findall(r"\b[a-zA-Z]{4,}\b", answer.lower()))
        ctx_words = set(re.findall(r"\b[a-zA-Z]{4,}\b", context.lower()))

        if not ans_words:
            return 1.0

        supported = ans_words.intersection(ctx_words)
        return round(len(supported) / len(ans_words), 4)
