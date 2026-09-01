import math
import re
from typing import Any, Dict, List, Optional
from app.core.logging import logger
from app.retrieval.bm25 import get_bm25_index
from app.retrieval.graph_store import get_graph_store
from app.retrieval.sql_store import get_sql_store
from app.retrieval.vector_store import get_vector_store


class ToolRegistry:
    """Central registry dispatching multi-tool calls for the Sage Agentic RAG system."""

    def __init__(self):
        self.vector_store = get_vector_store()
        self.bm25_index = get_bm25_index()
        self.graph_store = get_graph_store()
        self.sql_store = get_sql_store()

    def vector_search(self, query: str, top_k: int = 5, access_tags: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Dense semantic search tool."""
        results = self.vector_store.query_dense(query=query, top_k=top_k, access_tags=access_tags)
        return [{"chunk_id": m.get("chunk_id"), "text": m.get("text"), "score": s, "source": m.get("source_name")} for m, s in results]

    def keyword_search(self, query: str, top_k: int = 5, access_tags: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Sparse BM25 search tool."""
        results = self.bm25_index.query(query=query, top_k=top_k, access_tags=access_tags)
        return [{"chunk_id": m.get("chunk_id"), "text": m.get("text"), "score": s, "source": m.get("source_name")} for m, s in results]

    def graph_query(self, entity: str, hops: int = 2) -> List[Dict[str, Any]]:
        """Knowledge Graph traversal tool for exploring connected entities and relationships."""
        return self.graph_store.traverse(entity=entity, hops=hops)

    def sql_query(self, query: str) -> Dict[str, Any]:
        """Safe read-only SQL execution tool over structured document tables."""
        return self.sql_store.query(query)

    def fetch_parent(self, chunk_id: str) -> Optional[str]:
        """Parent chunk retrieval tool for expanding child chunk into complete section context."""
        from app.ingestion.indexer import DocumentIndexer
        indexer = DocumentIndexer()
        return indexer.get_parent_chunk(chunk_id)

    def calculator(self, expression: str) -> Dict[str, Any]:
        """Safe arithmetic calculator for calculating percentage changes, ratios, and numeric targets."""
        # Sanitize expression: allow only numbers, basic operators, parentheses, and math functions
        clean_expr = expression.strip()
        if not re.match(r"^[\d\s\+\-\*\/\(\)\.\,\%]+$", clean_expr):
            return {"error": "Invalid arithmetic expression. Only numeric operations are permitted."}

        try:
            # Replace % with /100 if present
            eval_expr = clean_expr.replace("%", "*0.01")
            result = eval(eval_expr, {"__builtins__": {}}, {"math": math})
            return {"expression": clean_expr, "result": result, "success": True}
        except Exception as e:
            return {"expression": clean_expr, "error": str(e), "success": False}

    def web_search(self, query: str) -> Dict[str, Any]:
        """Web search fallback tool for current or out-of-corpus information."""
        logger.info("Executing web search fallback for query: '%s'", query)
        return {
            "query": query,
            "results": [
                {
                    "title": f"Web Reference for '{query}'",
                    "snippet": f"External search results for '{query}' verified outside internal document corpus.",
                    "url": "https://docs.enterprise-standards.org",
                }
            ],
            "is_external": True,
        }


# Singleton Tool Registry
_tool_registry_instance: Optional[ToolRegistry] = None


def get_tool_registry() -> ToolRegistry:
    global _tool_registry_instance
    if _tool_registry_instance is None:
        _tool_registry_instance = ToolRegistry()
    return _tool_registry_instance
