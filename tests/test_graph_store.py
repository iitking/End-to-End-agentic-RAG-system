"""Tests for Knowledge Graph construction, relation extraction, and traversal in Sage.
"""

import tempfile
import pytest
from app.retrieval.graph_store import KnowledgeGraphStore


def test_knowledge_graph_insert_and_traverse():
    with tempfile.NamedTemporaryFile(suffix=".json") as tmp:
        store = KnowledgeGraphStore(persist_path=tmp.name)
        
        # Add relations
        store.add_relation("IAM", "REQUIRES", "MFA", source_doc="doc1")
        store.add_relation("IAM", "ROTATES", "CREDENTIALS_90_DAYS", source_doc="doc1")
        store.add_relation("MFA", "ENFORCES", "HARDWARE_TOKEN", source_doc="doc1")
        
        # 1-hop traversal from IAM
        res_1hop = store.traverse("IAM", hops=1)
        entities_1hop = [item["target"] for item in res_1hop]
        assert "MFA" in entities_1hop
        assert "CREDENTIALS_90_DAYS" in entities_1hop
        assert "HARDWARE_TOKEN" not in entities_1hop
        
        # 2-hop traversal from IAM
        res_2hop = store.traverse("IAM", hops=2)
        entities_2hop = [item["target"] for item in res_2hop]
        assert "HARDWARE_TOKEN" in entities_2hop


def test_knowledge_graph_text_extraction():
    with tempfile.NamedTemporaryFile(suffix=".json") as tmp:
        store = KnowledgeGraphStore(persist_path=tmp.name)
        sample_text = (
            "Service Gateway communicates with Auth Service using gRPC. "
            "Auth Service depends on PostgreSQL and Redis for caching."
        )
        triples = store.extract_and_add_relations(sample_text, doc_id="doc_arch_01")
        assert len(triples) > 0
        
        # Verify persistence and reload
        reloaded_store = KnowledgeGraphStore(persist_path=tmp.name)
        assert reloaded_store.graph.number_of_edges() == store.graph.number_of_edges()


def test_knowledge_graph_cypher_representation():
    with tempfile.NamedTemporaryFile(suffix=".json") as tmp:
        store = KnowledgeGraphStore(persist_path=tmp.name)
        store.add_relation("Incident_Commander", "DECLARES", "SEV1_INCIDENT", source_doc="sop")
        cypher = store.to_cypher_subgraph(["Incident_Commander"])
        assert "Incident_Commander" in cypher
        assert "DECLARES" in cypher
        assert "SEV1_INCIDENT" in cypher
