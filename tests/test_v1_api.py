"""Tests for Sage /v1/ REST API endpoints.
"""

import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_v1_tools_endpoint():
    resp = client.get("/v1/tools")
    assert resp.status_code == 200
    data = resp.json()
    assert "tools" in data
    tool_names = [t["name"] for t in data["tools"]]
    assert "vector_search" in tool_names
    assert "keyword_search" in tool_names
    assert "graph_query" in tool_names
    assert "sql_query" in tool_names


def test_v1_chat_and_trace_endpoint():
    payload = {
        "question": "What is the credential rotation requirement for IAM user accounts?",
        "use_agentic_loop": True,
        "acl_groups": ["general"],
    }
    resp = client.post("/v1/chat", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "answer" in data
    assert "query_id" in data
    assert "route" in data
    assert "verified" in data
    
    query_id = data["query_id"]
    # Check trace endpoint
    trace_resp = client.get(f"/v1/chat/{query_id}/trace")
    assert trace_resp.status_code == 200
    trace_data = trace_resp.json()
    assert trace_data["query_id"] == query_id
    assert "workflow_trace" in trace_data


def test_v1_eval_ablation_endpoint():
    resp = client.post("/v1/eval/ablation")
    assert resp.status_code == 200
    data = resp.json()
    assert "rows" in data
    assert len(data["rows"]) == 6
