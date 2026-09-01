import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_check_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "total_documents" in data
    assert "total_chunks" in data


def test_direct_document_ingest_and_list():
    payload = {
        "title": "API Policy",
        "content": "All external API calls must pass through rate limiters enforcing max 100 requests per minute.",
        "source_name": "api_policy.txt",
        "access_tags": ["engineering"],
    }
    resp = client.post("/documents/direct", json=payload)
    assert resp.status_code == 200
    res_data = resp.json()
    assert res_data["status"] == "indexed"
    doc_id = res_data["document_id"]

    # Verify in list
    list_resp = client.get("/documents")
    assert list_resp.status_code == 200
    docs = list_resp.json()["documents"]
    assert any(d["document_id"] == doc_id for d in docs)

    # Clean up
    del_resp = client.delete(f"/documents/{doc_id}")
    assert del_resp.status_code == 200


def test_chat_endpoint_execution():
    chat_payload = {
        "question": "What is the policy on API rate limits?",
        "use_agentic_loop": True,
        "max_attempts": 2,
    }
    resp = client.post("/chat", json=chat_payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "answer" in data
    assert "citations" in data
    assert "workflow_trace" in data


def test_feedback_endpoint():
    fb_payload = {
        "query_id": "test-query-1",
        "is_positive": True,
        "comment": "Accurate response with valid citations.",
    }
    resp = client.post("/feedback", json=fb_payload)
    assert resp.status_code == 200
    assert resp.json()["status"] == "success"
