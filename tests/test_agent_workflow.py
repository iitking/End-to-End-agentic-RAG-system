import pytest
from app.agent.workflow import AgenticWorkflow
from app.schemas.request import ChatRequest


def test_agent_workflow_bounds_max_attempts():
    workflow = AgenticWorkflow()
    # Unanswerable question
    req = ChatRequest(
        question="What is the quantum teleportation frequency of the mars rover?",
        use_agentic_loop=True,
        max_attempts=2,
    )
    resp = workflow.run(req)

    assert resp.attempts_made <= 2
    assert resp.query_id is not None
    assert len(resp.workflow_trace) > 0


def test_baseline_mode_runs_single_shot():
    workflow = AgenticWorkflow()
    req = ChatRequest(
        question="How often are keys rotated?",
        use_agentic_loop=False,
    )
    resp = workflow.run(req)

    # In baseline mode, no rewriting loops should execute
    assert resp.attempts_made == 1
    assert len(resp.rewritten_queries) == 0
