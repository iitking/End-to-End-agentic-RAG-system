import time
import uuid
from typing import Optional
from app.agent.nodes import AgentNodes
from app.agent.state import AgentState
from app.core.cache import get_query_cache
from app.core.config import get_settings
from app.core.logging import logger
from app.schemas.request import ChatRequest
from app.schemas.response import ChatResponse, RetrievedChunkInfo, WorkflowStep
from app.security.guardrails import get_guardrails_engine


class AgenticWorkflow:
    """Sage Orchestrator: Bounded state machine implementing routing, planning, hybrid search, reflection, and claim verification."""

    def __init__(self):
        self.settings = get_settings()
        self.nodes = AgentNodes()
        self.cache = get_query_cache()

    def run(self, request: ChatRequest) -> ChatResponse:
        overall_start = time.time()
        query_id = str(uuid.uuid4())[:8]
        acl = request.acl_groups or request.access_tags or ["general"]
        mode = "agentic" if request.use_agentic_loop else "naive_baseline"

        # 1. Semantic Query Cache Check
        if request.enable_cache and self.settings.enable_cache:
            cached_data = self.cache.get(request.question, acl_groups=acl, mode=mode)
            if cached_data:
                cached_resp = ChatResponse(**cached_data)
                cached_resp.query_id = f"cache-{query_id}"
                cached_resp.cache_hit = True
                cached_resp.latency_ms = round((time.time() - overall_start) * 1000, 2)
                return cached_resp

        max_attempts = request.max_attempts or self.settings.max_retrieval_attempts

        state = AgentState(
            query_id=query_id,
            original_question=request.question,
            user_id=request.user_id,
            acl_groups=acl,
            access_tags=acl,
            max_attempts=max_attempts,
            use_agentic_loop=request.use_agentic_loop,
        )

        if request.force_route:
            state.route = request.force_route

        logger.info(
            "Starting Sage workflow for query_id='%s' | question='%s' | agentic=%s | acl=%s",
            query_id,
            request.question[:60],
            request.use_agentic_loop,
            acl,
        )

        # 2. Router Node (Intent Classification & Input Guardrails)
        state = self.nodes.router_node(state)
        if state.abstained or state.answer is not None:
            # Blocked by injection guardrail or direct chitchat
            return self._build_response(state, overall_start, cache_result=False)

        # 3. Dedicated Route Handlers
        if state.route == "sql" and self.settings.enable_sql_agent:
            state = self.nodes.sql_node(state)
            return self._build_response(state, overall_start, cache_result=True)

        if state.route == "web":
            state = self.nodes.web_search_node(state)
            state = self.nodes.synthesizer_node(state)
            state = self.nodes.verifier_node(state)
            return self._build_response(state, overall_start, cache_result=True)

        if state.route == "multihop" and state.use_agentic_loop:
            state = self.nodes.planner_node(state)

        # 4. Main Retrieval & Reflection Loop (CRAG + Self-Correction)
        while state.attempts < state.max_attempts:
            # Execute Hybrid Retrieval + GraphRAG + Parent expansion
            state = self.nodes.retrieval_node(state)

            # Baseline Naive RAG shortcut (no self-correction / grading)
            if not state.use_agentic_loop:
                break

            # Assess Evidence Sufficiency (CRAG-style grader)
            state = self.nodes.evidence_assessor_node(state)

            if state.grade == "good":
                logger.info(
                    "Sufficient evidence confirmed on attempt %d (confidence: %.2f)",
                    state.attempts,
                    state.evidence_confidence,
                )
                break
            elif state.grade == "partial" and state.attempts < state.max_attempts:
                logger.info(
                    "Evidence partial on attempt %d. Triggering query rewriter...",
                    state.attempts,
                )
                state = self.nodes.query_rewriter_node(state)
            elif state.grade == "bad" and state.attempts < state.max_attempts:
                logger.info("Evidence bad on attempt %d. Retrying search with broadened synonyms...", state.attempts)
                state = self.nodes.query_rewriter_node(state)
            else:
                logger.info("Search cycle complete on attempt %d with grade='%s'", state.attempts, state.grade)
                break

        # 5. Synthesis & Claim-Level Grounding Verification
        if state.grade == "bad" or not state.retrieved_chunks:
            # Safe abstention guardrail to prevent hallucination
            state = self.nodes.abstain_node(state)
        else:
            state = self.nodes.synthesizer_node(state)
            if state.use_agentic_loop:
                state = self.nodes.verifier_node(state)

        return self._build_response(state, overall_start, cache_result=True)

    def _build_response(self, state: AgentState, start_time: float, cache_result: bool = True) -> ChatResponse:
        total_latency_ms = round((time.time() - start_time) * 1000, 2)

        formatted_chunks = [
            RetrievedChunkInfo(
                chunk_id=c.get("chunk_id", ""),
                source_name=c.get("source_name", "unknown"),
                page_number=c.get("page_number"),
                snippet=c.get("text", "")[:400] + ("..." if len(c.get("text", "")) > 400 else ""),
                text=c.get("text", ""),
                parent_id=c.get("parent_id"),
                dense_score=c.get("dense_score"),
                sparse_score=c.get("sparse_score"),
                rrf_score=c.get("rrf_score"),
                rerank_score=c.get("rerank_score"),
            )
            for c in state.retrieved_chunks
        ]

        # Output Guardrails: Scrub accidental secret or PII leakage before returning/caching
        raw_answer = state.answer or "No answer could be generated."
        out_guard = get_guardrails_engine().sanitize_output(raw_answer)
        safe_answer = out_guard.sanitized_text
        if out_guard.redacted_entities:
            state.workflow_trace.append(
                WorkflowStep(
                    step_name="output_guardrails",
                    details={"action": "scrubbed_output", "entities": out_guard.redacted_entities},
                    duration_ms=0.1,
                )
            )

        # Calculate estimated cost (e.g. ~$0.001 per query stage)
        steps_count = len(state.workflow_trace)
        approx_cost = round(steps_count * 0.0012, 4)

        resp = ChatResponse(
            query_id=state.query_id,
            answer=safe_answer,
            abstained=state.abstained,
            abstention_reason=state.abstention_reason,
            citations=state.citations,
            retrieved_chunks=formatted_chunks,
            attempts_made=state.attempts,
            route=state.route,
            sub_questions=state.sub_questions,
            graph_entities=state.graph_entities,
            sql_result=state.sql_result,
            rewritten_queries=state.rewritten_queries,
            workflow_trace=state.workflow_trace,
            verified=state.verified,
            confidence_score=round(state.evidence_confidence, 2) if state.evidence_confidence > 0 else (0.3 if state.abstained else 0.95),
            latency_ms=total_latency_ms,
            cache_hit=state.cache_hit,
            cost_usd=approx_cost,
            steps=steps_count,
        )

        # Cache valid grounded responses
        if cache_result and not state.abstained and self.settings.enable_cache:
            mode = "agentic" if state.use_agentic_loop else "naive_baseline"
            self.cache.set(
                query=state.original_question,
                data=resp.model_dump(),
                acl_groups=state.acl_groups,
                mode=mode,
            )

        return resp


# Singleton
_workflow_instance: Optional[AgenticWorkflow] = None


def get_agent_workflow() -> AgenticWorkflow:
    global _workflow_instance
    if _workflow_instance is None:
        _workflow_instance = AgenticWorkflow()
    return _workflow_instance
