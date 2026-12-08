import json
import time
from typing import Any, Dict, List
from app.agent.state import AgentState
from app.core.config import get_settings
from app.core.logging import logger
from app.generation.answer import AnswerGenerator
from app.generation.llm import get_llm_client
from app.generation.prompts import (
    SYSTEM_CLAIM_VERIFIER_PROMPT,
    SYSTEM_EVIDENCE_ASSESSOR_PROMPT,
    SYSTEM_PLANNER_PROMPT,
    SYSTEM_QUERY_REWRITER_PROMPT,
    SYSTEM_QUERY_ROUTER_PROMPT,
)
from app.retrieval.retriever import HybridRetriever
from app.retrieval.tools import get_tool_registry
from app.schemas.response import WorkflowStep
from app.security.guardrails import get_guardrails_engine
from app.security.validation import SecurityValidator


class AgentNodes:
    """Core functional nodes driving Sage's multi-tool, reflective Agentic RAG workflow."""

    def __init__(self):
        self.settings = get_settings()
        self.retriever = HybridRetriever()
        self.answer_generator = AnswerGenerator()
        self.llm = get_llm_client()
        self.tools = get_tool_registry()

    def router_node(self, state: AgentState) -> AgentState:
        """Input guardrail check & routing decision (direct, simple, multihop, sql, web)."""
        start_time = time.time()
        question = state.original_question.strip()

        # 1. Input Guardrails: Length, Prompt Injection, Unsafe Intent & PII Scrubbing
        guard_res = get_guardrails_engine().evaluate_input(question)
        if not guard_res.allowed:
            state.abstained = True
            state.abstention_reason = f"Security Violation: {guard_res.blocked_reason}"
            state.answer = "I cannot fulfill this request as it violates prompt safety and untrusted input guardrails."
            state.workflow_trace.append(
                WorkflowStep(
                    step_name="input_guardrails",
                    details={"action": "blocked", "reason": guard_res.blocked_reason, "risk_level": guard_res.risk_level},
                    duration_ms=round((time.time() - start_time) * 1000, 2),
                )
            )
            return state

        if guard_res.redacted_entities:
            question = guard_res.sanitized_text
            state.workflow_trace.append(
                WorkflowStep(
                    step_name="input_guardrails",
                    details={"action": "redacted_pii", "entities": guard_res.redacted_entities},
                    duration_ms=round((time.time() - start_time) * 1000, 2),
                )
            )

        # 2. Check if route was explicitly overridden in request
        if getattr(state, "route", None) and state.route in ["direct", "simple", "multihop", "sql", "web"]:
            # Route already set
            state.search_query = question
            state.workflow_trace.append(
                WorkflowStep(
                    step_name="router",
                    details={"route": state.route, "method": "manual_override"},
                    duration_ms=round((time.time() - start_time) * 1000, 2),
                )
            )
            return state

        # 3. LLM Router Node
        try:
            raw_router = self.llm.generate(
                system_prompt=SYSTEM_QUERY_ROUTER_PROMPT,
                user_message=f"USER QUESTION: {question}",
                json_mode=True,
            )
            parsed = self.answer_generator._extract_json(raw_router)
            route = parsed.get("route", "simple")
            if route not in ["direct", "simple", "multihop", "sql", "web"]:
                route = "simple"
            state.route = route
            state.search_query = parsed.get("cleaned_query", question)
        except Exception as e:
            logger.warning("Router fallback to simple: %s", e)
            state.route = "simple"
            state.search_query = question

        # If direct greeting/chitchat
        if state.route == "direct":
            state.answer = (
                "Hello! I am Sage, your production-grade Agentic RAG assistant. "
                "You can query technical documents, inspect structured SLA/configuration tables, or explore Knowledge Graph relationships."
            )
            state.abstained = False

        state.workflow_trace.append(
            WorkflowStep(
                step_name="router",
                details={"route": state.route, "search_query": state.search_query},
                duration_ms=round((time.time() - start_time) * 1000, 2),
            )
        )
        return state

    def planner_node(self, state: AgentState) -> AgentState:
        """Decomposes multi-hop or comparative questions into focused sub-questions (DAG)."""
        start_time = time.time()
        try:
            raw_plan = self.llm.generate(
                system_prompt=SYSTEM_PLANNER_PROMPT,
                user_message=f"USER QUESTION: {state.original_question}",
                json_mode=True,
            )
            parsed = self.answer_generator._extract_json(raw_plan)
            sub_qs = parsed.get("sub_questions", [])
            if isinstance(sub_qs, list) and sub_qs:
                state.sub_questions = [str(q).strip() for q in sub_qs]
            else:
                state.sub_questions = [state.original_question]
        except Exception as e:
            logger.warning("Planner decomposition failed: %s", e)
            state.sub_questions = [state.original_question]

        state.workflow_trace.append(
            WorkflowStep(
                step_name="planner_decomposition",
                details={"sub_questions": state.sub_questions, "count": len(state.sub_questions)},
                duration_ms=round((time.time() - start_time) * 1000, 2),
            )
        )
        return state

    def sql_node(self, state: AgentState) -> AgentState:
        """Executes safe read-only SQL queries over tabular data and formats results."""
        start_time = time.time()
        sql_query = self.tools.sql_store.natural_language_to_sql(state.original_question)

        if not sql_query:
            sql_query = "SELECT * FROM incident_slas"

        result = self.tools.sql_query(sql_query)
        state.sql_result = result

        if result.get("success") and result.get("rows"):
            rows = result["rows"]
            cols = result.get("columns", [])
            table_preview = json.dumps(rows, indent=2)
            state.answer = (
                f"Based on the structured database query (`{sql_query}`), here are the verified parameters:\n\n"
                f"```json\n{table_preview}\n```"
            )
            state.abstained = False
            state.verified = True
        else:
            state.answer = f"Executed read-only SQL query (`{sql_query}`), but no matching records were found."

        state.workflow_trace.append(
            WorkflowStep(
                step_name="sql_agent",
                details={
                    "generated_sql": sql_query,
                    "row_count": result.get("row_count", 0),
                    "success": result.get("success", False),
                },
                duration_ms=round((time.time() - start_time) * 1000, 2),
            )
        )
        return state

    def web_search_node(self, state: AgentState) -> AgentState:
        """Web search fallback tool for external/outside-corpus queries."""
        start_time = time.time()
        web_res = self.tools.web_search(state.search_query or state.original_question)

        mock_chunk = {
            "chunk_id": "web-search-0",
            "source_name": "Web Fallback Search",
            "page_number": 1,
            "text": web_res["results"][0]["snippet"],
            "dense_score": 0.8,
            "sparse_score": 0.8,
            "rrf_score": 0.8,
        }
        state.retrieved_chunks.append(mock_chunk)

        state.workflow_trace.append(
            WorkflowStep(
                step_name="web_search_fallback",
                details={"query": state.search_query, "source": "external_web"},
                duration_ms=round((time.time() - start_time) * 1000, 2),
            )
        )
        return state

    def retrieval_node(self, state: AgentState) -> AgentState:
        """Executes hybrid search (dense + BM25 with RRF) + Graph traversal + Parent context expansion."""
        start_time = time.time()
        state.attempts += 1

        queries_to_run = state.sub_questions if (state.route == "multihop" and state.sub_questions) else [state.search_query or state.original_question]
        acl = state.acl_groups or state.access_tags

        new_chunks = []
        for q in queries_to_run:
            hits = self.retriever.retrieve(
                query=q,
                top_k=self.settings.retrieval_top_k,
                access_tags=acl,
                use_hybrid=self.settings.use_hybrid_search,
                use_rerank=self.settings.use_reranker,
            )
            new_chunks.extend(hits)

        # Merge deduplicated
        existing_ids = {c.get("chunk_id") for c in state.retrieved_chunks}
        added_count = 0
        for chunk in new_chunks:
            cid = chunk.get("chunk_id")
            if cid not in existing_ids:
                # Parent-child expansion: if parent chunk exists, attach parent context
                parent_text = self.tools.fetch_parent(cid)
                if parent_text:
                    chunk["parent_text"] = parent_text

                state.retrieved_chunks.append(chunk)
                existing_ids.add(cid)
                added_count += 1

        # Knowledge Graph traversal for relational expansion
        graph_triples = []
        for word in state.original_question.split():
            clean_w = word.strip("?,.:;\"'")
            if len(clean_w) >= 3:
                triples = self.tools.graph_query(clean_w, hops=2)
                for t in triples:
                    if t not in graph_triples:
                        graph_triples.append(t)

        state.graph_entities = graph_triples[:5]

        state.workflow_trace.append(
            WorkflowStep(
                step_name=f"hybrid_retrieval_attempt_{state.attempts}",
                details={
                    "queries_executed": queries_to_run,
                    "new_chunks_found": added_count,
                    "total_accumulated_chunks": len(state.retrieved_chunks),
                    "graph_relations_expanded": len(state.graph_entities),
                },
                duration_ms=round((time.time() - start_time) * 1000, 2),
            )
        )
        return state

    def evidence_assessor_node(self, state: AgentState) -> AgentState:
        """CRAG-style Relevance Grader: classifies evidence sufficiency into 'good', 'partial', or 'bad'."""
        start_time = time.time()

        if not state.retrieved_chunks:
            state.grade = "bad"
            state.evidence_sufficient = False
            state.evidence_confidence = 0.0
            state.missing_information = "No chunks found matching query."
            state.workflow_trace.append(
                WorkflowStep(
                    step_name="grader_assessment",
                    details={"grade": "bad", "is_sufficient": False, "confidence": 0.0},
                    duration_ms=round((time.time() - start_time) * 1000, 2),
                )
            )
            return state

        # Build concise evidence snippets
        snippets = []
        for c in state.retrieved_chunks[:4]:
            cid = c.get("chunk_id", "")
            prev = c.get("text", "")[:1500]
            snippets.append(f"[{cid}]: {prev}")
        context_str = "\n".join(snippets)

        prompt = f"USER QUESTION: {state.original_question}\n\nRETRIEVED EXCERPTS:\n{context_str}\n\nPlease evaluate sufficiency."

        try:
            raw_grade = self.llm.generate(
                system_prompt=SYSTEM_EVIDENCE_ASSESSOR_PROMPT,
                user_message=prompt,
                json_mode=True,
            )
            parsed = self.answer_generator._extract_json(raw_grade)
            grade = parsed.get("grade", "good")
            if grade not in ["good", "partial", "bad"]:
                grade = "good" if parsed.get("is_sufficient", True) else "bad"

            is_suff = grade == "good" or bool(parsed.get("is_sufficient", False))
            conf = float(parsed.get("confidence_score", 0.5))
            missing = parsed.get("missing_information", "")
            reason = parsed.get("reasoning", "")

            state.grade = grade
            state.evidence_sufficient = is_suff and (conf >= self.settings.evidence_confidence_threshold)
            state.evidence_confidence = conf
            state.missing_information = missing

            state.workflow_trace.append(
                WorkflowStep(
                    step_name=f"evidence_grader_{state.attempts}",
                    details={
                        "grade": state.grade,
                        "is_sufficient": state.evidence_sufficient,
                        "confidence_score": conf,
                        "reasoning": reason,
                        "missing_information": missing,
                    },
                    duration_ms=round((time.time() - start_time) * 1000, 2),
                )
            )
        except Exception as e:
            logger.error("Evidence assessment failed: %s", e)
            state.grade = "good"
            state.evidence_sufficient = len(state.retrieved_chunks) > 0
            state.evidence_confidence = 0.5

        return state

    def query_rewriter_node(self, state: AgentState) -> AgentState:
        """Formulates an improved search query expanding domain synonyms and stripping noise."""
        start_time = time.time()
        state.loops += 1

        user_msg = (
            f"Original Question: {state.original_question}\n"
            f"Previous Search Query: {state.search_query}\n"
            f"Missing Information: {state.missing_information or 'General context'}\n\n"
            "Please generate an improved search query."
        )

        try:
            raw = self.llm.generate(
                system_prompt=SYSTEM_QUERY_REWRITER_PROMPT,
                user_message=user_msg,
                json_mode=True,
            )
            parsed = self.answer_generator._extract_json(raw)
            new_query = parsed.get("rewritten_query", state.original_question)
            reasoning = parsed.get("reasoning", "")

            state.rewritten_queries.append(new_query)
            state.search_query = new_query

            state.workflow_trace.append(
                WorkflowStep(
                    step_name=f"query_rewrite_{state.attempts}",
                    details={"new_query": new_query, "reasoning": reasoning, "loop": state.loops},
                    duration_ms=round((time.time() - start_time) * 1000, 2),
                )
            )
        except Exception as e:
            logger.error("Query rewrite failed: %s", e)
            state.search_query = " ".join(state.original_question.split()[:5])

        return state

    def synthesizer_node(self, state: AgentState) -> AgentState:
        """Generates grounded answer with claim-level citations from retrieved context & graph triples."""
        start_time = time.time()

        answer, citations, abstained, abstention_reason = self.answer_generator.generate_answer(
            question=state.original_question,
            retrieved_chunks=state.retrieved_chunks,
        )
        state.answer = answer
        state.citations = citations
        state.abstained = abstained
        state.abstention_reason = abstention_reason

        state.workflow_trace.append(
            WorkflowStep(
                step_name="answer_synthesis",
                details={
                    "abstained": abstained,
                    "citations_count": len(citations),
                    "valid_citations": [c.chunk_id for c in citations if c.is_valid],
                },
                duration_ms=round((time.time() - start_time) * 1000, 2),
            )
        )
        return state

    def verifier_node(self, state: AgentState) -> AgentState:
        """Claim-level Grounding Verifier: ensures all assertions are supported before returning to user."""
        start_time = time.time()
        if state.abstained or not state.answer:
            state.verified = True
            return state

        try:
            evidence_preview = "\n".join(
                [f"[{c.get('chunk_id')}]: {c.get('text', '')[:1500]}" for c in state.retrieved_chunks[:4]]
            )
            user_msg = f"CANDIDATE ANSWER: {state.answer}\n\nRETRIEVED CONTEXT:\n{evidence_preview}"
            raw_verify = self.llm.generate(
                system_prompt=SYSTEM_CLAIM_VERIFIER_PROMPT,
                user_message=user_msg,
                json_mode=True,
            )
            parsed = self.answer_generator._extract_json(raw_verify)
            is_verified = bool(parsed.get("verified", True))
            unsupported = parsed.get("unsupported_claims", [])

            state.verified = is_verified
            if not is_verified and unsupported:
                logger.warning("Verifier detected unsupported claims: %s", unsupported)

            state.workflow_trace.append(
                WorkflowStep(
                    step_name="claim_verifier",
                    details={"verified": is_verified, "unsupported_claims": unsupported},
                    duration_ms=round((time.time() - start_time) * 1000, 2),
                )
            )
        except Exception as e:
            logger.error("Verification node failed: %s", e)
            state.verified = True

        return state

    def abstain_node(self, state: AgentState) -> AgentState:
        """Gracefully declines to answer when the corpus lacks verifiable evidence."""
        start_time = time.time()
        state.abstained = True
        state.verified = True
        state.abstention_reason = (
            f"Unable to find sufficient verified evidence in indexed documents after {state.attempts} search attempts."
        )
        missing_clause = f" specifically concerning: {state.missing_information}" if state.missing_information else ""
        state.answer = (
            f"I cannot find sufficient evidence in the uploaded documents to answer your question accurately{missing_clause}. "
            "To prevent inaccurate claims or hallucinations, I am abstaining. You may provide additional relevant documentation."
        )
        state.citations = []

        state.workflow_trace.append(
            WorkflowStep(
                step_name="abstain_guardrail",
                details={"reason": state.abstention_reason, "attempts": state.attempts},
                duration_ms=round((time.time() - start_time) * 1000, 2),
            )
        )
        return state
