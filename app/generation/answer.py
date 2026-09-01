import json
import re
from typing import Any, Dict, List, Optional, Tuple
from app.core.logging import logger
from app.generation.llm import get_llm_client
from app.generation.prompts import SYSTEM_GROUNDED_ANSWER_PROMPT
from app.schemas.response import Citation
from app.security.validation import CitationValidator


class AnswerGenerator:
    """Generates strictly grounded answers with claim-level citations validated against retrieved context."""

    def __init__(self):
        self.llm = get_llm_client()

    def format_context_prompt(self, chunks: List[Dict[str, Any]]) -> str:
        """Serializes retrieved chunks into isolated evidence blocks with chunk metadata."""
        if not chunks:
            return "<retrieved_evidence>\n(No relevant documents were retrieved.)\n</retrieved_evidence>"

        blocks: List[str] = ["<retrieved_evidence>"]
        for c in chunks:
            cid = c.get("chunk_id", "unknown-id")
            source = c.get("source_name", "unknown-source")
            page = c.get("page_number", -1)
            page_str = f" | PAGE: {page}" if page != -1 and page is not None else ""
            text = c.get("text", "").strip()

            blocks.append(f"[CHUNK_ID: {cid} | SOURCE: {source}{page_str}]\nTEXT: {text}\n")

        blocks.append("</retrieved_evidence>")
        return "\n".join(blocks)

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: List[Dict[str, Any]],
    ) -> Tuple[str, List[Citation], bool, Optional[str]]:
        """Generates an answer from context and validates citations."""
        evidence_block = self.format_context_prompt(retrieved_chunks)
        user_message = f"{evidence_block}\n\nUSER QUESTION: {question}\n\nPlease provide your grounded JSON response."

        try:
            raw_response = self.llm.generate(
                system_prompt=SYSTEM_GROUNDED_ANSWER_PROMPT,
                user_message=user_message,
                json_mode=True,
            )
            parsed = self._extract_json(raw_response)

            answer = parsed.get("answer", "")
            abstained = bool(parsed.get("abstained", False))
            abstention_reason = parsed.get("abstention_reason")
            raw_citations = parsed.get("citations", [])

            # Validate citations against actually retrieved chunks
            validated_citations, warnings = CitationValidator.validate(raw_citations, retrieved_chunks)
            if warnings:
                logger.info("Citation validation warnings: %s", warnings)

            return answer, validated_citations, abstained, abstention_reason

        except Exception as e:
            logger.error("Failed to generate answer: %s", e)
            # Fallback safe abstention
            return (
                "I encountered an unexpected issue while generating a verified answer. Please try rephrasing your question.",
                [],
                True,
                f"Generation error: {str(e)}",
            )

    def _extract_json(self, raw_text: str) -> Dict[str, Any]:
        """Resiliently extracts JSON even if enclosed in markdown code fences or surrounded by prose."""
        cleaned = raw_text.strip()
        # Remove markdown code fences if present
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            # Try finding first { and last }
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end != -1 and end > start:
                try:
                    return json.loads(cleaned[start : end + 1])
                except json.JSONDecodeError:
                    pass
            # Final fallback dictionary
            return {"answer": raw_text, "citations": [], "abstained": False, "abstention_reason": None}
