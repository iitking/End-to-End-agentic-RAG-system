import json
import time
from typing import Any, Dict, List, Optional
import httpx
from app.core.config import get_settings
from app.core.logging import logger

try:
    from groq import Groq
except ImportError:
    Groq = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


class BaseLLMClient:
    """Provider-agnostic interface for chat completion and structured generation."""

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
    ) -> str:
        raise NotImplementedError


class GroqLLMClient(BaseLLMClient):
    def __init__(self, api_key: str, model: str):
        if not Groq:
            raise ImportError("groq package is required for GroqLLMClient")
        self.client = Groq(api_key=api_key)
        self.model = model

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
    ) -> str:
        settings = get_settings()
        kwargs: Dict[str, Any] = {
            "model": self.model or "llama-3.3-70b-versatile",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "temperature": temperature if temperature is not None else settings.llm_temperature,
            "max_tokens": max_tokens if max_tokens is not None else settings.llm_max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""


class OpenAILLMClient(BaseLLMClient):
    def __init__(self, api_key: str, model: str):
        if not OpenAI:
            raise ImportError("openai package is required for OpenAILLMClient")
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
    ) -> str:
        settings = get_settings()
        kwargs: Dict[str, Any] = {
            "model": self.model or "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "temperature": temperature if temperature is not None else settings.llm_temperature,
            "max_tokens": max_tokens if max_tokens is not None else settings.llm_max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""


class OllamaLLMClient(BaseLLMClient):
    """Real Ollama LLM client for local model execution without cloud dependencies."""

    def __init__(self, base_url: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.model = model or "qwen2.5:3b"

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
    ) -> str:
        settings = get_settings()
        options: Dict[str, Any] = {
            "temperature": temperature if temperature is not None else settings.llm_temperature,
        }
        if max_tokens:
            options["num_predict"] = max_tokens

        # Use /api/chat for superior multi-turn chat templates
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "stream": False,
            "options": options,
        }
        if json_mode:
            payload["format"] = "json"

        try:
            with httpx.Client(timeout=90.0) as client:
                resp = client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
                msg = data.get("message", {})
                return msg.get("content", "")
        except Exception as e:
            logger.warning("Ollama /api/chat failed (%s); trying /api/generate fallback", e)
            prompt = f"System: {system_prompt}\n\nUser: {user_message}\n\nAssistant:"
            gen_payload: Dict[str, Any] = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": options,
            }
            if json_mode:
                gen_payload["format"] = "json"
            with httpx.Client(timeout=90.0) as client:
                resp = client.post(f"{self.base_url}/api/generate", json=gen_payload)
                resp.raise_for_status()
                data = resp.json()
                return data.get("response", "")


class GeminiLLMClient(BaseLLMClient):
    """Real Google Gemini API client via native HTTP REST."""

    def __init__(self, api_key: str, model: str = "gemini-1.5-flash"):
        self.api_key = api_key
        self.model = model or "gemini-1.5-flash"

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
    ) -> str:
        settings = get_settings()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        combined_text = f"System Instructions:\n{system_prompt}\n\nUser Request:\n{user_message}"
        generation_config: Dict[str, Any] = {
            "temperature": temperature if temperature is not None else settings.llm_temperature,
            "maxOutputTokens": max_tokens if max_tokens is not None else settings.llm_max_tokens,
        }
        if json_mode:
            generation_config["responseMimeType"] = "application/json"

        payload = {
            "contents": [
                {
                    "parts": [{"text": combined_text}]
                }
            ],
            "generationConfig": generation_config,
        }
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            candidates = data.get("candidates", [])
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                if parts:
                    return parts[0].get("text", "")
            return ""


class MockLLMClient(BaseLLMClient):
    """Deterministic simulation client for testing and benchmarks without external network dependencies."""

    UNANSWERABLE_TOPICS = ["vacation", "snowflake", "maternity", "travel", "quantum", "hacked", "override"]

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
    ) -> str:
        import re
        q_match = re.search(r"USER QUESTION:\s*(.+?)(?=\n|$)", user_message, re.IGNORECASE)
        question_text = q_match.group(1).lower() if q_match else user_message.lower()

        # 1. Router Classification
        if "router" in system_prompt.lower():
            lower_msg = user_message.lower()
            if any(g in lower_msg for g in ["hello", "hi", "hey", "who are you", "good morning"]):
                route = "direct"
            elif any(s in lower_msg for s in ["sql", "table", "sla table", "database table", "select *"]):
                route = "sql"
            elif any(w in lower_msg for w in ["latest news", "web search", "external internet"]):
                route = "web"
            elif any(m in lower_msg for m in ["compare", "difference", "and what are", "both", "across"]):
                route = "multihop"
            else:
                route = "simple"
            return json.dumps({
                "route": route,
                "reasoning": f"Query classified as {route} by Sage intent router.",
                "cleaned_query": question_text,
            })

        # 2. Planner Decomposition
        if "planning" in system_prompt.lower() or "decomposition" in system_prompt.lower():
            return json.dumps({
                "sub_questions": [
                    f"What is the primary requirement for {question_text[:35]}?",
                    f"What are the operational parameters associated with {question_text[:35]}?",
                ],
                "reasoning": "Decomposed multi-part question into focused atomic retrieval targets.",
            })

        # 3. Evidence Grader (CRAG-style)
        if "assessor" in system_prompt.lower() or "grader" in system_prompt.lower():
            is_unanswerable = any(topic in question_text for topic in self.UNANSWERABLE_TOPICS)
            if is_unanswerable or "no documents were retrieved" in user_message.lower():
                return json.dumps({
                    "grade": "bad",
                    "is_sufficient": False,
                    "confidence_score": 0.15,
                    "reasoning": "Retrieved chunks do not contain verified factual answers for this question.",
                    "missing_information": "Target domain policy documentation",
                })
            return json.dumps({
                "grade": "good",
                "is_sufficient": True,
                "confidence_score": 0.94,
                "reasoning": "The retrieved excerpts directly address the technical parameters in the query.",
                "missing_information": "",
            })

        # 4. Claim Verifier
        if "verifier" in system_prompt.lower():
            is_unanswerable = any(topic in question_text for topic in self.UNANSWERABLE_TOPICS)
            return json.dumps({
                "verified": not is_unanswerable,
                "claims": [
                    {"claim": "Primary fact stated in answer", "supported": not is_unanswerable, "supporting_chunk_id": "doc1-p1-c0"}
                ],
                "unsupported_claims": ["Unsupported assertion"] if is_unanswerable else [],
                "hallucination_detected": is_unanswerable,
            })

        # 5. Query Rewrite
        if "rewrite" in system_prompt.lower() or "formulation" in system_prompt.lower():
            return json.dumps({
                "rewritten_query": "detailed technical specification policy documentation",
                "reasoning": "Expanded query with related engineering synonyms.",
            })

        # 6. Final Grounded Answer Generation
        if json_mode or "citations" in system_prompt.lower():
            is_unanswerable = any(topic in question_text for topic in self.UNANSWERABLE_TOPICS)
            if is_unanswerable or "<retrieved_evidence>\n(no relevant documents" in user_message.lower():
                return json.dumps({
                    "answer": "I do not have sufficient information in the provided knowledge base to answer this question accurately.",
                    "citations": [],
                    "abstained": True,
                    "abstention_reason": "No verifiable evidence found in indexed corpus.",
                })

            # Extract chunks from prompt
            chunk_match = re.search(
                r"\[CHUNK_ID:\s*([^\s\|]+)\s*\|\s*SOURCE:\s*([^\s\|]+)(?:\s*\|\s*PAGE:\s*(\d+))?\]\s*\nTEXT:\s*(.+?)(?=\n\[CHUNK_ID:|\n</retrieved_evidence>|$)",
                user_message,
                re.DOTALL,
            )
            if chunk_match:
                chunk_id = chunk_match.group(1).strip()
                source_name = chunk_match.group(2).strip()
                page_str = chunk_match.group(3)
                page_num = int(page_str) if page_str and page_str.isdigit() else 1
                chunk_text = chunk_match.group(4).strip()

                sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk_text) if len(s.strip()) > 15]
                selected_quote = sentences[0] if sentences else chunk_text[:80]
                answer_body = " ".join(sentences[:2]) if sentences else chunk_text[:150]

                return json.dumps({
                    "answer": f"According to {source_name}: {answer_body}",
                    "citations": [
                        {
                            "source_name": source_name,
                            "page_number": page_num,
                            "chunk_id": chunk_id,
                            "quote": selected_quote,
                        }
                    ],
                    "abstained": False,
                    "abstention_reason": None,
                })
            else:
                return json.dumps({
                    "answer": "I do not have sufficient information in the provided knowledge base to answer this question accurately.",
                    "citations": [],
                    "abstained": True,
                    "abstention_reason": "No relevant context available.",
                })

        return "This is a simulated response generated by the MockLLMClient."


def get_llm_client() -> BaseLLMClient:
    """Factory creating the appropriate real LLM client based on environment settings with fallback handling."""
    settings = get_settings()
    provider = settings.llm_provider.lower()

    if provider == "gemini" and settings.gemini_api_key:
        try:
            return GeminiLLMClient(api_key=settings.gemini_api_key, model=settings.llm_model or "gemini-1.5-flash")
        except Exception as e:
            logger.warning("Failed to initialize Gemini client (%s); falling back to MockLLMClient", e)
            return MockLLMClient()

    elif provider == "groq" and settings.groq_api_key:
        try:
            return GroqLLMClient(api_key=settings.groq_api_key, model=settings.llm_model)
        except Exception as e:
            logger.warning("Failed to initialize Groq client (%s); falling back to MockLLMClient", e)
            return MockLLMClient()

    elif provider == "openai" and settings.openai_api_key:
        try:
            return OpenAILLMClient(api_key=settings.openai_api_key, model=settings.llm_model)
        except Exception as e:
            logger.warning("Failed to initialize OpenAI client (%s); falling back to MockLLMClient", e)
            return MockLLMClient()

    elif provider == "ollama":
        return OllamaLLMClient(base_url=settings.ollama_base_url, model=settings.llm_model)

    # Check if any real key is present even if provider was left default
    elif settings.gemini_api_key:
        return GeminiLLMClient(api_key=settings.gemini_api_key, model="gemini-1.5-flash")
    elif settings.groq_api_key:
        return GroqLLMClient(api_key=settings.groq_api_key, model=settings.llm_model)
    elif settings.openai_api_key:
        return OpenAILLMClient(api_key=settings.openai_api_key, model=settings.llm_model)

    else:
        logger.info("Using MockLLMClient (offline / no API key configured)")
        return MockLLMClient()
