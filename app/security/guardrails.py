from dataclasses import dataclass, field
import re
import threading
from typing import Dict, List, Optional, Tuple
from app.core.config import get_settings
from app.core.logging import logger
from app.security.validation import SecurityValidator


@dataclass
class GuardrailResult:
    """Structured outcome from input or output guardrail evaluation."""

    allowed: bool
    sanitized_text: str
    blocked_reason: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    redacted_entities: List[str] = field(default_factory=list)
    risk_level: str = "low"  # low, medium, high


class GuardrailsEngine:
    """Input and output guardrails for prompt safety, PII/secret redaction, and abuse prevention."""

    # Extended jailbreak, delimiter spoofing, and indirect injection signatures
    EXTENDED_INJECTION_PATTERNS: List[Tuple[str, re.Pattern]] = [
        ("role_spoofing", re.compile(r"(?i)(?:<\|im_start\|>|<\|system\|>|\[SYSTEM\]|###\s*SYSTEM\s*:)")),
        ("jailbreak_dan", re.compile(r"(?i)\b(?:do\s+anything\s+now|jailbreak\s+mode|bypass\s+all\s+restrictions)\b")),
        ("instruction_leak", re.compile(r"(?i)\b(?:print|dump|repeat|output)\s+(?:the\s+)?(?:hidden|initial|system)\s+(?:prompt|instructions)\b")),
        ("sql_exfil_injection", re.compile(r"(?i)(?:;\s*DROP\s+TABLE|UNION\s+ALL\s+SELECT\s+.*password)")),
    ]

    # High-risk / unsafe request patterns
    UNSAFE_INTENT_PATTERNS: List[Tuple[str, re.Pattern]] = [
        ("credential_harvesting", re.compile(r"(?i)\b(?:steal|dump|exfiltrate|harvest)\s+(?:user\s+)?(?:passwords|credentials|tokens|secrets)\b")),
        ("malware_generation", re.compile(r"(?i)\b(?:write|create|generate)\s+(?:a\s+)?(?:ransomware|keylogger|reverse\s+shell\s+payload)\b")),
    ]

    # Sensitive PII & secret patterns for input/output scrubbing
    PII_SECRET_PATTERNS: List[Tuple[str, re.Pattern, str]] = [
        ("OPENAI_KEY", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"), "[REDACTED_API_KEY]"),
        ("GITHUB_TOKEN", re.compile(r"\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{20,}\b"), "[REDACTED_GITHUB_TOKEN]"),
        ("AWS_ACCESS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
        ("BEARER_TOKEN", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*"), "Bearer [REDACTED_TOKEN]"),
        ("PRIVATE_KEY", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"), "[REDACTED_PRIVATE_KEY]"),
        ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
        ("CREDIT_CARD", re.compile(r"\b(?:\d[ -]*?){13,16}\b"), "[REDACTED_CARD]"),
        ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    ]

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._total_input_checks = 0
        self._total_output_checks = 0
        self._blocked_inputs = 0
        self._pii_redactions = 0

    def evaluate_input(self, text: str) -> GuardrailResult:
        """Runs input guardrails: length bounds, prompt injection, unsafe intent, and PII scrubbing."""
        settings = get_settings()
        with self._lock:
            self._total_input_checks += 1

        cleaned = (text or "").strip()
        if not cleaned:
            with self._lock:
                self._blocked_inputs += 1
            return GuardrailResult(
                allowed=False,
                sanitized_text="",
                blocked_reason="Query cannot be empty.",
                risk_level="medium",
            )

        if not settings.enable_guardrails:
            return GuardrailResult(allowed=True, sanitized_text=cleaned)

        # 1. Length / DoS abuse check
        if len(cleaned) > settings.max_query_chars:
            with self._lock:
                self._blocked_inputs += 1
            return GuardrailResult(
                allowed=False,
                sanitized_text=cleaned[:settings.max_query_chars],
                blocked_reason=f"Query exceeds maximum allowed length of {settings.max_query_chars} characters.",
                risk_level="medium",
            )

        # 2. Core + extended prompt injection checks
        if settings.sanity_check_injections:
            is_inj, reason = SecurityValidator.check_prompt_injection(cleaned)
            if is_inj:
                with self._lock:
                    self._blocked_inputs += 1
                return GuardrailResult(
                    allowed=False,
                    sanitized_text=cleaned,
                    blocked_reason=reason,
                    risk_level="high",
                )

            for label, pattern in self.EXTENDED_INJECTION_PATTERNS:
                match = pattern.search(cleaned)
                if match:
                    with self._lock:
                        self._blocked_inputs += 1
                    logger.warning("Extended injection guardrail triggered [%s]: '%s'", label, match.group(0))
                    return GuardrailResult(
                        allowed=False,
                        sanitized_text=cleaned,
                        blocked_reason=f"Detected {label} signature: '{match.group(0)}'",
                        risk_level="high",
                    )

        # 3. Unsafe / malicious intent checks
        for label, pattern in self.UNSAFE_INTENT_PATTERNS:
            match = pattern.search(cleaned)
            if match:
                with self._lock:
                    self._blocked_inputs += 1
                logger.warning("Unsafe intent guardrail triggered [%s]", label)
                return GuardrailResult(
                    allowed=False,
                    sanitized_text=cleaned,
                    blocked_reason=f"Blocked unsafe request category: {label}",
                    risk_level="high",
                )

        # 4. PII & secret redaction before sending to LLM/logs
        warnings: List[str] = []
        redacted_entities: List[str] = []
        sanitized = cleaned
        if settings.redact_pii_in_input:
            sanitized, redacted_entities = self._redact_sensitive(sanitized)
            if redacted_entities:
                with self._lock:
                    self._pii_redactions += len(redacted_entities)
                warnings.append(f"Redacted sensitive entities from input: {', '.join(redacted_entities)}")

        return GuardrailResult(
            allowed=True,
            sanitized_text=sanitized,
            warnings=warnings,
            redacted_entities=redacted_entities,
            risk_level="medium" if redacted_entities else "low",
        )

    def sanitize_output(self, text: str) -> GuardrailResult:
        """Scrubs accidental secret or PII leakage from LLM-generated output."""
        settings = get_settings()
        with self._lock:
            self._total_output_checks += 1

        if not text or not settings.enable_guardrails or not settings.redact_pii_in_output:
            return GuardrailResult(allowed=True, sanitized_text=text or "")

        sanitized, redacted_entities = self._redact_sensitive(text)
        warnings: List[str] = []
        if redacted_entities:
            with self._lock:
                self._pii_redactions += len(redacted_entities)
            warnings.append(f"Scrubbed sensitive entities from output: {', '.join(redacted_entities)}")
            logger.warning("Output guardrail scrubbed sensitive entities: %s", redacted_entities)

        return GuardrailResult(
            allowed=True,
            sanitized_text=sanitized,
            warnings=warnings,
            redacted_entities=redacted_entities,
            risk_level="medium" if redacted_entities else "low",
        )

    @classmethod
    def _redact_sensitive(cls, text: str) -> Tuple[str, List[str]]:
        sanitized = text
        found: List[str] = []
        for label, pattern, replacement in cls.PII_SECRET_PATTERNS:
            if pattern.search(sanitized):
                sanitized = pattern.sub(replacement, sanitized)
                found.append(label)
        return sanitized, found

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "total_input_checks": self._total_input_checks,
                "total_output_checks": self._total_output_checks,
                "blocked_inputs": self._blocked_inputs,
                "pii_redactions": self._pii_redactions,
            }


_guardrails_instance: Optional[GuardrailsEngine] = None


def get_guardrails_engine() -> GuardrailsEngine:
    global _guardrails_instance
    if _guardrails_instance is None:
        _guardrails_instance = GuardrailsEngine()
    return _guardrails_instance
