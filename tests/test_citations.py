import pytest
from app.security.validation import CitationValidator


def test_citation_validator_accepts_valid_citations():
    retrieved_chunks = [
        {
            "chunk_id": "policy-p1-c0",
            "source_name": "policy.md",
            "page_number": 1,
            "text": "IAM user access keys must be automatically rotated every 90 days without exception.",
        }
    ]

    raw_citations = [
        {
            "source_name": "policy.md",
            "page_number": 1,
            "chunk_id": "policy-p1-c0",
            "quote": "automatically rotated every 90 days",
        }
    ]

    validated, warnings = CitationValidator.validate(raw_citations, retrieved_chunks)
    assert len(validated) == 1
    assert validated[0].is_valid is True
    assert validated[0].chunk_id == "policy-p1-c0"
    assert len(warnings) == 0


def test_citation_validator_rejects_hallucinated_chunk_id():
    retrieved_chunks = [
        {
            "chunk_id": "real-doc-p1-c0",
            "source_name": "real.txt",
            "text": "Actual verified document text.",
        }
    ]

    # LLM hallucinated a non-existent chunk ID
    raw_citations = [
        {
            "source_name": "fake.pdf",
            "page_number": 99,
            "chunk_id": "fake-doc-p99-c0",
            "quote": "Fabricated quote that does not exist",
        }
    ]

    validated, warnings = CitationValidator.validate(raw_citations, retrieved_chunks)
    # The hallucinated citation must be completely rejected
    assert len(validated) == 0
    assert len(warnings) == 1
    assert "fake-doc-p99-c0" in warnings[0]
