import pytest
from app.ingestion.cleaner import TextCleaner
from app.ingestion.chunker import SemanticChunker
from app.ingestion.loaders import DocumentLoader, DocumentPage


def test_text_cleaner_strips_page_numbers_and_normalizes():
    raw_text = "Standard Operating Procedure.\nPage 1 of 12\n\n\n\n\nSection 1.1: IAM Rules.  Multiple    spaces.   Page 5"
    cleaned = TextCleaner.clean(raw_text)

    assert "Page 1 of 12" not in cleaned
    assert "Page 5" not in cleaned
    assert "    " not in cleaned
    assert "Multiple spaces." in cleaned
    assert "\n\n\n" not in cleaned


def test_semantic_chunker_generates_stable_ids():
    chunker = SemanticChunker(chunk_size_tokens=50, chunk_overlap_tokens=10)
    pages = [
        DocumentPage(page_number=1, text="First sentence in paragraph one. Second sentence in paragraph one.\n\nParagraph two with essential technical guidelines."),
        DocumentPage(page_number=2, text="Page two begins here with distinct security policies for developers.")
    ]

    chunks = chunker.chunk_pages(pages, document_id="testdoc123", source_name="policy.txt", access_tags=["infra"])

    assert len(chunks) >= 2
    assert chunks[0].chunk_id.startswith("testdoc123-p1-c0")
    assert chunks[0].document_id == "testdoc123"
    assert chunks[0].source_name == "policy.txt"
    assert chunks[0].access_tags == ["infra"]
    assert len(chunks[0].chunk_hash) == 64  # SHA-256


def test_unsupported_file_extension_raises_error():
    with pytest.raises(ValueError) as excinfo:
        DocumentLoader.load("sample.exe")
    assert "Unsupported file format" in str(excinfo.value)
