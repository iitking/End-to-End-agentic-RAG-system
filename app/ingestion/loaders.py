import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional
import pymupdf as fitz
from docx import Document as DocxDocument
from app.core.logging import logger


@dataclass
class DocumentPage:
    """Represents an extracted page or section from a document."""
    page_number: int
    text: str
    metadata: Dict[str, str] = field(default_factory=dict)


class DocumentLoader:
    """Extracts raw text and structural metadata from PDF, DOCX, TXT, and Markdown files."""

    @classmethod
    def load(cls, file_path: str, source_name: Optional[str] = None) -> List[DocumentPage]:
        path = Path(file_path)
        ext = path.suffix.lower()
        if ext not in [".pdf", ".docx", ".txt", ".md", ".markdown"]:
            raise ValueError(f"Unsupported file format '{ext}'. Supported formats: .pdf, .docx, .txt, .md")

        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        name = source_name or path.name

        if ext == ".pdf":
            return cls._load_pdf(path, name)
        elif ext == ".docx":
            return cls._load_docx(path, name)
        elif ext in [".txt", ".md", ".markdown"]:
            return cls._load_text(path, name)
        else:
            raise ValueError(f"Unsupported file format '{ext}'. Supported formats: .pdf, .docx, .txt, .md")

    @classmethod
    def _load_pdf(cls, path: Path, source_name: str) -> List[DocumentPage]:
        pages: List[DocumentPage] = []
        try:
            doc = fitz.open(str(path))
            for page_idx in range(len(doc)):
                page = doc[page_idx]
                text = page.get_text("text") or ""
                pages.append(
                    DocumentPage(
                        page_number=page_idx + 1,
                        text=text,
                        metadata={"source_name": source_name, "total_pages": str(len(doc))},
                    )
                )
            doc.close()
            logger.info("Loaded PDF '%s' with %d pages", source_name, len(pages))
        except Exception as e:
            logger.error("Error loading PDF '%s': %s", source_name, str(e))
            raise
        return pages

    @classmethod
    def _load_docx(cls, path: Path, source_name: str) -> List[DocumentPage]:
        try:
            doc = DocxDocument(str(path))
            full_text_blocks = []
            for p in doc.paragraphs:
                if p.text.strip():
                    full_text_blocks.append(p.text.strip())

            # Also extract text from tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                    if row_text:
                        full_text_blocks.append(f"Table row: {row_text}")

            joined_text = "\n\n".join(full_text_blocks)
            logger.info("Loaded DOCX '%s' with %d paragraphs/blocks", source_name, len(full_text_blocks))
            return [
                DocumentPage(
                    page_number=1,
                    text=joined_text,
                    metadata={"source_name": source_name, "blocks": str(len(full_text_blocks))},
                )
            ]
        except Exception as e:
            logger.error("Error loading DOCX '%s': %s", source_name, str(e))
            raise

    @classmethod
    def _load_text(cls, path: Path, source_name: str) -> List[DocumentPage]:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()

            logger.info("Loaded text file '%s' (%d characters)", source_name, len(content))
            return [
                DocumentPage(
                    page_number=1,
                    text=content,
                    metadata={"source_name": source_name, "format": path.suffix.lower()},
                )
            ]
        except Exception as e:
            logger.error("Error loading text '%s': %s", source_name, str(e))
            raise
