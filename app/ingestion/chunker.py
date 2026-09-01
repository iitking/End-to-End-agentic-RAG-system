import datetime
import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from app.core.config import get_settings
from app.ingestion.cleaner import TextCleaner
from app.ingestion.loaders import DocumentPage


@dataclass
class DocumentChunk:
    """A clean, isolated chunk of text with traceable metadata and stable IDs."""
    chunk_id: str
    document_id: str
    source_name: str
    page_number: Optional[int]
    chunk_index: int
    text: str
    token_count: int
    created_at: str
    access_tags: List[str] = field(default_factory=lambda: ["general"])
    chunk_hash: str = ""
    parent_id: Optional[str] = None
    parent_text: Optional[str] = None

    def to_metadata(self) -> Dict[str, Any]:
        """Serializes chunk metadata for vector store and search indices."""
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "source_name": self.source_name,
            "page_number": self.page_number if self.page_number is not None else -1,
            "chunk_index": self.chunk_index,
            "created_at": self.created_at,
            "access_tags": ",".join(self.access_tags),
            "chunk_hash": self.chunk_hash,
            "token_count": self.token_count,
            "parent_id": self.parent_id or self.chunk_id,
        }


class SemanticChunker:
    """Splits document pages into semantically cohesive chunks with configurable size, overlap, and parent-child hierarchy."""

    def __init__(
        self,
        chunk_size_tokens: Optional[int] = None,
        chunk_overlap_tokens: Optional[int] = None,
        parent_size_tokens: Optional[int] = None,
    ):
        settings = get_settings()
        self.chunk_size_tokens = chunk_size_tokens or settings.chunk_size
        self.chunk_overlap_tokens = chunk_overlap_tokens or settings.chunk_overlap
        self.parent_size_tokens = parent_size_tokens or getattr(settings, "parent_chunk_size", 1400)

        # Rough conversion factor: 1 token ~ 4 characters in English
        self.max_chars = self.chunk_size_tokens * 4
        self.overlap_chars = self.chunk_overlap_tokens * 4
        self.parent_max_chars = self.parent_size_tokens * 4

    def chunk_pages(
        self,
        pages: List[DocumentPage],
        document_id: str,
        source_name: str,
        access_tags: Optional[List[str]] = None,
    ) -> List[DocumentChunk]:
        all_chunks: List[DocumentChunk] = []
        global_chunk_idx = 0
        tags = access_tags or ["general"]
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

        for page in pages:
            cleaned_text = TextCleaner.clean(page.text)
            if not cleaned_text:
                continue

            page_chunks_text = self._split_text(cleaned_text, max_len=self.max_chars)
            for text_chunk in page_chunks_text:
                if not text_chunk.strip():
                    continue

                chunk_hash = hashlib.sha256(text_chunk.encode("utf-8")).hexdigest()
                page_suffix = f"p{page.page_number}" if page.page_number else "p1"
                chunk_id = f"{document_id}-{page_suffix}-c{global_chunk_idx}"

                # Approximate token count
                approx_tokens = max(1, len(text_chunk) // 4)

                all_chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        document_id=document_id,
                        source_name=source_name,
                        page_number=page.page_number,
                        chunk_index=global_chunk_idx,
                        text=text_chunk,
                        token_count=approx_tokens,
                        created_at=now_iso,
                        access_tags=tags,
                        chunk_hash=chunk_hash,
                        parent_id=chunk_id,
                        parent_text=text_chunk,
                    )
                )
                global_chunk_idx += 1

        return all_chunks

    def chunk_pages_hierarchical(
        self,
        pages: List[DocumentPage],
        document_id: str,
        source_name: str,
        access_tags: Optional[List[str]] = None,
    ) -> Tuple[List[DocumentChunk], Dict[str, str]]:
        """Generates child chunks for high-precision retrieval paired with parent chunk context."""
        child_chunks: List[DocumentChunk] = []
        parent_store: Dict[str, str] = {}
        global_child_idx = 0
        tags = access_tags or ["general"]
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

        for page in pages:
            cleaned_text = TextCleaner.clean(page.text)
            if not cleaned_text:
                continue

            # 1. Split into large parent chunks
            parents = self._split_text(cleaned_text, max_len=self.parent_max_chars)
            for p_idx, parent_text in enumerate(parents):
                page_suffix = f"p{page.page_number}" if page.page_number else "p1"
                parent_id = f"{document_id}-{page_suffix}-parent{p_idx}"
                parent_store[parent_id] = parent_text

                # 2. Split parent chunk into smaller child chunks
                children = self._split_text(parent_text, max_len=self.max_chars)
                for child_text in children:
                    if not child_text.strip():
                        continue
                    child_id = f"{document_id}-{page_suffix}-c{global_child_idx}"
                    child_hash = hashlib.sha256(child_text.encode("utf-8")).hexdigest()
                    approx_tokens = max(1, len(child_text) // 4)

                    child_chunks.append(
                        DocumentChunk(
                            chunk_id=child_id,
                            document_id=document_id,
                            source_name=source_name,
                            page_number=page.page_number,
                            chunk_index=global_child_idx,
                            text=child_text,
                            token_count=approx_tokens,
                            created_at=now_iso,
                            access_tags=tags,
                            chunk_hash=child_hash,
                            parent_id=parent_id,
                            parent_text=parent_text,
                        )
                    )
                    global_child_idx += 1

        return child_chunks, parent_store

    def _split_text(self, text: str, max_len: Optional[int] = None) -> List[str]:
        """Splits text preserving paragraphs and sentences wherever possible."""
        limit = max_len or self.max_chars
        if len(text) <= limit:
            return [text]

        paragraphs = text.split("\n\n")
        chunks: List[str] = []
        current_chunk = ""

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            if len(current_chunk) + len(para) + 2 > limit:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = self._get_overlap_text(current_chunk) + "\n\n" + para
                else:
                    sentence_chunks = self._split_by_sentences(para, limit=limit)
                    chunks.extend(sentence_chunks[:-1])
                    current_chunk = sentence_chunks[-1] if sentence_chunks else ""
            else:
                if current_chunk:
                    current_chunk += "\n\n" + para
                else:
                    current_chunk = para

        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        return chunks

    def _get_overlap_text(self, text: str) -> str:
        """Extracts the end portion of the text to serve as overlap for the subsequent chunk."""
        if len(text) <= self.overlap_chars:
            return text
        return text[-self.overlap_chars:].strip()

    def _split_by_sentences(self, text: str, limit: Optional[int] = None) -> List[str]:
        """Splits long text blocks along sentence boundaries."""
        import re
        max_c = limit or self.max_chars
        sentences = re.split(r"(?<=[.!?])\s+", text)
        chunks: List[str] = []
        current = ""

        for sent in sentences:
            if len(current) + len(sent) + 1 > max_c:
                if current:
                    chunks.append(current.strip())
                current = sent
            else:
                current = (current + " " + sent).strip()

        if current:
            chunks.append(current.strip())
        return chunks
