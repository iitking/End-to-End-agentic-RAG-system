import datetime
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional
from app.core.config import get_settings
from app.core.logging import logger
from app.ingestion.chunker import SemanticChunker
from app.ingestion.loaders import DocumentLoader, DocumentPage
from app.retrieval.bm25 import get_bm25_index
from app.retrieval.graph_store import get_graph_store
from app.retrieval.vector_store import get_vector_store
from app.schemas.response import DocumentMetadata


class DocumentIndexer:
    """Coordinates parsing, hierarchical chunking, knowledge graph extraction, and dual-index storage."""

    def __init__(self):
        settings = get_settings()
        self.catalog_path = Path(settings.processed_data_path) / "document_catalog.json"
        self.parent_store_path = Path(settings.processed_data_path) / "parent_chunks.json"
        self.catalog_path.parent.mkdir(parents=True, exist_ok=True)

        self.catalog: Dict[str, Dict] = self._load_catalog()
        self.parent_store: Dict[str, str] = self._load_parent_store()

        self.chunker = SemanticChunker()
        self.vector_store = get_vector_store()
        self.bm25_index = get_bm25_index()
        self.graph_store = get_graph_store()

    def _load_catalog(self) -> Dict[str, Dict]:
        if self.catalog_path.exists():
            try:
                with open(self.catalog_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.error("Failed to load document catalog: %s", e)
        return {}

    def _save_catalog(self) -> None:
        try:
            with open(self.catalog_path, "w", encoding="utf-8") as f:
                json.dump(self.catalog, f, indent=2)
        except Exception as e:
            logger.error("Failed to save document catalog: %s", e)

    def _load_parent_store(self) -> Dict[str, str]:
        if self.parent_store_path.exists():
            try:
                with open(self.parent_store_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.error("Failed to load parent store: %s", e)
        return {}

    def _save_parent_store(self) -> None:
        try:
            with open(self.parent_store_path, "w", encoding="utf-8") as f:
                json.dump(self.parent_store, f, indent=2)
        except Exception as e:
            logger.error("Failed to save parent store: %s", e)

    def get_parent_chunk(self, chunk_id: str) -> Optional[str]:
        """Looks up parent chunk text for context expansion."""
        return self.parent_store.get(chunk_id)

    def ingest_file(
        self,
        file_path: str,
        source_name: Optional[str] = None,
        access_tags: Optional[List[str]] = None,
        force_reindex: bool = False,
    ) -> Dict:
        path = Path(file_path)
        name = source_name or path.name

        with open(path, "rb") as f:
            raw_bytes = f.read()

        content_hash = hashlib.sha256(raw_bytes).hexdigest()
        doc_id = hashlib.md5(name.encode("utf-8")).hexdigest()[:12]
        tags = access_tags or ["general"]

        # Check existing catalog for duplicate hash
        if not force_reindex and doc_id in self.catalog:
            existing = self.catalog[doc_id]
            if existing.get("content_hash") == content_hash:
                logger.info("Document '%s' unchanged (hash %s). Skipping reindex.", name, content_hash[:8])
                return {
                    "document_id": doc_id,
                    "source_name": name,
                    "chunks_created": existing.get("chunk_count", 0),
                    "status": "skipped",
                    "message": "Document already indexed with identical content hash.",
                }

        # Load and parse
        pages = DocumentLoader.load(str(path), source_name=name)

        # Hierarchical chunking
        chunks, parent_map = self.chunker.chunk_pages_hierarchical(
            pages, document_id=doc_id, source_name=name, access_tags=tags
        )

        # Update parent store
        self.parent_store.update(parent_map)
        for c in chunks:
            if c.parent_id and c.parent_id in parent_map:
                self.parent_store[c.chunk_id] = parent_map[c.parent_id]
        self._save_parent_store()

        # Clear any existing chunks for this doc_id to avoid duplication
        self.vector_store.delete_document_chunks(doc_id)
        self.bm25_index.delete_document_chunks(doc_id)

        # Index in both stores
        self.vector_store.upsert_chunks(chunks)
        self.bm25_index.add_chunks(chunks)

        # Extract Knowledge Graph relations from text
        total_extracted = 0
        for p in pages:
            total_extracted += self.graph_store.extract_from_text(p.text, source_doc=name)

        # Record in catalog
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.catalog[doc_id] = {
            "document_id": doc_id,
            "source_name": name,
            "file_type": path.suffix.lower().lstrip("."),
            "file_size_bytes": len(raw_bytes),
            "content_hash": content_hash,
            "chunk_count": len(chunks),
            "created_at": now_iso,
            "access_tags": tags,
            "entities_extracted": total_extracted,
        }
        self._save_catalog()

        logger.info(
            "Successfully ingested '%s': %d chunks indexed, %d relations in KG.",
            name,
            len(chunks),
            total_extracted,
        )
        return {
            "document_id": doc_id,
            "source_name": name,
            "chunks_created": len(chunks),
            "status": "indexed",
            "message": f"Successfully indexed {len(chunks)} chunks and {total_extracted} graph relations.",
        }

    def ingest_direct_text(
        self,
        title: str,
        text: str,
        source_name: Optional[str] = None,
        access_tags: Optional[List[str]] = None,
    ) -> Dict:
        name = source_name or f"{title}.txt"
        content_bytes = text.encode("utf-8")
        content_hash = hashlib.sha256(content_bytes).hexdigest()
        doc_id = hashlib.md5(name.encode("utf-8")).hexdigest()[:12]
        tags = access_tags or ["general"]

        pages = [DocumentPage(page_number=1, text=text, metadata={"title": title})]
        chunks, parent_map = self.chunker.chunk_pages_hierarchical(
            pages, document_id=doc_id, source_name=name, access_tags=tags
        )

        self.parent_store.update(parent_map)
        for c in chunks:
            if c.parent_id and c.parent_id in parent_map:
                self.parent_store[c.chunk_id] = parent_map[c.parent_id]
        self._save_parent_store()

        self.vector_store.delete_document_chunks(doc_id)
        self.bm25_index.delete_document_chunks(doc_id)

        self.vector_store.upsert_chunks(chunks)
        self.bm25_index.add_chunks(chunks)

        total_extracted = self.graph_store.extract_from_text(text, source_doc=name)

        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.catalog[doc_id] = {
            "document_id": doc_id,
            "source_name": name,
            "file_type": "txt",
            "file_size_bytes": len(content_bytes),
            "content_hash": content_hash,
            "chunk_count": len(chunks),
            "created_at": now_iso,
            "access_tags": tags,
            "entities_extracted": total_extracted,
        }
        self._save_catalog()

        return {
            "document_id": doc_id,
            "source_name": name,
            "chunks_created": len(chunks),
            "status": "indexed",
            "message": f"Successfully indexed {len(chunks)} chunks from direct text.",
        }

    def delete_document(self, document_id: str) -> Dict:
        if document_id not in self.catalog:
            return {"document_id": document_id, "chunks_deleted": 0, "success": False, "message": "Document not found."}

        v_deleted = self.vector_store.delete_document_chunks(document_id)
        b_deleted = self.bm25_index.delete_document_chunks(document_id)
        del self.catalog[document_id]
        self._save_catalog()

        total = max(v_deleted, b_deleted)
        logger.info("Deleted document '%s' (%d chunks removed)", document_id, total)
        return {
            "document_id": document_id,
            "chunks_deleted": total,
            "success": True,
            "message": f"Successfully deleted document and {total} chunks.",
        }

    def list_documents(self) -> List[DocumentMetadata]:
        docs: List[DocumentMetadata] = []
        for doc_id, info in self.catalog.items():
            docs.append(
                DocumentMetadata(
                    document_id=info["document_id"],
                    source_name=info["source_name"],
                    file_type=info["file_type"],
                    file_size_bytes=info["file_size_bytes"],
                    content_hash=info["content_hash"],
                    chunk_count=info["chunk_count"],
                    created_at=info["created_at"],
                    access_tags=info.get("access_tags", ["general"]),
                )
            )
        return docs
