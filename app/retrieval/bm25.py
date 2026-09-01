import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from rank_bm25 import BM25Okapi
from app.core.config import get_settings
from app.core.logging import logger
from app.ingestion.chunker import DocumentChunk


class BM25IndexManager:
    """Keyword search engine utilizing BM25Okapi for exact lexical matches, version numbers, and codes."""

    TOKEN_REGEX = re.compile(r"\b\w+\b")

    def __init__(self, persist_dir: Optional[Path] = None):
        settings = get_settings()
        self.persist_dir = Path(persist_dir) if persist_dir else Path(settings.processed_data_path)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.index_file = self.persist_dir / "bm25_corpus.json"

        # In-memory corpus and mapping
        self.chunk_ids: List[str] = []
        self.metadatas: List[Dict[str, Any]] = []
        self.tokenized_corpus: List[List[str]] = []
        self.bm25_model: Optional[BM25Okapi] = None

        self._load_from_disk()

    def _tokenize(self, text: str) -> List[str]:
        """Lowercases and extracts alphanumeric word tokens."""
        return self.TOKEN_REGEX.findall(text.lower())

    def _rebuild_index(self):
        if self.tokenized_corpus:
            self.bm25_model = BM25Okapi(self.tokenized_corpus)
        else:
            self.bm25_model = None

    def _load_from_disk(self):
        if self.index_file.exists():
            try:
                with open(self.index_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.chunk_ids = data.get("chunk_ids", [])
                    self.metadatas = data.get("metadatas", [])
                    self.tokenized_corpus = [self._tokenize(m.get("text", "")) for m in self.metadatas]
                    self._rebuild_index()
                logger.info("Loaded BM25 index with %d documents from disk", len(self.chunk_ids))
            except Exception as e:
                logger.error("Failed to load BM25 index from disk: %s", e)

    def _save_to_disk(self):
        try:
            with open(self.index_file, "w", encoding="utf-8") as f:
                json.dump({"chunk_ids": self.chunk_ids, "metadatas": self.metadatas}, f, indent=2)
        except Exception as e:
            logger.error("Failed to save BM25 index to disk: %s", e)

    def add_chunks(self, chunks: List[DocumentChunk]):
        """Adds or updates chunks in the BM25 index."""
        if not chunks:
            return

        # Remove existing chunk ids if they already exist
        chunk_ids_to_add = {c.chunk_id for c in chunks}
        indices_to_keep = [i for i, cid in enumerate(self.chunk_ids) if cid not in chunk_ids_to_add]

        self.chunk_ids = [self.chunk_ids[i] for i in indices_to_keep]
        self.metadatas = [self.metadatas[i] for i in indices_to_keep]

        for chunk in chunks:
            self.chunk_ids.append(chunk.chunk_id)
            meta = chunk.to_metadata()
            meta["text"] = chunk.text
            self.metadatas.append(meta)

        self.tokenized_corpus = [self._tokenize(m.get("text", "")) for m in self.metadatas]
        self._rebuild_index()
        self._save_to_disk()
        logger.info("BM25 index updated; total chunks: %d", len(self.chunk_ids))

    def delete_document_chunks(self, document_id: str) -> int:
        """Removes chunks belonging to a document from the BM25 index."""
        indices_to_keep = [
            i for i, meta in enumerate(self.metadatas) if meta.get("document_id") != document_id
        ]
        deleted_count = len(self.chunk_ids) - len(indices_to_keep)
        if deleted_count > 0:
            self.chunk_ids = [self.chunk_ids[i] for i in indices_to_keep]
            self.metadatas = [self.metadatas[i] for i in indices_to_keep]
            self.tokenized_corpus = [self._tokenize(m.get("text", "")) for m in self.metadatas]
            self._rebuild_index()
            self._save_to_disk()
            logger.info("Deleted %d chunks from BM25 index for document_id '%s'", deleted_count, document_id)
        return deleted_count

    def query(
        self,
        query: str,
        top_k: int = 5,
        access_tags: Optional[List[str]] = None,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Queries the BM25 index and returns top scoring chunks."""
        if not self.bm25_model or not self.chunk_ids:
            return []

        tokenized_query = self._tokenize(query)
        if not tokenized_query:
            return []

        scores = self.bm25_model.get_scores(tokenized_query)
        scored_pairs = list(enumerate(scores))
        scored_pairs.sort(key=lambda x: x[1], reverse=True)

        token_set = set(tokenized_query)
        results: List[Tuple[Dict[str, Any], float]] = []
        for idx, score in scored_pairs:
            doc_tokens = set(self.tokenized_corpus[idx])
            overlap = token_set.intersection(doc_tokens)
            if not overlap and score <= 0.0:
                continue

            meta = self.metadatas[idx]
            # Access control check
            if access_tags:
                doc_tags = [t.strip() for t in meta.get("access_tags", "").split(",") if t.strip()]
                if not any(tag in access_tags for tag in doc_tags) and "general" not in doc_tags:
                    continue

            final_score = float(score) if score > 0.0 else float(len(overlap) * 0.5)
            results.append((meta, final_score))
            if len(results) >= top_k:
                break

        return results


# Singleton instance
_bm25_instance: Optional[BM25IndexManager] = None


def get_bm25_index() -> BM25IndexManager:
    global _bm25_instance
    if _bm25_instance is None:
        _bm25_instance = BM25IndexManager()
    return _bm25_instance
