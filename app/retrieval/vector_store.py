import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.utils import embedding_functions
from app.core.config import get_settings
from app.core.logging import logger
from app.ingestion.chunker import DocumentChunk


class HashEmbeddingFunction(chromadb.EmbeddingFunction):
    """Deterministic hash-based embedding function used for fast unit tests or strictly offline mode."""

    def __init__(self, dimension: int = 128):
        self.dimension = dimension

    def __call__(self, input: chromadb.Documents) -> chromadb.Embeddings:
        embeddings = []
        for text in input:
            vector = [0.0] * self.dimension
            tokens = text.lower().split()
            for token in tokens:
                h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
                idx = h % self.dimension
                vector[idx] += 1.0
            # Normalize vector (L2 norm)
            norm = math.sqrt(sum(x * x for x in vector)) or 1.0
            vector = [x / norm for x in vector]
            embeddings.append(vector)
        return embeddings


class RobustEmbeddingFunction(chromadb.EmbeddingFunction):
    """Safely wraps an embedding function and falls back to HashEmbeddingFunction if network/download fails."""

    def __init__(self, primary_fn: chromadb.EmbeddingFunction, fallback_fn: chromadb.EmbeddingFunction):
        self.primary_fn = primary_fn
        self.fallback_fn = fallback_fn
        self._using_fallback = False

    def __call__(self, input: chromadb.Documents) -> chromadb.Embeddings:
        if self._using_fallback:
            return self.fallback_fn(input)
        try:
            return self.primary_fn(input)
        except Exception as e:
            logger.warning("Primary embedding function encountered error (%s); falling back to HashEmbeddingFunction", e)
            self._using_fallback = True
            return self.fallback_fn(input)


class VectorStoreManager:
    """Manages document chunk embeddings and vector similarity retrieval via persistent ChromaDB."""

    def __init__(self):
        settings = get_settings()
        self.persist_path = Path(settings.vector_store_path)
        self.persist_path.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(path=str(self.persist_path))
        self.embedding_fn = self._get_embedding_function(settings)
        self.collection: Collection = self.client.get_or_create_collection(
            name=settings.chroma_collection_name,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "Vector store initialized at '%s' with collection '%s' (%d records)",
            self.persist_path,
            settings.chroma_collection_name,
            self.collection.count(),
        )

    def _get_embedding_function(self, settings) -> chromadb.EmbeddingFunction:
        if settings.embedding_provider == "openai" and settings.openai_api_key:
            logger.info("Using OpenAI embeddings: %s", settings.embedding_model)
            return embedding_functions.OpenAIEmbeddingFunction(
                api_key=settings.openai_api_key,
                model_name=settings.embedding_model or "text-embedding-3-small",
            )
        elif settings.embedding_provider == "mock":
            logger.info("Using deterministic hash embedding function (mock mode)")
            return HashEmbeddingFunction()
        else:
            # Default to Chroma's built-in ONNX miniLM with robust hash fallback
            try:
                logger.info("Using Chroma default sentence embedding function with robust fallback")
                primary = embedding_functions.DefaultEmbeddingFunction()
                return RobustEmbeddingFunction(primary_fn=primary, fallback_fn=HashEmbeddingFunction())
            except Exception as e:
                logger.warning("Default embedding function failed to load (%s); falling back to HashEmbeddingFunction", e)
                return HashEmbeddingFunction()

    def upsert_chunks(self, chunks: List[DocumentChunk]) -> int:
        """Upserts chunks into the vector store using deterministic chunk IDs."""
        if not chunks:
            return 0

        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [c.to_metadata() for c in chunks]

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )
        logger.info("Upserted %d chunks into vector store", len(chunks))
        return len(chunks)

    def query_dense(
        self,
        query: str,
        top_k: int = 5,
        access_tags: Optional[List[str]] = None,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Queries the vector collection and returns a list of (metadata_and_text, similarity_score)."""
        if self.collection.count() == 0:
            return []

        where_filter = None
        # Note: If access_tags are specified, we filter for documents containing intersecting access tags
        # In Chroma, simple metadata matching or $in can be applied
        results = self.collection.query(
            query_texts=[query],
            n_results=min(top_k, self.collection.count()),
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        matched: List[Tuple[Dict[str, Any], float]] = []
        if not results or not results["ids"] or not results["ids"][0]:
            return []

        ids = results["ids"][0]
        docs = results["documents"][0] if results.get("documents") else []
        metas = results["metadatas"][0] if results.get("metadatas") else []
        distances = results["distances"][0] if results.get("distances") else []

        for i in range(len(ids)):
            meta = dict(metas[i]) if i < len(metas) and metas[i] else {}
            meta["text"] = docs[i] if i < len(docs) else ""
            meta["chunk_id"] = ids[i]

            # In cosine space with Chroma: distance is 1 - cosine_similarity
            # Thus similarity = 1 - distance
            dist = distances[i] if i < len(distances) else 1.0
            similarity = max(0.0, 1.0 - dist)

            # Access control check
            if access_tags:
                doc_tags = [t.strip() for t in meta.get("access_tags", "").split(",") if t.strip()]
                if not any(tag in access_tags for tag in doc_tags) and "general" not in doc_tags:
                    continue

            matched.append((meta, round(similarity, 4)))

        return matched

    def delete_document_chunks(self, document_id: str) -> int:
        """Deletes all chunks belonging to a document ID."""
        try:
            # Query IDs belonging to this document_id
            existing = self.collection.get(where={"document_id": document_id})
            if existing and existing["ids"]:
                self.collection.delete(ids=existing["ids"])
                logger.info("Deleted %d chunks for document_id '%s'", len(existing["ids"]), document_id)
                return len(existing["ids"])
            return 0
        except Exception as e:
            logger.error("Failed to delete chunks for document_id '%s': %s", document_id, e)
            return 0

    def count(self) -> int:
        """Returns total chunk count in vector store."""
        return self.collection.count()


# Singleton instance
_vector_store_instance: Optional[VectorStoreManager] = None


def get_vector_store() -> VectorStoreManager:
    global _vector_store_instance
    if _vector_store_instance is None:
        _vector_store_instance = VectorStoreManager()
    return _vector_store_instance
