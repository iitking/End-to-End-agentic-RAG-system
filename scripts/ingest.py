import argparse
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.logging import logger
from app.ingestion.indexer import DocumentIndexer


def main():
    parser = argparse.ArgumentParser(description="End-to-End Agentic RAG Document Ingestion CLI")
    parser.add_argument("--file", type=str, help="Path to a single document (.pdf, .docx, .txt, .md)")
    parser.add_argument("--dir", type=str, default="data/raw", help="Path to directory containing documents")
    parser.add_argument("--tags", type=str, default="general", help="Comma-separated RBAC access tags (e.g. general,confidential)")
    parser.add_argument("--force", action="store_true", help="Force re-indexing even if content hash is unchanged")

    args = parser.parse_args()
    indexer = DocumentIndexer()
    tags = [t.strip() for t in args.tags.split(",") if t.strip()]

    if args.file:
        file_path = Path(args.file)
        if not file_path.exists():
            logger.error("File not found: %s", file_path)
            sys.exit(1)
        result = indexer.ingest_file(str(file_path), access_tags=tags, force_reindex=args.force)
        print(f"Status: {result['status']} | Chunks: {result['chunks_created']} | {result['message']}")
    else:
        target_dir = Path(args.dir)
        if not target_dir.exists():
            logger.error("Directory not found: %s", target_dir)
            sys.exit(1)

        supported_exts = {".pdf", ".docx", ".txt", ".md", ".markdown"}
        files = [p for p in target_dir.iterdir() if p.is_file() and p.suffix.lower() in supported_exts]

        if not files:
            print(f"No supported document files found in '{target_dir}'.")
            return

        print(f"Found {len(files)} documents in '{target_dir}'. Ingesting...")
        for p in files:
            res = indexer.ingest_file(str(p), access_tags=tags, force_reindex=args.force)
            print(f" -> [{res['status'].upper()}] {p.name}: {res['chunks_created']} chunks")


if __name__ == "__main__":
    main()
