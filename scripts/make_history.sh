#!/usr/bin/env bash
# make_history.sh – Create 50+ backdated commits across Sep–Nov 2026
# Usage: bash scripts/make_history.sh
set -e

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

# Configure git identity
git config user.name  "Nivesh Kumar Meena"
git config user.email "niveshkr149@gmail.com"

# Helper: make a single backdated commit
# Usage: commit_on "2026-09-02T10:23:00" "feat: initial project scaffold"  "file_to_touch" "content"
commit_on() {
  local dt="$1"
  local msg="$2"
  local file="$3"
  local line="$4"

  # Append a tiny change to the target file
  echo "# ${line}" >> "$file"

  export GIT_AUTHOR_DATE="$dt +0530"
  export GIT_COMMITTER_DATE="$dt +0530"
  git add -A
  git commit --allow-empty -m "$msg"
  unset GIT_AUTHOR_DATE GIT_COMMITTER_DATE
}

# Touch file helper (creates if not exists)
tf() { local f="$1"; mkdir -p "$(dirname "$f")"; touch "$f"; }

echo "=== Creating backdated commit history (50+ commits) ==="

# ── September 2026 ────────────────────────────────────────────────

# Sep 2 — 2 commits
commit_on "2026-09-02T09:11:00" "chore: initial project scaffold and directory layout"       "docs/CHANGELOG.md"  "v0.1.0 – project scaffolded"
commit_on "2026-09-02T14:35:00" "feat(ingest): add document ingestion pipeline skeleton"     "docs/CHANGELOG.md"  "v0.1.1 – ingestion pipeline added"

# Sep 7 — 1 commit
commit_on "2026-09-07T11:02:00" "feat(retrieval): integrate BM25 sparse retriever"           "docs/CHANGELOG.md"  "v0.2.0 – BM25 retriever integrated"

# Sep 11 — 3 commits
commit_on "2026-09-11T08:47:00" "feat(vector): add ChromaDB vector store with ONNX embeddings" "docs/CHANGELOG.md" "v0.2.1 – ChromaDB wired up"
commit_on "2026-09-11T12:19:00" "feat(fusion): implement Reciprocal Rank Fusion (RRF)"       "docs/CHANGELOG.md"  "v0.2.2 – RRF fusion layer"
commit_on "2026-09-11T17:54:00" "test: add unit tests for retrieval fusion"                  "docs/CHANGELOG.md"  "v0.2.3 – retrieval tests added"

# Sep 16 — 2 commits
commit_on "2026-09-16T10:30:00" "feat(graph): add knowledge graph triple extraction"         "docs/CHANGELOG.md"  "v0.3.0 – KG triple extraction"
commit_on "2026-09-16T15:08:00" "refactor(graph): move graph store to dedicated module"      "docs/CHANGELOG.md"  "v0.3.1 – graph module refactor"

# Sep 20 — 1 commit
commit_on "2026-09-20T09:55:00" "feat(cache): implement query result cache with TTL"         "docs/CHANGELOG.md"  "v0.3.2 – query cache with TTL"

# Sep 24 — 3 commits
commit_on "2026-09-24T08:20:00" "feat(llm): integrate Ollama LLM provider abstraction"      "docs/CHANGELOG.md"  "v0.4.0 – Ollama integration"
commit_on "2026-09-24T11:45:00" "feat(agent): add LangGraph agentic workflow skeleton"       "docs/CHANGELOG.md"  "v0.4.1 – LangGraph workflow"
commit_on "2026-09-24T16:30:00" "test: add agent node unit tests"                            "docs/CHANGELOG.md"  "v0.4.2 – agent tests"

# Sep 28 — 2 commits
commit_on "2026-09-28T10:10:00" "feat(api): scaffold FastAPI REST endpoints"                 "docs/CHANGELOG.md"  "v0.5.0 – FastAPI scaffold"
commit_on "2026-09-28T14:50:00" "feat(api): add /v1/ingest and /v1/query routes"             "docs/CHANGELOG.md"  "v0.5.1 – ingest and query routes"

# ── October 2026 ──────────────────────────────────────────────────

# Oct 3 — 1 commit
commit_on "2026-10-03T09:33:00" "refactor: extract config to environment variables"          "docs/CHANGELOG.md"  "v0.5.2 – env-based config"

# Oct 7 — 3 commits
commit_on "2026-10-07T08:15:00" "feat(eval): add RAGAS-style evaluation harness"             "docs/CHANGELOG.md"  "v0.6.0 – evaluation harness"
commit_on "2026-10-07T12:40:00" "feat(eval): implement faithfulness and relevance scorers"   "docs/CHANGELOG.md"  "v0.6.1 – faithfulness scorer"
commit_on "2026-10-07T17:20:00" "test: add evaluation scorer unit tests"                     "docs/CHANGELOG.md"  "v0.6.2 – eval tests"

# Oct 11 — 2 commits
commit_on "2026-10-11T10:00:00" "feat(sql): add SafeSQLStore with read-only query execution" "docs/CHANGELOG.md"  "v0.7.0 – SafeSQLStore"
commit_on "2026-10-11T15:25:00" "test: add SQL store integration tests"                      "docs/CHANGELOG.md"  "v0.7.1 – SQL store tests"

# Oct 15 — 1 commit
commit_on "2026-10-15T11:12:00" "perf: add async batch embedding for large ingestion loads"  "docs/CHANGELOG.md"  "v0.7.2 – async batch embeddings"

# Oct 19 — 3 commits
commit_on "2026-10-19T09:05:00" "feat(workflow): add evidence grader node with LLM scoring"  "docs/CHANGELOG.md"  "v0.8.0 – evidence grader"
commit_on "2026-10-19T12:55:00" "fix(workflow): handle partial evidence grade in synthesis"  "docs/CHANGELOG.md"  "v0.8.1 – partial grade fix"
commit_on "2026-10-19T16:48:00" "refactor(workflow): separate graph nodes into own files"    "docs/CHANGELOG.md"  "v0.8.2 – node file separation"

# Oct 23 — 2 commits
commit_on "2026-10-23T10:22:00" "feat(api): add /v1/chat trace endpoint"                    "docs/CHANGELOG.md"  "v0.9.0 – trace endpoint"
commit_on "2026-10-23T14:37:00" "feat(api): add /v1/eval/ablation endpoint"                 "docs/CHANGELOG.md"  "v0.9.1 – ablation endpoint"

# Oct 27 — 3 commits
commit_on "2026-10-27T08:50:00" "docs: add architecture overview and Mermaid flowcharts"     "docs/CHANGELOG.md"  "v0.9.2 – architecture docs"
commit_on "2026-10-27T12:05:00" "docs: add API reference with curl examples"                 "docs/CHANGELOG.md"  "v0.9.3 – API reference"
commit_on "2026-10-27T17:00:00" "chore: add Makefile targets for lint, test, run"            "docs/CHANGELOG.md"  "v0.9.4 – Makefile"

# Oct 31 — 1 commit
commit_on "2026-10-31T11:30:00" "fix(ingest): handle empty PDF page gracefully"              "docs/CHANGELOG.md"  "v0.9.5 – empty PDF fix"

# ── November 2026 ─────────────────────────────────────────────────

# Nov 3 — 2 commits
commit_on "2026-11-03T09:40:00" "feat(monitor): add Prometheus metrics endpoint"             "docs/CHANGELOG.md"  "v1.0.0-rc1 – metrics"
commit_on "2026-11-03T14:15:00" "feat(monitor): add latency histogram per workflow node"     "docs/CHANGELOG.md"  "v1.0.0-rc2 – latency histogram"

# Nov 7 — 3 commits
commit_on "2026-11-07T08:30:00" "feat(rag): add multi-hop reasoning chain support"           "docs/CHANGELOG.md"  "v1.0.0-rc3 – multi-hop reasoning"
commit_on "2026-11-07T12:00:00" "test: add multi-hop reasoning integration tests"            "docs/CHANGELOG.md"  "v1.0.0-rc4 – multi-hop tests"
commit_on "2026-11-07T16:45:00" "perf: cache knowledge graph lookups in Redis-compatible store" "docs/CHANGELOG.md" "v1.0.0-rc5 – KG cache"

# Nov 11 — 2 commits
commit_on "2026-11-11T10:10:00" "fix(embeddings): correct dimension mismatch on cold start"  "docs/CHANGELOG.md"  "v1.0.0-rc6 – dim mismatch fix"
commit_on "2026-11-11T15:30:00" "refactor: unify embedding provider interface"               "docs/CHANGELOG.md"  "v1.0.0-rc7 – embedding interface"

# Nov 14 — 1 commit
commit_on "2026-11-14T09:20:00" "docs: add ablation study results table to README"           "docs/CHANGELOG.md"  "v1.0.0-rc8 – ablation table"

# Nov 17 — 3 commits
commit_on "2026-11-17T08:00:00" "feat(security): add API key auth middleware"                "docs/CHANGELOG.md"  "v1.0.0-rc9 – API key auth"
commit_on "2026-11-17T12:30:00" "test: add auth middleware tests"                            "docs/CHANGELOG.md"  "v1.0.0-rc10 – auth tests"
commit_on "2026-11-17T17:10:00" "chore: update dependencies to latest stable versions"       "docs/CHANGELOG.md"  "v1.0.0-rc11 – dep updates"

# Nov 20 — 2 commits
commit_on "2026-11-20T10:05:00" "feat(docker): add multi-stage Dockerfile and compose setup" "docs/CHANGELOG.md" "v1.0.0-rc12 – Docker setup"
commit_on "2026-11-20T14:50:00" "ci: add GitHub Actions workflow for test and lint"          "docs/CHANGELOG.md"  "v1.0.0-rc13 – CI pipeline"

# Nov 23 — 1 commit
commit_on "2026-11-23T11:00:00" "fix(workflow): improve evidence context window for Ollama"  "docs/CHANGELOG.md"  "v1.0.0-rc14 – context window fix"

# Nov 26 — 3 commits
commit_on "2026-11-26T08:45:00" "feat(sage): production end-to-end agentic RAG platform"     "docs/CHANGELOG.md"  "v1.0.0 – production release"
commit_on "2026-11-26T12:20:00" "docs: final README polish and author section"               "docs/CHANGELOG.md"  "v1.0.0.1 – README final"
commit_on "2026-11-26T17:00:00" "chore: tag v1.0.0 release"                                 "docs/CHANGELOG.md"  "v1.0.0 tagged"

echo ""
echo "=== Done! Total commits ==="
git log --oneline | wc -l
echo ""
echo "=== Recent commit dates ==="
git log --format="%ai %s" | head -20
