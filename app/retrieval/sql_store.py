import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from app.core.config import get_settings
from app.core.logging import logger


class SafeSQLStore:
    """Manages an isolated SQLite store for tabular document data with read-only execution guardrails."""

    DISALLOWED_KEYWORDS = re.compile(
        r"(?i)\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|EXEC|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|GRANT|REVOKE)\b"
    )

    def __init__(self, db_path: Optional[str] = None):
        settings = get_settings()
        self.db_path = (
            Path(db_path)
            if db_path
            else Path(settings.processed_data_path) / "sage_tables.db"
        )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_tables()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_tables(self) -> None:
        """Initializes default tables populated from enterprise policies and operational SOPs."""
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Table 1: Incident Severity SLAs
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS incident_slas (
                    severity_level TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    response_sla_minutes INTEGER NOT NULL,
                    resolution_target_hours INTEGER NOT NULL,
                    war_room_deadline_minutes INTEGER,
                    post_mortem_deadline_hours INTEGER
                )
            """)

            # Table 2: Credential & Key Rotation Standards
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS credential_rotation_rules (
                    credential_type TEXT PRIMARY KEY,
                    target_system TEXT NOT NULL,
                    rotation_interval_days INTEGER,
                    token_expiry_seconds INTEGER,
                    storage_location TEXT
                )
            """)

            # Table 3: Resiliency & Circuit Breakers
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS resiliency_parameters (
                    parameter_name TEXT PRIMARY KEY,
                    component TEXT NOT NULL,
                    metric_value TEXT NOT NULL,
                    unit TEXT,
                    scope TEXT
                )
            """)

            # Seed standard records if empty
            cursor.execute("SELECT COUNT(*) FROM incident_slas")
            if cursor.fetchone()[0] == 0:
                cursor.executemany(
                    "INSERT INTO incident_slas VALUES (?, ?, ?, ?, ?, ?)",
                    [
                        ("P1", "Critical Outage", 15, 2, 5, 48),
                        ("P2", "Major Degradation", 30, 6, 15, 72),
                        ("P3", "Minor Issue", 240, 24, None, None),
                    ],
                )

            cursor.execute("SELECT COUNT(*) FROM credential_rotation_rules")
            if cursor.fetchone()[0] == 0:
                cursor.executemany(
                    "INSERT INTO credential_rotation_rules VALUES (?, ?, ?, ?, ?)",
                    [
                        ("IAM User Access Keys", "AWS IAM", 90, None, "IAM Console / CLI"),
                        ("Service Account OAuth Tokens", "OAuth Provider", None, 3600, "In-memory token vault"),
                        ("Production Database Root", "AWS Secrets Manager", 30, None, "Secrets Manager"),
                    ],
                )

            cursor.execute("SELECT COUNT(*) FROM resiliency_parameters")
            if cursor.fetchone()[0] == 0:
                cursor.executemany(
                    "INSERT INTO resiliency_parameters VALUES (?, ?, ?, ?, ?)",
                    [
                        ("Circuit Breaker Failure Threshold", "Resilience4j / Envoy", "50%", "percent", "Outbound RPC"),
                        ("Open State Wait Duration", "Circuit Breaker", "15", "seconds", "Half-open transition"),
                        ("Half-Open Permitted Calls", "Circuit Breaker", "10", "calls", "Trial evaluation"),
                        ("Internal Client Timeout", "Microservice RPC", "800", "milliseconds", "gRPC / HTTP"),
                        ("Kafka Replication Factor", "Apache Kafka", "3", "factor", "Cross-AZ Topics"),
                        ("Kafka Minimum Partitions", "Apache Kafka", "3", "partitions", "Per Topic"),
                    ],
                )

            conn.commit()

    def query(self, sql_query: str, max_rows: int = 50) -> Dict[str, Any]:
        """Safely executes a read-only SQL query against structured tabular data."""
        clean_query = sql_query.strip()
        # Disallow semicolons chaining multiple statements
        if clean_query.count(";") > 1:
            return {"success": False, "error": "Multiple chained SQL statements are disallowed by security guardrails.", "rows": []}

        # Check for disallowed mutation keywords
        if self.DISALLOWED_KEYWORDS.search(clean_query):
            return {
                "success": False,
                "error": "Only read-only SELECT queries are permitted; mutations are disallowed by security guardrails.",
                "rows": [],
            }

        # Must start with SELECT
        if not re.match(r"(?i)^\s*SELECT\b", clean_query):
            return {"success": False, "error": "Query must begin with SELECT.", "rows": []}

        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(clean_query)
                rows = cursor.fetchmany(max_rows)
                col_names = [desc[0] for desc in cursor.description] if cursor.description else []
                results = [dict(zip(col_names, row)) for row in rows]
                return {
                    "success": True,
                    "columns": col_names,
                    "row_count": len(results),
                    "rows": results,
                }
        except Exception as e:
            logger.error("SQL execution error: %s [Query: %s]", e, clean_query)
            return {"success": False, "error": f"SQL execution failed: {str(e)}", "rows": []}

    def execute_read_only_query(self, sql_query: str, max_rows: int = 50) -> Dict[str, Any]:
        """Alias for query() with structured result."""
        return self.query(sql_query, max_rows=max_rows)

    def get_schema(self) -> str:
        """Alias for list_tables_schema()."""
        return self.list_tables_schema()

    def execute_natural_language_query(self, question: str) -> Dict[str, Any]:
        """Translates natural language to SQL and safely executes the query."""
        sql = self.natural_language_to_sql(question)
        if not sql:
            return {"success": False, "error": "Could not formulate safe SQL for query.", "rows": []}
        res = self.execute_read_only_query(sql)
        res["generated_sql"] = sql
        return res

    def list_tables_schema(self) -> str:
        """Returns schemas of available tables for Text-to-SQL planning."""
        schemas = [
            "TABLE incident_slas (severity_level TEXT, title TEXT, response_sla_minutes INTEGER, resolution_target_hours INTEGER, war_room_deadline_minutes INTEGER, post_mortem_deadline_hours INTEGER)",
            "TABLE credential_rotation_rules (credential_type TEXT, target_system TEXT, rotation_interval_days INTEGER, token_expiry_seconds INTEGER, storage_location TEXT)",
            "TABLE resiliency_parameters (parameter_name TEXT, component TEXT, metric_value TEXT, unit TEXT, scope TEXT)",
        ]
        return "\n".join(schemas)

    def natural_language_to_sql(self, question: str) -> Optional[str]:
        """Translates common analytical and tabular questions into safe SQL queries."""
        q = question.lower()

        # Check incident SLA queries
        if "p1" in q or "severity 1" in q:
            return "SELECT * FROM incident_slas WHERE severity_level = 'P1'"
        elif "p2" in q or "severity 2" in q:
            return "SELECT * FROM incident_slas WHERE severity_level = 'P2'"
        elif "sla" in q and "incident" in q:
            return "SELECT * FROM incident_slas"

        # Check credential rotation queries
        elif "rotation" in q or "credential" in q or "iam" in q:
            return "SELECT * FROM credential_rotation_rules"

        # Check circuit breaker / Kafka / timeout queries
        elif "circuit breaker" in q or "resiliency" in q or "kafka" in q or "timeout" in q:
            return "SELECT * FROM resiliency_parameters"

        return None


# Singleton SQL store
_sql_instance: Optional[SafeSQLStore] = None


def get_sql_store() -> SafeSQLStore:
    global _sql_instance
    if _sql_instance is None:
        _sql_instance = SafeSQLStore()
    return _sql_instance
