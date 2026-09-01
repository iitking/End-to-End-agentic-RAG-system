"""Tests for SQLite-backed structured incident store with read-only execution guardrails.
"""

import tempfile
import pytest
from app.retrieval.sql_store import SafeSQLStore


def test_sql_store_schema_and_seed():
    with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
        store = SafeSQLStore(db_path=tmp.name)
        schema = store.get_schema()
        assert "incident_slas" in schema
        assert "credential_rotation_rules" in schema
        assert "severity_level" in schema


def test_sql_store_safe_read_query():
    with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
        store = SafeSQLStore(db_path=tmp.name)
        res = store.execute_read_only_query("SELECT severity_level, response_sla_minutes FROM incident_slas WHERE severity_level = 'P1'")
        assert res["success"] is True
        assert len(res["rows"]) == 1
        assert res["rows"][0]["response_sla_minutes"] == 15


def test_sql_store_blocks_mutations():
    with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
        store = SafeSQLStore(db_path=tmp.name)
        
        # Attempt DROP TABLE
        res_drop = store.execute_read_only_query("DROP TABLE incident_slas")
        assert res_drop["success"] is False
        assert "disallowed" in res_drop["error"].lower()
        
        # Attempt INSERT
        res_insert = store.execute_read_only_query("INSERT INTO incident_slas VALUES ('SEV-5', 'Minor', 999, 999, 999, 0)")
        assert res_insert["success"] is False
        assert "disallowed" in res_insert["error"].lower()
        
        # Attempt DELETE
        res_delete = store.execute_read_only_query("DELETE FROM incident_slas WHERE severity_level = 'P1'")
        assert res_delete["success"] is False
        assert "disallowed" in res_delete["error"].lower()


def test_sql_store_natural_language_dispatch():
    with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
        store = SafeSQLStore(db_path=tmp.name)
        res = store.execute_natural_language_query("What is the response SLA for P1 incident?")
        assert res["success"] is True
        assert len(res["rows"]) > 0
        assert "response_sla_minutes" in res["rows"][0]
