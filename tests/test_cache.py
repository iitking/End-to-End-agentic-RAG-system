"""Tests for Semantic Query Cache with ACL partitioning and TTL support.
"""

import time
import pytest
from app.core.cache import QueryCache


def test_cache_put_and_get():
    cache = QueryCache(capacity=10, default_ttl_seconds=5)
    query = "What is the rotation requirement for IAM?"
    val = {"answer": "90 days", "route": "simple"}
    
    # Cache miss
    assert cache.get(query, acl_groups=["general"]) is None
    
    # Store
    cache.put(query, val, acl_groups=["general"])
    
    # Cache hit
    hit = cache.get(query, acl_groups=["general"])
    assert hit is not None
    assert hit["answer"] == "90 days"
    
    stats = cache.get_stats()
    assert stats["hits"] == 1
    assert stats["misses"] == 1
    assert stats["hit_rate"] == 0.5


def test_cache_acl_partitioning():
    cache = QueryCache(capacity=10, default_ttl_seconds=60)
    query = "What are the executive salaries?"
    val = {"answer": "$500,000", "route": "simple"}
    
    cache.put(query, val, acl_groups=["admin"])
    
    # Normal user should get miss
    assert cache.get(query, acl_groups=["general"]) is None
    
    # Admin gets hit
    assert cache.get(query, acl_groups=["admin"]) is not None


def test_cache_ttl_expiration():
    cache = QueryCache(capacity=10, default_ttl_seconds=1)
    query = "Quick cache test"
    cache.put(query, {"answer": "fast"}, ttl_seconds=1)
    
    # Immediate get hits
    assert cache.get(query) is not None
    
    # Sleep to expire
    time.sleep(1.1)
    assert cache.get(query) is None
