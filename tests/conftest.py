"""Shared test setup.

Tests never call OpenAI or the database. These dummy settings only let the modules import;
anything that would make a real call is replaced with a fake inside each test.
"""

import os

os.environ.setdefault("OPENAI_API_KEY", "test-key-not-used")
os.environ.setdefault("OPENAI_MODEL", "test-model")
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
os.environ.setdefault("READONLY_USER", "test_reader")
os.environ.setdefault("READONLY_PASSWORD", "test_password")
os.environ.setdefault("API_RATE_LIMIT", "1000/minute")  # so API tests never hit the limit
