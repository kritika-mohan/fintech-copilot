"""
conftest.py
-----------
Pytest fixtures and configuration.

Sets up temporary environment variables and provides a test client for FastAPI,
ensuring testing doesn't pollute the local persistent ChromaDB directory.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from typing import Generator

import pytest
from fastapi.testclient import TestClient

# Prevent OpenAI and LangSmith from running actual network requests or tracing during unit tests
os.environ["OPENAI_API_KEY"] = "mock-key-for-testing"
os.environ["LANGSMITH_API_KEY"] = ""
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGCHAIN_PROJECT"] = "finlaw-test-suite"

# Use a temporary directory for ChromaDB during testing
TEST_CHROMA_DIR = tempfile.mkdtemp()
os.environ["CHROMA_PATH"] = TEST_CHROMA_DIR


@pytest.fixture(scope="session", autolayout=True)
def test_env_cleanup() -> Generator[None, None, None]:
    """
    Ensure the temporary Chroma directory is removed after tests finish.
    """
    yield
    if os.path.exists(TEST_CHROMA_DIR):
        shutil.rmtree(TEST_CHROMA_DIR)


@pytest.fixture
def api_client() -> TestClient:
    """
    Return a FastAPI TestClient configured for the FinLaw app.
    """
    from finlaw.main import app
    return TestClient(app)
