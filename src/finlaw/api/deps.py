"""
deps.py
-------
Dependency injection helper functions for FastAPI.

Provides cached singletons of settings and the compiled LangGraph workflow.
"""

from __future__ import annotations

from typing import Any

from fastapi import Depends

from finlaw.agents.graph import create_compliance_graph
from finlaw.config import Settings, get_settings

# Module-level cache for compiled graph
_graph_instance: Any = None


def get_graph() -> Any:
    """
    Get the compiled LangGraph workflow instance.
    Initialises it as a singleton on first request.
    """
    global _graph_instance
    if _graph_instance is None:
        _graph_instance = create_compliance_graph()
    return _graph_instance


def get_api_settings(settings: Settings = Depends(get_settings)) -> Settings:
    """
    FastAPI dependency injection wrapper to get settings.
    """
    return settings
