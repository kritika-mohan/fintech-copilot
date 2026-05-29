"""
state.py
--------
Defines the shared LangGraph state TypedDict — ComplianceState.

Every agent node receives this state dict and returns a (partial) update.
LangGraph merges the updates into the canonical state between nodes.
The `messages` field uses the `add_messages` reducer so new messages
are appended rather than overwriting previous ones.
"""

from __future__ import annotations

from typing import Annotated, Optional

# add_messages is LangGraph's built-in reducer that appends to the messages list
# instead of replacing it — required for multi-turn conversation tracking.
from langgraph.graph.message import add_messages

from finlaw.models.schemas import ComplianceReport, RedlineClause, RiskFlag


class ComplianceState(dict):
    """
    Shared state passed between all nodes in the LangGraph StateGraph.

    Fields
    ------
    document_text       Raw extracted text from the uploaded PDF/DOCX.
    document_id         Unique identifier for the document being analysed.
    chunks              List of text chunks produced by the Ingestion agent.
    risk_flags          Detected compliance risks from the Risk Analyst agent.
    redlines            Suggested clause rewrites from the Redline agent.
    report              Final ComplianceReport from the Reporter agent.
    risk_score          Aggregated risk score (0.0–1.0) set by the Supervisor.
    requires_human_review  True when risk_score > threshold (set by Supervisor).
    messages            Conversation messages (uses add_messages reducer).
    """

    # NOTE: TypedDict fields are declared here for IDE type-checking.
    # LangGraph reads the annotations to determine state schema.
    document_text: str
    document_id: str
    chunks: list[str]
    risk_flags: list[RiskFlag]
    redlines: list[RedlineClause]
    report: Optional[ComplianceReport]
    risk_score: float          # 0.0 to 1.0
    requires_human_review: bool
    # add_messages is the LangGraph reducer — appends instead of replaces
    messages: Annotated[list, add_messages]


def initial_state(document_text: str, document_id: str) -> dict:
    """
    Return a fresh initial state dict for a new analysis run.

    Parameters
    ----------
    document_text : str
        Raw text extracted from the uploaded document.
    document_id : str
        A unique identifier for this document (e.g. UUID hex).
    """
    return {
        "document_text": document_text,
        "document_id": document_id,
        "chunks": [],
        "risk_flags": [],
        "redlines": [],
        "report": None,
        "risk_score": 0.0,
        "requires_human_review": False,
        "messages": [],
    }
