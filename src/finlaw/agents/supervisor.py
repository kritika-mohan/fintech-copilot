"""
supervisor.py
-------------
Supervisor Node — pure logic node, no LLM call.

Responsibilities:
  1. Read the aggregated risk_score already computed by the Risk Analyst.
  2. Set requires_human_review = True if risk_score exceeds the configured threshold.
  3. Return updated state fields for downstream conditional routing.

The conditional_router function (also defined here) is registered as the
conditional edge function in graph.py. LangGraph calls it AFTER the supervisor
node and uses the returned string to decide which node to execute next:
  - "human_review"  → route to the interrupt node (pauses graph for human input)
  - "redline"       → route directly to the Redline agent
"""

from __future__ import annotations

import logging

from finlaw.config import get_settings

logger = logging.getLogger(__name__)


def supervisor_node(state: dict) -> dict:
    """
    LangGraph node: compute requires_human_review flag from current risk_score.

    This node is intentionally LLM-free — it is a deterministic decision gate
    that controls whether the pipeline pauses for human oversight or continues
    automatically to the Redline agent.

    Reads
    -----
    state["risk_score"]  : float — aggregated risk score (0.0–1.0)

    Writes
    ------
    state["requires_human_review"] : bool

    Returns
    -------
    dict
        Partial state update ``{"requires_human_review": bool}``.
    """
    settings = get_settings()
    risk_score: float = state.get("risk_score", 0.0)
    threshold: float = settings.human_review_threshold  # default 0.75

    requires_human_review = risk_score > threshold

    logger.info(
        "Supervisor: risk_score=%.3f, threshold=%.2f → requires_human_review=%s",
        risk_score,
        threshold,
        requires_human_review,
    )

    return {"requires_human_review": requires_human_review}


def conditional_router(state: dict) -> str:
    """
    Conditional edge function registered in the LangGraph StateGraph.

    Called by LangGraph after the supervisor node to decide the next node.
    Returns a string key that matches a branch in add_conditional_edges().

    Returns
    -------
    str
        "human_review" if the document needs manual approval,
        "redline"      if the pipeline should proceed automatically.
    """
    if state.get("requires_human_review", False):
        logger.info("Conditional router → human_review (interrupt will pause graph)")
        return "human_review"
    else:
        logger.info("Conditional router → redline (automated path)")
        return "redline"
