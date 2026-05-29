"""
graph.py
--------
Defines the LangGraph StateGraph workflow for FinLaw Compliance Co-Pilot.

Workflow Nodes:
  ingestion ➔ risk_analyst ➔ supervisor ➔ (conditional edge)
                                            ➔ human_review (if risk_score > 0.75) ➔ redline
                                            ➔ redline (otherwise)
                                        ➔ reporter

Persistence is handled via MemorySaver checkpointer.
The graph is configured to interrupt *before* executing the "human_review" node.
"""

from __future__ import annotations

import logging
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from finlaw.agents.ingestion import ingestion_node
from finlaw.agents.redline import redline_node
from finlaw.agents.reporter import reporter_node
from finlaw.agents.risk_analyst import risk_analyst_node
from finlaw.agents.state import ComplianceState
from finlaw.agents.supervisor import supervisor_node, conditional_router

logger = logging.getLogger(__name__)


def human_review_node(state: ComplianceState) -> dict[str, Any]:
    """
    Human Review node.

    This node does not execute any automated LLM logic. It acts as an
    explicit state checkpoint that LangGraph interrupts *before* running.
    Once a human reviewer approves/rejects via the API, the graph is resumed,
    and this node executes (acting as a pass-through) before routing to redline.
    """
    logger.info("Human review node executed (resumed by compliance officer).")
    # Return empty dict so no state fields are overwritten during pass-through
    return {}


def create_compliance_graph() -> Any:
    """
    Construct, compile, and return the LangGraph StateGraph.

    Uses MemorySaver for in-memory checkpointing and sets an interrupt
    on the "human_review" node.
    """
    # Initialize the StateGraph with our ComplianceState TypedDict schema
    workflow = StateGraph(ComplianceState)

    # ── Define Nodes ─────────────────────────────────────────────────────────
    workflow.add_node("ingestion", ingestion_node)
    workflow.add_node("risk_analyst", risk_analyst_node)
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("human_review", human_review_node)
    workflow.add_node("redline", redline_node)
    workflow.add_node("reporter", reporter_node)

    # ── Define Static Transitions ────────────────────────────────────────────
    workflow.add_edge(START, "ingestion")
    workflow.add_edge("ingestion", "risk_analyst")
    workflow.add_edge("risk_analyst", "supervisor")

    # ── Define Conditional Router ────────────────────────────────────────────
    # After supervisor, route conditionally:
    # - "human_review" if risk_score > 0.75
    # - "redline" if risk_score <= 0.75
    workflow.add_conditional_edges(
        "supervisor",
        conditional_router,
        {
            "human_review": "human_review",
            "redline": "redline",
        },
    )

    # After human review is resumed and completes, proceed to redlining
    workflow.add_edge("human_review", "redline")
    workflow.add_edge("redline", "reporter")
    workflow.add_edge("reporter", END)

    # ── Compile with Checkpointer and Interrupts ──────────────────────────────
    # We compile the graph using an in-memory saver for persistence.
    # interrupt_before specifies that execution MUST pause before entering the "human_review" node.
    memory = MemorySaver()
    compiled_graph = workflow.compile(
        checkpointer=memory,
        interrupt_before=["human_review"],
    )

    logger.info("LangGraph compiled successfully with interrupt_before=['human_review']")
    return compiled_graph
