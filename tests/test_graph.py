"""
test_graph.py
-------------
Unit tests for individual LangGraph nodes and routing logic.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from finlaw.agents.ingestion import ingestion_node
from finlaw.agents.risk_analyst import risk_analyst_node
from finlaw.agents.supervisor import supervisor_node, conditional_router
from finlaw.models.schemas import RiskFlag, RiskFlagList, RiskLevel


def test_ingestion_node():
    """
    Test that the ingestion node correctly splits text and saves chunks.
    """
    state = {
        "document_text": "This is a simple contract clause about data privacy. " * 20,
        "document_id": "test_doc_1",
    }
    
    # We patch upsert_chunks to avoid writing to a real Chroma instance during this unit test
    with patch("finlaw.agents.ingestion.upsert_chunks") as mock_upsert:
        res = ingestion_node(state)
        
        # Verify chunks were returned
        assert "chunks" in res
        assert len(res["chunks"]) > 0
        assert mock_upsert.called


@patch("finlaw.agents.risk_analyst.ChatOpenAI")
@patch("finlaw.agents.risk_analyst.hybrid_search")
def test_risk_analyst_returns_flags(mock_search, mock_chat_openai):
    """
    Test that the Risk Analyst node processes chunks and returns correct RiskFlags.
    """
    # 1. Mock the hybrid retriever search result
    mock_search.return_value = []
    
    # 2. Mock the ChatOpenAI instance and its structured output method
    mock_llm = MagicMock()
    mock_chat_openai.return_value = mock_llm
    
    # Mock the return value of with_structured_output().invoke()
    mock_flag_list = RiskFlagList(
        flags=[
            RiskFlag(
                clause_text="We share user data unconditionally.",
                regulation_name="GDPR Article 17",
                risk_level=RiskLevel.CRITICAL,
                confidence=0.9,
                explanation="Unconditional sharing violates right to erasure.",
            )
        ]
    )
    
    mock_structured_llm = MagicMock()
    mock_structured_llm.invoke.return_value = mock_flag_list
    mock_llm.with_structured_output.return_value = mock_structured_llm
    
    state = {
        "chunks": ["We share user data unconditionally."],
        "document_id": "test_doc_2",
    }
    
    # 3. Call risk analyst node
    res = risk_analyst_node(state)
    
    # Assert flags and score are calculated
    assert "risk_flags" in res
    assert "risk_score" in res
    assert len(res["risk_flags"]) == 1
    assert res["risk_flags"][0].risk_level == RiskLevel.CRITICAL
    # Critical weight is 1.0, confidence is 0.9. Average risk score should be 0.9
    assert res["risk_score"] == pytest.approx(0.9)


def test_supervisor_routing_threshold():
    """
    Test that the supervisor sets human review flags and conditional router
    routes appropriately based on the risk score threshold.
    """
    # Case 1: Risk score is below threshold (0.5 <= 0.75)
    state_low = {
        "risk_score": 0.5,
    }
    res_low = supervisor_node(state_low)
    assert res_low["requires_human_review"] is False
    
    # Check low-risk routing
    routing_low = conditional_router({"requires_human_review": False})
    assert routing_low == "redline"
    
    # Case 2: Risk score is above threshold (0.8 > 0.75)
    state_high = {
        "risk_score": 0.8,
    }
    res_high = supervisor_node(state_high)
    assert res_high["requires_human_review"] is True
    
    # Check high-risk routing
    routing_high = conditional_router({"requires_human_review": True})
    assert routing_high == "human_review"
