"""
schemas.py
----------
Pydantic v2 data models shared across all agents and API layers.

All models are frozen (immutable) for safe concurrent use inside LangGraph nodes.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class RiskLevel(str, Enum):
    """Severity levels for a compliance risk flag."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class RiskFlag(BaseModel):
    """
    Represents a single detected compliance risk within a contract clause.

    Produced by the Risk Analyst agent using GPT-4o structured output.
    """

    model_config = ConfigDict(frozen=True)

    id: str = Field(default_factory=lambda: uuid4().hex, description="Unique flag identifier")
    clause_text: str = Field(..., description="The verbatim contract clause that raised the flag")
    regulation_name: str = Field(
        ..., description="The regulation violated (e.g. 'GDPR Article 17')"
    )
    risk_level: RiskLevel = Field(..., description="Severity: low / medium / high / critical")
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Model confidence score between 0 and 1"
    )
    explanation: str = Field(..., description="Plain-language explanation of the violation")


class RedlineClause(BaseModel):
    """
    A suggested rewrite for a non-compliant clause, produced by the Redline agent.
    """

    model_config = ConfigDict(frozen=True)

    id: str = Field(default_factory=lambda: uuid4().hex, description="Unique redline identifier")
    original_text: str = Field(..., description="The original non-compliant clause text")
    suggested_text: str = Field(..., description="The rewritten compliant clause text")
    rationale: str = Field(..., description="Why this rewrite achieves compliance")
    regulation_reference: str = Field(
        ..., description="The regulation(s) satisfied by the rewrite"
    )
    risk_flag_id: str = Field(..., description="ID of the RiskFlag this redline addresses")


class RecommendationEnum(str, Enum):
    """Final recommendation from the Reporter agent."""

    APPROVE = "APPROVE"
    APPROVE_WITH_CONDITIONS = "APPROVE_WITH_CONDITIONS"
    REJECT = "REJECT"


class ComplianceReport(BaseModel):
    """
    The final structured compliance report synthesised by the Reporter agent.
    """

    model_config = ConfigDict(frozen=True)

    document_id: str = Field(..., description="Unique identifier for the analysed document")
    timestamp: datetime = Field(
        default_factory=datetime.utcnow, description="UTC time of report generation"
    )
    overall_risk_score: float = Field(
        ..., ge=0.0, le=1.0, description="Aggregated risk score from all flags"
    )
    risk_summary: str = Field(..., description="Plain-language summary of all compliance risks")
    flags: list[RiskFlag] = Field(default_factory=list, description="All detected risk flags")
    redlines: list[RedlineClause] = Field(
        default_factory=list, description="All suggested clause rewrites"
    )
    recommendation: RecommendationEnum = Field(
        ..., description="Final compliance recommendation"
    )
    requires_human_review: bool = Field(
        default=False, description="Whether a human compliance officer must review"
    )


class AnalyzeRequest(BaseModel):
    """Request body model for the /analyze endpoint (used in non-multipart calls)."""

    model_config = ConfigDict(frozen=True)

    document_text: str = Field(..., min_length=1, description="Raw text extracted from a document")
    document_id: str = Field(
        default_factory=lambda: uuid4().hex, description="Optional document identifier"
    )
    thread_id: str = Field(
        default_factory=lambda: uuid4().hex, description="LangGraph thread/session identifier"
    )


class HumanReviewRequest(BaseModel):
    """Request body for the /human-review/{thread_id} endpoint."""

    model_config = ConfigDict(frozen=True)

    approved: bool = Field(..., description="True if the human approves the document")
    notes: str = Field(default="", description="Optional reviewer notes")


# ── Structured-output wrapper used by the Risk Analyst agent ──────────────────

class RiskFlagList(BaseModel):
    """Wrapper so GPT-4o can return a list of RiskFlags via with_structured_output."""

    model_config = ConfigDict(frozen=True)

    flags: list[RiskFlag] = Field(default_factory=list)


class RedlineClauseOutput(BaseModel):
    """Wrapper so GPT-4o can return a single RedlineClause via with_structured_output."""

    model_config = ConfigDict(frozen=True)

    suggested_text: str
    rationale: str
    regulation_reference: str
