"""
reporter.py
-----------
Reporter Agent Node — final node in the LangGraph pipeline.

Responsibilities:
  1. Synthesise all risk_flags and redlines into a structured ComplianceReport.
  2. Use GPT-4o to generate a risk_summary narrative and recommendation.
  3. Determine the final recommendation: APPROVE / APPROVE_WITH_CONDITIONS / REJECT.
  4. Serialize the ComplianceReport and store it in state["report"].

Uses @traceable for LangSmith tracing.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langsmith import traceable

from finlaw.config import get_settings
from finlaw.models.schemas import (
    ComplianceReport,
    RecommendationEnum,
    RedlineClause,
    RiskFlag,
    RiskLevel,
)

logger = logging.getLogger(__name__)

REPORTER_SYSTEM_PROMPT = """You are a chief compliance officer producing a final compliance assessment report.

Your report must:
1. Summarise all identified regulatory risks in plain, professional language.
2. Highlight the most critical issues that must be addressed before contract execution.
3. State a clear recommendation: APPROVE, APPROVE_WITH_CONDITIONS, or REJECT.
4. APPROVE: No high/critical risks found; document is compliant.
5. APPROVE_WITH_CONDITIONS: Medium risks exist but can be mitigated with the suggested redlines.
6. REJECT: One or more CRITICAL violations that fundamentally undermine legality or safety.

Be direct, concise, and actionable. Address lawyers and compliance officers as your audience."""


def _build_llm() -> ChatOpenAI:
    settings = get_settings()
    return ChatOpenAI(
        model=settings.llm_model,
        openai_api_key=settings.openai_api_key,
        temperature=0,
    )


def _determine_recommendation(
    risk_flags: list[RiskFlag],
    risk_score: float,
) -> RecommendationEnum:
    """
    Determine the final recommendation based on risk flag severity distribution.

    Logic:
    - Any CRITICAL flag → REJECT
    - risk_score > 0.5 or any HIGH flag → APPROVE_WITH_CONDITIONS
    - Otherwise → APPROVE
    """
    has_critical = any(f.risk_level == RiskLevel.CRITICAL for f in risk_flags)
    has_high = any(f.risk_level == RiskLevel.HIGH for f in risk_flags)

    if has_critical:
        return RecommendationEnum.REJECT
    elif has_high or risk_score > 0.5:
        return RecommendationEnum.APPROVE_WITH_CONDITIONS
    else:
        return RecommendationEnum.APPROVE


@traceable(name="reporter_agent")  # LangSmith: trace this as a named run
def reporter_node(state: dict) -> dict:
    """
    LangGraph node: generate the final ComplianceReport.

    Reads
    -----
    state["risk_flags"]          : list[RiskFlag]
    state["redlines"]            : list[RedlineClause]
    state["risk_score"]          : float
    state["document_id"]         : str
    state["requires_human_review"] : bool

    Writes
    ------
    state["report"] : ComplianceReport

    Returns
    -------
    dict
        Partial state update ``{"report": ComplianceReport}``.
    """
    risk_flags: list[RiskFlag] = state.get("risk_flags", [])
    redlines: list[RedlineClause] = state.get("redlines", [])
    risk_score: float = state.get("risk_score", 0.0)
    document_id: str = state.get("document_id", "unknown")
    requires_human_review: bool = state.get("requires_human_review", False)

    logger.info(
        "Reporter agent generating report for document '%s' "
        "(%d flags, %d redlines, score=%.3f)",
        document_id,
        len(risk_flags),
        len(redlines),
        risk_score,
    )

    # ── Determine recommendation ───────────────────────────────────────────
    recommendation = _determine_recommendation(risk_flags, risk_score)

    # ── Ask GPT-4o to write the risk summary narrative ─────────────────────
    llm = _build_llm()
    flag_summary = "\n".join(
        f"- [{f.risk_level.value.upper()}] {f.regulation_name}: {f.explanation}"
        for f in risk_flags
    ) or "No risk flags detected."

    redline_summary = "\n".join(
        f"- Original: '{r.original_text[:80]}...' → Rewritten per {r.regulation_reference}"
        for r in redlines
    ) or "No redlines required."

    messages = [
        SystemMessage(content=REPORTER_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"DOCUMENT ID: {document_id}\n"
                f"OVERALL RISK SCORE: {risk_score:.2f}/1.00\n"
                f"RECOMMENDATION: {recommendation.value}\n\n"
                f"RISK FLAGS:\n{flag_summary}\n\n"
                f"REDLINES SUGGESTED:\n{redline_summary}\n\n"
                "Write a concise professional risk summary (3–5 sentences) for the report."
            )
        ),
    ]

    try:
        response = llm.invoke(messages)
        risk_summary = response.content
    except Exception as exc:
        logger.error("Reporter LLM call failed: %s", exc)
        risk_summary = (
            f"Analysis complete. Risk score: {risk_score:.2f}. "
            f"Found {len(risk_flags)} compliance issue(s). "
            f"Recommendation: {recommendation.value}."
        )

    # ── Build the final ComplianceReport ──────────────────────────────────
    report = ComplianceReport(
        document_id=document_id,
        timestamp=datetime.utcnow(),
        overall_risk_score=risk_score,
        risk_summary=risk_summary,
        flags=risk_flags,
        redlines=redlines,
        recommendation=recommendation,
        requires_human_review=requires_human_review,
    )

    logger.info(
        "Reporter complete: recommendation=%s for document '%s'",
        recommendation.value,
        document_id,
    )

    # Return the report object — FastAPI routes will serialize it to JSON
    return {"report": report}
