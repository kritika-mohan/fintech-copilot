"""
redline.py
----------
Redline Agent Node — generates compliant rewrites for non-compliant clauses.

Responsibilities:
  1. Filter risk_flags to only HIGH and CRITICAL severity.
  2. For each filtered flag, call GPT-4o to produce a RedlineClause:
       - suggested_text  : a compliant rewrite of the original clause
       - rationale       : why the rewrite achieves compliance
       - regulation_reference : which regulation(s) are satisfied
  3. Return updated state with redlines list.

Uses @traceable for LangSmith tracing and with_structured_output for
type-safe GPT-4o structured responses.
"""

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langsmith import traceable

from finlaw.config import get_settings
from finlaw.models.schemas import RedlineClause, RedlineClauseOutput, RiskFlag, RiskLevel

logger = logging.getLogger(__name__)

# ── System prompt for the Legal Drafting Expert ───────────────────────────────
REDLINE_SYSTEM_PROMPT = """You are an expert legal drafting consultant specialising in financial services regulation.
Your task is to rewrite non-compliant contract clauses to achieve full regulatory compliance.

Rules:
1. Preserve the ORIGINAL COMMERCIAL INTENT of the clause as much as possible.
2. Make the minimum changes necessary to achieve compliance.
3. Use clear, precise, and unambiguous legal language.
4. Reference the specific regulation article that your rewrite satisfies.
5. Provide a concise rationale explaining how the rewrite addresses the violation.
6. Do NOT add new obligations beyond what regulation requires.
7. Return ONLY structured output — no free text outside the schema."""


def _build_llm() -> ChatOpenAI:
    """Build the GPT-4o chat model for legal redlining."""
    settings = get_settings()
    return ChatOpenAI(
        model=settings.llm_model,
        openai_api_key=settings.openai_api_key,
        temperature=0.1,  # slight creativity allowed for legal drafting
    )


@traceable(name="redline_agent")  # LangSmith: trace this as a named run
def redline_node(state: dict) -> dict:
    """
    LangGraph node: generate compliant clause rewrites for high/critical risk flags.

    Reads
    -----
    state["risk_flags"] : list[RiskFlag] — all detected compliance risk flags

    Writes
    ------
    state["redlines"] : list[RedlineClause] — suggested clause rewrites

    Returns
    -------
    dict
        Partial state update ``{"redlines": [...]}``.
    """
    risk_flags: list[RiskFlag] = state.get("risk_flags", [])
    document_id: str = state.get("document_id", "unknown")

    # Filter to only HIGH and CRITICAL severity flags
    actionable_flags = [
        flag for flag in risk_flags
        if flag.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
    ]

    if not actionable_flags:
        logger.info(
            "Redline agent: no high/critical flags for document '%s' — skipping", document_id
        )
        return {"redlines": []}

    logger.info(
        "Redline agent processing %d high/critical flags for document '%s'",
        len(actionable_flags),
        document_id,
    )

    llm = _build_llm()
    # GPT-4o with structured output — returns a RedlineClauseOutput object
    structured_llm = llm.with_structured_output(RedlineClauseOutput)

    redlines: list[RedlineClause] = []

    for flag in actionable_flags:
        messages = [
            SystemMessage(content=REDLINE_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"NON-COMPLIANT CLAUSE:\n{flag.clause_text}\n\n"
                    f"VIOLATION: {flag.explanation}\n"
                    f"REGULATION: {flag.regulation_name}\n"
                    f"RISK LEVEL: {flag.risk_level.value.upper()}\n\n"
                    "Rewrite this clause to achieve full compliance with the cited regulation "
                    "while preserving the original commercial intent."
                )
            ),
        ]

        try:
            result: RedlineClauseOutput = structured_llm.invoke(messages)
            redline = RedlineClause(
                original_text=flag.clause_text,
                suggested_text=result.suggested_text,
                rationale=result.rationale,
                regulation_reference=result.regulation_reference,
                risk_flag_id=flag.id,
            )
            redlines.append(redline)
            logger.debug(
                "Generated redline for flag '%s' (%s)", flag.id, flag.risk_level.value
            )
        except Exception as exc:
            logger.error(
                "Redline agent failed for flag '%s': %s", flag.id, exc
            )
            continue

    logger.info(
        "Redline agent complete: %d redlines generated for document '%s'",
        len(redlines),
        document_id,
    )

    return {"redlines": redlines}
