"""
risk_analyst.py
---------------
Risk Analyst Agent Node — second node in the LangGraph pipeline.

Responsibilities:
  1. For each text chunk, run hybrid retrieval against the regulatory corpus.
  2. Call GPT-4o with structured output to identify RiskFlags per chunk.
  3. Aggregate flags and compute an overall risk_score (weighted average).
  4. Return updated state with risk_flags and risk_score.

Uses @traceable for LangSmith tracing and with_structured_output for
type-safe GPT-4o responses.
"""

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langsmith import traceable

from finlaw.config import get_settings
from finlaw.models.schemas import RiskFlag, RiskFlagList
from finlaw.retrieval.hybrid import hybrid_search

logger = logging.getLogger(__name__)

# ── System prompt for the Risk Analyst ────────────────────────────────────────
RISK_ANALYST_SYSTEM_PROMPT = """You are a senior financial compliance expert with deep knowledge of:
- GDPR (General Data Protection Regulation) — especially Articles 5, 17, 25, 83
- RBI (Reserve Bank of India) Master Circulars on KYC, AML, and Fair Practices
- SEBI (Securities and Exchange Board of India) LODR Regulations 2015
- Basel III Pillar 1, 2, and 3 capital adequacy requirements
- FATF (Financial Action Task Force) Recommendations 10 and 16

Analyse the provided contract clause against the retrieved regulatory context.
Identify ALL compliance violations, ambiguities, and risk exposures.
Be precise: cite the exact regulation article or section number where possible.
Return ONLY structured RiskFlag objects — do not include free text outside the schema."""

# ── Risk level confidence weights for score aggregation ───────────────────────
RISK_LEVEL_WEIGHTS = {
    "critical": 1.0,
    "high": 0.75,
    "medium": 0.5,
    "low": 0.25,
}


def _build_llm() -> ChatOpenAI:
    """Build and return the GPT-4o chat model with LangSmith tracing enabled."""
    settings = get_settings()
    return ChatOpenAI(
        model=settings.llm_model,             # gpt-4o
        openai_api_key=settings.openai_api_key,
        temperature=0,                         # deterministic for compliance analysis
    )


@traceable(name="risk_analyst_agent")  # LangSmith: trace this as a named run
def risk_analyst_node(state: dict) -> dict:
    """
    LangGraph node: analyse each chunk for regulatory compliance violations.

    Reads
    -----
    state["chunks"]      : list[str] — document chunks from the Ingestion agent
    state["document_id"] : str — document identifier

    Writes
    ------
    state["risk_flags"]  : list[RiskFlag]
    state["risk_score"]  : float (0.0–1.0)

    Returns
    -------
    dict
        Partial state update ``{"risk_flags": [...], "risk_score": float}``.
    """
    chunks: list[str] = state.get("chunks", [])
    document_id: str = state.get("document_id", "unknown")

    if not chunks:
        logger.warning("Risk analyst received no chunks for document '%s'", document_id)
        return {"risk_flags": [], "risk_score": 0.0}

    logger.info(
        "Risk analyst starting analysis of %d chunks for document '%s'",
        len(chunks),
        document_id,
    )

    # GPT-4o with structured output — returns a RiskFlagList object
    llm = _build_llm()
    structured_llm = llm.with_structured_output(RiskFlagList)  # type-safe structured output

    all_flags: list[RiskFlag] = []

    for idx, chunk in enumerate(chunks):
        logger.debug("Analysing chunk %d/%d", idx + 1, len(chunks))

        # Retrieve relevant regulatory context via hybrid search (dense + BM25)
        relevant_docs = hybrid_search(query=chunk, collection_name="regulations", k=4)
        regulatory_context = "\n\n".join(
            f"[{doc.metadata.get('regulation', 'Regulation')}]\n{doc.page_content}"
            for doc in relevant_docs
        )

        # Build prompt for this chunk
        messages = [
            SystemMessage(content=RISK_ANALYST_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"CONTRACT CLAUSE (chunk {idx + 1}):\n{chunk}\n\n"
                    f"RETRIEVED REGULATORY CONTEXT:\n{regulatory_context}\n\n"
                    "Analyse the clause above for GDPR, RBI, SEBI, and Basel III violations. "
                    "Return a RiskFlagList with zero or more RiskFlag entries."
                )
            ),
        ]

        try:
            result: RiskFlagList = structured_llm.invoke(messages)
            all_flags.extend(result.flags)
            logger.debug(
                "Chunk %d: found %d risk flags", idx + 1, len(result.flags)
            )
        except Exception as exc:
            logger.error("Risk analyst failed on chunk %d: %s", idx + 1, exc)
            continue

    # ── Aggregate risk_score: weighted average of flag confidences ────────────
    if all_flags:
        weighted_sum = sum(
            flag.confidence * RISK_LEVEL_WEIGHTS.get(flag.risk_level.value, 0.5)
            for flag in all_flags
        )
        risk_score = min(weighted_sum / len(all_flags), 1.0)
    else:
        risk_score = 0.0

    logger.info(
        "Risk analyst complete: %d flags, risk_score=%.3f for document '%s'",
        len(all_flags),
        risk_score,
        document_id,
    )

    return {
        "risk_flags": all_flags,
        "risk_score": risk_score,
    }
