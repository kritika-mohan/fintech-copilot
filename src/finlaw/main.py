"""
main.py
-------
FastAPI application entrypoint.

Initialises the app, configures CORS, registers routes, and seeds the
ChromaDB regulatory corpus on first run so the application is ready
to use out of the box.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.documents import Document

from finlaw.config import get_settings
from finlaw.api.routes import router as api_router
from finlaw.retrieval.vectorstore import get_vectorstore

# Configure logging format and level
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ── Synthetic Regulatory Corpus for Seeding ──────────────────────────────────
SEED_REGULATIONS = [
    {
        "regulation": "GDPR Article 17 (Right to Erasure)",
        "content": (
            "GDPR Article 17: The data subject shall have the right to obtain from the "
            "controller the erasure of personal data concerning him or her without undue delay "
            "and the controller shall have the obligation to erase personal data without undue delay "
            "where: the personal data are no longer necessary in relation to the purposes for which "
            "they were collected, the data subject withdraws consent on which the processing is based, "
            "or the data subject objects to the processing and there are no overriding legitimate grounds."
        ),
    },
    {
        "regulation": "RBI KYC Master Circular",
        "content": (
            "Reserve Bank of India (RBI) KYC Master Circular: Regulated Entities (REs) must verify the "
            "identity of customers using independent, reliable sources. No accounts shall be opened in "
            "anonymous or fictitious names. Customer Due Diligence (CDD) procedures must be applied at "
            "the time of establishing an account-based relationship and on an ongoing basis. Transactions "
            "not matching the customer profile must be flagged as suspicious and reported to FIU-IND."
        ),
    },
    {
        "regulation": "SEBI LODR Regulation 30",
        "content": (
            "SEBI (Listing Obligations and Disclosure Requirements) Regulations, 2015 - Regulation 30: "
            "Every listed entity shall make disclosures of any events or information which, in the opinion "
            "of the board of directors of the listed company, are material. Material events include "
            "acquisitions, schemes of arrangement, revisions in ratings, disruption of operations, "
            "or key managerial changes, and must be disclosed to stock exchanges within 24 hours."
        ),
    },
    {
        "regulation": "Basel III Pillar 2 (Supervisory Review)",
        "content": (
            "Basel III Pillar 2 - Supervisory Review Process: Banks must have an Internal Capital Adequacy "
            "Assessment Process (ICAAP) to determine the amount of capital needed based on a comprehensive "
            "assessment of risks (credit, market, operational, liquidity, concentration, and reputational). "
            "Supervisors review and evaluate these assessments to ensure banks have adequate capital and sound "
            "risk management frameworks in place."
        ),
    },
    {
        "regulation": "FATF Recommendation 16 (Travel Rule)",
        "content": (
            "FATF Recommendation 16 - Wire Transfers (Travel Rule): Countries should ensure that financial "
            "institutions include required and accurate originator information (name, account number, address) "
            "and required beneficiary information on wire transfers and related messages. This information "
            "must remain with the wire transfer or related message throughout the payment chain to prevent "
            "money laundering and terrorist financing."
        ),
    },
]


async def seed_regulatory_corpus() -> None:
    """
    Check if the 'regulations' Chroma collection is empty.
    If empty, seed it with 5 synthetic regulatory snippets.
    """
    try:
        store = get_vectorstore("regulations")
        # Check if any documents exist in the collection
        existing = store.get(limit=1)
        if existing and existing.get("ids"):
            logger.info("ChromaDB regulatory collection 'regulations' already seeded.")
            return

        logger.info("Seeding ChromaDB 'regulations' collection with 5 synthetic regulations...")
        documents = [
            Document(
                page_content=item["content"],
                metadata={
                    "regulation": item["regulation"],
                    "source": "synthetic_seed",
                },
            )
            for item in SEED_REGULATIONS
        ]
        ids = [f"seed_{idx}" for idx in range(len(documents))]
        store.add_documents(documents, ids=ids)
        logger.info("Successfully seeded regulatory corpus.")
    except Exception as exc:
        logger.error("Failed to seed regulatory corpus: %s", exc, exc_info=True)


# ── Lifespan Context Manager ──────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan events for FastAPI. Runs startup seeding and cleanups.
    """
    logger.info("FastAPI application starting up...")
    # Seed the regulatory corpus so the application works immediately
    await seed_regulatory_corpus()
    yield
    logger.info("FastAPI application shutting down...")


# ── FastAPI App Initialisation ────────────────────────────────────────────────
app = FastAPI(
    title="FinLaw Compliance Co-Pilot API",
    description="Multi-agent compliance risk analysis and automated redlining backend.",
    version="0.1.0",
    lifespan=lifespan,
)

# ── CORS Middleware ───────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Streamlit runs on a different port/host in docker-compose
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Register Routers ──────────────────────────────────────────────────────────
app.include_router(api_router, tags=["Compliance Pipeline"])


@app.get("/health", summary="API Health Check")
async def health_check():
    """Return health status of the API server."""
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn
    settings = get_settings()
    uvicorn.run(
        "finlaw.main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
    )
