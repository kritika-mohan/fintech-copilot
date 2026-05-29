"""
ingestion.py
------------
Ingestion Agent Node — first node in the LangGraph pipeline.

Responsibilities:
  1. Receive raw document text from state.
  2. Split text into overlapping chunks via RecursiveCharacterTextSplitter.
  3. Upsert chunks into ChromaDB ("documents" collection) with metadata.
  4. Return updated state containing the chunks list.

This node is PURE in the sense that it performs no LLM calls; it is a
deterministic preprocessing step that prepares data for downstream agents.
"""

from __future__ import annotations

import logging

from langsmith import traceable

from finlaw.retrieval.chunker import chunk_text_with_metadata
from finlaw.retrieval.vectorstore import upsert_chunks

logger = logging.getLogger(__name__)


@traceable(name="ingestion_agent")  # LangSmith: trace this function as a named run
def ingestion_node(state: dict) -> dict:
    """
    LangGraph node: split the uploaded document into chunks and store them.

    Reads
    -----
    state["document_text"]  : raw text extracted from the uploaded file
    state["document_id"]    : unique identifier for the document

    Writes
    ------
    state["chunks"] : list[str] — ordered text chunks

    Returns
    -------
    dict
        Partial state update ``{"chunks": [...]}`` that LangGraph merges
        into the canonical ComplianceState.
    """
    document_text: str = state.get("document_text", "")
    document_id: str = state.get("document_id", "unknown")

    if not document_text.strip():
        logger.warning("Ingestion agent received empty document text for id=%s", document_id)
        return {"chunks": []}

    logger.info(
        "Ingestion agent processing document '%s' (%d chars)", document_id, len(document_text)
    )

    # Split into chunks with metadata (source, chunk_index, char_count)
    chunk_dicts = chunk_text_with_metadata(text=document_text, source=document_id)

    # Upsert chunks into ChromaDB "documents" collection for later retrieval
    upsert_chunks(chunks=chunk_dicts, collection_name="documents")

    # Extract plain text list for downstream agents
    chunks = [c["content"] for c in chunk_dicts]

    logger.info(
        "Ingestion complete: %d chunks stored for document '%s'", len(chunks), document_id
    )

    # Return partial state update — LangGraph merges this with existing state
    return {"chunks": chunks}
