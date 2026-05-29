"""
routes.py
---------
FastAPI router definition.

Endpoints:
  - POST /analyze                     : upload file, run multi-agent graph, stream events
  - GET /report/{thread_id}           : get compiled report for a session
  - POST /human-review/{thread_id}    : submit manual compliance approval/notes and resume graph
"""

from __future__ import annotations

import io
import json
import logging
from typing import Any, AsyncGenerator

import docx
import pypdf
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from finlaw.api.deps import get_graph
from finlaw.models.schemas import (
    ComplianceReport,
    HumanReviewRequest,
)

logger = logging.getLogger(__name__)

router = APIRouter()


def _extract_text_from_file(file_bytes: bytes, filename: str) -> str:
    """
    Extract raw text from PDF or DOCX file.
    """
    lower_filename = filename.lower()
    if lower_filename.endswith(".pdf"):
        try:
            reader = pypdf.PdfReader(io.BytesIO(file_bytes))
            text = ""
            for page_num, page in enumerate(reader.pages):
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
            return text
        except Exception as exc:
            logger.error("Failed to extract text from PDF: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Could not read PDF file: {exc}",
            )
    elif lower_filename.endswith(".docx"):
        try:
            doc = docx.Document(io.BytesIO(file_bytes))
            text = "\n".join([p.text for p in doc.paragraphs])
            return text
        except Exception as exc:
            logger.error("Failed to extract text from DOCX: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Could not read DOCX file: {exc}",
            )
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file format. Please upload a PDF or DOCX file.",
        )


def _serialize_for_sse(value: Any) -> Any:
    """
    Recursively serialize Pydantic models or special objects to JSON-friendly structures.
    """
    if isinstance(value, BaseModel):
        return json.loads(value.model_dump_json())
    if isinstance(value, list):
        return [_serialize_for_sse(item) for item in value]
    if isinstance(value, dict):
        return {k: _serialize_for_sse(v) for k, v in value.items()}
    if hasattr(value, "value"):  # For Enums
        return value.value
    if hasattr(value, "isoformat"):  # For datetimes
        return value.isoformat()
    return value


@router.post("/analyze", summary="Analyze a contract/document for regulatory compliance")
async def analyze_document(
    file: UploadFile = File(...),
    thread_id: str = Form(None),
    graph: Any = Depends(get_graph),
):
    """
    Upload a PDF or DOCX financial document to trigger the LangGraph analysis pipeline.

    Streams each node's completion as Server-Sent Events (SSE).
    """
    if not thread_id:
        import uuid
        thread_id = uuid.uuid4().hex

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    # 1. Extract text from the uploaded file
    document_text = _extract_text_from_file(file_bytes, file.filename or "document.pdf")

    # 2. Prepare LangGraph initial state and thread configuration
    config = {"configurable": {"thread_id": thread_id}}
    initial_input = {
        "document_text": document_text,
        "document_id": file.filename or "uploaded_doc",
        "chunks": [],
        "risk_flags": [],
        "redlines": [],
        "report": None,
        "risk_score": 0.0,
        "requires_human_review": False,
        "messages": [],
    }

    # 3. Stream graph execution node-by-node
    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            # Yield initial handshake event with thread ID
            yield f"data: {json.dumps({'event': 'started', 'thread_id': thread_id})}\n\n"

            # Run the graph asynchronously using .astream (stream_mode="updates")
            # This yields events containing node updates as they finish
            async for event in graph.astream(initial_input, config, stream_mode="updates"):
                # event is a dict of the form: { "node_name": { ...updates... } }
                for node_name, node_update in event.items():
                    logger.info("Node '%s' completed execution.", node_name)
                    
                    # Package the node name and its output fields
                    serialized_update = _serialize_for_sse(node_update)
                    payload = {"node": node_name, **serialized_update}
                    
                    yield f"data: {json.dumps(payload)}\n\n"
            
            # Retrieve final state to check if we are currently interrupted
            state_snapshot = await graph.aget_state(config)
            next_steps = state_snapshot.next
            
            # If the next node is 'human_review', we have hit the interrupt point
            if "human_review" in next_steps:
                yield f"data: {json.dumps({'event': 'interrupted', 'requires_human_review': True, 'thread_id': thread_id})}\n\n"
            else:
                yield f"data: {json.dumps({'event': 'completed', 'thread_id': thread_id})}\n\n"

        except Exception as exc:
            logger.error("Error in graph execution stream: %s", exc, exc_info=True)
            yield f"data: {json.dumps({'event': 'error', 'detail': str(exc)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.get("/report/{thread_id}", response_model=ComplianceReport, summary="Get compiled compliance report")
async def get_report(thread_id: str, graph: Any = Depends(get_graph)):
    """
    Retrieve the generated ComplianceReport for a given thread_id.
    """
    config = {"configurable": {"thread_id": thread_id}}
    state_snapshot = await graph.aget_state(config)
    
    if not state_snapshot or not state_snapshot.values:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session thread not found or no state exists.",
        )
        
    report = state_snapshot.values.get("report")
    if not report:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Compliance report has not been generated yet for this session.",
        )
        
    return report


@router.post("/human-review/{thread_id}", summary="Submit human review decision and resume pipeline")
async def human_review(
    thread_id: str,
    review_req: HumanReviewRequest,
    graph: Any = Depends(get_graph),
):
    """
    Provide human approval or notes, then resume the LangGraph workflow.
    
    Returns the final updated state after graph run completes.
    """
    config = {"configurable": {"thread_id": thread_id}}
    state_snapshot = await graph.aget_state(config)
    
    if not state_snapshot or not state_snapshot.values:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session thread not found.",
        )
        
    next_steps = state_snapshot.next
    if "human_review" not in next_steps:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Session is not currently waiting for human review.",
        )

    # 1. Update the state with the human review decision.
    # We write a message to state["messages"] to document the human input.
    review_msg = f"Human Review Decision: {'Approved' if review_req.approved else 'Rejected'}. Notes: {review_req.notes}"
    await graph.aupdate_state(
        config,
        {
            "messages": [HumanMessage(content=review_msg)],
            # Clear requires_human_review to show approval has been processed
            "requires_human_review": False,
        },
        as_node="human_review",
    )
    
    # 2. Resume execution by invoking with None input
    logger.info("Resuming graph for thread %s after human review", thread_id)
    try:
        final_state = await graph.ainvoke(None, config)
    except Exception as exc:
        logger.error("Failed to resume graph: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to resume pipeline execution: {exc}",
        )
        
    # 3. Return the serialized updated state
    return _serialize_for_sse(final_state)
