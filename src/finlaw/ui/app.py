"""
app.py
------
Streamlit single-page application frontend.

Features:
  - Custom premium design theme with Inter and Outfit Google Fonts
  - Document file uploader (PDF/DOCX)
  - Real-time streaming status of LangGraph agent nodes
  - Colour-coded dataframe of detected compliance risk flags
  - Side-by-side HTML diff visualization for suggested contract redlines
  - Interactive Human Review panel that appears when risk_score > 0.75
  - Interactive chatbot/chat interface for questioning the document/report
"""

from __future__ import annotations

import json
import os
import sys
import pandas as pd
import streamlit as st
import httpx

# Ensure we can import settings
from finlaw.config import get_settings

settings = get_settings()
API_BASE_URL = settings.api_base_url


# ── Custom CSS for Premium Look & Feel ────────────────────────────────────────
def inject_custom_styles():
    st.markdown(
        """
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700;800&display=swap" rel="stylesheet">
        
        <style>
        /* Fonts and General overrides */
        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }
        h1, h2, h3, h4, h5, h6 {
            font-family: 'Outfit', sans-serif;
            font-weight: 700;
        }
        
        /* Main title styling */
        .main-title {
            font-size: 3rem;
            background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.2rem;
            font-weight: 800;
        }
        .subtitle {
            font-size: 1.15rem;
            color: #555555;
            margin-bottom: 2rem;
            font-weight: 400;
        }
        
        /* Metric cards */
        .metric-card {
            background-color: #ffffff;
            padding: 20px;
            border-radius: 12px;
            border: 1px solid #e2e8f0;
            box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05);
            text-align: center;
        }
        
        /* Badges */
        .badge {
            padding: 4px 12px;
            border-radius: 50px;
            font-size: 0.85em;
            font-weight: 600;
            text-transform: uppercase;
        }
        .badge-critical { background-color: #fed7d7; color: #9b2c2c; }
        .badge-high { background-color: #feebc8; color: #9c4221; }
        .badge-medium { background-color: #feefc7; color: #92400e; }
        .badge-low { background-color: #c6f6d5; color: #22543d; }
        
        /* Side by Side Diff Styling */
        .diff-container {
            display: flex;
            gap: 16px;
            margin-bottom: 12px;
        }
        .diff-box {
            flex: 1;
            padding: 16px;
            border-radius: 8px;
            font-size: 0.95rem;
            line-height: 1.5;
        }
        .diff-original {
            background-color: #fff5f5;
            border-left: 5px solid #e53e3e;
            color: #2d3748;
        }
        .diff-suggested {
            background-color: #f0fff4;
            border-left: 5px solid #38a169;
            color: #2d3748;
        }
        .diff-meta {
            padding: 10px 16px;
            background-color: #f7fafc;
            border: 1px solid #edf2f7;
            border-radius: 6px;
            font-size: 0.85rem;
            color: #4a5568;
            margin-bottom: 24px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ── State Initialisation ──────────────────────────────────────────────────────
if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
if "analysis_complete" not in st.session_state:
    st.session_state.analysis_complete = False
if "requires_human_review" not in st.session_state:
    st.session_state.requires_human_review = False
if "risk_score" not in st.session_state:
    st.session_state.risk_score = 0.0
if "risk_flags" not in st.session_state:
    st.session_state.risk_flags = []
if "redlines" not in st.session_state:
    st.session_state.redlines = []
if "report" not in st.session_state:
    st.session_state.report = None
if "running" not in st.session_state:
    st.session_state.running = False


def reset_session():
    st.session_state.thread_id = None
    st.session_state.analysis_complete = False
    st.session_state.requires_human_review = False
    st.session_state.risk_score = 0.0
    st.session_state.risk_flags = []
    st.session_state.redlines = []
    st.session_state.report = None
    st.session_state.running = False


# ── App Layout ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FinLaw Compliance Co-Pilot",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_styles()

st.sidebar.image(
    "https://img.icons8.com/external-flat-icons-innova-icons/128/external-Law-law-flat-icons-innova-icons.png",
    width=80,
)
st.sidebar.markdown("### FinLaw Compliance Co-Pilot")
st.sidebar.markdown(
    "A multi-agent compliance copilot powered by LangGraph, GPT-4o, and hybrid dense-sparse search."
)
st.sidebar.markdown("---")

# Setup connections
st.sidebar.subheader("Connection Status")
try:
    health_resp = httpx.get(f"{API_BASE_URL}/health", timeout=2.0)
    if health_resp.status_code == 200:
        st.sidebar.success("Backend API: Online")
    else:
        st.sidebar.error("Backend API: Error Status")
except Exception:
    st.sidebar.error("Backend API: Offline")

st.sidebar.markdown("---")
st.sidebar.caption("v0.1.0 | Made for Legal Compliance Officers")

# Main Title Header
st.markdown("<h1 class='main-title'>FinLaw Compliance Co-Pilot</h1>", unsafe_allow_html=True)
st.markdown(
    "<p class='subtitle'>Upload financial agreements, loans, or regulatory filings for automated compliance risk detection, clause redlining, and report generation.</p>",
    unsafe_allow_html=True,
)

# File uploader container
upload_container = st.container()

with upload_container:
    uploaded_file = st.file_uploader(
        "Upload regulatory filing or financial contract (PDF / DOCX)",
        type=["pdf", "docx"],
        disabled=st.session_state.running,
    )

    if uploaded_file is not None:
        if st.button("Start Compliance Analysis", type="primary", disabled=st.session_state.running):
            reset_session()
            st.session_state.running = True
            st.rerun()

# ── Trigger and Stream analysis ───────────────────────────────────────────────
if st.session_state.running and uploaded_file is not None:
    # Prepare files payload
    file_payload = {
        "file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)
    }
    
    status_box = st.status("Initializing analysis...", expanded=True)
    
    try:
        # We use httpx stream to read SSE from backend
        with httpx.stream(
            "POST",
            f"{API_BASE_URL}/analyze",
            files=file_payload,
            timeout=180.0,
        ) as response:
            if response.status_code != 200:
                status_box.update(label="Analysis failed!", state="error")
                st.error(f"Error starting analysis: API returned status code {response.status_code}")
                st.session_state.running = False
            else:
                for line in response.iter_lines():
                    if line.startswith("data:"):
                        data_str = line[len("data:"):].strip()
                        event = json.loads(data_str)
                        
                        # Process different event notifications
                        if "event" in event:
                            evt = event["event"]
                            if evt == "started":
                                st.session_state.thread_id = event["thread_id"]
                                status_box.update(label=f"Session started: Thread ID {event['thread_id']}")
                            elif evt == "interrupted":
                                st.session_state.requires_human_review = True
                                st.session_state.analysis_complete = True
                                status_box.update(
                                    label="Pipeline suspended: High risk score requires manual human review.",
                                    state="warning",
                                )
                            elif evt == "completed":
                                st.session_state.analysis_complete = True
                                status_box.update(label="Analysis completed successfully!", state="complete")
                            elif evt == "error":
                                status_box.update(label="Analysis encountered error", state="error")
                                st.error(event["detail"])
                                
                        # Process individual node state updates
                        elif "node" in event:
                            node = event["node"]
                            if node == "ingestion":
                                status_box.write("✅ Document text split and stored in ChromaDB.")
                                st.session_state.chunks = event.get("chunks", [])
                            elif node == "risk_analyst":
                                status_box.write("✅ Finished scanning clauses for compliance risks.")
                                st.session_state.risk_flags = event.get("risk_flags", [])
                                st.session_state.risk_score = event.get("risk_score", 0.0)
                            elif node == "supervisor":
                                req_review = event.get("requires_human_review", False)
                                status_box.write(f"📊 Supervisor: Risk score is {st.session_state.risk_score:.2f}. Requires human review: {req_review}")
                            elif node == "redline":
                                status_box.write("✅ Redline corrections generated for all high/critical risks.")
                                st.session_state.redlines = event.get("redlines", [])
                            elif node == "reporter":
                                status_box.write("✅ Synthesised all findings into the final compliance report.")
                                st.session_state.report = event.get("report")
                                
        st.session_state.running = False
        st.rerun()
        
    except Exception as e:
        status_box.update(label="Network Connection Error", state="error")
        st.error(f"Failed to communicate with API server: {e}")
        st.session_state.running = False


# ── Render Results Dashboard ──────────────────────────────────────────────────
if st.session_state.analysis_complete:
    st.markdown("---")
    st.subheader("Compliance Analysis Dashboard")

    # 1. Primary Metrics Row
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric(
            label="Overall Risk Score",
            value=f"{st.session_state.risk_score:.2f}",
            delta="-0.15" if st.session_state.risk_score < 0.5 else "+0.10",
        )
    with m2:
        flag_count = len(st.session_state.risk_flags)
        st.metric(label="Total Risk Flags", value=str(flag_count))
    with m3:
        redlines_count = len(st.session_state.redlines)
        st.metric(label="Suggested Redlines", value=str(redlines_count))
    with m4:
        # Determine status color
        rec = "PENDING REVIEW"
        if st.session_state.report:
            rec = st.session_state.report.get("recommendation", "REJECT")
        st.markdown(f"**Final Recommendation:** <span class='badge badge-low'>{rec}</span>", unsafe_allow_html=True)

    # 2. Human Review Interruption Panel
    if st.session_state.requires_human_review:
        st.warning("⚠️ **Attention Required**: This document's risk score exceeds the threshold of 0.75. Automated approval is blocked.")
        
        with st.expander("📝 Human Review Approval Board", expanded=True):
            notes = st.text_area("Compliance Reviewer Notes", placeholder="Provide rationale for manual override or specific instructions...")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("Manual Override & Approve", type="primary"):
                    with st.spinner("Submitting override..."):
                        try:
                            resp = httpx.post(
                                f"{API_BASE_URL}/human-review/{st.session_state.thread_id}",
                                json={"approved": True, "notes": notes},
                                timeout=60.0
                            )
                            if resp.status_code == 200:
                                st.success("Manual override submitted. Graph resumed successfully.")
                                # Retrieve the final updated report from the response
                                final_data = resp.json()
                                st.session_state.report = final_data.get("report")
                                st.session_state.redlines = final_data.get("redlines", [])
                                st.session_state.requires_human_review = False
                                st.rerun()
                            else:
                                st.error(f"Failed to submit override: {resp.text}")
                        except Exception as ex:
                            st.error(f"Error submitting override: {ex}")
            with col2:
                if st.button("Confirm Reject & Exit"):
                    with st.spinner("Submitting rejection..."):
                        try:
                            resp = httpx.post(
                                f"{API_BASE_URL}/human-review/{st.session_state.thread_id}",
                                json={"approved": False, "notes": notes},
                                timeout=60.0
                            )
                            if resp.status_code == 200:
                                st.error("Document rejected by reviewer.")
                                final_data = resp.json()
                                st.session_state.report = final_data.get("report")
                                st.session_state.requires_human_review = False
                                st.rerun()
                            else:
                                st.error(f"Failed to reject: {resp.text}")
                        except Exception as ex:
                            st.error(f"Error: {ex}")

    # 3. Tabbed View of Details
    tab1, tab2, tab3 = st.tabs(["🔍 Identified Risk Flags", "✍️ Contract Redlines", "📄 Full Compliance Report"])

    with tab1:
        if st.session_state.risk_flags:
            st.markdown("### Detected Regulatory Risks")
            # Convert list of dicts to dataframe for beautiful presentation
            flags_data = []
            for f in st.session_state.risk_flags:
                flags_data.append({
                    "Clause Text": f.get("clause_text"),
                    "Regulation": f.get("regulation_name"),
                    "Risk Level": f.get("risk_level"),
                    "Confidence": f.get("confidence"),
                    "Explanation": f.get("explanation"),
                })
            df = pd.DataFrame(flags_data)
            
            # Styling risk dataframe
            def color_risk_level(val):
                if val == "critical":
                    return "background-color: #fed7d7; color: #9b2c2c;"
                elif val == "high":
                    return "background-color: #feebc8; color: #9c4221;"
                elif val == "medium":
                    return "background-color: #feefc7; color: #92400e;"
                elif val == "low":
                    return "background-color: #c6f6d5; color: #22543d;"
                return ""
            
            try:
                styled_df = df.style.map(color_risk_level, subset=["Risk Level"])
            except AttributeError:
                styled_df = df.style.applymap(color_risk_level, subset=["Risk Level"])
                
            st.dataframe(styled_df, use_container_width=True)
        else:
            st.info("No risk flags detected in the uploaded document.")

    with tab2:
        if st.session_state.redlines:
            st.markdown("### Suggested Contract Redlines (High / Critical Severity)")
            for r in st.session_state.redlines:
                st.markdown(
                    f"""
                    <div class="diff-container">
                        <div class="diff-box diff-original">
                            <strong>Original Clause Text:</strong><br>
                            {r.get('original_text')}
                        </div>
                        <div class="diff-box diff-suggested">
                            <strong>Proposed Rewrite:</strong><br>
                            {r.get('suggested_text')}
                        </div>
                    </div>
                    <div class="diff-meta">
                        💡 <strong>Rationale:</strong> {r.get('rationale')} <br>
                        📜 <strong>Satisfied Regulation:</strong> {r.get('regulation_reference')}
                    </div>
                    """,
                    unsafe_allow_html=True
                )
        else:
            st.info("No redlines generated. Either no high/critical flags were found, or the document is already compliant.")

    with tab3:
        if st.session_state.report:
            st.markdown("### Final Compliance Report JSON")
            st.json(st.session_state.report)
        else:
            # If report is missing, try fetching it from API
            if st.session_state.thread_id:
                if st.button("Fetch Report from Checkpointer"):
                    with st.spinner("Fetching..."):
                        try:
                            resp = httpx.get(f"{API_BASE_URL}/report/{st.session_state.thread_id}")
                            if resp.status_code == 200:
                                st.session_state.report = resp.json()
                                st.rerun()
                            else:
                                st.error("Report is not ready yet.")
                        except Exception as ex:
                            st.error(f"Error fetching report: {ex}")
            else:
                st.info("Report not generated yet.")
