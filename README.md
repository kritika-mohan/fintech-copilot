# FinLaw Compliance Co-Pilot ⚖️🤖

FinLaw Compliance Co-Pilot is a production-ready, multi-agent artificial intelligence application built with **FastAPI**, **Streamlit**, and **LangGraph**. It helps legal teams and compliance officers automate the detection, assessment, and correction of regulatory compliance risks in financial agreements and documents (PDFs and DOCXs).

---

## 🛠️ Architecture Overview

The system utilizes a structured LangGraph state pipeline to coordinate tasks across specialized agents:

```text
               +-------------------------------------------+
               |            Document Upload                |
               +-------------------------------------------+
                                     |
                                     v
                       +---------------------------+
                       |      Ingestion Agent      | (Splits text & stores in ChromaDB)
                       +---------------------------+
                                     |
                                     v
                       +---------------------------+
                       |    Risk Analyst Agent     | (Hybrid dense + sparse search &
                       +---------------------------+  GPT-4o risk flagging)
                                     |
                                     v
                       +---------------------------+
                       |     Supervisor Node       | (Calculates risk score & threshold)
                       +---------------------------+
                                     |
                                     +-----------------------+
                                     | (score > 0.75)        | (score <= 0.75)
                                     v                       v
                        +-------------------------+          |
                        |      Human Review       |          |
                        |       Interrupt         |          |
                        +-------------------------+          |
                                     |                       |
                                     +<----------------------+
                                     |
                                     v
                       +---------------------------+
                       |      Redline Agent        | (Drafts compliant rewrites using GPT-4o)
                       +---------------------------+
                                     |
                                     v
                       +---------------------------+
                       |      Reporter Agent       | (Synthesises final ComplianceReport JSON)
                       +---------------------------+
```

---

## 📦 Tech Stack

- **Backend:** Python 3.11, FastAPI, LangChain 0.3, LangGraph 0.2
- **LLM:** OpenAI GPT-4o via `langchain-openai`
- **Vector DB:** ChromaDB (Local persistent store)
- **Embeddings:** OpenAI `text-embedding-3-small`
- **Frontend:** Streamlit
- **Dependency Management:** `pyproject.toml` with `uv`
- **Deployment:** Docker & docker-compose

---

## 🚀 Setup & Local Execution

### Prerequisites
1. Install [uv](https://github.com/astral-sh/uv) (recommended Python package manager).
2. Get an [OpenAI API Key](https://platform.openai.com/).

### Configuration
Create a `.env` file from the example:
```bash
cp .env.example .env
```
Open the `.env` file and insert your `OPENAI_API_KEY`.

### Running with Docker (Recommended)
Build and run the entire stack inside Docker containers:
```bash
docker-compose up --build
```
- Streamlit UI will be available at: http://localhost:8501
- FastAPI Docs will be available at: http://localhost:8000/docs

### Running Locally without Docker
1. **Sync dependencies:**
   ```bash
   uv sync --all-extras --dev
   ```
2. **Start the FastAPI Backend:**
   ```bash
   uv run uvicorn src.finlaw.main:app --host 0.0.0.0 --port 8000 --reload
   ```
3. **Start the Streamlit Frontend:**
   ```bash
   uv run streamlit run src/finlaw/ui/app.py --server.port 8501
   ```

---

## 🧪 Testing & Linting

Run automated linting and unit tests using `uv`:
```bash
# Run Ruff lint check
uv run ruff check .

# Run all test suites
uv run pytest tests/ -v
```

---

## 📡 API Reference & Example Commands

### 1. Run Compliance Analysis
Analyze a contract document and stream the node-by-node updates as Server-Sent Events (SSE).

**Command:**
```bash
curl -X POST "http://localhost:8000/analyze" \
  -H "accept: text/event-stream" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@path/to/your/contract.pdf" \
  -F "thread_id=session_12345"
```

### 2. Fetch Completed Report
Retrieve the generated compliance report from the persistent checkpointer.

**Command:**
```bash
curl -X GET "http://localhost:8000/report/session_12345"
```

**Sample Output JSON:**
```json
{
  "document_id": "contract.pdf",
  "timestamp": "2026-05-29T15:20:00Z",
  "overall_risk_score": 0.85,
  "risk_summary": "The analyzed document has critical violations under GDPR Article 17 regarding absolute data retention clauses that deny customers the right to erasure. Additionally, wire transfer clauses fail to incorporate necessary Travel Rule originator details required by FATF Recommendation 16.",
  "flags": [
    {
      "id": "f5e93dc49c124808a3f87c95e0c5d00a",
      "clause_text": "Company retains all user financial transaction history indefinitely without customer option to delete.",
      "regulation_name": "GDPR Article 17 (Right to Erasure)",
      "risk_level": "critical",
      "confidence": 0.95,
      "explanation": "Clause allows indefinite data retention and fails to recognize the user's right to have personal data deleted upon request."
    }
  ],
  "redlines": [
    {
      "id": "r8b91dc49c324808a9f87c95e0c5d99b",
      "original_text": "Company retains all user financial transaction history indefinitely without customer option to delete.",
      "suggested_text": "Company shall retain user financial transaction history only for the duration required by applicable financial laws, after which data shall be deleted or anonymized upon customer request in compliance with GDPR Article 17.",
      "rationale": "Explicitly limits retention and introduces deletion rights upon request to resolve erasure compliance issues.",
      "regulation_reference": "GDPR Article 17",
      "risk_flag_id": "f5e93dc49c124808a3f87c95e0c5d00a"
    }
  ],
  "recommendation": "REJECT",
  "requires_human_review": true
}
```

### 3. Submit Human Review Decision
Resumes the pipeline execution from an interrupt state when the document is flagged for manual oversight.

**Command:**
```bash
curl -X POST "http://localhost:8000/human-review/session_12345" \
  -H "Content-Type: application/json" \
  -d '{"approved": true, "notes": "Approved with proposed redlines added to final draft."}'
```
