FROM python:3.11-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/root/.local/bin/:$PATH"

# Install curl and build dependencies (required for some compiled python packages)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install astral-sh uv dependency manager
RUN curl -LsSf https://astral.sh/uv/install.sh | sh

# Set working directory
WORKDIR /app

# Copy dependency definition files first for caching
COPY pyproject.toml README.md ./

# Synchronize/Install dependencies (excluding the root project itself for caching)
RUN uv sync --no-install-project

# Copy application source code
COPY src/ ./src/

# Expose FastAPI port (8000) and Streamlit port (8501)
EXPOSE 8000
EXPOSE 8501

# Default command starts the FastAPI server
CMD ["uv", "run", "uvicorn", "finlaw.main:app", "--host", "0.0.0.0", "--port", "8000"]
