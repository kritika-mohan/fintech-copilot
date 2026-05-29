"""
config.py
---------
Centralised application configuration using Pydantic BaseSettings.
All values are read from environment variables (or a .env file).
"""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application-wide settings resolved from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── OpenAI ────────────────────────────────────────────────────────────────
    openai_api_key: str = Field(..., description="OpenAI API key for GPT-4o and embeddings")

    # ── LangSmith ─────────────────────────────────────────────────────────────
    langsmith_api_key: str = Field(default="", description="LangSmith API key for tracing")
    langchain_tracing_v2: str = Field(default="true", description="Enable LangSmith tracing")
    langchain_project: str = Field(
        default="finlaw-copilot", description="LangSmith project name"
    )

    # ── ChromaDB ──────────────────────────────────────────────────────────────
    chroma_path: str = Field(default="./chroma_db", description="Persistent ChromaDB directory")
    regulatory_corpus_path: str = Field(
        default="./data/regulations",
        description="Directory containing external regulatory documents",
    )

    # ── FastAPI ───────────────────────────────────────────────────────────────
    host: str = Field(default="0.0.0.0", description="FastAPI bind host")
    port: int = Field(default=8000, description="FastAPI bind port")

    # ── Streamlit ─────────────────────────────────────────────────────────────
    api_base_url: str = Field(
        default="http://localhost:8000", description="Backend API URL for Streamlit"
    )

    # ── Model names ───────────────────────────────────────────────────────────
    llm_model: str = Field(default="gpt-4o", description="OpenAI chat model")
    embedding_model: str = Field(
        default="text-embedding-3-small", description="OpenAI embedding model"
    )

    # ── Chunking parameters ───────────────────────────────────────────────────
    chunk_size: int = Field(default=800, description="Characters per chunk")
    chunk_overlap: int = Field(default=100, description="Overlap between adjacent chunks")

    # ── Risk thresholds ───────────────────────────────────────────────────────
    human_review_threshold: float = Field(
        default=0.75, description="Risk score above which human review is required"
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton Settings instance."""
    return Settings()
