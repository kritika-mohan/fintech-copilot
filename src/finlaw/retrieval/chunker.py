"""
chunker.py
----------
Semantic text chunking utilities using LangChain's RecursiveCharacterTextSplitter.
Splits raw document text into overlapping chunks suitable for embedding and retrieval.
"""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from finlaw.config import get_settings


def build_splitter() -> RecursiveCharacterTextSplitter:
    """
    Build and return a RecursiveCharacterTextSplitter configured from app settings.

    The splitter tries to break text at paragraph, sentence, and word boundaries
    in that order, falling back to character-level splitting as a last resort.
    """
    settings = get_settings()
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,       # max characters per chunk (800)
        chunk_overlap=settings.chunk_overlap, # overlap to preserve context (100)
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )


def chunk_text(text: str) -> list[str]:
    """
    Split *text* into overlapping chunks.

    Parameters
    ----------
    text : str
        Raw document text (already extracted from PDF/DOCX).

    Returns
    -------
    list[str]
        Ordered list of text chunk strings.
    """
    splitter = build_splitter()
    docs = splitter.create_documents([text])
    return [doc.page_content for doc in docs]


def chunk_text_with_metadata(
    text: str,
    source: str = "unknown",
) -> list[dict]:
    """
    Split *text* and attach metadata to each chunk.

    Parameters
    ----------
    text : str
        Raw document text.
    source : str
        Identifier for the source document (file name or document ID).

    Returns
    -------
    list[dict]
        List of dicts with keys: ``content``, ``source``, ``chunk_index``, ``char_count``.
    """
    chunks = chunk_text(text)
    return [
        {
            "content": chunk,
            "source": source,
            "chunk_index": idx,
            "char_count": len(chunk),
        }
        for idx, chunk in enumerate(chunks)
    ]
