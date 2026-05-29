"""
test_retrieval.py
--------------
Unit tests for the chunking and retrieval modules.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from finlaw.retrieval.chunker import chunk_text, chunk_text_with_metadata


def test_chunk_text():
    """
    Test that chunk_text correctly splits text into parts.
    """
    sample_text = (
        "This is paragraph one containing a lot of information. " * 15
        + "\n\n"
        + "This is paragraph two, which adds more details and context." * 15
    )
    
    chunks = chunk_text(sample_text)
    
    # Assert we got some chunked results
    assert isinstance(chunks, list)
    assert len(chunks) >= 2
    
    # Assert every chunk is below or equal to the size limits (with some leeway)
    for c in chunks:
        assert len(c) <= 900  # chunk_size is 800 + overlap 100


def test_chunk_text_with_metadata():
    """
    Test that chunk_text_with_metadata returns dictionaries with the expected keys.
    """
    sample_text = "Standard legal clause. " * 30
    source_name = "test_contract.pdf"
    
    chunk_dicts = chunk_text_with_metadata(sample_text, source=source_name)
    
    assert len(chunk_dicts) > 0
    for idx, c in enumerate(chunk_dicts):
        assert c["source"] == source_name
        assert c["chunk_index"] == idx
        assert c["char_count"] == len(c["content"])
        assert isinstance(c["content"], str)
