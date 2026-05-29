"""
hybrid.py
---------
Hybrid retrieval combining dense ChromaDB search (weight=0.6) with
sparse BM25 keyword search (weight=0.4) using LangChain's EnsembleRetriever.

Dense retrieval captures semantic similarity; BM25 captures exact keyword
matches that the embedding model might miss (e.g. regulation code numbers).
"""

from __future__ import annotations

import logging

from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from finlaw.retrieval.vectorstore import get_retriever, get_vectorstore

logger = logging.getLogger(__name__)


def build_hybrid_retriever(
    collection_name: str = "regulations",
    k: int = 4,
    dense_weight: float = 0.6,
    sparse_weight: float = 0.4,
) -> EnsembleRetriever:
    """
    Build an EnsembleRetriever that combines ChromaDB (dense) and BM25 (sparse).

    The ensemble uses Reciprocal Rank Fusion to merge results from both retrievers
    before applying the specified weights.

    Parameters
    ----------
    collection_name : str
        Chroma collection to use for dense retrieval.
    k : int
        Number of top results each retriever fetches before fusion.
    dense_weight : float
        Weight assigned to the ChromaDB dense retriever (default 0.6).
    sparse_weight : float
        Weight assigned to the BM25 sparse retriever (default 0.4).

    Returns
    -------
    EnsembleRetriever
        The combined retriever ready for `.invoke()` calls.
    """
    # ── Dense retriever: ChromaDB embedding similarity ─────────────────────
    dense_retriever = get_retriever(collection_name=collection_name, k=k)

    # ── Sparse retriever: BM25 over all stored documents ──────────────────
    # We pull all documents from the collection to build the BM25 index.
    store = get_vectorstore(collection_name)
    all_docs: list[Document] = store.get()  # type: ignore[attr-defined]

    if not all_docs:
        logger.warning(
            "Collection '%s' is empty — BM25Retriever will return no results. "
            "Seed the regulatory corpus first.",
            collection_name,
        )
        # Return dense-only retriever when BM25 has nothing to index
        return dense_retriever  # type: ignore[return-value]

    # Build BM25 index from the raw Document objects
    bm25_retriever = BM25Retriever.from_documents(all_docs, k=k)

    # ── EnsembleRetriever: weighted fusion of dense + sparse ───────────────
    # LangGraph-note: EnsembleRetriever is stateless and thread-safe.
    ensemble = EnsembleRetriever(
        retrievers=[dense_retriever, bm25_retriever],
        weights=[dense_weight, sparse_weight],  # 0.6 dense + 0.4 sparse = 1.0
    )
    logger.info(
        "Built hybrid retriever for '%s' (dense=%.1f, sparse=%.1f)",
        collection_name,
        dense_weight,
        sparse_weight,
    )
    return ensemble


def hybrid_search(
    query: str,
    collection_name: str = "regulations",
    k: int = 4,
) -> list[Document]:
    """
    Convenience function: build a hybrid retriever and immediately invoke it.

    Parameters
    ----------
    query : str
        The search query.
    collection_name : str
        Chroma collection to search.
    k : int
        Number of results to retrieve per sub-retriever.

    Returns
    -------
    list[Document]
        Fused and ranked list of relevant documents.
    """
    retriever = build_hybrid_retriever(collection_name=collection_name, k=k)
    return retriever.invoke(query)
