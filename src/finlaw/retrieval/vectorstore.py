"""
vectorstore.py
--------------
ChromaDB wrapper providing upsert and similarity-search operations.

Two named collections are used:
  - "documents"    : chunks from uploaded contracts (written by the Ingestion agent)
  - "regulations"  : pre-seeded regulatory corpus (GDPR, RBI, SEBI, Basel III, FATF)

The collection is persisted to disk at CHROMA_PATH so data survives restarts.
"""

from __future__ import annotations

import logging

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from finlaw.config import get_settings

logger = logging.getLogger(__name__)

# Module-level cache so we don't reinitialise embeddings on every call
_embeddings: OpenAIEmbeddings | None = None
_stores: dict[str, Chroma] = {}


def _get_embeddings() -> OpenAIEmbeddings:
    """Lazily initialise and cache the OpenAI embedding model."""
    global _embeddings
    if _embeddings is None:
        settings = get_settings()
        _embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,  # text-embedding-3-small
            openai_api_key=settings.openai_api_key,
        )
    return _embeddings


def get_vectorstore(collection_name: str = "documents") -> Chroma:
    """
    Return (or create) a persistent ChromaDB collection.

    Parameters
    ----------
    collection_name : str
        Name of the Chroma collection. Use "documents" for uploaded contracts
        and "regulations" for the regulatory corpus.
    """
    global _stores
    if collection_name not in _stores:
        settings = get_settings()
        _stores[collection_name] = Chroma(
            collection_name=collection_name,
            embedding_function=_get_embeddings(),
            persist_directory=settings.chroma_path,  # persists to ./chroma_db
        )
        logger.info("Opened ChromaDB collection '%s' at %s", collection_name, settings.chroma_path)
    return _stores[collection_name]


def upsert_chunks(
    chunks: list[dict],
    collection_name: str = "documents",
) -> None:
    """
    Upsert a list of chunk dicts into the specified Chroma collection.

    Parameters
    ----------
    chunks : list[dict]
        Each dict must have keys: ``content``, ``source``, ``chunk_index``, ``char_count``.
    collection_name : str
        Target collection name.
    """
    store = get_vectorstore(collection_name)
    documents = [
        Document(
            page_content=c["content"],
            metadata={
                "source": c["source"],
                "chunk_index": c["chunk_index"],
                "char_count": c["char_count"],
            },
        )
        for c in chunks
    ]
    ids = [f"{c['source']}_chunk_{c['chunk_index']}" for c in chunks]
    store.add_documents(documents, ids=ids)
    logger.info(
        "Upserted %d chunks into collection '%s'", len(documents), collection_name
    )


def similarity_search(
    query: str,
    collection_name: str = "regulations",
    k: int = 4,
) -> list[Document]:
    """
    Run a dense similarity search against *collection_name*.

    Parameters
    ----------
    query : str
        The query text to embed and search with.
    collection_name : str
        Which Chroma collection to search.
    k : int
        Number of results to return.

    Returns
    -------
    list[Document]
        The *k* most similar documents.
    """
    store = get_vectorstore(collection_name)
    return store.similarity_search(query, k=k)


def get_retriever(collection_name: str = "regulations", k: int = 4):
    """Return a LangChain VectorStoreRetriever for use in EnsembleRetriever."""
    store = get_vectorstore(collection_name)
    return store.as_retriever(search_kwargs={"k": k})
