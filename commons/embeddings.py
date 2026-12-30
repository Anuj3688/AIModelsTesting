"""Helpers for generating and attaching embeddings to KnowledgeDocument records."""

import logging
import os
import time
from typing import TypedDict

from openai import OpenAI

from commons.knowledge_base import DocumentMetadata, KnowledgeDocument
from commons.metrics import record_embedding_metrics

DEFAULT_BATCH_SIZE = 16

logger = logging.getLogger("assistant.embeddings")


class EmbeddedDocument(TypedDict):
    """RAG document record enriched with its embedding vector."""

    id: str
    text: str
    metadata: DocumentMetadata
    embedding: list[float]


def resolve_embedding_model(model: str | None = None) -> str:
    """Return the embedding model name from argument or OLLAMA_EMBEDDING_MODEL."""
    if model is not None:
        selected_model = model.strip()
    else:
        selected_model = os.getenv("OLLAMA_EMBEDDING_MODEL", "").strip()

    if selected_model == "":
        raise ValueError(
            "OLLAMA_EMBEDDING_MODEL is not set. Add it to .env or pass model=..."
        )
    return selected_model


def embed_documents(
    client: OpenAI,
    documents: list[KnowledgeDocument],
    model: str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[EmbeddedDocument]:
    """Generate embeddings for each document and return enriched copies."""
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0.")

    if len(documents) == 0:
        logger.warning("embed_documents called with an empty document list.")
        return []

    selected_model = resolve_embedding_model(model)
    embedded_docs: list[EmbeddedDocument] = []
    total_start = time.perf_counter()
    vector_dims = 0

    for start_index in range(0, len(documents), batch_size):
        end_index = start_index + batch_size
        batch_docs = documents[start_index:end_index]

        batch_texts: list[str] = []
        for doc in batch_docs:
            batch_texts.append(doc["text"])

        logger.debug(
            "Embedding batch | model=%s | range=%d..%d | count=%d",
            selected_model,
            start_index,
            start_index + len(batch_docs) - 1,
            len(batch_docs),
        )
        batch_start = time.perf_counter()
        response = client.embeddings.create(model=selected_model, input=batch_texts)
        batch_elapsed = time.perf_counter() - batch_start

        if len(response.data) != len(batch_docs):
            raise RuntimeError(
                f"Expected {len(batch_docs)} embeddings, got {len(response.data)}."
            )

        sorted_items = sorted(response.data, key=lambda item: item.index)
        for doc, item in zip(batch_docs, sorted_items, strict=True):
            vector = list(item.embedding)
            vector_dims = len(vector)

            metadata_copy: DocumentMetadata = {
                "source": doc["metadata"]["source"],
                "path": doc["metadata"]["path"],
                "size_bytes": doc["metadata"]["size_bytes"],
                "word_count": doc["metadata"]["word_count"],
            }
            embedded_record: EmbeddedDocument = {
                "id": doc["id"],
                "text": doc["text"],
                "metadata": metadata_copy,
                "embedding": vector,
            }
            embedded_docs.append(embedded_record)

        logger.debug(
            "Batch embedded | count=%d | dims=%d | %.3fs",
            len(batch_docs),
            vector_dims,
            batch_elapsed,
        )

    total_elapsed = time.perf_counter() - total_start
    record_embedding_metrics(
        action="embed_docs",
        model=selected_model,
        count=len(embedded_docs),
        dims=vector_dims,
        elapsed_s=total_elapsed,
    )
    logger.info(
        "Embeddings generated | docs=%d | dims=%d | model=%s | %.3fs",
        len(embedded_docs),
        vector_dims,
        selected_model,
        total_elapsed,
    )
    return embedded_docs
