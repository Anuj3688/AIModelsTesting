"""Simple JSON persistence helpers for Knowledge_Base docs and embeddings."""

import json
import logging
import os
from pathlib import Path
from typing import cast

from commons.embeddings import EmbeddedDocument
from commons.knowledge_base import KnowledgeDocument

DEFAULT_DOCUMENTS_FILE = "data/documents.json"
DEFAULT_EMBEDDINGS_FILE = "data/embeddings.json"

logger = logging.getLogger("assistant.vector_store")


def resolve_documents_path(file_path: str | Path | None = None) -> Path:
    """Return the documents JSON path from argument or DOCUMENTS_FILE env var."""
    if file_path is not None:
        return Path(file_path)
    raw_path = os.getenv("DOCUMENTS_FILE", DEFAULT_DOCUMENTS_FILE)
    return Path(raw_path)


def resolve_embeddings_path(file_path: str | Path | None = None) -> Path:
    """Return the embeddings JSON path from argument or EMBEDDINGS_FILE env var."""
    if file_path is not None:
        return Path(file_path)
    raw_path = os.getenv("EMBEDDINGS_FILE", DEFAULT_EMBEDDINGS_FILE)
    return Path(raw_path)


def save_documents(
    documents: list[KnowledgeDocument],
    file_path: str | Path | None = None,
) -> Path:
    """Write loaded knowledge base documents to a JSON file."""
    target_path = resolve_documents_path(file_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    with open(target_path, mode="w", encoding="utf-8") as file_handle:
        json.dump(documents, file_handle, indent=2, ensure_ascii=False)

    logger.info("Saved documents | count=%d | path=%s", len(documents), target_path)
    return target_path


def load_documents(file_path: str | Path | None = None) -> list[KnowledgeDocument]:
    """Read previously saved knowledge base documents from a JSON file."""
    target_path = resolve_documents_path(file_path)
    if not target_path.exists():
        raise FileNotFoundError(
            f"Documents file not found: {target_path}. "
            "Run build_knowledge_base.py first."
        )

    with open(target_path, encoding="utf-8") as file_handle:
        raw_data = json.load(file_handle)

    if not isinstance(raw_data, list):
        raise TypeError(f"Expected a JSON list in {target_path}.")

    documents = cast(list[KnowledgeDocument], raw_data)
    logger.info("Loaded documents | count=%d | path=%s", len(documents), target_path)
    return documents


def save_embeddings(
    embedded_docs: list[EmbeddedDocument],
    file_path: str | Path | None = None,
) -> Path:
    """Write embedded documents and vectors to a JSON file."""
    target_path = resolve_embeddings_path(file_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    with open(target_path, mode="w", encoding="utf-8") as file_handle:
        json.dump(embedded_docs, file_handle, ensure_ascii=False)

    logger.info(
        "Saved embeddings | count=%d | path=%s",
        len(embedded_docs),
        target_path,
    )
    return target_path


def load_embeddings(file_path: str | Path | None = None) -> list[EmbeddedDocument]:
    """Read previously saved embedded documents from a JSON file."""
    target_path = resolve_embeddings_path(file_path)
    if not target_path.exists():
        raise FileNotFoundError(
            f"Embeddings file not found: {target_path}. Run build_embeddings.py first."
        )

    with open(target_path, encoding="utf-8") as file_handle:
        raw_data = json.load(file_handle)

    if not isinstance(raw_data, list):
        raise TypeError(f"Expected a JSON list in {target_path}.")

    embedded_docs = cast(list[EmbeddedDocument], raw_data)
    logger.info(
        "Loaded embeddings | count=%d | path=%s",
        len(embedded_docs),
        target_path,
    )
    return embedded_docs
