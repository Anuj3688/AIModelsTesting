"""Simple word-based document chunking with overlap for better RAG search."""

import logging
import os

from commons.knowledge_base import DocumentMetadata, KnowledgeDocument

DEFAULT_CHUNK_SIZE = 120
DEFAULT_CHUNK_OVERLAP = 25

logger = logging.getLogger("assistant.chunking")


def resolve_chunk_settings(
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> tuple[int, int]:
    """Return (chunk_size, overlap) in words from args or .env."""
    if chunk_size is not None:
        size = chunk_size
    else:
        size = int(os.getenv("CHUNK_SIZE", str(DEFAULT_CHUNK_SIZE)).strip())

    if overlap is not None:
        step_overlap = overlap
    else:
        step_overlap = int(
            os.getenv("CHUNK_OVERLAP", str(DEFAULT_CHUNK_OVERLAP)).strip()
        )

    if size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if step_overlap < 0:
        raise ValueError("overlap cannot be negative.")
    if step_overlap >= size:
        raise ValueError("overlap must be smaller than chunk_size.")

    return size, step_overlap


def _split_into_word_chunks(
    text: str,
    chunk_size: int,
    overlap: int,
) -> list[str]:
    """Split text into overlapping chunks of up to chunk_size words."""
    words = text.split()
    if len(words) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words)
        chunks.append(chunk_text)

        if end >= len(words):
            break
        start = end - overlap

    return chunks


def _get_title_prefix(text: str) -> str:
    """Return the first non-empty line of a document to keep policy context."""
    lines = text.splitlines()
    for line in lines:
        cleaned = line.strip()
        if cleaned != "":
            return cleaned
    return ""


def chunk_documents(
    documents: list[KnowledgeDocument],
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[KnowledgeDocument]:
    """Split each document into smaller overlapping KnowledgeDocument chunks."""
    size, step_overlap = resolve_chunk_settings(chunk_size, overlap)
    chunked_docs: list[KnowledgeDocument] = []

    for doc in documents:
        title = _get_title_prefix(doc["text"])
        raw_chunks = _split_into_word_chunks(doc["text"], size, step_overlap)

        chunk_index = 0
        for raw_chunk in raw_chunks:
            # Add the document title so each chunk stays tied to its policy.
            if title != "" and not raw_chunk.startswith(title):
                chunk_text = f"{title}\n{raw_chunk}"
            else:
                chunk_text = raw_chunk

            chunk_words = chunk_text.split()
            metadata: DocumentMetadata = {
                "source": doc["metadata"]["source"],
                "path": doc["metadata"]["path"],
                "size_bytes": len(chunk_text.encode("utf-8")),
                "word_count": len(chunk_words),
            }
            chunk_doc: KnowledgeDocument = {
                "id": f"{doc['id']}::chunk_{chunk_index}",
                "text": chunk_text,
                "metadata": metadata,
            }
            chunked_docs.append(chunk_doc)
            chunk_index += 1

    logger.info(
        "Chunked documents | input_docs=%d | output_chunks=%d | "
        "chunk_size=%d | overlap=%d",
        len(documents),
        len(chunked_docs),
        size,
        step_overlap,
    )
    return chunked_docs
