"""Loader for reading Knowledge_Base text files into RAG-ready records."""

import logging
import os
from pathlib import Path
from typing import TypedDict

DEFAULT_KNOWLEDGE_BASE_DIR = "Knowledge_Base"
DEFAULT_EXTENSIONS = (".txt", ".md")

logger = logging.getLogger("assistant.knowledge_base")


class DocumentMetadata(TypedDict):
    """Metadata describing a loaded Knowledge_Base document."""

    source: str
    path: str
    size_bytes: int
    word_count: int


class KnowledgeDocument(TypedDict):
    """Standard RAG document record with id, text, and separated metadata."""

    id: str
    text: str
    metadata: DocumentMetadata


def resolve_knowledge_base_dir(kb_dir: str | Path | None = None) -> Path:
    """Return the Knowledge_Base directory path from argument or env."""
    if kb_dir is not None:
        raw_path: str | Path = kb_dir
    else:
        raw_path = os.getenv("KNOWLEDGE_BASE_DIR", DEFAULT_KNOWLEDGE_BASE_DIR)

    path = Path(raw_path)
    if not path.exists():
        raise FileNotFoundError(f"Knowledge base directory not found: {path}")
    if not path.is_dir():
        raise NotADirectoryError(f"Knowledge base path is not a directory: {path}")
    return path


def load_knowledge_base(
    kb_dir: str | Path | None = None,
    extensions: tuple[str, ...] = DEFAULT_EXTENSIONS,
) -> list[KnowledgeDocument]:
    """Read supported files into a list of {id, text, metadata} records."""
    directory = resolve_knowledge_base_dir(kb_dir)

    allowed_extensions: set[str] = set()
    for ext in extensions:
        allowed_extensions.add(ext.lower())

    documents: list[KnowledgeDocument] = []
    total_words = 0

    all_entries = sorted(directory.iterdir())
    for file_path in all_entries:
        if not file_path.is_file():
            continue

        file_extension = file_path.suffix.lower()
        if file_extension not in allowed_extensions:
            continue

        try:
            with open(file_path, encoding="utf-8") as file_handle:
                raw_text = file_handle.read()
        except (OSError, UnicodeDecodeError) as exc:
            logger.error("Failed to read %s | %s", file_path, exc)
            continue

        text = raw_text.strip()
        if text == "":
            logger.warning("Skipping empty knowledge base file: %s", file_path.name)
            continue

        file_stats = file_path.stat()
        size_bytes = file_stats.st_size
        words = text.split()
        word_count = len(words)
        total_words += word_count

        metadata: DocumentMetadata = {
            "source": file_path.name,
            "path": str(file_path),
            "size_bytes": size_bytes,
            "word_count": word_count,
        }
        document: KnowledgeDocument = {
            "id": file_path.stem,
            "text": text,
            "metadata": metadata,
        }
        documents.append(document)
        logger.debug(
            "Loaded %s | bytes=%d | words=%d",
            file_path.name,
            size_bytes,
            word_count,
        )

    logger.info(
        "Knowledge base loaded | docs=%d | words=%d | dir=%s",
        len(documents),
        total_words,
        directory,
    )
    return documents
