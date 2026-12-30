"""Simple cosine-similarity search over locally saved document embeddings."""

import logging
import os
import time
from typing import TypedDict

import numpy as np
from openai import OpenAI

from commons.embeddings import EmbeddedDocument, resolve_embedding_model
from commons.knowledge_base import DocumentMetadata
from commons.metrics import record_embedding_metrics

DEFAULT_TOP_K = 5

logger = logging.getLogger("assistant.search")


class SearchResult(TypedDict):
    """One ranked match returned by search_documents."""

    rank: int
    score: float
    id: str
    text: str
    metadata: DocumentMetadata


def resolve_top_k(top_k: int | None = None) -> int:
    """Return top_k from argument or SEARCH_TOP_K in .env."""
    if top_k is not None:
        selected_top_k = top_k
    else:
        raw_value = os.getenv("SEARCH_TOP_K", str(DEFAULT_TOP_K)).strip()
        try:
            selected_top_k = int(raw_value)
        except ValueError as exc:
            raise ValueError(
                f"Invalid SEARCH_TOP_K='{raw_value}'. Must be a positive integer."
            ) from exc

    if selected_top_k <= 0:
        raise ValueError("top_k must be greater than 0.")
    return selected_top_k


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Return cosine similarity between two equal-length vectors."""
    arr_a = np.asarray(vec_a, dtype=np.float64)
    arr_b = np.asarray(vec_b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError(
            f"Vector lengths do not match: {arr_a.size} vs {arr_b.size}."
        )

    norm_a = float(np.linalg.norm(arr_a))
    norm_b = float(np.linalg.norm(arr_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    dot_product = float(np.dot(arr_a, arr_b))
    return dot_product / (norm_a * norm_b)


def _get_result_score(result: SearchResult) -> float:
    """Helper used to sort SearchResult items by score."""
    return result["score"]


def search_documents(
    client: OpenAI,
    embedded_docs: list[EmbeddedDocument],
    query: str,
    top_k: int | None = None,
    model: str | None = None,
) -> list[SearchResult]:
    """Embed the query, score every document, and return the top_k matches."""
    cleaned_query = query.strip()
    if cleaned_query == "":
        raise ValueError("Search query cannot be empty.")

    if len(embedded_docs) == 0:
        return []

    selected_top_k = resolve_top_k(top_k)
    selected_model = resolve_embedding_model(model)

    # 1. Embed the user's search query using the same model.
    start_time = time.perf_counter()
    response = client.embeddings.create(model=selected_model, input=cleaned_query)
    query_vector = list(response.data[0].embedding)

    # 2. Score every stored document against the query vector.
    all_matches: list[SearchResult] = []
    for doc in embedded_docs:
        score = cosine_similarity(query_vector, doc["embedding"])
        match: SearchResult = {
            "rank": 0,
            "score": score,
            "id": doc["id"],
            "text": doc["text"],
            "metadata": doc["metadata"],
        }
        all_matches.append(match)

    # 3. Sort highest score first and keep only the top_k results.
    all_matches.sort(key=_get_result_score, reverse=True)
    top_results = all_matches[:selected_top_k]

    # 4. Fill in readable 1-based rank numbers.
    position = 1
    for result in top_results:
        result["rank"] = position
        position += 1

    elapsed = time.perf_counter() - start_time
    top_score = top_results[0]["score"] if len(top_results) > 0 else 0.0
    record_embedding_metrics(
        action="search",
        model=selected_model,
        count=len(top_results),
        dims=len(query_vector),
        elapsed_s=elapsed,
        top_score=top_score if len(top_results) > 0 else None,
    )
    logger.info(
        "Search done | top_k=%d | returned=%d | top_score=%.4f | %.3fs",
        selected_top_k,
        len(top_results),
        top_score,
        elapsed,
    )
    return top_results
