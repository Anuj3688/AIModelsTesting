"""Interactive CLI script to compare two strings using cosine similarity."""

import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from commons.client import create_client  # noqa: E402
from commons.config import EXIT_COMMANDS  # noqa: E402
from commons.logging_utils import configure_logging  # noqa: E402


def resolve_embedding_model() -> str:
    """Return OLLAMA_EMBEDDING_MODEL from env, or prompt if unset."""
    model = os.getenv("OLLAMA_EMBEDDING_MODEL", "").strip()
    if model:
        return model

    entered = input("Embedding model name (e.g. nomic-embed-text:latest): ").strip()
    if not entered:
        raise ValueError(
            "No embedding model provided. Set OLLAMA_EMBEDDING_MODEL in .env."
        )
    return entered


def compute_cosine_similarity(
    vec_a: list[float],
    vec_b: list[float],
) -> tuple[float, float, float, float]:
    """Return (similarity, dot_product, norm_a, norm_b) using NumPy."""
    arr_a = np.asarray(vec_a, dtype=np.float64)
    arr_b = np.asarray(vec_b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError(
            f"Vector lengths do not match: {arr_a.size} vs {arr_b.size}."
        )
    dot_product = float(np.dot(arr_a, arr_b))
    norm_a = float(np.linalg.norm(arr_a))
    norm_b = float(np.linalg.norm(arr_b))
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("Cannot compute cosine similarity for a zero vector.")
    similarity = dot_product / (norm_a * norm_b)
    return similarity, dot_product, norm_a, norm_b


def interpret_score(score: float) -> str:
    """Return a plain-English label for a cosine similarity score."""
    if score >= 0.80:
        return "Very similar meaning"
    if score >= 0.50:
        return "Moderately similar"
    if score >= 0.20:
        return "Loosely related"
    if score >= 0.0:
        return "Unrelated / very different"
    return "Opposite direction"


def compare_texts(
    logger: logging.Logger,
    client: OpenAI,
    model: str,
    text_a: str,
    text_b: str,
) -> None:
    """Embed two strings, compute cosine similarity, and print the breakdown."""
    start = time.perf_counter()
    response = client.embeddings.create(model=model, input=[text_a, text_b])
    elapsed = time.perf_counter() - start

    vec_a = response.data[0].embedding
    vec_b = response.data[1].embedding
    similarity, dot_product, norm_a, norm_b = compute_cosine_similarity(vec_a, vec_b)
    label = interpret_score(similarity)

    logger.info(
        "Cosine | model=%s | dims=%d | score=%.4f | %.3fs",
        model,
        len(vec_a),
        similarity,
        elapsed,
    )

    print(f"\nModel: {model} | Dims: {len(vec_a)} | Latency: {elapsed:.3f}s")
    print(f"Dot product (A . B): {dot_product:.4f}")
    print(f"Magnitude |A|: {norm_a:.4f} | Magnitude |B|: {norm_b:.4f}")
    print(f"Cosine similarity: {similarity:.4f} ({label})")


def main() -> None:
    """Run the interactive two-string cosine similarity loop."""
    load_dotenv(PROJECT_ROOT / ".env")
    logger = configure_logging()

    try:
        client, _ = create_client()
        model = resolve_embedding_model()
        logger.info("Cosine similarity session started | model=%s", model)

        while True:
            text_a = input("\nString 1: ")
            if text_a.strip().lower() in EXIT_COMMANDS:
                logger.info("Cosine similarity session ended by user.")
                break
            text_b = input("String 2: ")
            if text_b.strip().lower() in EXIT_COMMANDS:
                logger.info("Cosine similarity session ended by user.")
                break
            if not text_a.strip() or not text_b.strip():
                print("Please enter non-empty strings for both inputs.")
                continue

            try:
                compare_texts(logger, client, model, text_a, text_b)
            except Exception as exc:
                logger.error("Cosine comparison failed | model=%s | %s", model, exc)
                print(f"Error comparing strings: {exc}")
    except (KeyboardInterrupt, EOFError):
        logger.info("Cosine similarity session interrupted by user.")
        print("\nExiting gracefully. Bye!\n\nOperation Interrupted by you")
    finally:
        logging.shutdown()


if __name__ == "__main__":
    main()
