"""Interactive CLI script to test Ollama embedding models."""

import logging
import os
import sys
import time
from pathlib import Path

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

    entered = input("Embedding model name (e.g. nomic-embed-text): ").strip()
    if not entered:
        raise ValueError(
            "No embedding model provided. Set OLLAMA_EMBEDDING_MODEL in .env."
        )
    return entered


def generate_embedding(
    logger: logging.Logger,
    client: OpenAI,
    model: str,
    text: str,
) -> None:
    """Create and print an embedding vector along with dimension and latency."""
    start = time.perf_counter()
    response = client.embeddings.create(model=model, input=text)
    elapsed = time.perf_counter() - start

    vector = response.data[0].embedding
    usage = response.usage
    prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
    token_info = (
        f" | prompt_tokens={prompt_tokens}" if prompt_tokens is not None else ""
    )

    logger.info(
        "Embedding | model=%s | dims=%d | %.3fs%s",
        model,
        len(vector),
        elapsed,
        token_info,
    )

    print(f"\nModel: {model}")
    print(f"Dimensions: {len(vector)}")
    print(f"Latency: {elapsed:.3f}s{token_info}")
    print(f"Embedding:\n{vector}")


def main() -> None:
    """Run the interactive embedding test loop."""
    load_dotenv(PROJECT_ROOT / ".env")
    logger = configure_logging()

    try:
        client, _ = create_client()
        model = resolve_embedding_model()
        logger.info("Embedding session started | model=%s", model)

        while True:
            user_input = input("\nText to embed: ")
            if user_input.strip().lower() in EXIT_COMMANDS:
                logger.info("Embedding session ended by user.")
                break
            if not user_input.strip():
                continue

            try:
                generate_embedding(logger, client, model, user_input)
            except Exception as exc:
                logger.error("Embedding failed | model=%s | %s", model, exc)
                print(f"Error generating embedding: {exc}")
    except (KeyboardInterrupt, EOFError):
        logger.info("Embedding session interrupted by user.")
        print("\nExiting gracefully. Bye!\n\nOperation Interrupted by you")
    finally:
        logging.shutdown()


if __name__ == "__main__":
    main()
