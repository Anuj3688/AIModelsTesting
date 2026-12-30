"""Interactive semantic search over data/embeddings.json."""

import logging

from dotenv import load_dotenv

from commons.client import create_client
from commons.config import EXIT_COMMANDS
from commons.logging_utils import configure_logging
from commons.search import SearchResult, resolve_top_k, search_documents
from commons.vector_store import load_embeddings

PREVIEW_LENGTH = 220


def format_preview(text: str, max_length: int = PREVIEW_LENGTH) -> str:
    """Collapse newlines into spaces and trim text to a readable preview."""
    single_line = " ".join(text.split())
    if len(single_line) <= max_length:
        return single_line
    return single_line[:max_length] + "..."


def print_results(results: list[SearchResult]) -> None:
    """Display ranked search results cleanly in the terminal."""
    if len(results) == 0:
        print("No matching documents found.")
        return

    print()
    for result in results:
        source = result["metadata"]["source"]
        preview = format_preview(result["text"])
        print(f"#{result['rank']} | score={result['score']:.4f} | {source}")
        print(f"   {preview}\n")


def main() -> None:
    """Load embeddings once and run an interactive search loop."""
    load_dotenv()
    logger = configure_logging()

    try:
        embedded_docs = load_embeddings()
        client, _ = create_client()
        top_k = resolve_top_k()

        print(f"Loaded {len(embedded_docs)} documents | top_k={top_k}")
        logger.info(
            "Search session started | docs=%d | top_k=%d",
            len(embedded_docs),
            top_k,
        )

        while True:
            query = input("\nSearch query: ")
            if query.strip().lower() in EXIT_COMMANDS:
                logger.info("Search session ended by user.")
                break
            if query.strip() == "":
                continue

            try:
                results = search_documents(
                    client=client,
                    embedded_docs=embedded_docs,
                    query=query,
                    top_k=top_k,
                )
                print_results(results)
            except Exception as exc:
                logger.error("Search failed | %s", exc)
                print(f"Error running search: {exc}")
    except (KeyboardInterrupt, EOFError):
        logger.info("Search session interrupted by user.")
        print("\nExiting gracefully. Bye!\n\nOperation Interrupted by User")
    except Exception as exc:
        logger.error("Search startup failed | %s", exc)
        print(f"Error starting search: {exc}")
    finally:
        logging.shutdown()


if __name__ == "__main__":
    main()
