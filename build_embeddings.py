"""Step 2: Load data/documents.json, embed each doc, and save embeddings."""

import logging

from dotenv import load_dotenv

from commons.client import create_client
from commons.embeddings import embed_documents
from commons.logging_utils import configure_logging
from commons.vector_store import load_documents, save_embeddings


def main() -> None:
    """Read saved documents, generate embeddings via Ollama, and save them."""
    load_dotenv()
    logger = configure_logging()

    try:
        documents = load_documents()
        client, _ = create_client()
        embedded_docs = embed_documents(client, documents)
        output_path = save_embeddings(embedded_docs)
        dims = 0
        if len(embedded_docs) > 0:
            dims = len(embedded_docs[0]["embedding"])
        print(f"Saved {len(embedded_docs)} embeddings (dims={dims}) to {output_path}")
    except (KeyboardInterrupt, EOFError):
        logger.info("Embedding build interrupted by user.")
        print("\nExiting gracefully. Bye!\n\nOperation Interrupted by User")
    except Exception as exc:
        logger.error("Failed to build embeddings | %s", exc)
        print(f"Error building embeddings: {exc}")
    finally:
        logging.shutdown()


if __name__ == "__main__":
    main()
