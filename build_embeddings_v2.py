"""Step 2 (v2): Chunk data/documents.json and save chunk embeddings."""

import logging
import os

from dotenv import load_dotenv

from commons.chunking import chunk_documents
from commons.client import create_client
from commons.embeddings import embed_documents
from commons.logging_utils import configure_logging
from commons.vector_store import load_documents, save_embeddings

DEFAULT_EMBEDDINGS_V2_FILE = "data/embeddings_v2.json"


def main() -> None:
    """Load saved documents, split into chunks, embed each chunk, and save."""
    load_dotenv()
    logger = configure_logging()

    try:
        documents = load_documents()
        chunks = chunk_documents(documents)
        print(f"Split {len(documents)} documents into {len(chunks)} chunks.")

        client, _ = create_client()
        embedded_chunks = embed_documents(client, chunks)

        target_file = os.getenv("EMBEDDINGS_V2_FILE", DEFAULT_EMBEDDINGS_V2_FILE)
        output_path = save_embeddings(embedded_chunks, file_path=target_file)

        dims = 0
        if len(embedded_chunks) > 0:
            dims = len(embedded_chunks[0]["embedding"])
        print(
            f"Saved {len(embedded_chunks)} chunk embeddings "
            f"(dims={dims}) to {output_path}"
        )
    except (KeyboardInterrupt, EOFError):
        logger.info("Embedding v2 build interrupted by user.")
        print("\nExiting gracefully. Bye!\n\nOperation Interrupted by User")
    except Exception as exc:
        logger.error("Failed to build embeddings v2 | %s", exc)
        print(f"Error building embeddings v2: {exc}")
    finally:
        logging.shutdown()


if __name__ == "__main__":
    main()
