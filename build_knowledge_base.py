"""Step 1: Load Knowledge_Base files and save them to data/documents.json."""

import logging

from dotenv import load_dotenv

from commons.knowledge_base import load_knowledge_base
from commons.logging_utils import configure_logging
from commons.vector_store import save_documents


def main() -> None:
    """Load policy files from Knowledge_Base and persist them as JSON."""
    load_dotenv()
    logger = configure_logging()

    try:
        documents = load_knowledge_base()
        output_path = save_documents(documents)
        print(f"Saved {len(documents)} documents to {output_path}")
    except Exception as exc:
        logger.error("Failed to build knowledge base | %s", exc)
        print(f"Error building knowledge base: {exc}")
    finally:
        logging.shutdown()


if __name__ == "__main__":
    main()
