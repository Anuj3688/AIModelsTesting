"""Shared OpenAI-compatible client factory."""

import os

from openai import OpenAI


def create_client() -> tuple[OpenAI, str]:
    """Initialize the OpenAI-compatible client from environment variables."""
    base_url = os.getenv("OLLAMA_BASE_URL")
    api_key = os.getenv("OLLAMA_API_KEY")
    model = os.getenv("OLLAMA_MODEL", "")
    if not model:
        raise ValueError("OLLAMA_MODEL is not set in .env.")

    client = OpenAI(base_url=base_url, api_key=api_key)
    return client, model
