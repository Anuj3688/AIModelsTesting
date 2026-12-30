import json
import logging
import time
from datetime import datetime
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from openai import OpenAI
from openai.types.chat import (
    ChatCompletionToolMessageParam,
    ChatCompletionToolUnionParam,
)

from commons.client import create_client
from commons.embeddings import EmbeddedDocument
from commons.metrics import record_tool_metrics
from commons.search import search_documents
from commons.vector_store import load_embeddings

logger = logging.getLogger("assistant.tools")

_CACHED_CLIENT: OpenAI | None = None
_CACHED_EMBEDDINGS: list[EmbeddedDocument] | None = None


def get_curr_time() -> str:
    """Return the local current time as HH:MM."""
    return datetime.now().strftime("%H:%M")


def get_time_in_timezone(timezone: str) -> str:
    """Return the current date and time for an IANA timezone."""
    try:
        tz = ZoneInfo(timezone)
    except ZoneInfoNotFoundError:
        return (
            f"Error: unknown timezone '{timezone}'. "
            "Use an IANA name like 'Asia/Kolkata' or 'America/New_York'."
        )
    return datetime.now(tz).strftime("%Y-%m-%d %H:%M %Z")


def _fetch_wttr(path: str, timeout: int = 10) -> str:
    """Fetch text from wttr.in, raising detailed errors for HTTP failures."""
    url = f"https://wttr.in/{path}"
    request = Request(url, headers={"User-Agent": "curl/8.0"})
    logger.debug("HTTP GET %s (timeout=%ss)", url, timeout)
    try:
        with urlopen(request, timeout=timeout) as response:
            text = response.read().decode("utf-8").strip()
            logger.debug(
                "HTTP %s %s (%d chars)",
                response.status,
                url,
                len(text),
            )
            return text
    except HTTPError as exc:
        raw_body = exc.read() if exc.fp else b""
        body = raw_body.decode("utf-8", errors="replace").strip()[:200]
        logger.debug("HTTP error body for %s: %r", url, body)
        detail = f" | body={body}" if body else ""
        raise RuntimeError(f"HTTP {exc.code} {exc.reason} for {url}{detail}") from exc


def get_current_city() -> str:
    """Return the user's current city/location via wttr.in."""
    try:
        location = _fetch_wttr("?format=%l")
    except (RuntimeError, URLError, TimeoutError) as exc:
        return f"Error: failed to get current city ({exc})."
    return location or "Error: could not determine current city."


def get_weather(city: str) -> str:
    """Return a concise weather summary for the given city via wttr.in."""
    cleaned_city = city.strip()
    if not cleaned_city:
        return "Error: city name cannot be empty."
    try:
        encoded_city = quote(cleaned_city)
        return _fetch_wttr(
            f"{encoded_city}?format=%l:+%C,+%t+(feels+like+%f),+humidity+%h,+wind+%w"
        )
    except (RuntimeError, URLError, TimeoutError) as exc:
        return f"Error: failed to fetch weather for '{cleaned_city}' ({exc})."


def _get_search_resources() -> tuple[OpenAI, list[EmbeddedDocument]]:
    """Load the Ollama client and saved embeddings once on first search."""
    global _CACHED_CLIENT, _CACHED_EMBEDDINGS

    if _CACHED_CLIENT is None:
        client, _ = create_client()
        _CACHED_CLIENT = client

    if _CACHED_EMBEDDINGS is None:
        _CACHED_EMBEDDINGS = load_embeddings()

    return _CACHED_CLIENT, _CACHED_EMBEDDINGS


def search_knowledge_base(query: str) -> str:
    """Search company policy documents and return the top matching passages."""
    cleaned_query = query.strip()
    if cleaned_query == "":
        return "Error: search query cannot be empty."

    try:
        client, embedded_docs = _get_search_resources()
        results = search_documents(
            client=client,
            embedded_docs=embedded_docs,
            query=cleaned_query,
        )
    except Exception as exc:
        return f"Error: failed to search knowledge base ({exc})."

    if len(results) == 0:
        return "No matching company policy documents were found."

    sections: list[str] = []
    for result in results:
        source = result["metadata"]["source"]
        score = result["score"]
        block = (
            f"[{result['rank']}] Source: {source} (score={score:.4f})\n"
            f"{result['text']}"
        )
        sections.append(block)

    return "\n\n---\n\n".join(sections)


TOOL_FUNCTIONS = {
    "get_curr_time": get_curr_time,
    "get_time_in_timezone": get_time_in_timezone,
    "get_current_city": get_current_city,
    "get_weather": get_weather,
    "search_knowledge_base": search_knowledge_base,
}


def execute_tool_call(
    tool_call: Any,
    log: logging.Logger | None = None,
) -> ChatCompletionToolMessageParam:
    """Run one requested tool safely, log outcome, and return its tool message."""
    active_logger = log or logger
    func_name = tool_call.function.name
    tool_fn = TOOL_FUNCTIONS.get(func_name)
    start = time.perf_counter()
    args: dict[str, Any] = {}
    raw_args = tool_call.function.arguments or "{}"
    status = "ok"

    active_logger.debug("Tool request | %s | raw_args=%r", func_name, raw_args)

    try:
        if tool_fn is None:
            raise LookupError(f"unknown tool '{func_name}'.")

        parsed_args = json.loads(raw_args)
        if not isinstance(parsed_args, dict):
            raise TypeError(
                f"Expected JSON object arguments, got {type(parsed_args).__name__}."
            )
        args = parsed_args
        result: Any = tool_fn(**args)
        if isinstance(result, str) and result.startswith("Error:"):
            status = "error"
    except json.JSONDecodeError as exc:
        status = "error"
        result = f"Tool error ({func_name}): invalid JSON arguments ({exc.msg})."
    except TypeError as exc:
        status = "error"
        result = f"Tool error ({func_name}): invalid arguments ({exc})."
    except Exception as exc:
        status = "error"
        result = f"Tool error ({func_name}): {exc}"

    elapsed = time.perf_counter() - start
    record_tool_metrics(tool_name=func_name, status=status, elapsed_s=elapsed)
    if status == "error":
        active_logger.error(
            "Tool | %s | %s(%s) | %.4fs | %s",
            status,
            func_name,
            args,
            elapsed,
            result,
        )
    else:
        active_logger.info(
            "Tool | %s | %s(%s) | %.4fs",
            status,
            func_name,
            args,
            elapsed,
        )
        active_logger.debug("Tool result | %s | %r", func_name, result)

    return {
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": str(result),
    }

TOOLS: list[ChatCompletionToolUnionParam] = [
    {
        "type": "function",
        "function": {
            "name": "get_curr_time",
            "description": "Returns the current time as a formatted string (HH:MM).",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time_in_timezone",
            "description": (
                "Returns the current date and time in the given IANA timezone."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {
                        "type": "string",
                        "description": (
                            "IANA timezone name, e.g. 'Asia/Kolkata', "
                            "'America/New_York', 'Europe/London', or 'UTC'."
                        ),
                    },
                },
                "required": ["timezone"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_city",
            "description": (
                "Returns the user's current city/location based on their IP "
                "via wttr.in."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": (
                "Returns the current weather summary for a given city using wttr.in. "
                "If the user does not specify a city, call get_current_city first."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": (
                            "City name, e.g. 'Kolkata', 'Tokyo', 'London', "
                            "or 'New York'."
                        ),
                    },
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": (
                "Searches Northstar Labs company policy documents using semantic "
                "similarity. Use this when the user asks about company policies "
                "such as remote work, PTO/leave, expenses, security, code of "
                "conduct, equipment/IT support, learning & development, "
                "performance reviews, data privacy, or onboarding/offboarding."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "The question or topic to search for in company policies."
                        ),
                    },
                },
                "required": ["query"],
            },
        },
    },
]
