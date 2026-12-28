import json
import logging
import os
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from tools import TOOL_FUNCTIONS, TOOLS

SYSTEM_PROMPT = (
    "You are a helpful AI assistant. Respond directly and concisely to "
    "normal conversation and greetings without calling any tools. "
    "Only call a tool when it is strictly necessary to answer the user's "
    "request (for example, when they ask for the current time, timezone, "
    "current city, or weather)."
)
EXIT_COMMANDS = {"exit", "q", "bye"}
MAX_LLM_CALLS = 10
DEFAULT_LOG_FILE = "logs/assistant.log"
DEFAULT_LOG_LEVEL = "INFO"
MAX_LOG_BYTES = 5 * 1024 * 1024
LOG_BACKUP_COUNT = 3
VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
TRUTHY_VALUES = {"1", "true", "yes", "on"}


LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
LEVEL_COLORS = {
    logging.DEBUG: "\033[36m",  # cyan
    logging.INFO: "\033[32m",  # green
    logging.WARNING: "\033[33m",  # yellow
    logging.ERROR: "\033[31m",  # red
    logging.CRITICAL: "\033[1;31m",  # bold red
}
ANSI_RESET = "\033[0m"


class ColorLogFormatter(logging.Formatter):
    """Add ANSI colors by log level for terminal output."""

    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        color = LEVEL_COLORS.get(record.levelno, "")
        if not color:
            return message
        return f"{color}{message}{ANSI_RESET}"


def _env_flag(name: str, default: bool = False) -> bool:
    """Parse a boolean environment variable."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in TRUTHY_VALUES


def configure_logging() -> logging.Logger:
    """Configure rotating file logging (and optional console output) from env."""
    log_file = Path(os.getenv("LOG_FILE", DEFAULT_LOG_FILE))
    requested_level = os.getenv("LOG_LEVEL", DEFAULT_LOG_LEVEL).strip().upper()
    level_name = requested_level if requested_level in VALID_LOG_LEVELS else "INFO"
    level = getattr(logging, level_name)
    log_to_console = _env_flag("LOG_TO_CONSOLE", default=False)

    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("assistant")
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        logger.handlers.clear()

    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)

    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=MAX_LOG_BYTES,
        backupCount=LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    if log_to_console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        use_color = sys.stderr.isatty() and "NO_COLOR" not in os.environ
        console_formatter = (
            ColorLogFormatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
            if use_color
            else formatter
        )
        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)

    if requested_level not in VALID_LOG_LEVELS:
        logger.warning(
            "Invalid LOG_LEVEL='%s'; falling back to INFO.",
            requested_level,
        )

    return logger


def create_client() -> tuple[OpenAI, str]:
    """Initialize the OpenAI-compatible client from environment variables."""
    base_url = os.getenv("OLLAMA_BASE_URL")
    api_key = os.getenv("OLLAMA_API_KEY")
    model = os.getenv("OLLAMA_MODEL", "")
    if not model:
        raise ValueError("OLLAMA_MODEL is not set in .env.")

    client = OpenAI(base_url=base_url, api_key=api_key)
    return client, model


def log_llm_call(
    logger: logging.Logger,
    call_num: int,
    response: Any,
    elapsed: float,
) -> None:
    """Log latency, token usage, and optional debug details for one LLM call."""
    message = response.choices[0].message
    call_type = "tool_call" if message.tool_calls else "final"
    usage = response.usage
    reasoning = (
        getattr(message, "reasoning", None)
        or getattr(message, "reasoning_content", None)
        or (message.model_extra or {}).get("reasoning")
        or ""
    )

    parts = [f"LLM #{call_num} | {call_type} | {elapsed:.2f}s"]
    if usage:
        tps = usage.completion_tokens / elapsed if elapsed > 0 else 0
        parts.append(
            f"in={usage.prompt_tokens} out={usage.completion_tokens} ({tps:.1f} tok/s)"
        )
    if reasoning:
        parts.append(f"reasoning_chars={len(reasoning)}")

    logger.info(" | ".join(parts))
    logger.debug(
        "LLM #%d content=%r | reasoning=%r",
        call_num,
        message.content,
        reasoning,
    )


def format_assistant_tool_calls(message: Any) -> dict[str, Any]:
    """Convert an assistant message with tool calls into chat-history dict format."""
    return {
        "role": "assistant",
        "content": message.content or "",
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in message.tool_calls
        ],
    }


def execute_tool_call(logger: logging.Logger, tool_call: Any) -> dict[str, str]:
    """Run one requested tool safely, log outcome, and return its tool message."""
    func_name = tool_call.function.name
    tool_fn = TOOL_FUNCTIONS.get(func_name)
    start = time.perf_counter()
    args: dict[str, Any] = {}
    raw_args = tool_call.function.arguments or "{}"
    status = "ok"

    logger.debug("Tool request | %s | raw_args=%r", func_name, raw_args)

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
    if status == "error":
        logger.error(
            "Tool | %s | %s(%s) | %.4fs | %s",
            status,
            func_name,
            args,
            elapsed,
            result,
        )
    else:
        logger.info("Tool | %s | %s(%s) | %.4fs", status, func_name, args, elapsed)
        logger.debug("Tool result | %s | %r", func_name, result)

    return {
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": str(result),
    }


def run_turn(
    logger: logging.Logger,
    client: OpenAI,
    model: str,
    messages: list[dict[str, Any]],
) -> None:
    """Process one user turn, handling tool calls until a final reply arrives."""
    turn_start = time.perf_counter()

    for call_num in range(1, MAX_LLM_CALLS + 1):
        logger.debug(
            "LLM #%d request | model=%s | messages=%d | tools=%d",
            call_num,
            model,
            len(messages),
            len(TOOLS),
        )
        llm_start = time.perf_counter()
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
            # reasoning_effort="none",
        )
        llm_elapsed = time.perf_counter() - llm_start
        log_llm_call(logger, call_num, response, llm_elapsed)

        message = response.choices[0].message
        if not message.tool_calls:
            assistant_reply = message.content or ""
            messages.append({"role": "assistant", "content": assistant_reply})
            print("Response from ollama:")
            print(assistant_reply)
            logger.info("Total turn | %.2fs", time.perf_counter() - turn_start)
            return

        messages.append(format_assistant_tool_calls(message))
        for tool_call in message.tool_calls:
            messages.append(execute_tool_call(logger, tool_call))

    logger.warning(
        "Stopped | Reached max LLM calls (%d) | %.2fs",
        MAX_LLM_CALLS,
        time.perf_counter() - turn_start,
    )
    print(f"Stopped after reaching the max tool-call limit ({MAX_LLM_CALLS}).")


def main() -> None:
    """Run the interactive CLI chat loop."""
    load_dotenv()
    logger = configure_logging()
    client, model = create_client()
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    logger.info(
        "Session started | model=%s | log_level=%s | log_file=%s",
        model,
        logging.getLevelName(logger.level),
        os.getenv("LOG_FILE", DEFAULT_LOG_FILE),
    )

    while True:
        user_input = input("\nYou: ")
        if user_input.strip().lower() in EXIT_COMMANDS:
            logger.info("Session ended by user.")
            break

        logger.info("User | %s", user_input)
        messages.append({"role": "user", "content": user_input})
        run_turn(logger, client, model, messages)


if __name__ == "__main__":
    main()
