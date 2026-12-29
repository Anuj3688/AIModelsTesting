import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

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
