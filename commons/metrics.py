"""CSV timing and token metrics writer for LLM response analysis."""

import csv
import os
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_METRICS_CSV_FILE = "logs/metrics.csv"
DEFAULT_TOOL_METRICS_CSV_FILE = "logs/tool_metrics.csv"
DEFAULT_EMBEDDING_METRICS_CSV_FILE = "logs/embedding_metrics.csv"
METRICS_FIELDS = [
    "timestamp",
    "session_id",
    "model",
    "turn_id",
    "call_num",
    "call_type",
    "ttft_s",
    "elapsed_s",
    "prompt_tokens",
    "completion_tokens",
    "tokens_per_s",
    "avg_ms_per_token",
    "reasoning_chars",
    "tool_calls_count",
    "tool_names",
    "tool_time_s",
    "turn_total_s",
]
TOOL_METRICS_FIELDS = [
    "timestamp",
    "tool_name",
    "status",
    "elapsed_s",
]
EMBEDDING_METRICS_FIELDS = [
    "timestamp",
    "action",
    "model",
    "count",
    "dims",
    "elapsed_s",
    "top_score",
]


def _append_csv_row(
    csv_path: Path,
    fieldnames: list[str],
    row: dict[str, Any],
) -> None:
    """Create parent dirs/header if needed and append one row to a CSV file."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0

    with open(csv_path, mode="a", encoding="utf-8", newline="") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _fmt_float(value: float | None, decimals: int = 4) -> str:
    """Format an optional float for CSV output."""
    if value is None:
        return ""
    return f"{value:.{decimals}f}"


def record_llm_metrics(
    *,
    session_id: str,
    model: str,
    turn_id: int,
    call_num: int,
    call_type: str,
    elapsed_s: float,
    ttft_s: float | None,
    usage: Any,
    reasoning_chars: int,
    tool_names: list[str],
    tool_time_s: float = 0.0,
    turn_total_s: float | None = None,
) -> None:
    """Append one LLM call timing/token metrics row to the CSV log file."""
    csv_path = Path(os.getenv("METRICS_CSV_FILE", DEFAULT_METRICS_CSV_FILE))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0

    prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
    completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
    tokens_per_s: float | None = None
    avg_ms_per_token: float | None = None
    if completion_tokens and elapsed_s > 0:
        tokens_per_s = completion_tokens / elapsed_s
        avg_ms_per_token = (elapsed_s * 1000) / completion_tokens

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "session_id": session_id,
        "model": model,
        "turn_id": turn_id,
        "call_num": call_num,
        "call_type": call_type,
        "ttft_s": _fmt_float(ttft_s),
        "elapsed_s": _fmt_float(elapsed_s),
        "prompt_tokens": "" if prompt_tokens is None else prompt_tokens,
        "completion_tokens": "" if completion_tokens is None else completion_tokens,
        "tokens_per_s": _fmt_float(tokens_per_s, decimals=2),
        "avg_ms_per_token": _fmt_float(avg_ms_per_token, decimals=2),
        "reasoning_chars": reasoning_chars,
        "tool_calls_count": len(tool_names),
        "tool_names": "|".join(tool_names),
        "tool_time_s": _fmt_float(tool_time_s) if tool_names else "0.0000",
        "turn_total_s": _fmt_float(turn_total_s),
    }

    _append_csv_row(csv_path, METRICS_FIELDS, row)


def record_tool_metrics(
    *,
    tool_name: str,
    status: str,
    elapsed_s: float,
) -> None:
    """Append one tool execution timing row to logs/tool_metrics.csv."""
    csv_path = Path(
        os.getenv("TOOL_METRICS_CSV_FILE", DEFAULT_TOOL_METRICS_CSV_FILE)
    )
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "tool_name": tool_name,
        "status": status,
        "elapsed_s": _fmt_float(elapsed_s),
    }
    _append_csv_row(csv_path, TOOL_METRICS_FIELDS, row)


def record_embedding_metrics(
    *,
    action: str,
    model: str,
    count: int,
    dims: int,
    elapsed_s: float,
    top_score: float | None = None,
) -> None:
    """Append one embedding or search timing row to logs/embedding_metrics.csv."""
    csv_path = Path(
        os.getenv("EMBEDDING_METRICS_CSV_FILE", DEFAULT_EMBEDDING_METRICS_CSV_FILE)
    )
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "action": action,
        "model": model,
        "count": count,
        "dims": dims,
        "elapsed_s": _fmt_float(elapsed_s),
        "top_score": _fmt_float(top_score),
    }
    _append_csv_row(csv_path, EMBEDDING_METRICS_FIELDS, row)
