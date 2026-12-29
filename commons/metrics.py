"""CSV timing and token metrics writer for LLM response analysis."""

import csv
import os
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_METRICS_CSV_FILE = "logs/metrics.csv"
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

    with csv_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=METRICS_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
