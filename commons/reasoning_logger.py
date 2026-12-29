"""Dedicated timestamped reasoning log writer."""

import os
from datetime import datetime
from pathlib import Path

DEFAULT_REASONING_LOG_FILE = "logs/reasoning.log"


def log_reasoning(
    session_id: str,
    model: str,
    turn_id: int,
    call_num: int,
    call_type: str,
    reasoning: str,
) -> None:
    """Append a timestamped reasoning block to the reasoning log file."""
    if not reasoning:
        return

    log_path = Path(os.getenv("REASONING_LOG_FILE", DEFAULT_REASONING_LOG_FILE))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    header = (
        f"=== {timestamp} | session={session_id} | model={model} | "
        f"turn={turn_id} | call=#{call_num} ({call_type}) | chars={len(reasoning)} ==="
    )

    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(f"{header}\n{reasoning.rstrip()}\n\n")
