import logging
import os
import time
import uuid
from types import SimpleNamespace
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from commons.client import create_client
from commons.config import EXIT_COMMANDS, MAX_LLM_CALLS, SYSTEM_PROMPT
from commons.logging_utils import DEFAULT_LOG_FILE, configure_logging
from commons.messages import format_assistant_tool_calls
from commons.metrics import record_llm_metrics
from commons.reasoning_logger import log_reasoning
from tools import TOOLS, execute_tool_call


def _extract_reasoning(delta: Any) -> str:
    """Return reasoning text from a stream delta when present."""
    return (
        getattr(delta, "reasoning", None)
        or getattr(delta, "reasoning_content", None)
        or (delta.model_extra or {}).get("reasoning")
        or ""
    )


def _build_tool_calls(
    tool_calls_by_index: dict[int, dict[str, str]],
) -> list[SimpleNamespace]:
    """Convert accumulated stream tool-call chunks into tool-call objects."""
    return [
        SimpleNamespace(
            id=entry["id"],
            function=SimpleNamespace(
                name=entry["name"],
                arguments=entry["arguments"],
            ),
        )
        for _, entry in sorted(tool_calls_by_index.items())
    ]


def _log_stream_summary(
    logger: logging.Logger,
    session_id: str,
    model: str,
    turn_id: int,
    call_num: int,
    elapsed: float,
    ttft: float | None,
    usage: Any,
    content: str,
    reasoning: str,
    tool_names: list[str],
    tool_time_s: float = 0.0,
    turn_total_s: float | None = None,
) -> None:
    """Write stream results to the dump log, reasoning log, and metrics CSV."""
    call_type = "tool_call" if tool_names else "final"
    parts = [f"session={session_id} | LLM #{call_num} | {call_type} | {elapsed:.2f}s"]
    if ttft is not None:
        parts.append(f"ttft={ttft:.2f}s")
    if usage:
        tps = usage.completion_tokens / elapsed if elapsed > 0 else 0
        parts.append(
            f"in={usage.prompt_tokens} out={usage.completion_tokens} ({tps:.1f} tok/s)"
        )
    if reasoning:
        parts.append(f"reasoning_chars={len(reasoning)}")

    logger.info(" | ".join(parts))
    logger.debug(
        "session=%s | LLM #%d content=%r | reasoning=%r",
        session_id,
        call_num,
        content,
        reasoning,
    )

    log_reasoning(session_id, model, turn_id, call_num, call_type, reasoning)
    record_llm_metrics(
        session_id=session_id,
        model=model,
        turn_id=turn_id,
        call_num=call_num,
        call_type=call_type,
        elapsed_s=elapsed,
        ttft_s=ttft,
        usage=usage,
        reasoning_chars=len(reasoning),
        tool_names=tool_names,
        tool_time_s=tool_time_s,
        turn_total_s=turn_total_s,
    )


def stream_llm_call(
    logger: logging.Logger,
    client: OpenAI,
    model: str,
    messages: list[dict[str, Any]],
    call_num: int,
) -> SimpleNamespace:
    """Stream one LLM response, printing content live and assembling tool calls."""
    llm_start = time.perf_counter()
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=TOOLS,
        stream=True,
        stream_options={"include_usage": True},
        # reasoning_effort="none",
    )

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_by_index: dict[int, dict[str, str]] = {}
    usage: Any = None
    ttft: float | None = None
    printed_header = False

    try:
        for chunk in stream:
            if chunk.usage is not None:
                usage = chunk.usage
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta

            reasoning_chunk = _extract_reasoning(delta)
            if reasoning_chunk:
                reasoning_parts.append(reasoning_chunk)

            if delta.content:
                if not printed_header:
                    ttft = time.perf_counter() - llm_start
                    print("Response from ollama:")
                    printed_header = True
                print(delta.content, end="", flush=True)
                content_parts.append(delta.content)

            if delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index if tc_delta.index is not None else 0
                    entry = tool_calls_by_index.setdefault(
                        idx,
                        {"id": "", "name": "", "arguments": ""},
                    )
                    if tc_delta.id:
                        entry["id"] = tc_delta.id
                    if tc_delta.function:
                        if tc_delta.function.name:
                            entry["name"] += tc_delta.function.name
                        if tc_delta.function.arguments:
                            entry["arguments"] += tc_delta.function.arguments
    finally:
        if printed_header:
            print()
        close_stream = getattr(stream, "close", None)
        if callable(close_stream):
            close_stream()

    elapsed = time.perf_counter() - llm_start
    return SimpleNamespace(
        content="".join(content_parts),
        reasoning="".join(reasoning_parts),
        tool_calls=_build_tool_calls(tool_calls_by_index),
        usage=usage,
        ttft=ttft,
        elapsed=elapsed,
    )


def run_turn(
    logger: logging.Logger,
    session_id: str,
    client: OpenAI,
    model: str,
    messages: list[dict[str, Any]],
    turn_id: int,
) -> None:
    """Process one user turn with streaming replies and chained tool calls."""
    turn_start = time.perf_counter()

    for call_num in range(1, MAX_LLM_CALLS + 1):
        logger.debug(
            "session=%s | LLM #%d request | model=%s | messages=%d | tools=%d",
            session_id,
            call_num,
            model,
            len(messages),
            len(TOOLS),
        )
        result = stream_llm_call(logger, client, model, messages, call_num)
        tool_names = [tc.function.name for tc in result.tool_calls]

        if not result.tool_calls:
            turn_total = time.perf_counter() - turn_start
            messages.append({"role": "assistant", "content": result.content})
            _log_stream_summary(
                logger,
                session_id,
                model,
                turn_id,
                call_num,
                result.elapsed,
                result.ttft,
                result.usage,
                result.content,
                result.reasoning,
                tool_names,
                turn_total_s=turn_total,
            )
            logger.info("session=%s | Total turn | %.2fs", session_id, turn_total)
            return

        messages.append(format_assistant_tool_calls(result))
        tool_start = time.perf_counter()
        for tool_call in result.tool_calls:
            messages.append(execute_tool_call(tool_call))
        tool_time_s = time.perf_counter() - tool_start

        _log_stream_summary(
            logger,
            session_id,
            model,
            turn_id,
            call_num,
            result.elapsed,
            result.ttft,
            result.usage,
            result.content,
            result.reasoning,
            tool_names,
            tool_time_s=tool_time_s,
        )

    logger.warning(
        "session=%s | Stopped | Reached max LLM calls (%d) | %.2fs",
        session_id,
        MAX_LLM_CALLS,
        time.perf_counter() - turn_start,
    )
    print(f"Stopped after reaching the max tool-call limit ({MAX_LLM_CALLS}).")


def main() -> None:
    """Run the interactive streaming CLI chat loop."""
    load_dotenv()
    logger = configure_logging()
    client, model = create_client()
    session_id = uuid.uuid4().hex[:12]
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    logger.info(
        "Session started | session_id=%s | model=%s | log_level=%s | log_file=%s",
        session_id,
        model,
        logging.getLevelName(logger.level),
        os.getenv("LOG_FILE", DEFAULT_LOG_FILE),
    )

    turn_id = 0
    try:
        while True:
            user_input = input("\nYou: ")
            if user_input.strip().lower() in EXIT_COMMANDS:
                logger.info("Session ended by user | session_id=%s", session_id)
                break

            turn_id += 1
            logger.info(
                "session=%s | User (turn %d) | %s",
                session_id,
                turn_id,
                user_input,
            )
            messages.append({"role": "user", "content": user_input})
            run_turn(logger, session_id, client, model, messages, turn_id)
    except (KeyboardInterrupt, EOFError):
        logger.info("Session interrupted | session_id=%s", session_id)
        print("\nExiting gracefully. Bye!\n\nOperation Interrupted by User")
    finally:
        logging.shutdown()


if __name__ == "__main__":
    main()
