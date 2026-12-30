import logging
import os
import time
import uuid
from types import SimpleNamespace
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from commons.client import create_client
from commons.config import EXIT_COMMANDS, MAX_LLM_CALLS, SYSTEM_PROMPT
from commons.embeddings import EmbeddedDocument
from commons.logging_utils import DEFAULT_LOG_FILE, configure_logging
from commons.messages import format_assistant_tool_calls
from commons.metrics import record_llm_metrics
from commons.reasoning_logger import log_reasoning
from commons.search import SearchResult, search_documents
from commons.vector_store import load_embeddings
from tools import TOOLS, execute_tool_call


def _get_non_rag_tools() -> list[Any]:
    """Exclude search_knowledge_base since classic RAG searches every turn."""
    filtered_tools: list[Any] = []
    for tool in TOOLS:
        if tool["type"] == "function":
            if tool["function"]["name"] == "search_knowledge_base":
                continue
        filtered_tools.append(tool)
    return filtered_tools


def build_rag_prompt(user_question: str, results: list[SearchResult]) -> str:
    """Combine retrieved policy passages and the user question into one prompt."""
    if len(results) == 0:
        return user_question

    context_blocks: list[str] = []
    for result in results:
        source = result["metadata"]["source"]
        score = result["score"]
        block = (
            f"[{result['rank']}] Source: {source} (score={score:.4f})\n"
            f"{result['text']}"
        )
        context_blocks.append(block)

    context_text = "\n\n---\n\n".join(context_blocks)
    return (
        "Use the company policy context below when it is relevant to answer "
        "the question. Cite the policy source filename when using it.\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question:\n{user_question}"
    )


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
    messages: list[ChatCompletionMessageParam],
    call_num: int,
) -> SimpleNamespace:
    """Stream one LLM response, printing content live and assembling tool calls."""
    llm_start = time.perf_counter()
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=_get_non_rag_tools(),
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
    messages: list[ChatCompletionMessageParam],
    embedded_docs: list[EmbeddedDocument],
    user_input: str,
    turn_id: int,
) -> None:
    """Process one user turn using classic RAG (search first) and streaming."""
    turn_start = time.perf_counter()

    # Step 1: Always search the knowledge base before calling the LLM.
    results = search_documents(
        client=client,
        embedded_docs=embedded_docs,
        query=user_input,
    )
    rag_prompt = build_rag_prompt(user_input, results)

    # Save only the clean user question in long-term history so old context
    # does not pile up on future turns.
    messages.append({"role": "user", "content": user_input})

    # Build a temporary list for this turn that includes the retrieved context.
    request_messages: list[ChatCompletionMessageParam] = list(messages[:-1])
    request_messages.append({"role": "user", "content": rag_prompt})

    for call_num in range(1, MAX_LLM_CALLS + 1):
        logger.debug(
            "session=%s | LLM #%d request | model=%s | messages=%d | rag_docs=%d",
            session_id,
            call_num,
            model,
            len(request_messages),
            len(results),
        )
        result = stream_llm_call(logger, client, model, request_messages, call_num)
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

        assistant_tool_msg = format_assistant_tool_calls(result)
        messages.append(assistant_tool_msg)
        request_messages.append(assistant_tool_msg)

        tool_start = time.perf_counter()
        for tool_call in result.tool_calls:
            tool_msg = execute_tool_call(tool_call)
            messages.append(tool_msg)
            request_messages.append(tool_msg)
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
    """Run the interactive streaming CLI chat loop with classic RAG."""
    load_dotenv()
    logger = configure_logging()
    client, model = create_client()
    embedded_docs = load_embeddings()
    session_id = uuid.uuid4().hex[:12]
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]
    logger.info(
        "Session started | session_id=%s | model=%s | rag_docs=%d | "
        "log_level=%s | log_file=%s",
        session_id,
        model,
        len(embedded_docs),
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
            if user_input.strip() == "":
                continue

            turn_id += 1
            logger.info(
                "session=%s | User (turn %d) | %s",
                session_id,
                turn_id,
                user_input,
            )
            run_turn(
                logger,
                session_id,
                client,
                model,
                messages,
                embedded_docs,
                user_input,
                turn_id,
            )
    except (KeyboardInterrupt, EOFError):
        logger.info("Session interrupted | session_id=%s", session_id)
        print("\nExiting gracefully. Bye!\n\nOperation Interrupted by User")
    finally:
        logging.shutdown()


if __name__ == "__main__":
    main()
