import json
import os
import time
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


def create_client() -> tuple[OpenAI, str]:
    """Load environment variables and initialize the OpenAI-compatible client."""
    load_dotenv()
    client = OpenAI(
        base_url=os.getenv("OLLAMA_BASE_URL"),
        api_key=os.getenv("OLLAMA_API_KEY"),
    )
    model = os.getenv("OLLAMA_MODEL", "")
    return client, model


def log_llm_call(call_num: int, response: Any, elapsed: float) -> None:
    """Print latency, token usage, and hidden reasoning length for one LLM call."""
    message = response.choices[0].message
    call_type = "tool_call" if message.tool_calls else "final"
    usage = response.usage
    reasoning = (
        getattr(message, "reasoning", None)
        or getattr(message, "reasoning_content", None)
        or (message.model_extra or {}).get("reasoning")
        or ""
    )

    parts = [f"[LLM #{call_num} | {call_type}] {elapsed:.2f}s"]
    if usage:
        tps = usage.completion_tokens / elapsed if elapsed > 0 else 0
        parts.append(
            f"in={usage.prompt_tokens} out={usage.completion_tokens} ({tps:.1f} tok/s)"
        )
    if reasoning:
        parts.append(f"reasoning_chars={len(reasoning)}")

    print(" | ".join(parts))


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


def execute_tool_call(tool_call: Any) -> dict[str, str]:
    """Run a single requested tool safely, log its outcome, and return its tool message."""
    func_name = tool_call.function.name
    tool_fn = TOOL_FUNCTIONS.get(func_name)
    start = time.perf_counter()
    args: dict[str, Any] = {}
    status = "ok"

    try:
        if tool_fn is None:
            raise LookupError(f"unknown tool '{func_name}'.")

        raw_args = tool_call.function.arguments or "{}"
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
    print(f"[Tool | {status}] {func_name}({args}) {elapsed:.4f}s")
    if status == "error":
        print(f"  -> {result}")

    return {
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": str(result),
    }


def run_turn(client: OpenAI, model: str, messages: list[dict[str, Any]]) -> None:
    """Process one user turn, handling any tool calls until a final reply arrives."""
    turn_start = time.perf_counter()

    for call_num in range(1, MAX_LLM_CALLS + 1):
        llm_start = time.perf_counter()

        # here we create the connection to the model and call the api
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
            # reasoning_effort="none",
        )
        llm_elapsed = time.perf_counter() - llm_start
        log_llm_call(call_num, response, llm_elapsed)

        message = response.choices[0].message
        if not message.tool_calls:
            assistant_reply = message.content or ""
            messages.append({"role": "assistant", "content": assistant_reply})
            print("Response from ollama:")
            print(assistant_reply)
            print(f"[Total turn] {time.perf_counter() - turn_start:.2f}s")
            return

        messages.append(format_assistant_tool_calls(message))
        for tool_call in message.tool_calls:
            messages.append(execute_tool_call(tool_call))

    print(f"[Stopped] Reached max LLM calls ({MAX_LLM_CALLS}) for this turn.")
    print(f"[Total turn] {time.perf_counter() - turn_start:.2f}s")


def main() -> None:
    client, model = create_client()
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    while True:
        user_input = input("\nYou: ")
        if user_input.strip().lower() in EXIT_COMMANDS:
            break

        messages.append({"role": "user", "content": user_input})
        run_turn(client, model, messages)


if __name__ == "__main__":
    main()
