import logging
import os
import time

from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from commons.client import create_client
from commons.config import EXIT_COMMANDS, MAX_LLM_CALLS, SYSTEM_PROMPT
from commons.logging_utils import DEFAULT_LOG_FILE, configure_logging, log_llm_call
from commons.messages import format_assistant_tool_calls
from tools import TOOLS, execute_tool_call


def run_turn(
    logger: logging.Logger,
    client: OpenAI,
    model: str,
    messages: list[ChatCompletionMessageParam],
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
            messages.append(execute_tool_call(tool_call))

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
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]
    logger.info(
        "Session started | model=%s | log_level=%s | log_file=%s",
        model,
        logging.getLevelName(logger.level),
        os.getenv("LOG_FILE", DEFAULT_LOG_FILE),
    )

    try:
        while True:
            user_input = input("\nYou: ")
            if user_input.strip().lower() in EXIT_COMMANDS:
                logger.info("Session ended by user.")
                break

            logger.info("User | %s", user_input)
            messages.append({"role": "user", "content": user_input})
            run_turn(logger, client, model, messages)
    except (KeyboardInterrupt, EOFError):
        logger.info("Session interrupted by user.")
        print("\nExiting gracefully. Bye!\n\nOperation Interrupted by User")
    finally:
        logging.shutdown()


if __name__ == "__main__":
    main()
