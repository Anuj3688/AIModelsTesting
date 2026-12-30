"""Shared chat-message formatting helpers."""

from typing import Any

from openai.types.chat import ChatCompletionAssistantMessageParam


def format_assistant_tool_calls(message: Any) -> ChatCompletionAssistantMessageParam:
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
