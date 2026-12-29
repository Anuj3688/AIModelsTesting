"""Shared chat-message formatting helpers."""

from typing import Any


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
