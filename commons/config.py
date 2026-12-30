"""Shared configuration constants for assistant scripts."""

SYSTEM_PROMPT = (
    "You are a helpful AI assistant. Respond directly and concisely to "
    "normal conversation and greetings without calling any tools. "
    "Only call a tool when it is strictly necessary to answer the user's "
    "request (for example, when they ask for the current time, timezone, "
    "current city, weather, or Northstar Labs company policies). "
    "When answering from search_knowledge_base results, cite the policy "
    "source filename and stick to the facts returned by the tool."
)
EXIT_COMMANDS = {"exit", "q", "bye"}
MAX_LLM_CALLS = 10
