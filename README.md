# AIModelsTesting

A simple local AI assistant built with Python, the OpenAI-compatible API, and Ollama, supporting conversation memory, tool calling (parallel and chained), and latency/token logging.

## Files

- `simple_ai_assistant.py` — Interactive CLI assistant with history, tool-call loop (capped at `MAX_LLM_CALLS = 10`), and per-call timing/token logs.
- `tools.py` — Tool definitions and implementations:
  - `get_curr_time()` — Returns the local time (`HH:MM`).
  - `get_time_in_timezone(timezone)` — Returns date/time for an IANA timezone.
  - `get_current_city()` — Detects current city/location via `https://wttr.in/`.
  - `get_weather(city)` — Fetches a concise weather summary via `https://wttr.in/`.

## Setup

Create a `.env` file (excluded from git via `.gitignore`):

```env
OLLAMA_BASE_URL=http://127.0.0.1:11434/v1
OLLAMA_API_KEY="no_key"
OLLAMA_MODEL=qwen3:4b
# Optional logging config
LOG_LEVEL=INFO
LOG_TO_CONSOLE=false
LOG_FILE=logs/assistant.log
```

Set `LOG_LEVEL=DEBUG` to record detailed request/response, tool argument, and HTTP debug logs (and `LOG_TO_CONSOLE=true` to mirror logs to stderr). Logs rotate automatically at 5 MB (3 backups).

Then run:

```bash
python simple_ai_assistant.py
```
