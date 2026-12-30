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
OLLAMA_EMBEDDING_MODEL=nomic-embed-text:latest
# Optional logging config
LOG_LEVEL=INFO
LOG_TO_CONSOLE=false
LOG_FILE=logs/assistant.log
REASONING_LOG_FILE=logs/reasoning.log
METRICS_CSV_FILE=logs/metrics.csv
KNOWLEDGE_BASE_DIR=Knowledge_Base
# Optional vector search config
SEARCH_TOP_K=5
SEARCH_METRIC=cosine
# SEARCH_MIN_SCORE=0.3
```

### Local RAG Pipeline

```bash
python build_knowledge_base.py   # Step 1: Knowledge_Base/*.txt -> data/documents.json
python build_embeddings.py       # Step 2: data/documents.json -> data/embeddings.json
python search_knowledge_base.py  # Step 3: interactive semantic search over embeddings
```

Set `LOG_LEVEL=DEBUG` to record detailed request/response, tool argument, and HTTP debug logs (and `LOG_TO_CONSOLE=true` to mirror logs to stderr). Logs rotate automatically at 5 MB (3 backups).

`stream_ai_assitant.py` also writes:
- `logs/reasoning.log` — timestamped reasoning blocks only.
- `logs/metrics.csv` — per-call `session_id`, TTFT, elapsed time, token counts, `tokens_per_s`, `avg_ms_per_token`, tool calls/duration, and `turn_total_s`.

Then run:

```bash
python simple_ai_assistant.py
```
