# AI Business Chatbot Agent

> **Rewrite in progress: tool use, tests and evals.**
>
> This branch (`v2`) holds the rewrite: a customer service agent for TechStore MX, a fictional store, in Spanish and English. `main` still holds the legacy v1, tagged `v1.0-legacy`. v1 calls the model `claude-sonnet-4-20250514`, which Anthropic retired on June 15, 2026, so v1 returns an API error for every message that is not escalated.

## Architecture

1. `server.py`: FastAPI with `POST /chat` and `GET /health`, bound to `127.0.0.1` and closed to other browser origins by default.
2. `agent.py`: a manual tool use loop with one append only history per `session_id` and at most 5 tool iterations per message.
3. `tools.py`: `search_faq`, `lookup_order`, `capture_lead` and `escalate_to_human`, with strict JSON schemas; the model decides when to escalate.
4. Data: a bilingual FAQ in `faq.json`, and SQLite (standard library) for synthetic orders, leads and tickets.
5. `prompts.py`: builds the system prompt from [POLICIES.md](POLICIES.md); the client is the official Anthropic Python SDK and can be replaced in tests.

## Run the tests

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer. The tests need no API key and never call the API: they use a scripted client and block network access in the test process.

```bash
git clone https://github.com/OscarJ290/ai-chatbot-agent.git
cd ai-chatbot-agent
git switch v2
uv sync --locked
uv run --locked pytest
```

## Run the server

A chat request calls the Anthropic API and needs `ANTHROPIC_API_KEY` in the environment. `.env` files are not loaded. This branch has only been tested against a scripted client, not yet against the live API.

```bash
uv run --locked python -m techstore_agent
```

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "demo", "message": "Where is my order TS10236?"}'
```

| Variable | Default | Purpose |
|----------|---------|---------|
| `ANTHROPIC_API_KEY` | none | API credential |
| `ANTHROPIC_MODEL` | `claude-sonnet-5-5` | Model ID |
| `ANTHROPIC_EFFORT` | not sent | `low`, `medium`, `high`, `xhigh` or `max`; without it the API default of the model applies |
| `ANTHROPIC_TIMEOUT` | `300` | Seconds per API request, a positive number |
| `AGENT_HOST` | `127.0.0.1` | Server address |
| `AGENT_PORT` | `8000` | Server port |
| `AGENT_DB_PATH` | `var/techstore.db` | SQLite file, created and seeded at startup |
| `AGENT_POLICIES_PATH` | `POLICIES.md` in the repository | Source of the system prompt |
| `AGENT_CORS_ORIGINS` | empty | Comma separated list of allowed origins, `*` is rejected |

## Known limits

* Session histories live in memory: they are lost on restart and are never expired
* The API has no authentication or rate limit, and anyone who knows a `session_id` can continue that session
* There is no limit on message length
* An order lookup needs only the order ID, so it never returns the customer name

## Not in this branch yet

* The eval set with a fixed held out split, variance across repeated runs and a case by case comparison between prompt versions

## Legacy v1 (reference only)

```bash
git checkout v1.0-legacy
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here
python src/agent.py --server --port 8000
```

v1 has no tool use and no tests, escalates by keyword, shares one conversation history between every client and installs on Python 3.12, not on 3.13 or newer on Windows.

## License

MIT, see `LICENSE`.
