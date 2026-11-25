# AI Business Chatbot Agent

> **Rewrite in progress: tool use, tests and evals.**
>
> The code in `main` is the legacy v1, tagged `v1.0-legacy`. v1 calls the model `claude-sonnet-4-20250514`, which Anthropic retired on June 15, 2026, so today v1 returns an API error for every message that is not escalated. The rewrite replaces it.

## What v1 does

* Runs as a command line chat or as an HTTP API (FastAPI), calling the Claude Messages API directly over HTTP
* Reads persona, tone, language and FAQs from a JSON config file and puts the FAQs in the system prompt
* Escalates by keyword: if a message contains a configured keyword, it returns a fixed handoff message without calling the model
* Keeps one conversation history in memory per process, shared by every HTTP client
* Saves the session to a JSON file in `output/`

## Known limitations of v1

* The model ID is hardcoded and that model is retired
* Keyword escalation also catches questions the FAQ answers, for example a question about the refund policy
* No tool use: the model never calls a function
* No tests
* The API key must be set in the environment; `.env` files are not loaded
* The pinned dependencies install on Python 3.12, not on 3.13 or newer on Windows

## What the rewrite adds

* Real tool use: FAQ search, order lookup, lead capture and escalation decided by the model
* One conversation history per session
* Tests that run in CI without calling the API
* An eval set with a fixed held out split, variance across repeated runs and a case by case comparison between prompt versions

## Run v1 (reference only)

```bash
git clone https://github.com/OscarJ290/ai-chatbot-agent.git
cd ai-chatbot-agent
git checkout v1.0-legacy
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here
python src/agent.py
python src/agent.py --config src/config_example.json
python src/agent.py --server --port 8000
```

## HTTP API (v1)

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/chat` | Send a message, get the response |
| GET | `/session` | View the conversation |
| POST | `/session/save` | Export the session to JSON |
| GET | `/health` | Agent status |

## License

MIT, see `LICENSE`.
