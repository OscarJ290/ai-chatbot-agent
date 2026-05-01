# 💬 AI Business Chatbot Agent — Portfolio Project

Fully configurable AI chatbot powered by the **Claude API**. Handles multi-turn conversations, FAQ lookup, lead capture, and escalation detection. Runs as CLI or HTTP API.

Built by **Oscar J. Villa García** · [ojviga@gmail.com](mailto:ojviga@gmail.com)

---

## 🚀 Quick Start

```bash
git clone https://github.com/oscarjvilla290/ai-chatbot-agent.git
cd ai-chatbot-agent && pip install -r requirements.txt
echo "ANTHROPIC_API_KEY=sk-ant-your-key-here" > .env

# CLI mode
python src/agent.py

# Spanish config example
python src/agent.py --config src/config_example.json

# HTTP API mode
python src/agent.py --server --port 8000
```

---

## ✨ Features

- Multi-turn memory — full conversation context
- FAQ lookup — answers from your knowledge base first
- Auto-escalation — detects urgent keywords
- Lead capture — saves name + email + inquiry
- Fully configurable via JSON (persona, tone, language, FAQs)
- HTTP API mode (FastAPI) for website integration
- Session export as JSON

---

## 🌐 HTTP API

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/chat` | Send message, get response |
| GET | `/session` | View conversation + leads |
| POST | `/session/save` | Export session to JSON |
| GET | `/health` | Agent status |

---

## 🛠️ Tech Stack

**Python 3.11+** · **Claude API** · **FastAPI** · **uvicorn**

---

## 📄 License

MIT
