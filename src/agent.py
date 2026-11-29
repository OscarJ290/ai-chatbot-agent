"""
AI Business Chatbot Agent - Portfolio Project
Author: Oscar J. Villa García
Description: Multi-turn conversational AI agent powered by Claude API.
             Configurable persona, FAQ lookup, lead capture, escalation detection.
             Runs as CLI or HTTP API server.
"""

import os, sys, json, logging, argparse
from pathlib import Path
from datetime import datetime
import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

CLAUDE_API = "https://api.anthropic.com/v1/messages"
MODEL      = "claude-sonnet-4-20250514"
OUTPUT_DIR = Path(__file__).parent.parent / "output"

DEFAULT_CONFIG = {
    "agent_name":   "Aria",
    "company_name": "Acme Corp",
    "language":     "English",
    "tone":         "friendly and professional",
    "max_tokens":   512,
    "faqs": [
        {"q": "What are your business hours?",       "a": "We're open Monday-Friday 9 AM-6 PM EST."},
        {"q": "Do you offer refunds?",               "a": "Yes, full refunds within 30 days of purchase."},
        {"q": "How can I contact support?",          "a": "Email support@acmecorp.com or call 1-800-ACME."},
        {"q": "What payment methods do you accept?", "a": "We accept Visa, Mastercard, PayPal, and bank transfers."},
    ],
    "escalation_keywords": ["urgent", "legal", "lawsuit", "refund", "manager", "supervisor"],
}


class AgentTools:
    def __init__(self, config):
        self.config = config
        self.leads = []

    def faq_lookup(self, question):
        q_lower = question.lower()
        for faq in self.config.get("faqs", []):
            if any(word in q_lower for word in faq["q"].lower().split()):
                return faq["a"]
        return None

    def capture_lead(self, name, email, inquiry):
        lead = {"name": name, "email": email, "inquiry": inquiry, "captured_at": datetime.now().isoformat()}
        self.leads.append(lead)
        log.info(f"Lead captured: {name} <{email}>")
        return f"Thanks {name}! I've noted your info and someone will reach out to {email} shortly."

    def check_escalation(self, message):
        m = message.lower()
        return any(kw in m for kw in self.config.get("escalation_keywords", []))

    def escalate(self):
        return "This seems like something that needs personal attention. I'm connecting you with a human agent — please hold or email us directly."


class ChatbotAgent:
    def __init__(self, config=None):
        self.config = config or DEFAULT_CONFIG
        self.tools = AgentTools(self.config)
        self.history = []
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError("ANTHROPIC_API_KEY not set.")
        self.api_key = api_key

    @property
    def system_prompt(self):
        faqs_text = "\n".join(f"Q: {f['q']}\nA: {f['a']}" for f in self.config.get("faqs", []))
        return f"""You are {self.config['agent_name']}, a {self.config['tone']} AI assistant for {self.config['company_name']}.

Your role:
- Answer customer questions clearly and helpfully
- Use the FAQs below as your primary knowledge base
- If you don't know something, say so honestly
- Keep responses concise (2-4 sentences max)
- Never make up information about products, prices, or policies

FAQs:
{faqs_text}

Language: {self.config['language']}"""

    def reply(self, user_message):
        if self.tools.check_escalation(user_message):
            response = self.tools.escalate()
            self.history.append({"role": "user", "content": user_message})
            self.history.append({"role": "assistant", "content": response})
            return response
        self.history.append({"role": "user", "content": user_message})
        resp = requests.post(
            CLAUDE_API,
            headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={"model": MODEL, "max_tokens": self.config.get("max_tokens", 512), "system": self.system_prompt, "messages": self.history},
            timeout=30,
        )
        resp.raise_for_status()
        response = resp.json()["content"][0]["text"]
        self.history.append({"role": "assistant", "content": response})
        return response

    def save_session(self):
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUTPUT_DIR / f"session_{self.session_id}.json"
        path.write_text(json.dumps({"session_id": self.session_id, "agent": self.config["agent_name"], "company": self.config["company_name"], "messages": self.history, "leads": self.tools.leads, "total_turns": len([m for m in self.history if m["role"] == "user"])}, indent=2, ensure_ascii=False))
        log.info(f"Session saved -> {path}")
        return path

    def reset(self):
        self.history = []


def start_server(agent, port=8000):
    try:
        from fastapi import FastAPI
        from fastapi.middleware.cors import CORSMiddleware
        from pydantic import BaseModel
        import uvicorn

        app = FastAPI(title="AI Chatbot Agent", version="1.0.0")
        app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

        class ChatRequest(BaseModel):
            message: str
            session_reset: bool = False

        @app.post("/chat")
        def chat(req: ChatRequest):
            if req.session_reset:
                agent.reset()
            response = agent.reply(req.message)
            return {"response": response, "turns": len([m for m in agent.history if m["role"] == "user"])}

        @app.get("/session")
        def get_session():
            return {"history": agent.history, "leads": agent.tools.leads}

        @app.post("/session/save")
        def save():
            return {"saved": str(agent.save_session())}

        @app.get("/health")
        def health():
            return {"status": "ok", "agent": agent.config["agent_name"]}

        print(f"\n🤖 {agent.config['agent_name']} running at http://localhost:{port}")
        uvicorn.run(app, host="0.0.0.0", port=port)
    except ImportError:
        print("FastAPI not installed. Run: pip install fastapi uvicorn")


def run_cli(agent):
    print(f"\n🤖 {agent.config['agent_name']} — {agent.config['company_name']}")
    print("   Type 'exit' to quit, 'reset' to clear history, 'save' to export log.\n")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_input:
            continue
        if user_input.lower() == "exit":
            break
        if user_input.lower() == "reset":
            agent.reset()
            print("--- History cleared ---\n")
            continue
        if user_input.lower() == "save":
            print(f"--- Session saved: {agent.save_session()} ---\n")
            continue
        print(f"\n{agent.config['agent_name']}: {agent.reply(user_input)}\n")
    agent.save_session()


if __name__ == "__main__":
    # Redirected output keeps the locale's encoding (cp1252 on Windows), which
    # cannot encode the startup banner's emoji and killed the process before
    # the server or CLI started. Replacing unencodable characters keeps the
    # banner intact on normal terminals and never crashes on redirected ones.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, OSError):
            pass
    parser = argparse.ArgumentParser(description="AI Chatbot Agent — Claude API")
    parser.add_argument("--config", default=None, help="Path to JSON config file")
    parser.add_argument("--server", action="store_true", help="Run as HTTP API server")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    config = DEFAULT_CONFIG
    if args.config:
        config = json.loads(Path(args.config).read_text())
    agent = ChatbotAgent(config)
    start_server(agent, args.port) if args.server else run_cli(agent)
