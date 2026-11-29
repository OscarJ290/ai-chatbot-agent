"""The four tools of the agent: their API definitions and their implementations.

A normal outcome, such as an order that does not exist, is returned as data.
A failure, such as an invalid email or a database error, raises ToolError and
reaches the model as a tool result marked with is_error.
"""

import json
import logging
import re
import sqlite3
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from .db import DATA_DIR, connect

log = logging.getLogger(__name__)


def _definition(name: str, description: str, properties: dict[str, str]) -> dict:
    return {
        "name": name,
        "description": description,
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                field: {"type": "string", "description": text} for field, text in properties.items()
            },
            "required": list(properties),
            "additionalProperties": False,
        },
    }


TOOL_DEFINITIONS = [
    _definition(
        "search_faq",
        "Search the store FAQ in Spanish and English. Use it for general questions about "
        "business hours, shipping, returns and refunds, payment methods and warranty.",
        {"query": "The customer question or its key words, in any language."},
    ),
    _definition(
        "lookup_order",
        "Look up the status of one order. Use it only when the customer gave an order ID.",
        {"order_id": "Order ID, the letters TS followed by five digits, for example TS10234."},
    ),
    _definition(
        "capture_lead",
        "Save the contact details of a customer who wants to be contacted or asks for a quote. "
        "Call it only with a name, email and inquiry that the customer actually gave.",
        {
            "name": "Name of the customer, as they gave it.",
            "email": "Email address of the customer, as they gave it.",
            "inquiry": "What the customer wants, in one or two sentences.",
        },
    ),
    _definition(
        "escalate_to_human",
        "Open a ticket for a person to handle the conversation. Use it for the cases that "
        "the store policies say must always be escalated.",
        {"reason": "Short summary of why a person is needed, including the order ID if known."},
    ),
]

EMAIL_PATTERN = re.compile(
    r"[A-Za-z0-9_%+-]+(\.[A-Za-z0-9_%+-]+)*"
    r"@([A-Za-z0-9]([A-Za-z0-9-]*[A-Za-z0-9])?\.)+[A-Za-z]{2,}"
)

# Common words that say nothing about the topic of a question.
STOPWORDS = frozenset(
    """a about an and any are at be can do does for from have how i in is it me my of on or
    our the their there to we what when where which with you your
    al como con cual cuales cuando de del donde el en es hay la las lo los me mi para
    por que se si son su sus tienen un una usted ustedes y
    hacen aceptan product products producto productos mexico""".split()
)

MAX_FAQ_RESULTS = 3


class ToolError(Exception):
    """A tool call that failed. The message is sent to the model."""


@dataclass(frozen=True)
class ToolResult:
    content: str
    is_error: bool = False


def _words(text: str) -> set[str]:
    """Lowercase words without accents or stopwords."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(char for char in decomposed if not unicodedata.combining(char))
    return set(re.findall(r"[a-z0-9]+", plain)) - STOPWORDS


def _required(arguments: dict, field: str, max_length: int) -> str:
    value = arguments.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ToolError(f"'{field}' is required and must be non empty text.")
    value = value.strip()
    if len(value) > max_length:
        raise ToolError(f"'{field}' is too long, the limit is {max_length} characters.")
    return value


class Toolbox:
    def __init__(self, db_path: Path, faq_path: Path = DATA_DIR / "faq.json"):
        self.db_path = db_path
        self.faq = json.loads(faq_path.read_text(encoding="utf-8"))

    @property
    def definitions(self) -> list[dict]:
        return TOOL_DEFINITIONS

    def execute(self, name: str, arguments: dict, session_id: str) -> ToolResult:
        """Run one tool call. This method does not raise."""
        try:
            if name == "search_faq":
                result = self.search_faq(_required(arguments, "query", 40_000))
            elif name == "lookup_order":
                result = self.lookup_order(_required(arguments, "order_id", 40))
            elif name == "capture_lead":
                result = self.capture_lead(
                    _required(arguments, "name", 200),
                    _required(arguments, "email", 254),
                    _required(arguments, "inquiry", 2000),
                    session_id,
                )
            elif name == "escalate_to_human":
                result = self.escalate_to_human(_required(arguments, "reason", 1000), session_id)
            else:
                known = ", ".join(tool["name"] for tool in TOOL_DEFINITIONS)
                raise ToolError(f"Unknown tool '{name}'. The available tools are: {known}.")
        except ToolError as error:
            return ToolResult(str(error), is_error=True)
        except sqlite3.Error:
            log.exception("Database error in tool %s", name)
            return ToolResult(
                "The store database is not available, so the action was not completed.",
                is_error=True,
            )
        except Exception:
            log.exception("Unexpected error in tool %s", name)
            return ToolResult(f"The tool '{name}' failed unexpectedly.", is_error=True)
        return ToolResult(json.dumps(result, ensure_ascii=False))

    def search_faq(self, query: str) -> dict:
        wanted = _words(query)
        scored = []
        for entry in self.faq:
            known = _words(" ".join(entry["keywords"]))
            for language in ("es", "en"):
                known |= _words(entry[language]["question"])
            score = len(wanted & known)
            if score:
                scored.append((score, entry))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        results = [
            {"id": entry["id"], "es": entry["es"], "en": entry["en"]}
            for _, entry in scored[:MAX_FAQ_RESULTS]
        ]
        return {"found": bool(results), "results": results}

    def lookup_order(self, order_id: str) -> dict:
        order_id = order_id.upper()
        with connect(self.db_path) as connection:
            # The customer name stays in the database: an order ID alone does not prove identity.
            row = connection.execute(
                "SELECT order_id, item, quantity, total_mxn, status, ordered_on, "
                "estimated_delivery, delivered_on FROM orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
        if row is None:
            return {"found": False, "order_id": order_id, "message": "Order not found."}
        return {"found": True, "order": dict(row)}

    def capture_lead(self, name: str, email: str, inquiry: str, session_id: str) -> dict:
        if len(email) > 254 or not EMAIL_PATTERN.fullmatch(email):
            raise ToolError(
                "The email address is not valid. Ask the customer to check it, "
                "the lead was not saved."
            )
        with connect(self.db_path) as connection:
            cursor = connection.execute(
                "INSERT INTO leads (session_id, name, email, inquiry) VALUES (?, ?, ?, ?)",
                (session_id, name, email, inquiry),
            )
        return {"saved": True, "lead_id": cursor.lastrowid}

    def escalate_to_human(self, reason: str, session_id: str) -> dict:
        with connect(self.db_path) as connection:
            cursor = connection.execute(
                "INSERT INTO tickets (session_id, reason) VALUES (?, ?)",
                (session_id, reason),
            )
        return {"created": True, "ticket_id": f"TK{cursor.lastrowid:05d}"}
