"""The agent loop: one history per session and a limited number of tool rounds.

History is append only. The content of every assistant response is stored exactly
as it arrived, including thinking blocks, because the API rejects or drops thinking
blocks whose earlier conversation was edited. One exception: the content of a
refusal is incomplete by definition and is not stored.
"""

import logging
import threading
from dataclasses import dataclass, field

from .config import DEFAULT_MODEL
from .tools import Toolbox

log = logging.getLogger(__name__)

MAX_TOKENS = 16000
MAX_TOOL_ITERATIONS = 5

TOOL_LIMIT_REPLY = (
    "Lo siento, no pude completar tu solicitud. Intenta de nuevo con un mensaje más "
    "específico o pide hablar con una persona.\n\n"
    "Sorry, I could not complete your request. Please try again with a more specific "
    "message or ask to talk to a person."
)
REFUSAL_REPLY = (
    "Lo siento, no puedo ayudar con esa solicitud.\n\n"
    "Sorry, I cannot help with that request."
)
NO_ANSWER_REPLY = (
    "Lo siento, no pude generar una respuesta completa. Por favor intenta de nuevo.\n\n"
    "Sorry, I could not produce a complete answer. Please try again."
)
NOT_EXECUTED = "This tool call was not executed: {reason}."


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict
    is_error: bool
    # The content of the tool result, exactly as it was sent to the model.
    output: str


@dataclass(frozen=True)
class AgentReply:
    text: str
    stop_reason: str
    tool_calls: tuple[ToolCall, ...] = ()
    limit_reached: bool = False


@dataclass
class _Session:
    history: list = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


class Agent:
    """Answers customer messages.

    `client` is anything with `messages.create(**kwargs)`: the Anthropic client in
    production and a scripted fake in tests.
    """

    def __init__(
        self,
        client,
        toolbox: Toolbox,
        system_prompt: str,
        model: str = DEFAULT_MODEL,
        effort: str | None = None,
    ):
        self.client = client
        self.toolbox = toolbox
        self.system_prompt = system_prompt
        self.model = model
        self.effort = effort
        self._sessions: dict[str, _Session] = {}
        self._sessions_lock = threading.Lock()

    def history(self, session_id: str) -> list:
        """A copy of the messages of one session."""
        with self._sessions_lock:
            session = self._sessions.get(session_id)
        return list(session.history) if session else []

    def reply(self, session_id: str, message: str) -> AgentReply:
        with self._sessions_lock:
            session = self._sessions.setdefault(session_id, _Session())
        # Two requests of the same session must not interleave their messages.
        with session.lock:
            return self._run(session_id, session.history, message)

    def _run(self, session_id: str, history: list, message: str) -> AgentReply:
        history.append({"role": "user", "content": message})
        calls: list[ToolCall] = []
        iterations = 0
        # Without an explicit effort the request does not mention it.
        options = {"output_config": {"effort": self.effort}} if self.effort else {}

        while True:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=MAX_TOKENS,
                system=self.system_prompt,
                tools=self.toolbox.definitions,
                messages=list(history),
                **options,
            )
            stop_reason = response.stop_reason

            if stop_reason == "refusal":
                log.warning("The model declined a request")
                history.append(_assistant_text(REFUSAL_REPLY))
                return AgentReply(REFUSAL_REPLY, stop_reason, tuple(calls))

            if response.content:
                history.append({"role": "assistant", "content": response.content})
            requested = [block for block in response.content if block.type == "tool_use"]

            if not requested:
                text = _text_of(response.content)
                if not text:
                    text = NO_ANSWER_REPLY
                    if not response.content:
                        history.append(_assistant_text(text))
                return AgentReply(text, stop_reason, tuple(calls))

            limit_reached = iterations >= MAX_TOOL_ITERATIONS
            if stop_reason != "tool_use" or limit_reached:
                # A truncated or surplus call is never run, but it still needs a result.
                reason = (
                    "the limit of tool iterations was reached"
                    if stop_reason == "tool_use"
                    else f"the response stopped with {stop_reason}"
                )
                results = [
                    _tool_result(block.id, NOT_EXECUTED.format(reason=reason), is_error=True)
                    for block in requested
                ]
                history.append({"role": "user", "content": results})
                text = TOOL_LIMIT_REPLY if stop_reason == "tool_use" else NO_ANSWER_REPLY
                history.append(_assistant_text(text))
                return AgentReply(
                    text, stop_reason, tuple(calls), limit_reached=stop_reason == "tool_use"
                )

            iterations += 1
            results = []
            for block in requested:
                arguments = dict(block.input)
                result = self.toolbox.execute(block.name, arguments, session_id)
                calls.append(ToolCall(block.name, arguments, result.is_error, result.content))
                results.append(_tool_result(block.id, result.content, result.is_error))
            # All results of one response go together in a single user message.
            history.append({"role": "user", "content": results})


def _assistant_text(text: str) -> dict:
    return {"role": "assistant", "content": [{"type": "text", "text": text}]}


def _tool_result(tool_use_id: str, content: str, is_error: bool) -> dict:
    result = {"type": "tool_result", "tool_use_id": tool_use_id, "content": content}
    if is_error:
        result["is_error"] = True
    return result


def _text_of(content: list) -> str:
    """The visible answer: text blocks only, never thinking blocks."""
    return "\n\n".join(block.text for block in content if block.type == "text").strip()
