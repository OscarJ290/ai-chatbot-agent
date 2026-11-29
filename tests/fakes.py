"""A scripted stand in for the Anthropic client. It never opens a connection."""

import copy
import itertools

from anthropic.types import Message, TextBlock, ThinkingBlock, ToolUseBlock, Usage

_ids = itertools.count(1)


def text(value):
    return TextBlock(type="text", text=value)


def thinking(value="", signature="sig-test"):
    return ThinkingBlock(type="thinking", thinking=value, signature=signature)


def tool_use(name, arguments):
    return ToolUseBlock(type="tool_use", id=f"toolu_{next(_ids):04d}", name=name, input=arguments)


def response(*blocks, stop_reason=None):
    if stop_reason is None:
        stop_reason = "tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn"
    return Message(
        id=f"msg_{next(_ids):04d}",
        type="message",
        role="assistant",
        model="claude-sonnet-5-5",
        content=list(blocks),
        stop_reason=stop_reason,
        usage=Usage(input_tokens=1, output_tokens=1),
    )


class FakeClient:
    """Returns the scripted responses in order and records every request.

    A script item can also be a function that receives the request and returns a
    response, or an exception to raise.
    """

    def __init__(self, *script):
        self.script = list(script)
        self.requests = []
        self.messages = self

    def create(self, **request):
        self.requests.append(copy.deepcopy(request))
        if not self.script:
            raise AssertionError("the agent called the model more times than scripted")
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item(request) if callable(item) else item
