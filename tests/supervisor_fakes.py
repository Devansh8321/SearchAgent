"""Shared fake OpenAI-compatible clients for offline supervisor tests."""

from __future__ import annotations

import json
from types import SimpleNamespace

from openai.types.chat import ChatCompletion


class CallableSupervisor:
    """Fake OpenAI client for supervisor loops supporting callables + recording offered tools."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.seen_tools: list[list[dict]] = []
        self._i = 0
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.seen_tools.append(list(kwargs.get("tools") or []))
        step = self.steps[self._i]
        self._i += 1
        name, args = step(kwargs["messages"]) if callable(step) else step
        call = SimpleNamespace(
            id=f"sc_{self._i}",
            type="function",
            function=SimpleNamespace(name=name, arguments=json.dumps(args)),
        )
        msg = SimpleNamespace(
            role="assistant",
            content=None,
            tool_calls=[call],
            model_dump=lambda **_kw: {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": name, "arguments": call.function.arguments},
                    }
                ],
            },
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )


def _completion(name: str, args: dict):
    return ChatCompletion.model_validate(
        {
            "id": "x",
            "created": 0,
            "model": "fake",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"call-{name}",
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": json.dumps(args),
                                },
                            }
                        ],
                    },
                }
            ],
        }
    )
