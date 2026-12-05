"""Wire-format tests for provider adapters using fake SDK clients (no network)."""

import json
from types import SimpleNamespace as NS

from agent_orchestra.llm.anthropic import AnthropicLLM
from agent_orchestra.llm.openai import OpenAILLM
from agent_orchestra.messages import Message, ToolCall

TOOLS = [{"name": "add", "description": "Add", "parameters": {"type": "object", "properties": {}}}]


def transcript():
    tc1, tc2 = ToolCall("add", {"a": 1}, "t1"), ToolCall("add", {"a": 2}, "t2")
    return [
        Message.user("hi"),
        Message.assistant("thinking", [tc1, tc2]),
        Message.tool(tc1, "1"),
        Message.tool(tc2, "2"),
    ]


class FakeAnthropic:
    def __init__(self):
        self.kwargs = None
        self.messages = self

    async def create(self, **kwargs):
        self.kwargs = kwargs
        return NS(
            content=[NS(type="text", text="ok"), NS(type="tool_use", id="t3", name="add", input={"a": 3})],
            usage=NS(input_tokens=10, output_tokens=5),
            stop_reason="tool_use",
        )


async def test_anthropic_wire_format_groups_tool_results():
    fake = FakeAnthropic()
    llm = AnthropicLLM("claude-test", client=fake)
    resp = await llm.complete(transcript(), system="sys", tools=TOOLS)
    wire = fake.kwargs["messages"]
    assert fake.kwargs["system"] == "sys"
    assert fake.kwargs["tools"][0]["input_schema"] == {"type": "object", "properties": {}}
    assert [b["type"] for b in wire[1]["content"]] == ["text", "tool_use", "tool_use"]
    assert len(wire) == 3 and [b["tool_use_id"] for b in wire[2]["content"]] == ["t1", "t2"]
    assert resp.content == "ok" and resp.tool_calls[0].arguments == {"a": 3}
    assert resp.usage.total == 15


class FakeOpenAI:
    def __init__(self):
        self.kwargs = None
        self.chat = NS(completions=self)

    async def create(self, **kwargs):
        self.kwargs = kwargs
        tc = NS(id="t3", function=NS(name="add", arguments='{"a": 3}'))
        return NS(
            choices=[NS(message=NS(content=None, tool_calls=[tc]), finish_reason="tool_calls")],
            usage=NS(prompt_tokens=7, completion_tokens=3),
        )


async def test_openai_wire_format():
    fake = FakeOpenAI()
    resp = await OpenAILLM("gpt-test", client=fake).complete(transcript(), system="sys", tools=TOOLS)
    wire = fake.kwargs["messages"]
    assert wire[0] == {"role": "system", "content": "sys"}
    assert json.loads(wire[2]["tool_calls"][1]["function"]["arguments"]) == {"a": 2}
    assert [m["role"] for m in wire] == ["system", "user", "assistant", "tool", "tool"]
    assert fake.kwargs["tools"][0]["type"] == "function"
    assert resp.tool_calls[0].name == "add" and resp.usage.total == 10
