from typing import Literal

import pytest

from agent_orchestra import Agent, ApprovalPolicy, Blackboard, Budget, Tracer, tool
from agent_orchestra.llm import FunctionLLM, ScriptedLLM, call, calls
from agent_orchestra.memory import window
from agent_orchestra.messages import Message, Role, ToolCall
from agent_orchestra.tools import ToolError


@tool
def add(a: int, b: int = 0) -> int:
    """Add two integers.

    Args:
        a: First addend.
        b: Second addend.
    """
    return a + b


@tool
async def lookup(country: Literal["AU", "US"]) -> dict:
    """Look up a capital city."""
    return {"AU": "Canberra", "US": "Washington"}[country]


@tool(requires_approval=True)
def wire_funds(amount: float) -> str:
    """Move money (dangerous)."""
    return f"sent {amount}"


def test_schema_from_signature_and_docstring():
    assert add.name == "add"
    assert add.description == "Add two integers."
    props = add.parameters["properties"]
    assert props["a"] == {"type": "integer", "description": "First addend."}
    assert props["b"]["default"] == 0
    assert add.parameters["required"] == ["a"]
    assert lookup.parameters["properties"]["country"]["enum"] == ["AU", "US"]


async def test_tool_validation():
    assert await add.invoke({"a": 2, "b": 3}) == "5"
    assert await lookup.invoke({"country": "AU"}) == "Canberra"
    with pytest.raises(ToolError, match="missing"):
        await add.invoke({})
    with pytest.raises(ToolError, match="unknown"):
        await add.invoke({"a": 1, "zzz": 2})
    with pytest.raises(ToolError, match="one of"):
        await lookup.invoke({"country": "NZ"})


async def test_agent_tool_loop_runs_parallel_calls():
    llm = ScriptedLLM(
        [
            calls(("add", {"a": 2, "b": 3}), ("lookup", {"country": "AU"})),
            "5 and Canberra",
        ]
    )
    tracer = Tracer()
    agent = Agent("calc", llm, tools=[add, lookup], tracer=tracer)
    result = await agent.run("do things")
    assert result.output == "5 and Canberra"
    assert result.steps == 2
    tool_msgs = [m for m in result.messages if m.role == Role.TOOL]
    assert [m.content for m in tool_msgs] == ["5", "Canberra"]
    assert tracer.summary()["tool_calls"] == {"add": 1, "lookup": 1}
    assert result.usage.total > 0


async def test_tool_errors_become_observations():
    llm = ScriptedLLM([call("nope"), call("add"), "recovered"])
    result = await Agent("a", llm, tools=[add]).run("x")
    contents = [m.content for m in result.messages if m.role == Role.TOOL]
    assert contents[0].startswith("ERROR: unknown tool")
    assert "missing required" in contents[1]
    assert result.output == "recovered"


async def test_budget_halts_runaway_agent():
    llm = FunctionLLM(lambda turn: call("add", a=1))
    result = await Agent("loop", llm, tools=[add], budget=Budget(max_steps=3)).run("forever")
    assert "step limit" in result.stopped_by
    assert result.steps == 4  # the 4th step trips the limit


async def test_shared_budget_across_agents():
    shared = Budget(max_steps=3)
    a = Agent("a", ScriptedLLM(["one", "two"]))
    await a.run("x", budget=shared)
    await a.run("y", budget=shared)
    b = Agent("b", ScriptedLLM(["three", "four"]))
    await b.run("z", budget=shared)
    result = await b.run("w", budget=shared)
    assert result.stopped_by != "completed"


async def test_approval_policy_and_human_in_the_loop():
    seen = []

    async def reviewer(agent, tc: ToolCall):
        seen.append((agent, tc.arguments["amount"]))
        return tc.arguments["amount"] < 100

    llm = ScriptedLLM([call("wire_funds", amount=50.0), call("wire_funds", amount=5000.0), "done"])
    result = await Agent("ops", llm, tools=[wire_funds], policy=ApprovalPolicy(reviewer=reviewer)).run("pay")
    outs = [m.content for m in result.messages if m.role == Role.TOOL]
    assert outs[0] == "sent 50.0"
    assert outs[1].startswith("BLOCKED: reviewer rejected")
    assert seen == [("ops", 50.0), ("ops", 5000.0)]

    denied = await Agent(
        "x", ScriptedLLM([call("add", a=1), "ok"]), tools=[add], policy=ApprovalPolicy(deny=["add"])
    ).run("t")
    assert "denied" in denied.messages[2].content

    unreviewed = await Agent("y", ScriptedLLM([call("wire_funds", amount=1.0), "ok"]), tools=[wire_funds]).run("t")
    assert "no reviewer" in unreviewed.messages[2].content


async def test_persistent_memory_and_context():
    llm = ScriptedLLM(["first", "second"])
    agent = Agent("p", llm, persistent=True)
    await agent.run("hello", context="ctx")
    await agent.run("again")
    second_call = llm.calls[1]
    assert [m.content for m in second_call if m.role == Role.USER][0].startswith("hello")
    assert "<context>" in second_call[0].content


def test_window_never_orphans_tool_results():
    tc = ToolCall("add", {})
    msgs = [
        Message.user("task"),
        Message.assistant("", [tc]),
        Message.tool(tc, "1"),
        Message.tool(tc, "2"),
        Message.assistant("final"),
    ]
    kept = window(msgs, 3)
    assert kept[0].content == "task"
    assert all(m.role != Role.TOOL for m in kept[1:2])


async def test_agent_as_tool_delegation():
    worker = Agent("worker", ScriptedLLM(["worker says hi"]), description="Greets people")
    t = worker.as_tool()
    assert t.name == "ask_worker"
    assert "Greets people" in t.description
    assert await t.invoke({"task": "greet"}) == "worker says hi"


async def test_blackboard_pubsub():
    bb = Blackboard()
    events = []
    bb.subscribe(lambda e: events.append(e.key))
    await bb.post("finding", 42, author="analyst")
    assert bb.get("finding") == 42
    assert events == ["finding"]
    assert "analyst" in bb.render()
    assert await bb.wait_for("finding", timeout=1) == 42


def test_tracer_json_roundtrip(tmp_path):
    tr = Tracer()
    tr.emit("tool_call", "a", tool="add")
    out = tmp_path / "trace.json"
    tr.to_json(out)
    assert '"tool": "add"' in out.read_text()
