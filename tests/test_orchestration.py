import asyncio
import time

import pytest

from agent_orchestra import (
    Agent,
    Debate,
    Parallel,
    Reflection,
    Router,
    Sequential,
    Supervisor,
    Tracer,
    Workflow,
    WorkflowError,
)
from agent_orchestra.llm import FunctionLLM, ScriptedLLM, call, calls


def echo(name: str) -> Agent:
    return Agent(name, FunctionLLM(lambda t: f"{name}({t.task.splitlines()[0]})"), description=f"{name} agent")


async def test_sequential_pipeline_passes_output_forward():
    a = Agent("a", ScriptedLLM(["draft"]))
    b_llm = ScriptedLLM(["polished"])
    b = Agent("b", b_llm)
    result = await Sequential([a, b]).run("write")
    assert result.output == "polished"
    assert "draft" in b_llm.calls[0][0].content
    assert list(result.steps) == ["a", "b"]


async def test_parallel_runs_concurrently_and_aggregates():
    async def slow(turn):
        await asyncio.sleep(0.2)
        return "done"

    agents = [Agent(f"w{i}", FunctionLLM(slow)) for i in range(5)]
    t0 = time.perf_counter()
    result = await Parallel(agents, aggregator=lambda outs: f"{len(outs)} results").run("go")
    assert time.perf_counter() - t0 < 0.6
    assert result.output == "5 results"


async def test_parallel_with_agent_aggregator_and_per_agent_tasks():
    synth_llm = ScriptedLLM(["synthesis"])
    result = await Parallel([echo("x"), echo("y")], aggregator=Agent("synth", synth_llm)).run(
        "default", tasks={"y": "special"}
    )
    assert result.steps["y"].output == "y(special)"
    assert "<x>" in synth_llm.calls[0][0].content
    assert result.output == "synthesis"


async def test_supervisor_delegates_to_workers():
    tracer = Tracer()
    boss = ScriptedLLM(
        [
            calls(("ask_research", {"task": "find facts"}), ("ask_math", {"task": "crunch"})),
            call("ask_writer", task="write it up", context="facts + numbers"),
            "FINAL REPORT",
        ]
    )
    sup = Supervisor(boss, [echo("research"), echo("math"), echo("writer")], tracer=tracer)
    result = await sup.run("make a report")
    assert result.output == "FINAL REPORT"
    assert result.metadata["delegations"] == ["ask_research", "ask_math", "ask_writer"]
    assert "research: research agent" in sup.manager.instructions


async def test_router_dispatches_to_one_specialist():
    router = Router(
        ScriptedLLM([call("route", target="billing", reason="invoice question"), "ok"]),
        [echo("billing"), echo("tech")],
    )
    result = await router.run("Why was I charged twice?")
    assert result.metadata["route"] == "billing"
    assert result.output.startswith("billing(")
    assert "tech" not in result.steps


async def test_router_falls_back_on_invalid_choice():
    router = Router(
        ScriptedLLM([call("route", target="nonexistent", reason="?"), "gave up"]),
        [echo("billing")],
        fallback=echo("general"),
    )
    result = await router.run("hmm")
    assert result.metadata["route"] == "general"


async def test_reflection_loop_until_approved():
    gen = Agent("gen", ScriptedLLM(["v1", "v2"]))
    critic = Agent("critic", ScriptedLLM(["add tests", "APPROVED"]))
    result = await Reflection(gen, critic, max_rounds=3).run("code")
    assert result.output == "v2"
    assert result.metadata == {"rounds": 2, "approved": True}


async def test_reflection_gives_up_after_max_rounds():
    gen = Agent("gen", ScriptedLLM(["v1", "v2"]))
    critic = Agent("critic", ScriptedLLM(["no", "still no"]))
    result = await Reflection(gen, critic, max_rounds=2).run("code")
    assert result.metadata["approved"] is False
    assert result.output == "v2"


async def test_debate_shares_positions_between_rounds():
    pro_llm = ScriptedLLM(["pro opening", "pro rebuttal"])
    con_llm = ScriptedLLM(["con opening", "con rebuttal"])
    judge_llm = ScriptedLLM(["pro wins"])
    result = await Debate([Agent("pro", pro_llm), Agent("con", con_llm)], Agent("judge", judge_llm), rounds=2).run(
        "Should we?"
    )
    assert "con opening" in pro_llm.calls[1][0].content
    assert "pro rebuttal" in judge_llm.calls[0][0].content
    assert result.output == "pro wins"


async def test_workflow_dag_ordering_parallelism_and_conditions():
    tracer = Tracer()
    wf = Workflow(tracer=tracer)
    wf.add("a", echo("a"))
    wf.add("b", echo("b"))
    wf.add("score", lambda outs: "HIGH" if "a(" in outs["a"] else "LOW", deps=["a"])
    wf.add(
        "escalate",
        echo("esc"),
        deps=["score", "b"],
        prompt="escalate {score} {b}",
        when=lambda outs: outs["score"] == "HIGH",
    )
    wf.add("ignore", echo("ign"), deps=["score"], when=lambda outs: outs["score"] == "LOW")
    wf.add("after_ignore", echo("x"), deps=["ignore"])
    assert wf.order() == [["a", "b"], ["score"], ["escalate", "ignore"], ["after_ignore"]]
    result = await wf.run("data room")
    outs = result.metadata["outputs"]
    assert outs["escalate"].startswith("esc(escalate HIGH b(")
    assert set(result.metadata["skipped"]) == {"ignore", "after_ignore"}
    assert result.output == outs["escalate"]
    assert "escalate{{escalate?}}" in wf.mermaid()
    assert wf.blackboard.get("score") == "HIGH"


def test_workflow_validation():
    wf = Workflow()
    wf.add("a", echo("a"), deps=["b"])
    wf.add("b", echo("b"), deps=["a"])
    with pytest.raises(WorkflowError, match="cycle"):
        wf.order()
    with pytest.raises(WorkflowError, match="undeclared"):
        Workflow().add("x", echo("x"), prompt="{missing}")
    bad = Workflow().add("x", echo("x"), deps=["ghost"])
    with pytest.raises(WorkflowError, match="unknown"):
        bad.order()


async def test_workflow_retries_then_fails():
    attempts = []

    def flaky(outs):
        attempts.append(1)
        if len(attempts) < 2:
            raise ConnectionError("transient")
        return "ok"

    result = await Workflow().add("f", flaky, retries=1).run("go")
    assert result.output == "ok"

    def broken(outs):
        raise ValueError("nope")

    with pytest.raises(WorkflowError, match="failed after 2"):
        await Workflow().add("g", broken, retries=1).run("go")


async def test_workflow_explicit_output_node():
    wf = Workflow(output="a")
    wf.add("a", echo("a"))
    wf.add("b", echo("b"))
    assert (await wf.run("t")).output.startswith("a(")
