"""Declarative DAG workflows: nodes run as soon as their dependencies finish.

Example::

    wf = Workflow(tracer=tracer)
    wf.add("ip", ip_agent, prompt="Review IP risks in: {input}")
    wf.add("privacy", privacy_agent, prompt="Review privacy risks in: {input}")
    wf.add("memo", writer, deps=["ip", "privacy"], prompt="Write a memo from:\\n{ip}\\n{privacy}")
    result = await wf.run("Target company data room summary ...")
"""

from __future__ import annotations

import asyncio
import string
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field

from ..agent import Agent, AgentResult
from ..memory import Blackboard
from ..messages import Usage
from ..tracing import NullTracer, Tracer
from .base import OrchestrationResult

NodeFn = Callable[[dict[str, str]], str | Awaitable[str]]
Condition = Callable[[dict[str, str]], bool]


class WorkflowError(RuntimeError):
    pass


@dataclass
class Node:
    name: str
    runner: Agent | NodeFn
    deps: list[str] = field(default_factory=list)
    prompt: str = "{input}"
    when: Condition | None = None
    retries: int = 0


class Workflow:
    def __init__(
        self,
        *,
        max_concurrency: int = 8,
        output: str | None = None,
        blackboard: Blackboard | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        self.nodes: dict[str, Node] = {}
        self.max_concurrency = max_concurrency
        self.output = output
        self.blackboard = blackboard or Blackboard()
        self.tracer = tracer or NullTracer()

    def add(
        self,
        name: str,
        runner: Agent | NodeFn,
        *,
        deps: Sequence[str] = (),
        prompt: str = "{input}",
        when: Condition | None = None,
        retries: int = 0,
    ) -> Workflow:
        if name in self.nodes or name == "input":
            raise WorkflowError(f"invalid or duplicate node name: {name!r}")
        fields = {f for _, f, _, _ in string.Formatter().parse(prompt) if f}
        undeclared = fields - set(deps) - {"input"}
        if undeclared:
            raise WorkflowError(f"node {name!r} prompt references undeclared deps {sorted(undeclared)}")
        self.nodes[name] = Node(name, runner, list(deps), prompt, when, retries)
        return self

    def order(self) -> list[list[str]]:
        """Topological layers (Kahn's algorithm). Raises on unknown deps or cycles."""
        for node in self.nodes.values():
            for d in node.deps:
                if d not in self.nodes:
                    raise WorkflowError(f"node {node.name!r} depends on unknown node {d!r}")
        indegree = {n: len(node.deps) for n, node in self.nodes.items()}
        layers: list[list[str]] = []
        ready = sorted(n for n, k in indegree.items() if k == 0)
        seen = 0
        while ready:
            layers.append(ready)
            seen += len(ready)
            nxt = []
            for done in ready:
                for n, node in self.nodes.items():
                    if done in node.deps:
                        indegree[n] -= 1
                        if indegree[n] == 0:
                            nxt.append(n)
            ready = sorted(nxt)
        if seen != len(self.nodes):
            cyclic = sorted(n for n, k in indegree.items() if k > 0)
            raise WorkflowError(f"cycle detected among {cyclic}")
        return layers

    def mermaid(self) -> str:
        """Render the workflow as a Mermaid flowchart (paste into GitHub markdown)."""
        lines = ["flowchart LR", "    input([input])"]
        for node in self.nodes.values():
            shape = f"{node.name}{{{{{node.name}?}}}}" if node.when else f"{node.name}[{node.name}]"
            lines.append(f"    {shape}")
            for d in node.deps or ["input"]:
                lines.append(f"    {d} --> {node.name}")
        return "\n".join(lines)

    async def run(self, task: str) -> OrchestrationResult:
        self.order()  # validate before doing any work
        outputs: dict[str, str] = {"input": task}
        steps: dict[str, AgentResult] = {}
        skipped: list[str] = []
        done: dict[str, asyncio.Event] = {n: asyncio.Event() for n in self.nodes}
        sem = asyncio.Semaphore(self.max_concurrency)

        async def execute(node: Node) -> None:
            try:
                await asyncio.gather(*(done[d].wait() for d in node.deps))
                if any(d in skipped for d in node.deps) or (node.when and not node.when(outputs)):
                    skipped.append(node.name)
                    self.tracer.emit("node_skipped", node.name)
                    return
                prompt = node.prompt.format(**{k: outputs.get(k, "") for k in ["input", *node.deps]})
                async with sem:
                    self.tracer.emit("node_start", node.name, deps=node.deps)
                    out = await self._attempt(node, prompt, outputs, steps)
                outputs[node.name] = out
                await self.blackboard.post(node.name, out, author=node.name)
                self.tracer.emit("node_done", node.name)
            finally:
                done[node.name].set()

        await asyncio.gather(*(execute(n) for n in self.nodes.values()))

        if self.output is not None:
            finals = [outputs.get(self.output, "")]
        else:
            sinks = [n for n in self.nodes if not any(n in o.deps for o in self.nodes.values())]
            finals = [outputs[s] for s in sinks if s in outputs]
        return OrchestrationResult(
            "\n\n".join(finals),
            steps,
            {"outputs": {k: v for k, v in outputs.items() if k != "input"}, "skipped": skipped, "layers": self.order()},
        )

    async def _attempt(self, node: Node, prompt: str, outputs: dict[str, str], steps: dict) -> str:
        last_exc: Exception | None = None
        for attempt in range(node.retries + 1):
            try:
                if isinstance(node.runner, Agent):
                    result = await node.runner.run(prompt)
                    steps[node.name] = result
                    return result.output
                value = node.runner(dict(outputs))
                if asyncio.iscoroutine(value):
                    value = await value
                steps[node.name] = AgentResult(node.name, str(value), [], 0, Usage())
                return str(value)
            except Exception as exc:  # retry transient failures
                last_exc = exc
                self.tracer.emit("node_retry", node.name, attempt=attempt + 1, error=repr(exc))
        raise WorkflowError(f"node {node.name!r} failed after {node.retries + 1} attempt(s)") from last_exc
