"""Canonical multi-agent orchestration patterns.

* :class:`Sequential`  - pipeline; each agent refines the previous output.
* :class:`Parallel`    - fan-out / fan-in with bounded concurrency.
* :class:`Supervisor`  - hierarchical delegation; a manager plans and calls workers as tools.
* :class:`Router`      - triage; a classifier dispatches to exactly one specialist.
* :class:`Reflection`  - generator ↔ critic loop until the critic approves.
* :class:`Debate`      - N agents argue over rounds, a judge rules.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence

from ..agent import Agent, AgentResult
from ..guardrails import Budget
from ..llm.base import LLM
from ..tools import tool
from ..tracing import NullTracer, Tracer
from .base import OrchestrationResult


class Sequential:
    def __init__(self, agents: Sequence[Agent], *, tracer: Tracer | None = None) -> None:
        if not agents:
            raise ValueError("Sequential needs at least one agent")
        self.agents = list(agents)
        self.tracer = tracer or NullTracer()

    async def run(self, task: str) -> OrchestrationResult:
        steps: dict[str, AgentResult] = {}
        current = task
        for i, agent in enumerate(self.agents):
            self.tracer.emit("stage", "sequential", index=i, agent=agent.name)
            context = None if i == 0 else f"Original task: {task}\n\nOutput of previous stage:\n{current}"
            prompt = task if i == 0 else "Continue the work using the previous stage's output."
            result = await agent.run(prompt, context=context)
            steps[agent.name] = result
            current = result.output
        return OrchestrationResult(current, steps)


Aggregator = Agent | Callable[[dict[str, str]], str | Awaitable[str]]


class Parallel:
    """Run agents concurrently on the same task (or per-agent tasks), then merge."""

    def __init__(
        self,
        agents: Sequence[Agent],
        *,
        aggregator: Aggregator | None = None,
        max_concurrency: int = 8,
        tracer: Tracer | None = None,
    ) -> None:
        self.agents = list(agents)
        self.aggregator = aggregator
        self.semaphore = asyncio.Semaphore(max_concurrency)
        self.tracer = tracer or NullTracer()

    async def _one(self, agent: Agent, task: str) -> AgentResult:
        async with self.semaphore:
            return await agent.run(task)

    async def run(self, task: str, *, tasks: dict[str, str] | None = None) -> OrchestrationResult:
        tasks = tasks or {}
        self.tracer.emit("fan_out", "parallel", agents=[a.name for a in self.agents])
        results = await asyncio.gather(*(self._one(a, tasks.get(a.name, task)) for a in self.agents))
        steps = {r.agent: r for r in results}
        outputs = {name: r.output for name, r in steps.items()}
        self.tracer.emit("fan_in", "parallel", received=list(outputs))

        if self.aggregator is None:
            merged = "\n\n".join(f"## {name}\n{out}" for name, out in outputs.items())
        elif isinstance(self.aggregator, Agent):
            context = "\n\n".join(f"<{n}>\n{o}\n</{n}>" for n, o in outputs.items())
            agg = await self.aggregator.run(f"Synthesize these independent results for: {task}", context=context)
            steps[self.aggregator.name] = agg
            merged = agg.output
        else:
            merged = self.aggregator(outputs)
            if asyncio.iscoroutine(merged):
                merged = await merged
        return OrchestrationResult(merged, steps)


class Supervisor:
    """A manager agent that decomposes the task and delegates to worker agents.

    Workers are exposed to the manager as tools, so the manager's own LLM decides
    the plan, the order of delegation, and when the job is done. Independent
    delegations requested in the same turn execute in parallel.
    """

    DEFAULT_INSTRUCTIONS = (
        "You are a supervisor coordinating a team of specialist agents. Break the task "
        "into sub-tasks, delegate each to the most suitable specialist using your tools, "
        "review their work, and delegate again if something is missing. When the work is "
        "complete, reply with the final deliverable (no tool call)."
    )

    def __init__(
        self,
        llm: LLM,
        workers: Sequence[Agent],
        *,
        name: str = "supervisor",
        instructions: str | None = None,
        budget: Budget | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        self.workers = {w.name: w for w in workers}
        self.tracer = tracer or NullTracer()
        roster = "\n".join(f"- {w.name}: {w.description}" for w in workers)
        self.manager = Agent(
            name,
            llm,
            instructions=f"{instructions or self.DEFAULT_INSTRUCTIONS}\n\nYour team:\n{roster}",
            tools=[w.as_tool() for w in workers],
            budget=budget or Budget(max_steps=20),
            tracer=self.tracer,
        )

    async def run(self, task: str) -> OrchestrationResult:
        result = await self.manager.run(task)
        delegations = self.tracer.filter("tool_call", agent=self.manager.name)
        return OrchestrationResult(
            result.output,
            {self.manager.name: result},
            {"delegations": [e.data["tool"] for e in delegations]},
        )


class Router:
    """Classify a request and hand it to exactly one specialist."""

    def __init__(
        self,
        llm: LLM,
        routes: Sequence[Agent],
        *,
        fallback: Agent | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        self.routes = {a.name: a for a in routes}
        self.fallback = fallback
        self.tracer = tracer or NullTracer()
        self._choice: dict[str, str] = {}
        names = list(self.routes)

        @tool(name="route")
        def route(target: str, reason: str) -> str:
            """Send the request to one specialist.

            Args:
                target: Name of the specialist to handle the request.
                reason: One sentence explaining the choice.
            """
            self._choice = {"target": target, "reason": reason}
            return f"routed to {target}"

        route.parameters["properties"]["target"]["enum"] = names
        menu = "\n".join(f"- {a.name}: {a.description}" for a in routes)
        self.classifier = Agent(
            "router",
            llm,
            instructions=f"Route each request to the single best specialist by calling `route`.\n{menu}",
            tools=[route],
            budget=Budget(max_steps=3),
            tracer=self.tracer,
        )

    async def run(self, task: str) -> OrchestrationResult:
        self._choice = {}
        triage = await self.classifier.run(task)
        target = self.routes.get(self._choice.get("target", ""), self.fallback)
        if target is None:
            raise RuntimeError("router chose no valid route and no fallback is configured")
        self.tracer.emit("routed", "router", target=target.name, reason=self._choice.get("reason"))
        result = await target.run(task)
        return OrchestrationResult(
            result.output, {"router": triage, target.name: result}, {"route": target.name, **self._choice}
        )


class Reflection:
    """Generator/critic loop: draft, critique, revise - until approved or out of rounds."""

    def __init__(
        self,
        generator: Agent,
        critic: Agent,
        *,
        max_rounds: int = 3,
        approval_token: str = "APPROVED",
        tracer: Tracer | None = None,
    ) -> None:
        self.generator, self.critic = generator, critic
        self.max_rounds = max_rounds
        self.token = approval_token
        self.tracer = tracer or NullTracer()

    async def run(self, task: str) -> OrchestrationResult:
        steps: dict[str, AgentResult] = {}
        draft = await self.generator.run(task)
        steps["draft_1"] = draft
        for round_ in range(1, self.max_rounds + 1):
            review = await self.critic.run(
                f"Review this draft for the task below. Reply with {self.token} if it is ready to ship; "
                f"otherwise list concrete, actionable fixes.\n\nTask: {task}",
                context=draft.output,
            )
            steps[f"review_{round_}"] = review
            approved = self.token in review.output
            self.tracer.emit("review", "reflection", round=round_, approved=approved)
            if approved:
                return OrchestrationResult(draft.output, steps, {"rounds": round_, "approved": True})
            if round_ == self.max_rounds:
                break
            draft = await self.generator.run(
                f"Revise your draft to address every point of feedback.\n\nTask: {task}",
                context=f"Previous draft:\n{draft.output}\n\nFeedback:\n{review.output}",
            )
            steps[f"draft_{round_ + 1}"] = draft
        return OrchestrationResult(draft.output, steps, {"rounds": self.max_rounds, "approved": False})


class Debate:
    """Several agents argue over multiple rounds, seeing each other's positions; a judge decides."""

    def __init__(
        self,
        debaters: Sequence[Agent],
        judge: Agent,
        *,
        rounds: int = 2,
        tracer: Tracer | None = None,
    ) -> None:
        if len(debaters) < 2:
            raise ValueError("a debate needs at least two debaters")
        self.debaters, self.judge, self.rounds = list(debaters), judge, rounds
        self.tracer = tracer or NullTracer()

    async def run(self, question: str) -> OrchestrationResult:
        steps: dict[str, AgentResult] = {}
        positions: dict[str, str] = {}
        for r in range(1, self.rounds + 1):

            async def argue(agent: Agent, r: int = r) -> AgentResult:
                others = "\n\n".join(f"{n}: {p}" for n, p in positions.items() if n != agent.name)
                prompt = (
                    f"Question: {question}\nState your position and strongest argument."
                    if r == 1
                    else f"Question: {question}\nRebut the other positions or refine yours."
                )
                return await agent.run(prompt, context=others or None)

            results = await asyncio.gather(*(argue(a) for a in self.debaters))
            for res in results:
                positions[res.agent] = res.output
                steps[f"{res.agent}_r{r}"] = res
            self.tracer.emit("debate_round", "debate", round=r)
        transcript = "\n\n".join(f"<{n}>\n{p}\n</{n}>" for n, p in positions.items())
        verdict = await self.judge.run(f"Decide the question on the merits: {question}", context=transcript)
        steps[self.judge.name] = verdict
        return OrchestrationResult(verdict.output, steps, {"rounds": self.rounds})
