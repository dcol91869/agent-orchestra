"""The core agent: an LLM in a reason → act → observe loop with typed tools."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from dataclasses import dataclass, field

from .guardrails import ALLOW_ALL, ApprovalPolicy, Budget, BudgetExceeded
from .llm.base import LLM
from .memory import window
from .messages import Message, ToolCall, Usage
from .tools import Tool, ToolError, ToolRegistry, tool
from .tracing import NullTracer, Tracer


@dataclass
class AgentResult:
    agent: str
    output: str
    messages: list[Message]
    steps: int
    usage: Usage = field(default_factory=Usage)
    stopped_by: str = "completed"

    def __str__(self) -> str:
        return self.output


class Agent:
    """An autonomous, tool-using agent.

    Each :meth:`run` executes the loop::

        while not done:
            response = llm(history, tools)        # reason
            if response has tool calls:
                results = run tools concurrently  # act (guarded by policy)
                history += results                # observe
            else:
                return response.content           # final answer

    Agents are stateless between runs unless ``persistent=True``, which keeps
    the conversation so follow-up tasks build on prior context.
    """

    def __init__(
        self,
        name: str,
        llm: LLM,
        *,
        instructions: str = "You are a helpful, precise assistant.",
        tools: Iterable[Tool] = (),
        budget: Budget | None = None,
        policy: ApprovalPolicy = ALLOW_ALL,
        tracer: Tracer | None = None,
        memory_window: int | None = None,
        persistent: bool = False,
        description: str | None = None,
    ) -> None:
        self.name = name
        self.llm = llm
        self.instructions = instructions
        self.tools = ToolRegistry(tools)
        self.budget_template = budget
        self.policy = policy
        self.tracer = tracer or NullTracer()
        self.memory_window = memory_window
        self.persistent = persistent
        self.description = description or instructions.split(".")[0]
        self._history: list[Message] = []

    def __repr__(self) -> str:
        return f"Agent({self.name!r}, tools={[t.name for t in self.tools]})"

    async def run(self, task: str, *, context: str | None = None, budget: Budget | None = None) -> AgentResult:
        budget = budget or self._fresh_budget()
        prompt = f"{task}\n\n<context>\n{context}\n</context>" if context else task
        history = self._history if self.persistent else []
        history.append(Message.user(prompt))
        usage = Usage()
        steps = 0
        self.tracer.emit("agent_start", self.name, task=task)

        try:
            while True:
                response = await self.llm.complete(
                    window(history, self.memory_window),
                    system=self.instructions,
                    tools=self.tools.specs,
                )
                steps += 1
                usage = usage + response.usage
                budget.record_step(response.usage)
                history.append(Message.assistant(response.content, response.tool_calls))
                self.tracer.emit(
                    "llm_response",
                    self.name,
                    text=response.content,
                    tool_calls=[c.name for c in response.tool_calls],
                    tokens=response.usage.total,
                )
                if not response.wants_tools:
                    self.tracer.emit("agent_finish", self.name, output=response.content, steps=steps)
                    return AgentResult(self.name, response.content, list(history), steps, usage)

                budget.record_tool_calls(len(response.tool_calls))
                results = await asyncio.gather(*(self._run_tool(c) for c in response.tool_calls))
                history.extend(Message.tool(c, r) for c, r in zip(response.tool_calls, results, strict=True))
        except BudgetExceeded as exc:
            self.tracer.emit("budget_exceeded", self.name, reason=str(exc))
            last = next((m.content for m in reversed(history) if m.content and m.role.value == "assistant"), "")
            return AgentResult(self.name, last or f"[halted: {exc}]", list(history), steps, usage, stopped_by=str(exc))

    async def _run_tool(self, call: ToolCall) -> str:
        try:
            t = self.tools.get(call.name)
        except ToolError as exc:
            self.tracer.emit("tool_error", self.name, tool=call.name, error=str(exc))
            return f"ERROR: {exc}"
        allowed, reason = await self.policy.check(self.name, call, t.requires_approval)
        if not allowed:
            self.tracer.emit("tool_blocked", self.name, tool=call.name, reason=reason)
            return f"BLOCKED: {reason}"
        self.tracer.emit("tool_call", self.name, tool=call.name, args=call.arguments)
        try:
            result = await t.invoke(call.arguments)
        except Exception as exc:  # tool failures are observations, not crashes
            self.tracer.emit("tool_error", self.name, tool=call.name, error=repr(exc))
            return f"ERROR: {type(exc).__name__}: {exc}"
        self.tracer.emit("tool_result", self.name, tool=call.name, result=result)
        return result

    def _fresh_budget(self) -> Budget:
        if self.budget_template is None:
            return Budget()
        b = self.budget_template
        return Budget(b.max_steps, b.max_tool_calls, b.max_tokens)

    def reset(self) -> None:
        self._history.clear()

    def as_tool(self, name: str | None = None, description: str | None = None) -> Tool:
        """Expose this agent as a tool so another agent can delegate to it.

        This is the building block for hierarchical (supervisor/worker) systems.
        """
        agent = self

        async def delegate(task: str, context: str = "") -> str:
            result = await agent.run(task, context=context or None)
            return result.output

        t = tool(
            delegate,
            name=name or f"ask_{self.name}",
            description=description or f"Delegate a sub-task to the {self.name} agent: {self.description}",
        )
        t.parameters["properties"]["task"]["description"] = "A clear, self-contained instruction."
        t.parameters["properties"]["context"]["description"] = "Relevant facts the worker needs."
        t.metadata["agent"] = self.name
        return t
