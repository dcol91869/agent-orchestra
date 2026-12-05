"""Hierarchical multi-agent research team (Supervisor pattern).

A supervisor plans the work and delegates to three specialists exposed as tools:

    supervisor ──┬── researcher  (web_search tool)
                 ├── analyst     (calculator tool)
                 └── writer

The researcher and analyst are dispatched in the same turn and run in parallel;
the writer is called once their results are in.

    python examples/research_team.py            # offline, scripted
    python examples/research_team.py --live     # real model
"""

import asyncio
import json

from _common import args, finish, llm, safe_eval, tracer

from agent_orchestra import Agent, Budget, Supervisor, tool
from agent_orchestra.llm import call, calls

CORPUS = {
    "agent adoption": "Industry surveys in 2026 report that a majority of large enterprises run at least one "
    "production AI agent, most commonly for customer support, coding and document review.",
    "multi-agent": "Multi-agent systems split work across specialised agents coordinated by an orchestrator; "
    "reported benefits include parallelism and separation of concerns, at the cost of extra tokens.",
    "governance": "Regulators increasingly expect human oversight, logging and risk controls for autonomous "
    "AI systems, e.g. the EU AI Act's record-keeping and human-oversight obligations for high-risk systems.",
}


@tool
def web_search(query: str, max_results: int = 3) -> list[str]:
    """Search an (offline) knowledge base and return matching snippets.

    Args:
        query: Keywords to search for.
        max_results: Maximum snippets to return.
    """
    q = query.lower()
    hits = [text for key, text in CORPUS.items() if any(w in q for w in key.split())]
    return hits[:max_results] or ["no results"]


@tool
def calculator(expression: str) -> float:
    """Evaluate an arithmetic expression, e.g. '1200 * 0.35'.

    Args:
        expression: Arithmetic using + - * / ** % and parentheses.
    """
    return safe_eval(expression)


# ── offline policies: what a well-behaved model would do at each step ──────────
def researcher_policy(t):
    if t.step == 0:
        return calls(("web_search", {"query": "agent adoption"}), ("web_search", {"query": "governance"}))
    snippets = [s for m in t.messages if m.name == "web_search" for s in json.loads(m.content)]
    return "Key findings:\n" + "\n".join(f"- {s}" for s in snippets)


def analyst_policy(t):
    if t.step == 0:
        return call("calculator", expression="(4 * 2500) * 1.3")
    return (
        f"A 4-agent pipeline at ~2,500 tokens per agent plus 30% coordination overhead costs "
        f"~{float(t.tool_results['calculator']):,.0f} tokens per task."
    )


def writer_policy(t):
    return (
        "# Briefing: Multi-agent AI in the enterprise\n\n"
        "**Adoption.** Production agents are now mainstream in large enterprises, led by support, "
        "coding and document-review use cases.\n\n"
        "**Economics.** Orchestration buys parallelism and specialisation but costs tokens: a 4-agent "
        "pipeline runs ~13,000 tokens per task including coordination overhead.\n\n"
        "**Governance.** Expect obligations around human oversight, logging and risk management; "
        "build budgets, approval gates and traces in from day one."
    )


def supervisor_policy(t):
    if t.step == 0:
        return calls(
            ("ask_researcher", {"task": "Research enterprise adoption of AI agents and governance trends."}),
            ("ask_analyst", {"task": "Estimate the token cost of a 4-agent pipeline."}),
        )
    if t.step == 1:
        r = t.tool_results
        return call(
            "ask_writer",
            task="Write a concise executive briefing on multi-agent AI.",
            context=f"Research:\n{r['ask_researcher']}\n\nAnalysis:\n{r['ask_analyst']}",
        )
    return t.tool_results["ask_writer"]


async def main():
    tr = tracer()
    researcher = Agent(
        "researcher",
        llm(researcher_policy),
        tools=[web_search],
        tracer=tr,
        instructions="You are a meticulous researcher. Use web_search, cite only what you find.",
    )
    analyst = Agent(
        "analyst",
        llm(analyst_policy),
        tools=[calculator],
        tracer=tr,
        instructions="You are a quantitative analyst. Always compute numbers with the calculator.",
    )
    writer = Agent(
        "writer",
        llm(writer_policy),
        tracer=tr,
        instructions="You are an executive writer. Produce crisp markdown briefings.",
    )
    team = Supervisor(llm(supervisor_policy), [researcher, analyst, writer], budget=Budget(max_steps=8), tracer=tr)
    result = await team.run("Prepare an executive briefing on the state of multi-agent AI in the enterprise.")
    finish("SUPERVISOR OUTPUT", result, tr)
    print(f"delegation order: {result.metadata['delegations']}")


if __name__ == "__main__":
    args()
    asyncio.run(main())
