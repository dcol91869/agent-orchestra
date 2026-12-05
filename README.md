# agent-orchestra

**A compact, dependency-free Python framework for agentic AI and multi-agent orchestration.**

[![CI](https://github.com/dcol91869/agent-orchestra/actions/workflows/ci.yml/badge.svg)](https://github.com/dcol91869/agent-orchestra/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![Dependencies](https://img.shields.io/badge/core%20dependencies-0-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

`agent-orchestra` implements the core ideas behind modern agent systems (tool-using agents, hierarchical delegation, parallel fan-out, DAG workflows, self-critique loops, debate) in about 1,500 lines of readable, fully typed, async Python. It also builds in the controls that production and regulated deployments need: **budgets, tool allow/deny-lists, human-in-the-loop approval and structured audit traces**.

It works with **Anthropic Claude**, **OpenAI-compatible** endpoints (OpenAI, Azure, vLLM, Ollama, LiteLLM), or a **deterministic offline LLM**. Every example and test runs without an API key.

---

## Contents

- [Why this exists](#why-this-exists)
- [Quick start](#quick-start)
- [Architecture](#architecture)
- [Orchestration patterns](#orchestration-patterns)
- [Guardrails and governance](#guardrails-and-governance)
- [Examples](#examples)
- [Testing](#testing)
- [Design notes](#design-notes)

## Why this exists

Agent frameworks are often large and full of abstractions, which makes it hard to see what the model is actually doing. This project takes the opposite approach:

| Principle | What it means here |
|---|---|
| **Transparent** | The agent loop is about 60 lines. Every LLM turn, tool call, block and retry is a structured trace event. |
| **Provider-agnostic** | One neutral message format; thin adapters translate to each vendor's wire format. |
| **Safe by default** | Step and tool-call budgets are always on. Tools can require approval. Tool failures are fed back to the model as observations instead of crashing the run. |
| **Composable** | Any agent can become a tool (`agent.as_tool()`), so patterns nest inside each other: a Workflow node can be a Supervisor whose workers run a Reflection loop. |
| **Testable** | `ScriptedLLM` / `FunctionLLM` make multi-agent behaviour deterministic for unit tests and CI. |

## Quick start

```bash
git clone https://github.com/dcol91869/agent-orchestra.git
cd agent-orchestra
pip install -e ".[dev]"          # core has zero runtime dependencies
pip install -e ".[anthropic]"    # optional: Claude adapter
pytest                           # 28 tests, no API key needed
python examples/research_team.py # offline demo with a live event trace
```

### A tool-using agent in 15 lines

```python
import asyncio
from agent_orchestra import Agent, tool
from agent_orchestra.llm import AnthropicLLM

@tool
def get_exchange_rate(base: str, quote: str) -> float:
    """Return the spot FX rate.

    Args:
        base: ISO currency code, e.g. AUD.
        quote: ISO currency code, e.g. USD.
    """
    return 0.66  # call a real API here

agent = Agent("fx", AnthropicLLM(), tools=[get_exchange_rate],
              instructions="You are a treasury analyst.")
print(asyncio.run(agent.run("How many USD is AUD 25,000?")))
```

The `@tool` decorator builds the JSON schema from the type hints (`int`, `float`, `list[str]`, `Literal[...]`, `Optional`, …) and the Google-style docstring. The model sees a precise schema, and arguments are validated before your function runs.

## Architecture

```mermaid
flowchart TB
    subgraph Orchestration["Orchestration layer"]
        SEQ[Sequential] --- PAR[Parallel] --- SUP[Supervisor] --- RTR[Router] --- REF[Reflection] --- DEB[Debate] --- WF[Workflow DAG]
    end
    subgraph Agent["Agent runtime"]
        LOOP["reason → act → observe loop"]
        TOOLS[Typed tool registry]
        MEM[Windowed memory]
    end
    subgraph Controls["Governance"]
        BUD[Budget]
        POL[Approval policy / HITL]
        TRC[Tracer / audit log]
    end
    subgraph Providers["LLM adapters"]
        ANT[AnthropicLLM]
        OAI[OpenAILLM]
        MOCK[Scripted / Function LLM]
    end
    BB[(Blackboard<br/>shared state)]

    Orchestration --> Agent
    Agent --> Providers
    LOOP --> TOOLS
    LOOP --> MEM
    Controls -. enforced on .-> LOOP
    WF --> BB
```

### The agent loop

```mermaid
sequenceDiagram
    participant U as Caller
    participant A as Agent
    participant L as LLM
    participant P as ApprovalPolicy
    participant T as Tools
    U->>A: run(task)
    loop until final answer or budget exhausted
        A->>L: history + tool schemas
        L-->>A: text and/or tool calls
        alt tool calls requested
            par each call concurrently
                A->>P: check(call)
                P-->>A: allow / block (+ human reviewer)
                A->>T: invoke(validated args)
                T-->>A: result or error as observation
            end
        else no tool calls
            A-->>U: AgentResult(output, steps, usage, messages)
        end
    end
```

### Package layout

```
src/agent_orchestra/
├── agent.py              # Agent loop, AgentResult, agent.as_tool()
├── tools.py              # @tool decorator, schema inference, validation, registry
├── guardrails.py         # Budget, ApprovalPolicy (allow/deny lists, human reviewer)
├── memory.py             # tool-call-safe context window, async Blackboard
├── tracing.py            # structured event log, summaries, JSON export
├── messages.py           # provider-neutral Message / ToolCall / Usage
├── llm/
│   ├── anthropic.py      # Claude Messages API adapter
│   ├── openai.py         # Chat Completions adapter (any compatible server)
│   └── mock.py           # ScriptedLLM, FunctionLLM for tests and offline demos
└── orchestration/
    ├── patterns.py       # Sequential, Parallel, Supervisor, Router, Reflection, Debate
    └── graph.py          # Workflow: DAG execution, conditions, retries, Mermaid export
```

## Orchestration patterns

| Pattern | Topology | Use it when |
|---|---|---|
| `Sequential` | A → B → C | Staged refinement (draft → edit → format) |
| `Parallel` | fan-out → fan-in | Independent analyses merged by an aggregator agent or function; bounded concurrency |
| `Supervisor` | manager ⇄ workers-as-tools | Open-ended tasks where an LLM should plan, delegate, review and re-delegate |
| `Router` | classify → one specialist | Triage (support desks, intake), saving cost by running only one specialist |
| `Reflection` | generator ⇄ critic | Quality gates: loop until the critic says `APPROVED` or the round limit is hit |
| `Debate` | N debaters × rounds → judge | Adversarial reasoning and stress-testing a position |
| `Workflow` | arbitrary DAG | Known process graphs with parallel branches, conditional nodes, retries and pure-Python steps |

```python
from agent_orchestra import Supervisor, Workflow, Reflection

# Hierarchical: the manager's LLM decides who to call, in what order, and when to stop.
team = Supervisor(llm, [researcher, analyst, writer])

# Declarative DAG: nodes start as soon as their dependencies finish.
wf = Workflow(output="memo")
wf.add("ip",      ip_agent,      prompt="IP review: {input}")
wf.add("privacy", privacy_agent, prompt="Privacy review: {input}")
wf.add("score",   score_fn,      deps=["ip", "privacy"])          # plain Python node
wf.add("escalate", partner_agent, deps=["score"], when=lambda o: "HIGH" in o["score"])
wf.add("memo",    writer,        deps=["ip", "privacy", "score"], prompt="{ip}\n{privacy}\n{score}")
print(wf.mermaid())   # diagram of the graph

# Patterns compose: a Reflection loop is just another async callable a Workflow node can use.
```

## Guardrails and governance

Autonomous systems need limits, oversight and records. These are built into the runtime, not added afterwards.

```python
from agent_orchestra import Agent, ApprovalPolicy, Budget, Tracer, tool

@tool(requires_approval=True)
def issue_refund(invoice_id: str, amount: float) -> str: ...

async def human_reviewer(agent: str, call) -> bool:
    return await ask_on_slack(f"{agent} wants {call.name}({call.arguments}). Approve?")

agent = Agent(
    "billing", llm, tools=[issue_refund, lookup_invoice],
    budget=Budget(max_steps=10, max_tool_calls=20, max_tokens=50_000),
    policy=ApprovalPolicy(deny=["delete_account"], reviewer=human_reviewer),
    tracer=(tracer := Tracer()),
)
...
tracer.to_json("audit/run-2026-12-05.json")   # complete, replayable record
```

- **Budgets** cap steps, tool calls and tokens. Pass one `Budget` to several runs to set a *global* ceiling on a whole multi-agent job. When a budget runs out, the run stops cleanly and returns its last output and the reason (`stopped_by`). It does not raise mid-workflow.
- **Approval policies** combine allow-lists, deny-lists and a sync or async reviewer callback for sensitive tools. A blocked call goes back to the model as an observation so it can change course.
- **Tracing** records every `agent_start`, `llm_response`, `tool_call`, `tool_blocked`, `tool_error`, `node_retry`, `budget_exceeded` … with timestamps. You can export it for audit logs, debugging or evaluation datasets.

These map directly to the record-keeping, human-oversight and risk-management expectations of frameworks such as the EU AI Act and NIST AI RMF.

## Examples

All examples run offline with scripted policies that show realistic behaviour. Add `--live` (with `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` set) to run the same agent graph against a real model. Add `--trace out.json` to save the audit trail.

| Example | Pattern | What it shows |
|---|---|---|
| [`research_team.py`](examples/research_team.py) | Supervisor | Manager delegates to researcher (search tool) and analyst (safe calculator) **in parallel**, then a writer |
| [`due_diligence_dag.py`](examples/due_diligence_dag.py) | Workflow DAG | Tech M&A due diligence: IP, privacy and security reviewers in parallel → deterministic risk score → **conditional** partner escalation → memo |
| [`reflection_code_review.py`](examples/reflection_code_review.py) | Reflection | Coder ⇄ reviewer; the reviewer **actually executes the tests** (ABN checksum validator) and approves on the second round |
| [`support_router.py`](examples/support_router.py) | Router + HITL | Ticket triage to billing, tech or legal; refunds go through an **approval gate** |

Sample (abridged) trace from `research_team.py`:

```
[  0.001s] supervisor         llm_response   tool_calls=["ask_researcher", "ask_analyst"]
[  0.001s] researcher         tool_call      tool=web_search, args={"query": "agent adoption"}
[  0.001s] analyst            tool_call      tool=calculator, args={"expression": "(4 * 2500) * 1.3"}
[  0.002s] analyst            agent_finish   output=A 4-agent pipeline ... ~13,000 tokens per task.
[  0.002s] supervisor         tool_call      tool=ask_writer, args={"task": "Write a concise executive briefing..."}
[  0.003s] supervisor         agent_finish   output=# Briefing: Multi-agent AI in the enterprise ...
```

## Testing

```bash
pytest          # unit + orchestration + adapter wire-format + doctests
ruff check .    # lint
```

The suite covers schema inference and validation, parallel tool execution, error recovery, step/token/tool budgets (including shared budgets), approval and HITL flows, memory windowing that never orphans tool results, every orchestration pattern, DAG cycle detection, conditional skipping and retries, and the Anthropic/OpenAI wire formats (with fake clients, so no network is needed). CI runs on Python 3.10 to 3.13.

## Design notes

- **Async-first.** Parallel tool calls, parallel workers and DAG branches all use `asyncio.gather`, bounded by semaphores. Sync tools run in a thread pool automatically.
- **Errors are observations.** Unknown tools, bad arguments, policy blocks and exceptions are returned to the model as `ERROR:` / `BLOCKED:` messages. Agents can recover, which matches how frontier models are trained to use tools.
- **Context safety.** `memory_window` trims history but never separates an assistant tool call from its results. A split would produce a transcript that providers reject.
- **No hidden prompts.** The only prompt text the framework adds is the short, inspectable instruction inside each orchestration pattern.
- **Extending.** To add a provider, subclass `LLM` and implement one method: `complete(messages, system=, tools=)`. To add a pattern, write a class with `async run(task) -> OrchestrationResult`.

## Roadmap

- Streaming responses and token-level tracing
- OpenTelemetry exporter for traces
- Persistent checkpoints so long workflows can resume
- MCP (Model Context Protocol) tool-server integration
- Evaluation harness that replays traces against new models

## License

MIT. See [LICENSE](LICENSE).
