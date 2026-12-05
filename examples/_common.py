"""Shared helpers for the examples.

Every example runs fully offline by default using deterministic scripted
policies, so you can see the orchestration mechanics with no API key. Pass
``--live`` (with ``ANTHROPIC_API_KEY`` or ``OPENAI_API_KEY`` set) to run the exact
same agent graph against a real model.
"""

from __future__ import annotations

import argparse
import ast
import operator
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_orchestra import Tracer  # noqa: E402
from agent_orchestra.llm import LLM, FunctionLLM  # noqa: E402

_ARGS = None


def args() -> argparse.Namespace:
    global _ARGS
    if _ARGS is None:
        p = argparse.ArgumentParser()
        p.add_argument("--live", action="store_true", help="use a real LLM instead of offline policies")
        p.add_argument("--quiet", action="store_true", help="hide the event trace")
        p.add_argument("--trace", help="write the full JSON trace to this path")
        _ARGS = p.parse_args()
    return _ARGS


def llm(policy) -> LLM:
    """Real model when --live, otherwise the scripted offline policy."""
    if not args().live:
        return FunctionLLM(policy)
    if os.getenv("ANTHROPIC_API_KEY"):
        from agent_orchestra.llm import AnthropicLLM

        return AnthropicLLM()
    if os.getenv("OPENAI_API_KEY"):
        from agent_orchestra.llm import OpenAILLM

        return OpenAILLM()
    sys.exit("--live needs ANTHROPIC_API_KEY or OPENAI_API_KEY")


def tracer() -> Tracer:
    return Tracer(verbose=not args().quiet)


def finish(title: str, result, tr: Tracer) -> None:
    bar = "=" * 78
    print(f"\n{bar}\n{title}\n{bar}\n{result.output}\n{bar}")
    s = tr.summary()
    print(f"agents: {', '.join(s['agents'])}")
    print(f"events: {s['events']}  tool calls: {s['tool_calls']}  tokens: {result.usage.total}")
    if args().trace:
        tr.to_json(args().trace)
        print(f"trace written to {args().trace}")


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.Mod: operator.mod,
}


def safe_eval(expr: str) -> float:
    """Evaluate arithmetic without ``eval`` - a safe calculator for agents."""

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError(f"unsupported expression: {ast.dump(node)}")

    return ev(ast.parse(expr, mode="eval").body)
