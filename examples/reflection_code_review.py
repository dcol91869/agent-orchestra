"""Generator ↔ critic self-improvement loop (Reflection pattern).

A coder drafts a function; a reviewer with a *real* test-runner tool executes
the draft against test cases and either approves it or returns concrete fixes.

    python examples/reflection_code_review.py
"""

import asyncio
import re

from _common import args, finish, llm, tracer

from agent_orchestra import Agent, Reflection, tool
from agent_orchestra.llm import call

V1 = """def parse_abn(abn):
    return abn.replace(" ", "")"""

V2 = '''def parse_abn(abn: str) -> str:
    """Normalise and validate an Australian Business Number (ABN)."""
    digits = "".join(ch for ch in abn if ch.isdigit())
    if len(digits) != 11:
        raise ValueError("ABN must contain 11 digits")
    weights = [10, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19]
    nums = [int(d) for d in digits]
    nums[0] -= 1
    if sum(w * n for w, n in zip(weights, nums)) % 89:
        raise ValueError("ABN checksum is invalid")
    return digits'''

CASES = [("51 824 753 556", "51824753556", None), ("12 345 678 901", None, ValueError), ("123", None, ValueError)]


@tool
def run_tests(code: str) -> str:
    """Execute candidate code for `parse_abn` against the test suite.

    Args:
        code: Python source defining parse_abn.
    """
    ns: dict = {}
    exec(compile(code, "<candidate>", "exec"), ns)  # demo only - sandbox untrusted code in production
    fn, report = ns["parse_abn"], []
    for arg, expected, exc in CASES:
        try:
            out = fn(arg)
            ok = exc is None and out == expected
            report.append(f"{'PASS' if ok else 'FAIL'} parse_abn({arg!r}) -> {out!r}")
        except Exception as e:  # noqa: BLE001
            ok = exc is not None and isinstance(e, exc)
            report.append(f"{'PASS' if ok else 'FAIL'} parse_abn({arg!r}) raised {type(e).__name__}")
    return "\n".join(report)


def coder_policy(t):
    return f"```python\n{V2 if 'Feedback' in t.task else V1}\n```"


def reviewer_policy(t):
    if t.step == 0:
        code = re.search(r"```python\n(.*?)```", t.task, re.S).group(1)
        return call("run_tests", code=code)
    results = t.tool_results["run_tests"]
    if "FAIL" in results:
        return (
            f"Test results:\n{results}\n\nFixes required:\n1. Strip all non-digits, not only spaces.\n"
            "2. Reject inputs that are not exactly 11 digits.\n3. Validate the ABN modulus-89 checksum.\n"
            "4. Add type hints and a docstring."
        )
    return f"Test results:\n{results}\n\nAPPROVED"


async def main():
    tr = tracer()
    coder = Agent(
        "coder",
        llm(coder_policy),
        tracer=tr,
        instructions="You write production-quality Python. Reply with one ```python block.",
    )
    reviewer = Agent(
        "reviewer",
        llm(reviewer_policy),
        tools=[run_tests],
        tracer=tr,
        instructions="You are a strict code reviewer. Always run the tests before judging.",
    )
    loop = Reflection(coder, reviewer, max_rounds=3, tracer=tr)
    result = await loop.run("Write parse_abn(abn) that normalises and validates an Australian Business Number.")
    finish(f"APPROVED={result.metadata['approved']} after {result.metadata['rounds']} round(s)", result, tr)


if __name__ == "__main__":
    args()
    asyncio.run(main())
